#!/usr/bin/env python3
"""ONNX model -> model.tsm, the flat file the C engine (c/src/tsm_model.c) runs.

    python3 tools/convert_model.py Sources/TasmeeEngine/Model/tasmee/model.int8.onnx \
        Sources/TasmeeEngine/Resources/tasmee/tokens.txt Sources/TasmeeEngine/Model/tasmee/model.tsm

What it does, in order:

1. Fixes the batch size to 1 and runs the graph once in numpy (tools/onnx_numpy.py). Every
   tensor then has a concrete shape, and every tensor that does not depend on the audio or the
   stream state is a constant: all the Shape/Gather/Concat/... shape arithmetic folds away.
2. The few tensors that depend only on `processed_lens` (how many frames the stream has seen)
   are attention and padding masks. They are evaluated here for processed_lens = 0, 32, 64, ...
   until they stop changing and stored as a small table; the C code picks a row by chunk index.
   After that the C engine has no integer or boolean tensors at all.
3. Fuses the fixed patterns of the export into single ops: DynamicQuantizeLinear feeds
   MatMulInteger + Cast + Mul + Add (one quantized linear layer), and the two spellings of the
   Swoosh activations become one unary op each. Fused ops do the same float operations in the
   same order as the graph, so each op can be checked against onnxruntime tensor for tensor.
4. Plans memory: every temporary gets an offset in one arena, reusing space by lifetime;
   Reshape/Unsqueeze share their input's storage.
5. Writes the file (format below) and, next to it, <out>.map.json for tools/verify_model.py:
   which ONNX tensor each C tensor is.

File format, little-endian, version 1 (see also c/src/tsm_model.h):

    header   64 x u32: magic 'TSM1', version, n_tensors, n_ops, n_states, arena_bytes,
                 state_bytes, input tensor, output tensor, chunk frames T, chunk shift,
                 feature dim, output frames, vocab, n_mask_rows, tokens offset, tokens bytes,
                 tensors offset, ops offset, states offset, data offset, data bytes,
                 front end offset, front end bytes, 0...
    tensors  n_tensors x { u8 kind (0 const, 1 arena, 2 state), u8 dtype (0 f32, 1 u8, 2 i8,
                 3 i32), u8 ndim, u8 0, i32 dims[4], u32 offset, u32 bytes }
                 offset: const -> from the start of the data block; arena / state -> in that block
    ops      n_ops x { u16 opcode, u8 n_in, u8 0, i32 in[4], i32 out, i32 ia[10], f32 fa[4] }
    states   n_states x { i32 state tensor, i32 tensor holding its next value }
    tokens   vocab NUL-terminated UTF-8 strings
    front end  u32 sample rate, frame length, frame shift, FFT size, mel bins, weight count;
                 f32 pre-emphasis, energy floor; f32 window[frame length]; u32 first FFT bin and
                 u32 bin count per mel filter; f32 weights; (pad to 8) f64 cos and sin of
                 2 pi k / FFT size for k < FFT size / 2
    data     constants, each aligned to 64 bytes

Build tool only (needs `onnx` and `numpy`); nothing here ships in the library.
"""
import json
import struct
import sys
from collections import Counter, defaultdict

import numpy as np
import onnx

import onnx_numpy as on

MAGIC = 0x314D5354  # 'TSM1'
VERSION = 1

OPCODES = ['CONV', 'DQL', 'QMATMUL', 'MATMUL', 'ADD', 'SUB', 'MUL', 'POW', 'SWOOSH_A', 'SWOOSH_B',
           'SIGMOID', 'TANH', 'SOFTMAX', 'LOGSOFTMAX', 'REDUCE_MEAN', 'REDUCE_SUM',
           'GATHER_ELEMENTS', 'TRANSPOSE', 'SLICE', 'CONCAT', 'EXPAND', 'MASKFILL']
OP = {name: i for i, name in enumerate(OPCODES)}
DTYPES = {np.dtype(np.float32): 0, np.dtype(np.uint8): 1, np.dtype(np.int8): 2, np.dtype(np.int32): 3}
KIND_CONST, KIND_ARENA, KIND_STATE = 0, 1, 2
ALIGN = 64
DATA, PLEN = 1, 2


class Converter:
    def __init__(self, model):
        self.model = model
        self.g = model.graph
        on.fix_batch(model)
        feeds = on.zero_inputs(model)
        self.values, self.const = on.trace(model, feeds)
        self.feeds = feeds
        self.producer = {}
        self.consumers = defaultdict(list)
        for node in self.g.node:
            for o in node.output:
                self.producer[o] = node
            for i in node.input:
                self.consumers[i].append(node)
        self.graph_outputs = [o.name for o in self.g.output]
        self._dependencies()
        self._mask_rows()
        # C tensors
        self.tensors = []        # dicts: kind, dtype, shape, data / storage, name
        self.tid = {}            # ONNX data tensor name -> C tensor id
        self.const_key = {}
        self.storage_of = {}     # C tensor id -> storage root id (alias groups)
        self.ops = []            # dicts: op, ins, out, ia, fa, name
        self.used = set()        # ONNX node output names swallowed by a fused op

    # --- analysis -------------------------------------------------------------------------

    def _dependencies(self):
        dep = {}
        for v in self.g.input:
            dep[v.name] = PLEN if v.name == 'processed_lens' else DATA
        for node in self.g.node:
            d = 0
            if node.op_type != 'Shape':
                for i in node.input:
                    d |= dep.get(i, 0)
            for o in node.output:
                dep[o] = d
        self.dep = dep

    def _mask_rows(self):
        """Values of every processed_lens-only tensor for 0, 32, 64, ... frames seen."""
        mask_nodes = [n for n in self.g.node if self.dep[n.output[0]] == PLEN]
        step = int(self.values['new_processed_lens'][0])   # with processed_lens = 0
        rows = []
        for k in range(16):
            vals = dict(self.values)
            vals['processed_lens'] = np.array([k * step], np.int64)
            for node in mask_nodes:
                outs = on.run_node(node, [vals[i] if i else None for i in node.input])
                for name, v in zip(node.output, outs):
                    vals[name] = np.asarray(v)
            rows.append({o: vals[o] for n in mask_nodes for o in n.output})
        # Only what the audio path reads has to settle: the Where conditions.
        read = {i for n in self.g.node if self.dep[n.output[0]] & DATA for i in n.input if self.dep.get(i, 0) == PLEN}
        same = lambda a, b: all(np.array_equal(a[k], b[k]) for k in read)
        first_stable = next(k for k in range(16) if all(same(rows[k], rows[j]) for j in range(k, 16)))
        assert first_stable <= 8, 'masks still changing after 8 chunks'
        self.mask_rows = rows[:first_stable + 1]
        self.frames_per_chunk = step

    def is_const(self, name):
        return name in self.const

    def is_data(self, name):
        return bool(self.dep.get(name, 0) & DATA)

    def only_consumer(self, name, op_type=None):
        cs = self.consumers[name]
        assert len(cs) == 1 and name not in self.graph_outputs, (name, [c.op_type for c in cs])
        assert op_type is None or cs[0].op_type == op_type, (name, cs[0].op_type, op_type)
        return cs[0]

    def scalar(self, name):
        assert self.is_const(name) and self.values[name].size == 1, name
        return float(self.values[name].reshape(-1)[0])

    # --- C tensors ------------------------------------------------------------------------

    def add_const(self, array, name=''):
        array = np.ascontiguousarray(array)
        assert array.dtype in DTYPES, array.dtype
        key = (array.dtype.str, array.shape, array.tobytes())
        if key not in self.const_key:
            assert array.ndim <= 4, array.shape
            self.const_key[key] = len(self.tensors)
            self.tensors.append(dict(kind=KIND_CONST, dtype=array.dtype, shape=list(array.shape), data=array, name=name))
        return self.const_key[key]

    def data_tensor(self, name, dtype=np.float32, alias_of=None):
        """The C tensor of an ONNX data tensor, made on first use."""
        if name in self.tid:
            return self.tid[name]
        v = self.values[name]
        assert v.ndim <= 4, (name, v.shape)
        is_input = name in self.feeds
        t = len(self.tensors)
        self.tensors.append(dict(kind=KIND_STATE if is_input and name != 'x' else KIND_ARENA,
                                 dtype=np.dtype(dtype), shape=list(v.shape), name=name))
        self.tid[name] = t
        self.storage_of[t] = t if alias_of is None else self.storage_of[alias_of]
        return t

    def operand(self, name):
        """Tensor id of an op input: a constant or a data tensor that already exists."""
        if self.is_const(name):
            v = self.values[name]
            assert v.dtype == np.float32, (name, v.dtype)
            return self.add_const(v, name)
        assert name in self.tid or name in self.feeds, 'used before made: ' + name
        return self.data_tensor(name)

    def emit(self, op, ins, out_name, ia=(), fa=(), out_dtype=np.float32):
        out = self.data_tensor(out_name, out_dtype)
        assert len(ins) <= 4 and len(ia) <= 10 and len(fa) <= 4
        self.ops.append(dict(op=op, ins=list(ins), out=out, ia=list(ia), fa=list(fa), name=out_name))
        return out

    def alias(self, out_name, in_name):
        self.data_tensor(out_name, alias_of=self.operand(in_name))

    # --- lowering -------------------------------------------------------------------------

    def lower(self):
        for node in self.g.node:
            out = node.output[0]
            if out in self.used or not self.is_data(out):
                continue
            getattr(self, 'op_' + node.op_type)(node)
        for name in self.graph_outputs:
            assert name in self.tid or name == 'new_processed_lens', name

    def op_Reshape(self, node):
        self.alias(node.output[0], node.input[0])

    op_Unsqueeze = op_Reshape

    def op_Conv(self, node):
        a = on.attrs(node)
        x, w, b = node.input
        wv = self.values[w]
        assert self.is_const(w) and self.is_const(b) and all(d == 1 for d in a['dilations'])
        if wv.ndim == 3:       # 1-d: a row of height 1
            wv = wv[:, :, None, :]
            strides, pads = [1, a['strides'][0]], [0, a['pads'][0], 0, a['pads'][1]]
        else:
            strides, pads = a['strides'], a['pads']
        group = a['group']
        channels = self.values[x].shape[1]
        assert group == 1 or (group == channels == wv.shape[0] and wv.shape[1] == 1), 'full or depthwise only'
        self.emit('CONV', [self.operand(x), self.add_const(wv, w), self.operand(b)], node.output[0],
                  ia=[group, wv.shape[2], wv.shape[3], strides[0], strides[1], pads[0], pads[1], pads[2], pads[3]])

    def op_DynamicQuantizeLinear(self, node):
        self.emit('DQL', [self.operand(node.input[0])], node.output[0], out_dtype=np.uint8)
        self.used.update(node.output[1:])

    def op_MatMulInteger(self, node):
        q, w, zp, wzp = node.input
        dql = self.producer[q]
        assert dql.op_type == 'DynamicQuantizeLinear' and zp == dql.output[2]
        assert self.is_const(w) and self.values[w].dtype == np.int8 and self.scalar(wzp) == 0
        cast = self.only_consumer(node.output[0], 'Cast')
        mul = self.only_consumer(cast.output[0], 'Mul')
        scales = self.producer[[i for i in mul.input if i != cast.output[0]][0]]
        assert scales.op_type == 'Mul' and scales.input[0] == dql.output[1]
        w_scale = self.scalar(scales.input[1])
        out, bias = mul.output[0], -1
        cs = self.consumers[out]
        if len(cs) == 1 and cs[0].op_type == 'Add' and out not in self.graph_outputs:
            other = [i for i in cs[0].input if i != out][0]
            if self.is_const(other) and self.values[other].ndim == 1:
                bias = self.add_const(self.values[other], other)
                out = cs[0].output[0]
        wv = self.values[w]                                   # [K, M]
        wt = np.ascontiguousarray(wv.T)                       # [M, K]: one output's weights in a row
        wsum = wv.astype(np.int32).sum(axis=0).astype(np.int32)
        self.emit('QMATMUL', [self.tid[q], self.add_const(wt, w), self.add_const(wsum, w + ':sum'), bias], out, fa=[w_scale])
        self.used.update([node.output[0], cast.output[0], scales.output[0], mul.output[0], out])

    def op_Mul(self, node):
        # A quantized layer's scale product is part of QMATMUL.
        if any(self.producer.get(i) is not None and self.producer[i].op_type == 'DynamicQuantizeLinear' for i in node.input):
            assert self.values[node.output[0]].size == 1
            return
        self.binary('MUL', node)

    def op_Add(self, node):
        self.binary('ADD', node)

    def op_Sub(self, node):
        if self.swoosh(node):
            return
        self.binary('SUB', node)

    def binary(self, op, node):
        self.emit(op, [self.operand(i) for i in node.input], node.output[0])

    def swoosh(self, sub):
        """Sub(x, b) opening one of the two exported Swoosh spellings; emits the fused op."""
        x, b = sub.input
        if not (self.is_const(b) and self.values[b].size == 1):
            return False
        s = sub.output[0]
        kinds = sorted(c.op_type for c in self.consumers[s])
        mul = [c for c in self.consumers[x] if c.op_type == 'Mul' and c.input[0] == x
               and self.is_const(c.input[1]) and self.values[c.input[1]].size == 1]
        if kinds == ['Exp', 'Where']:
            # l = log(exp(s) + 1); w = isinf(l) ? s : l; out = (w - x * k) - c
            exp = [c for c in self.consumers[s] if c.op_type == 'Exp'][0]
            add = self.only_consumer(exp.output[0], 'Add')
            assert add.input[0] == exp.output[0] and self.scalar(add.input[1]) == 1
            log = self.only_consumer(add.output[0], 'Log')
            cast = self.only_consumer(log.output[0], 'Cast')
            eq, where = sorted(self.consumers[cast.output[0]], key=lambda c: c.op_type)
            assert eq.op_type == 'Equal' and np.isposinf(self.scalar(eq.input[1])) and where.op_type == 'Where'
            assert list(where.input) == [eq.output[0], s, cast.output[0]]
            sub1 = self.only_consumer(where.output[0], 'Sub')
            inner = [exp, add, log, cast, eq, where]
            opcode = 'SWOOSH_B'
        elif kinds == ['Max', 'Sub']:
            # out = ((max(0, s) + log(1 + exp(-|0 - s|))) - x * k) - c
            mx, neg_s = sorted(self.consumers[s], key=lambda c: c.op_type)
            assert self.scalar(mx.input[0]) == 0 and mx.input[1] == s
            assert self.scalar(neg_s.input[0]) == 0 and neg_s.input[1] == s
            ab = self.only_consumer(neg_s.output[0], 'Abs')
            neg = self.only_consumer(ab.output[0], 'Neg')
            exp = self.only_consumer(neg.output[0], 'Exp')
            add = self.only_consumer(exp.output[0], 'Add')
            assert self.scalar(add.input[0]) == 1 and add.input[1] == exp.output[0]
            log = self.only_consumer(add.output[0], 'Log')
            add1 = self.only_consumer(log.output[0], 'Add')
            assert list(add1.input) == [mx.output[0], log.output[0]]
            sub1 = self.only_consumer(add1.output[0], 'Sub')
            inner = [mx, neg_s, ab, neg, exp, add, log, add1]
            opcode = 'SWOOSH_A'
        else:
            return False
        mul = [m for m in mul if self.consumers[m.output[0]] == [sub1]]
        assert len(mul) == 1 and sub1.input[1] == mul[0].output[0] and sub1.input[0] == inner[-1].output[0]
        last = self.only_consumer(sub1.output[0], 'Sub')
        assert last.input[0] == sub1.output[0]
        fa = [self.scalar(b), self.scalar(mul[0].input[1]), self.scalar(last.input[1])]
        self.emit(opcode, [self.operand(x)], last.output[0], fa=fa)
        for n in [sub, mul[0], sub1, last] + inner:
            self.used.update(n.output)
        return True

    def op_Pow(self, node):
        self.emit('POW', [self.operand(node.input[0])], node.output[0], fa=[self.scalar(node.input[1])])

    def unary(self, node):
        self.emit(node.op_type.upper(), [self.operand(node.input[0])], node.output[0])

    op_Sigmoid = unary
    op_Tanh = unary

    def last_axis(self, node):
        axis = on.attrs(node).get('axis', -1)
        assert axis in (-1, self.values[node.input[0]].ndim - 1)
        self.unary(node)

    op_Softmax = last_axis
    op_LogSoftmax = last_axis

    def op_ReduceMean(self, node):
        a = on.attrs(node)
        assert a.get('keepdims', 1) == 1 and len(a['axes']) == 1
        self.emit('REDUCE_MEAN', [self.operand(node.input[0])], node.output[0], ia=[a['axes'][0] % self.values[node.input[0]].ndim])

    def op_ReduceSum(self, node):
        a = on.attrs(node)
        axes = self.values[node.input[1]].reshape(-1)
        assert a.get('keepdims', 1) == 0 and len(axes) == 1
        self.emit('REDUCE_SUM', [self.operand(node.input[0])], node.output[0], ia=[int(axes[0]) % self.values[node.input[0]].ndim])

    def op_MatMul(self, node):
        a, b = (self.values[i] for i in node.input)
        assert a.shape[:-2] == b.shape[:-2], 'batched matmul without broadcasting only'
        self.binary('MATMUL', node)

    def op_GatherElements(self, node):
        x, idx = node.input
        assert on.attrs(node).get('axis', 0) == 1 and self.values[x].ndim == 2 and self.is_const(idx)
        index = self.values[idx]
        assert index.min() >= 0 and index.max() < self.values[x].shape[1]
        self.emit('GATHER_ELEMENTS', [self.operand(x), self.add_const(index.astype(np.int32), idx)], node.output[0])

    def op_Transpose(self, node):
        perm = list(on.attrs(node)['perm'])
        self.emit('TRANSPOSE', [self.operand(node.input[0])], node.output[0], ia=perm)

    def op_Slice(self, node):
        x = self.values[node.input[0]]
        starts, ends, axes = (self.values[i].reshape(-1) for i in node.input[1:4])
        steps = self.values[node.input[4]].reshape(-1) if len(node.input) > 4 else [1]
        assert len(starts) == 1 and steps[0] == 1
        axis = int(axes[0]) % x.ndim
        start = slice(int(starts[0]), int(ends[0])).indices(x.shape[axis])[0]
        self.emit('SLICE', [self.operand(node.input[0])], node.output[0], ia=[axis, start])

    def op_Concat(self, node):
        if len(node.input) == 1:
            return self.alias(node.output[0], node.input[0])
        assert len(node.input) == 2
        axis = on.attrs(node)['axis'] % self.values[node.output[0]].ndim
        self.emit('CONCAT', [self.operand(i) for i in node.input], node.output[0], ia=[axis])

    def op_Expand(self, node):
        self.emit('EXPAND', [self.operand(node.input[0])], node.output[0])

    def op_Where(self, node):
        cond, value, x = node.input
        assert self.dep[cond] == PLEN and self.is_data(x), 'Where on a processed_lens mask only'
        shape = self.values[node.output[0]].shape
        rows = np.stack([np.broadcast_to(r[cond], shape) for r in self.mask_rows]).astype(np.uint8)
        rows = rows.reshape(len(self.mask_rows), -1)
        self.emit('MASKFILL', [self.operand(x), self.add_const(rows, cond)], node.output[0], fa=[self.scalar(value)])

    # --- memory ---------------------------------------------------------------------------

    def plan(self):
        """Arena offsets by lifetime (first fit), state offsets one after another."""
        nbytes = lambda t: int(np.prod(t['shape'], dtype=np.int64)) * t['dtype'].itemsize
        for t, root in self.storage_of.items():       # a view of a state tensor lives in the state block
            self.tensors[t]['kind'] = self.tensors[root]['kind']
        first, last = {}, {}
        end = len(self.ops)
        x = self.tid['x']
        first[self.storage_of[x]] = -1
        for i, op in enumerate(self.ops):
            for t in op['ins']:
                if t >= 0 and self.tensors[t]['kind'] == KIND_ARENA:
                    last[self.storage_of[t]] = i
            first.setdefault(self.storage_of[op['out']], i)
        self.states = []
        for name in self.graph_outputs:
            if name in self.tid:
                last[self.storage_of[self.tid[name]]] = end
            if name.startswith('new_') and name[4:] in self.tid:
                self.states.append((self.tid[name[4:]], self.tid[name]))
        size = {}
        for t, root in self.storage_of.items():
            size[root] = max(size.get(root, 0), nbytes(self.tensors[t]))
        offset = {}
        state_bytes = 0
        for root in size:
            if self.tensors[root]['kind'] == KIND_STATE:
                offset[root] = state_bytes
                state_bytes += -(-size[root] // ALIGN) * ALIGN
        arena = [r for r in size if self.tensors[r]['kind'] == KIND_ARENA]
        for r in arena:
            assert r in first, self.tensors[r]['name']
            last.setdefault(r, first[r])        # made, never read: lives for its own op
        live = []                               # (offset, size, root)
        arena_bytes = 0
        for r in sorted(arena, key=lambda r: first[r]):
            live = [b for b in live if last[b[2]] >= first[r]]   # an input may not share with its op's output
            need = -(-size[r] // ALIGN) * ALIGN
            at = 0
            for o, s, _ in sorted(live):
                if at + need <= o:
                    break
                at = max(at, o + s)
            live.append((at, need, r))
            offset[r] = at
            arena_bytes = max(arena_bytes, at + need)
        for t, root in self.storage_of.items():
            self.tensors[t]['offset'] = offset[root]
        self.arena_bytes, self.state_bytes = arena_bytes, state_bytes

    # --- output ---------------------------------------------------------------------------

    def write(self, tokens, path):
        data = bytearray()
        for t in self.tensors:
            if t['kind'] == KIND_CONST:
                data.extend(b'\0' * (-len(data) % ALIGN))
                t['offset'] = len(data)
                data.extend(t['data'].tobytes())
        tensors = bytearray()
        for t in self.tensors:
            dims = t['shape'] + [1] * (4 - len(t['shape']))
            size = int(np.prod(t['shape'], dtype=np.int64)) * t['dtype'].itemsize
            tensors += struct.pack('<4B4i2I', t['kind'], DTYPES[t['dtype']], len(t['shape']), 0, *dims, t['offset'], size)
        ops = bytearray()
        for op in self.ops:
            ins = op['ins'] + [-1] * (4 - len(op['ins']))
            ia = [int(v) for v in op['ia']] + [0] * (10 - len(op['ia']))
            fa = op['fa'] + [0.0] * (4 - len(op['fa']))
            ops += struct.pack('<H2B4ii10i4f', OP[op['op']], len(op['ins']), 0, *ins, op['out'], *ia, *fa)
        states = b''.join(struct.pack('<2i', s, n) for s, n in self.states)
        toks = b''.join(t.encode('utf-8') + b'\0' for t in tokens)
        out = self.values['log_probs']
        x = self.values['x']
        assert len(tokens) == out.shape[2]
        header_bytes = 64 * 4
        tensors_at = header_bytes
        ops_at = tensors_at + len(tensors)
        states_at = ops_at + len(ops)
        tokens_at = states_at + len(states)
        fbank = fbank_tables()
        fbank_at = -(-(tokens_at + len(toks)) // 8) * 8
        data_at = -(-(fbank_at + len(fbank)) // ALIGN) * ALIGN
        fields = [MAGIC, VERSION, len(self.tensors), len(self.ops), len(self.states), self.arena_bytes,
                  self.state_bytes, self.tid['x'], self.tid['log_probs'], x.shape[1], self.frames_per_chunk * 2,
                  x.shape[2], out.shape[1], out.shape[2], len(self.mask_rows), tokens_at, len(toks),
                  tensors_at, ops_at, states_at, data_at, len(data), fbank_at, len(fbank)]
        header = struct.pack('<64I', *(fields + [0] * (64 - len(fields))))
        with open(path, 'wb') as f:
            f.write(header + tensors + ops + states + toks)
            f.write(b'\0' * (fbank_at - tokens_at - len(toks)) + fbank)
            f.write(b'\0' * (data_at - fbank_at - len(fbank)))
            f.write(data)
        quant = {}
        for node in self.g.node:
            if node.op_type == 'DynamicQuantizeLinear' and node.output[0] in self.tid:
                quant[node.output[0]] = [node.output[1], node.output[2]]
        with open(path + '.map.json', 'w') as f:
            json.dump(dict(tensors=self.tid, quant=quant), f)
        return data_at + len(data)


def fbank_tables(sample_rate=16000, frame_ms=25, shift_ms=10, n_mel=80, low=20.0, high=-400.0, preemph=0.97):
    """The front end's constants, as kaldi-native-fbank (and so sherpa-onnx) computes them:
    povey window, Kaldi mel filters, and the FFT's cosines and sines, so that the C code calls
    no libm function and every platform computes the same features."""
    f32 = np.float32
    length = sample_rate * frame_ms // 1000
    shift = sample_rate * shift_ms // 1000
    fft = 1 << (length - 1).bit_length()
    a = 2 * np.pi / (length - 1)
    window = np.power(0.5 - 0.5 * np.cos(a * np.arange(length)), 0.85).astype(f32)
    mel = lambda f: f32(1127.0) * np.log(f32(1.0) + f32(f) / f32(700.0), dtype=f32)
    nyquist = f32(0.5) * f32(sample_rate)
    high = f32(high) if high > 0 else nyquist + f32(high)
    bin_width = f32(sample_rate) / f32(fft)
    mel_low, mel_high = mel(low), mel(high)
    delta = f32((mel_high - mel_low) / f32(n_mel + 1))
    starts, counts, weights = [], [], []
    for b in range(n_mel):
        left, center, right = (f32(mel_low + f32(b + k) * delta) for k in range(3))
        row = []
        for i in range(fft // 2):
            m = mel(bin_width * f32(i))
            if left < m < right:
                row.append((i, f32((m - left) / (center - left)) if m <= center else f32((right - m) / (right - center))))
        assert row and [i for i, _ in row] == list(range(row[0][0], row[0][0] + len(row)))
        starts.append(row[0][0])
        counts.append(len(row))
        weights += [w for _, w in row]
    angle = 2 * np.pi * np.arange(fft // 2) / fft
    out = struct.pack('<6I2f', sample_rate, length, shift, fft, n_mel, len(weights), preemph, np.finfo(f32).eps)
    out += window.tobytes() + np.array(starts + counts, np.uint32).tobytes() + np.array(weights, f32).tobytes()
    out += b'\0' * (-len(out) % 8)
    return out + np.cos(angle).astype(np.float64).tobytes() + np.sin(angle).astype(np.float64).tobytes()


def read_tokens(path):
    rows = [line.rstrip('\n').rsplit(' ', 1) for line in open(path, encoding='utf-8') if line.strip()]
    tokens = [None] * len(rows)
    for tok, idx in rows:
        tokens[int(idx)] = tok
    assert all(t is not None for t in tokens)
    return tokens


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    onnx_path, tokens_path, out_path = sys.argv[1:]
    model = onnx.load(onnx_path)
    meta = {p.key: p.value for p in model.metadata_props}
    before = Counter(n.op_type for n in model.graph.node)
    c = Converter(model)
    assert int(meta['T']) == c.values['x'].shape[1]
    c.lower()
    c.plan()
    assert int(meta['decode_chunk_len']) == c.frames_per_chunk * 2
    size = c.write(read_tokens(tokens_path), out_path)
    live = [n for n in model.graph.node if c.is_data(n.output[0])]
    print(f'{sum(before.values())} ONNX nodes, {len(before)} op types')
    print(f'{len(live)} depend on the audio after folding: ' + ', '.join(f'{k} {v}' for k, v in Counter(n.op_type for n in live).most_common()))
    after = Counter(o['op'] for o in c.ops)
    print(f'{len(c.ops)} ops written, {len(after)} kinds: ' + ', '.join(f'{k} {v}' for k, v in after.most_common()))
    print(f'{len(c.tensors)} tensors, {len(c.states)} state tensors ({c.state_bytes} bytes), arena {c.arena_bytes} bytes, '
          f'{len(c.mask_rows)} mask rows, file {size} bytes -> {out_path}')


if __name__ == '__main__':
    main()
