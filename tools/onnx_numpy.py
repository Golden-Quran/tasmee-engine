"""A small numpy interpreter for the ONNX ops the Tasmee model uses (opset 13).

It exists for the converter (tools/convert_model.py): one run with N = 1 gives every tensor a
concrete shape, says which tensors do not depend on the audio (and so can be folded into
constants), and serves as the readable definition of each op that c/src/tsm_nn.c implements.
Build tool only: nothing here ships in the library.
"""
import numpy as np
import onnx
from onnx import numpy_helper

F32 = np.float32


def attrs(node):
    out = {}
    for a in node.attribute:
        out[a.name] = onnx.helper.get_attribute_value(a)
    return out


def round_half_even_f32(x):
    return np.rint(x.astype(F32)).astype(F32)


def dynamic_quantize_linear(x):
    """ONNX DynamicQuantizeLinear as onnxruntime computes it, all in float32."""
    x = x.astype(F32)
    lo = min(F32(0), x.min()) if x.size else F32(0)
    hi = max(F32(0), x.max()) if x.size else F32(0)
    scale = F32(1) if hi == lo else F32((hi - lo) / F32(255))
    zp_f = F32(0) - F32(lo / scale)
    zp = np.uint8(np.rint(min(F32(255), max(F32(0), zp_f))))
    q = np.rint((x / scale).astype(F32)) + F32(zp)
    return np.clip(q, 0, 255).astype(np.uint8), np.array(scale, F32), np.array(zp, np.uint8)


def conv(x, w, b, a):
    """N-d Conv over NCHW / NCW float32 with groups, pads, strides (dilations 1)."""
    group = a.get('group', 1)
    strides = a.get('strides', [1] * (x.ndim - 2))
    pads = a.get('pads', [0] * (2 * (x.ndim - 2)))
    dil = a.get('dilations', [1] * (x.ndim - 2))
    assert all(d == 1 for d in dil), dil
    one_d = x.ndim == 3
    if one_d:
        x = x[:, :, None, :]
        w = w[:, :, None, :]
        strides = [1, strides[0]]
        pads = [0, pads[0], 0, pads[1]]
    n, c, h, wd = x.shape
    m, cg, kh, kw = w.shape
    x = np.pad(x, ((0, 0), (0, 0), (pads[0], pads[2]), (pads[1], pads[3])))
    oh = (x.shape[2] - kh) // strides[0] + 1
    ow = (x.shape[3] - kw) // strides[1] + 1
    out = np.zeros((n, m, oh, ow), F32)
    mg = m // group
    for g in range(group):
        xs = x[:, g * cg:(g + 1) * cg]
        ws = w[g * mg:(g + 1) * mg]
        # windows: (n, cg, oh, ow, kh, kw)
        win = np.lib.stride_tricks.sliding_window_view(xs, (kh, kw), axis=(2, 3))[:, :, ::strides[0], ::strides[1]]
        out[:, g * mg:(g + 1) * mg] = np.einsum('ncxyhw,mchw->nmxy', win, ws, optimize=True)
    if b is not None:
        out += b.reshape(1, -1, 1, 1)
    return out[:, :, 0, :] if one_d else out


def softmax(x, axis):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return (e / e.sum(axis=axis, keepdims=True)).astype(x.dtype)


def run_node(node, ins):
    """Outputs of one node as a list of numpy arrays."""
    t = node.op_type
    a = attrs(node)
    x = ins[0] if ins else None
    if t == 'Constant':
        return [numpy_helper.to_array(a['value'])]
    if t == 'Add':
        return [x + ins[1]]
    if t == 'Sub':
        return [x - ins[1]]
    if t == 'Mul':
        return [x * ins[1]]
    if t == 'Div':
        if np.issubdtype(x.dtype, np.integer):
            return [np.trunc(x / ins[1]).astype(x.dtype)]
        return [x / ins[1]]
    if t == 'Pow':
        return [np.power(x, ins[1]).astype(x.dtype)]
    if t == 'Neg':
        return [-x]
    if t == 'Abs':
        return [np.abs(x)]
    if t == 'Exp':
        return [np.exp(x)]
    if t == 'Log':
        return [np.log(x)]
    if t == 'Sigmoid':
        return [(1 / (1 + np.exp(-x))).astype(x.dtype)]
    if t == 'Tanh':
        return [np.tanh(x)]
    if t == 'Max':
        out = x
        for o in ins[1:]:
            out = np.maximum(out, o)
        return [out]
    if t == 'Equal':
        return [x == ins[1]]
    if t == 'LessOrEqual':
        return [x <= ins[1]]
    if t == 'Where':
        return [np.where(x, ins[1], ins[2])]
    if t == 'Shape':
        return [np.array(x.shape, np.int64)]
    if t == 'Cast':
        return [x.astype(onnx.helper.tensor_dtype_to_np_dtype(a['to']))]
    if t == 'Unsqueeze':
        out = x
        for ax in sorted(int(v) for v in ins[1]):
            out = np.expand_dims(out, ax)
        return [out]
    if t == 'Gather':
        return [np.take(x, ins[1], axis=a.get('axis', 0))]
    if t == 'GatherElements':
        return [np.take_along_axis(x, ins[1], axis=a.get('axis', 0))]
    if t == 'Slice':
        starts, ends = ins[1], ins[2]
        axes = ins[3] if len(ins) > 3 else np.arange(len(starts))
        steps = ins[4] if len(ins) > 4 else np.ones(len(starts), np.int64)
        sl = [slice(None)] * x.ndim
        for s, e, ax, st in zip(starts, ends, axes, steps):
            sl[int(ax)] = slice(int(s), int(e), int(st))
        return [x[tuple(sl)]]
    if t == 'Concat':
        return [np.concatenate(ins, axis=a['axis'])]
    if t == 'Reshape':
        shape = [x.shape[i] if d == 0 else int(d) for i, d in enumerate(ins[1])]
        return [x.reshape(shape)]
    if t == 'Transpose':
        return [np.transpose(x, a.get('perm'))]
    if t == 'Expand':
        return [x * np.ones(tuple(int(v) for v in ins[1]), x.dtype)]
    if t == 'ConstantOfShape':
        v = numpy_helper.to_array(a['value']) if 'value' in a else np.zeros(1, F32)
        return [np.full(tuple(int(d) for d in x), v[0], v.dtype)]
    if t == 'Range':
        return [np.arange(x, ins[1], ins[2]).astype(x.dtype)]
    if t == 'Tile':
        return [np.tile(x, tuple(int(v) for v in ins[1]))]
    if t == 'ReduceMean':
        return [x.mean(axis=tuple(a['axes']), keepdims=bool(a.get('keepdims', 1))).astype(x.dtype)]
    if t == 'ReduceSum':
        return [x.sum(axis=tuple(int(v) for v in ins[1]), keepdims=bool(a.get('keepdims', 1))).astype(x.dtype)]
    if t == 'Softmax':
        return [softmax(x, a.get('axis', -1))]
    if t == 'LogSoftmax':
        ax = a.get('axis', -1)
        s = x - x.max(axis=ax, keepdims=True)
        return [(s - np.log(np.exp(s).sum(axis=ax, keepdims=True))).astype(x.dtype)]
    if t == 'MatMul':
        return [np.matmul(x, ins[1])]
    if t == 'MatMulInteger':
        za = ins[2].astype(np.int32) if len(ins) > 2 else 0
        zb = ins[3].astype(np.int32) if len(ins) > 3 else 0
        return [np.matmul(x.astype(np.int32) - za, ins[1].astype(np.int32) - zb).astype(np.int32)]
    if t == 'DynamicQuantizeLinear':
        return list(dynamic_quantize_linear(x))
    if t == 'Conv':
        return [conv(x, ins[1], ins[2] if len(ins) > 2 else None, a)]
    raise NotImplementedError(t)


def fix_batch(model, n=1):
    """Every symbolic batch dimension 'N' becomes n."""
    for v in list(model.graph.input) + list(model.graph.output):
        for d in v.type.tensor_type.shape.dim:
            if d.dim_param == 'N':
                d.dim_value = n


def zero_inputs(model):
    out = {}
    for v in model.graph.input:
        shape = [d.dim_value for d in v.type.tensor_type.shape.dim]
        out[v.name] = np.zeros(shape, onnx.helper.tensor_dtype_to_np_dtype(v.type.tensor_type.elem_type))
    return out


def trace(model, feeds):
    """Run the graph; returns (values by name, set of names that do not depend on the feeds).

    A Shape output counts as constant: with N fixed every shape in this model is static.
    """
    g = model.graph
    values = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    const = set(values)
    values.update(feeds)
    for node in g.node:
        ins = [values[n] if n else None for n in node.input]
        outs = run_node(node, ins)
        is_const = node.op_type == 'Shape' or all((not n) or n in const for n in node.input)
        for name, v in zip(node.output, outs):
            values[name] = np.asarray(v)
            if is_const:
                const.add(name)
    return values, const
