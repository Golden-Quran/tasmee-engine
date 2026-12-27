/* Loader and interpreter for model.tsm. See tsm_model.h and tools/convert_model.py. */
#include "tsm_model.h"
#include "tsm_kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#define TSM_MAGIC 0x314D5354u /* 'TSM1' */
#define TSM_FILE_VERSION 1u
#define HEADER_WORDS 64
#define ALIGN 64

_Static_assert(sizeof(tsm_tensor) == 28, "tsm_tensor is the file's tensor record");
_Static_assert(sizeof(tsm_op) == 80, "tsm_op is the file's op record");

struct tsm_model {
    void *owned;                /* our copy of the file, or NULL when used in place */
    const uint8_t *data;        /* constants */
    uint32_t data_bytes;
    const uint8_t *frontend;    /* tsm_fbank's tables */
    uint32_t frontend_bytes;
    const tsm_tensor *tensors;
    const tsm_op *ops;
    const int32_t *states;      /* pairs: state tensor, tensor holding its next value */
    const char **tokens;
    uint32_t n_tensors, n_ops, n_states, arena_bytes, state_bytes;
    uint32_t input, output, chunk_frames, chunk_shift, feature_dim, out_frames, vocab, mask_rows;
    size_t scratch_floats;
    int32_t encoder;            /* the tensor the output layer reads, when a run leaves it whole; else -1 */
    uint32_t head_hash;
};

struct tsm_state {
    void *arena_base, *state_base;
    uint8_t *arena, *state;
    float *qscale;
    int32_t *qzero;
    float *scratch;
    uint32_t chunk;
    int simd;
};

static const char *const OP_NAMES[TSM_OP_COUNT] = {
    "CONV", "DQL", "QMATMUL", "MATMUL", "ADD", "SUB", "MUL", "POW", "SWOOSH_A", "SWOOSH_B", "SIGMOID",
    "TANH", "SOFTMAX", "LOGSOFTMAX", "REDUCE_MEAN", "REDUCE_SUM", "GATHER_ELEMENTS", "TRANSPOSE", "SLICE",
    "CONCAT", "EXPAND", "MASKFILL",
};

const char *tsm_op_name(int opcode) { return opcode >= 0 && opcode < TSM_OP_COUNT ? OP_NAMES[opcode] : "?"; }

/* --- shapes ---------------------------------------------------------------------------- */

/* At most 2^31 - 1 (check_tensor), so it fits a size_t everywhere; a product of two of these
 * does not where size_t has 32 bits (32-bit ARM, WebAssembly), and the checks below that
 * multiply do it in 64. */
static size_t numel(const tsm_tensor *t) { return (size_t)t->dims[0] * t->dims[1] * t->dims[2] * t->dims[3]; }

/* The most floats a convolution may ask of the scratch block: 1 GB of them. */
#define SCRATCH_FLOATS_MAX ((uint64_t)1 << 28)

/* The shape with leading ones, as broadcasting and transposes line dimensions up. */
static void right4(const tsm_tensor *t, int d[4]) {
    const int lead = 4 - t->ndim;
    for (int i = 0; i < 4; i++) d[i] = i < lead ? 1 : t->dims[i - lead];
}

static int last_dim(const tsm_tensor *t) { return t->ndim ? t->dims[t->ndim - 1] : 1; }

/* --- loading and checking -------------------------------------------------------------- */

#define FAIL(msg) do { *error = (msg); return 0; } while (0)

static int check_tensor(const tsm_model *m, const tsm_tensor *t, const char **error) {
    static const uint32_t item[4] = { 4, 1, 1, 4 };
    if (t->kind > TSM_KIND_STATE || t->dtype > TSM_I32 || t->ndim > 4) FAIL("bad tensor record");
    uint64_t n = 1;
    for (int i = 0; i < 4; i++) {
        if (t->dims[i] < 1 || (i >= t->ndim && t->dims[i] != 1)) FAIL("bad tensor shape");
        n *= (uint64_t)t->dims[i];
        if (n > 0x7fffffffu) FAIL("tensor too large");
    }
    if (n * item[t->dtype] != t->bytes) FAIL("tensor size does not match its shape");
    const uint32_t block = t->kind == TSM_KIND_CONST ? m->data_bytes : t->kind == TSM_KIND_ARENA ? m->arena_bytes : m->state_bytes;
    if ((uint64_t)t->offset + t->bytes > block) FAIL("tensor outside its block");
    if (item[t->dtype] == 4 && t->offset % 4) FAIL("tensor not aligned");
    return 1;
}

static int same_shape(const tsm_tensor *a, const tsm_tensor *b) {
    return a->ndim == b->ndim && !memcmp(a->dims, b->dims, sizeof a->dims);
}

static int broadcasts_to(const tsm_tensor *a, const tsm_tensor *out) {
    int ad[4], od[4];
    right4(a, ad);
    right4(out, od);
    for (int i = 0; i < 4; i++) if (ad[i] != od[i] && ad[i] != 1) return 0;
    return a->ndim <= out->ndim;
}

static int check_op(tsm_model *m, const tsm_op *op, const char **error) {
    static const uint8_t arity[TSM_OP_COUNT] = { 3, 1, 4, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 1, 2 };
    if (op->opcode >= TSM_OP_COUNT || op->n_in != arity[op->opcode]) FAIL("bad op record");
    const tsm_tensor *in[4] = { 0, 0, 0, 0 };
    if (op->out < 0 || (uint32_t)op->out >= m->n_tensors) FAIL("op output out of range");
    const tsm_tensor *out = &m->tensors[op->out];
    if (out->kind != TSM_KIND_ARENA) FAIL("op writes outside the arena");
    for (int i = 0; i < op->n_in; i++) {
        const int optional = op->opcode == TSM_OP_QMATMUL && i == 3;
        if (op->in[i] == -1 && optional) continue;
        if (op->in[i] < 0 || (uint32_t)op->in[i] >= m->n_tensors) FAIL("op input out of range");
        in[i] = &m->tensors[op->in[i]];
        /* An op never computes in place. */
        if (in[i]->kind == TSM_KIND_ARENA && in[i]->offset < out->offset + out->bytes && out->offset < in[i]->offset + in[i]->bytes)
            FAIL("op output overlaps an input");
    }
    const tsm_tensor *x = in[0], *y = in[1];
    const int32_t *ia = op->ia;
    const int out_f32 = out->dtype == TSM_F32;
#define F32(t) ((t)->dtype == TSM_F32)
#define CONST_OF(t, type) ((t)->kind == TSM_KIND_CONST && (t)->dtype == (type))
    switch (op->opcode) {
    case TSM_OP_CONV: {
        const tsm_tensor *w = in[1], *b = in[2];
        if (!F32(x) || !out_f32 || !CONST_OF(w, TSM_F32) || !CONST_OF(b, TSM_F32)) FAIL("conv: types");
        /* [1, C, L] is a row of height 1. */
        const int xc = x->dims[1], xh = x->ndim == 4 ? x->dims[2] : 1, xw = x->ndim == 4 ? x->dims[3] : x->dims[2];
        const int oc = out->dims[1], oh = out->ndim == 4 ? out->dims[2] : 1, ow = out->ndim == 4 ? out->dims[3] : out->dims[2];
        if (x->ndim < 3 || out->ndim != x->ndim || x->dims[0] != 1 || out->dims[0] != 1 || w->ndim != 4) FAIL("conv: rank");
        const int group = ia[0], kh = ia[1], kw = ia[2], sh = ia[3], sw = ia[4];
        if (kh < 1 || kw < 1 || sh < 1 || sw < 1 || ia[5] < 0 || ia[6] < 0 || ia[7] < 0 || ia[8] < 0) FAIL("conv: attributes");
        if (ia[5] >= kh || ia[7] >= kh || ia[6] >= kw || ia[8] >= kw) FAIL("conv: padding wider than the kernel");
        if (w->dims[0] != oc || w->dims[2] != kh || w->dims[3] != kw || (int)numel(b) != oc) FAIL("conv: weights");
        if (!((group == 1 && w->dims[1] == xc) || (group == xc && oc == xc && w->dims[1] == 1))) FAIL("conv: groups");
        if (xh + ia[5] + ia[7] < kh || xw + ia[6] + ia[8] < kw) FAIL("conv: input smaller than the kernel");
        if (oh != (xh + ia[5] + ia[7] - kh) / sh + 1 || ow != (xw + ia[6] + ia[8] - kw) / sw + 1) FAIL("conv: output shape");
        if (group == 1) {
            /* Room for the kernel's packing, and for im2col unless the conv is pointwise. */
            const int pointwise = kh == 1 && kw == 1 && sh == 1 && sw == 1 && !ia[5] && !ia[6];
            const uint64_t need = (uint64_t)xc * (uint64_t)kh * (uint64_t)kw * (TSM_GEMM_COLS + (pointwise ? 0 : (uint64_t)oh * (uint64_t)ow));
            if (need > SCRATCH_FLOATS_MAX) FAIL("conv: too large");
            if (need > m->scratch_floats) m->scratch_floats = (size_t)need;
        }
        break;
    }
    case TSM_OP_DQL:
        if (!F32(x) || out->dtype != TSM_U8 || numel(x) != numel(out)) FAIL("dql");
        break;
    case TSM_OP_QMATMUL: {
        const tsm_tensor *w = in[1], *ws = in[2], *b = in[3];
        if (x->dtype != TSM_U8 || x->kind != TSM_KIND_ARENA || !out_f32 || !CONST_OF(w, TSM_I8) || !CONST_OF(ws, TSM_I32)) FAIL("qmatmul: types");
        const int mm = w->dims[0], k = w->dims[1];
        if (w->ndim != 2 || last_dim(x) != k || last_dim(out) != mm || (int)numel(ws) != mm) FAIL("qmatmul: shapes");
        if (numel(x) / (size_t)k != numel(out) / (size_t)mm) FAIL("qmatmul: rows");
        if (b && (!CONST_OF(b, TSM_F32) || (int)numel(b) != mm)) FAIL("qmatmul: bias");
        break;
    }
    case TSM_OP_MATMUL: {
        if (!F32(x) || !F32(y) || !out_f32 || x->ndim < 2 || y->ndim != x->ndim || out->ndim != x->ndim) FAIL("matmul: types");
        const int r = x->ndim;
        for (int i = 0; i < r - 2; i++) if (x->dims[i] != y->dims[i] || x->dims[i] != out->dims[i]) FAIL("matmul: batch");
        if (x->dims[r - 1] != y->dims[r - 2] || out->dims[r - 2] != x->dims[r - 2] || out->dims[r - 1] != y->dims[r - 1]) FAIL("matmul: shapes");
        break;
    }
    case TSM_OP_ADD: case TSM_OP_SUB: case TSM_OP_MUL: {
        if (!F32(x) || !F32(y) || !out_f32 || !broadcasts_to(x, out) || !broadcasts_to(y, out)) FAIL("binary op");
        int a[4], b[4], o[4];
        right4(x, a); right4(y, b); right4(out, o);
        for (int i = 0; i < 4; i++) if (o[i] != (a[i] > b[i] ? a[i] : b[i])) FAIL("binary op: output shape");
        break;
    }
    case TSM_OP_POW:
        if (op->fa[0] != 2.0f && op->fa[0] != -0.5f) FAIL("pow: exponent");
        /* fall through */
    case TSM_OP_SWOOSH_A: case TSM_OP_SWOOSH_B: case TSM_OP_SIGMOID: case TSM_OP_TANH:
    case TSM_OP_SOFTMAX: case TSM_OP_LOGSOFTMAX:
        if (!F32(x) || !out_f32 || !same_shape(x, out)) FAIL("unary op");
        break;
    case TSM_OP_REDUCE_MEAN: case TSM_OP_REDUCE_SUM:
        if (!F32(x) || !out_f32 || ia[0] < 0 || ia[0] >= x->ndim || (uint64_t)numel(out) * (uint64_t)x->dims[ia[0]] != numel(x)) FAIL("reduce");
        break;
    case TSM_OP_GATHER_ELEMENTS: {
        if (!F32(x) || !out_f32 || !CONST_OF(y, TSM_I32) || x->ndim != 2 || y->ndim != 2 || !same_shape(y, out) || y->dims[0] != x->dims[0]) FAIL("gather");
        const int32_t *index = (const int32_t *)(m->data + y->offset);
        for (size_t i = 0; i < numel(y); i++) if (index[i] < 0 || index[i] >= x->dims[1]) FAIL("gather: index out of range");
        break;
    }
    case TSM_OP_TRANSPOSE: {
        if (!F32(x) || !out_f32 || out->ndim != x->ndim) FAIL("transpose");
        int seen = 0;
        for (int i = 0; i < x->ndim; i++) {
            if (ia[i] < 0 || ia[i] >= x->ndim || out->dims[i] != x->dims[ia[i]]) FAIL("transpose: permutation");
            seen |= 1 << ia[i];
        }
        if (seen != (1 << x->ndim) - 1) FAIL("transpose: permutation");
        break;
    }
    case TSM_OP_SLICE:
        if (!F32(x) || !out_f32 || out->ndim != x->ndim || ia[0] < 0 || ia[0] >= x->ndim || ia[1] < 0) FAIL("slice");
        for (int i = 0; i < 4; i++) {
            if (i == ia[0] ? (int64_t)ia[1] + out->dims[i] > x->dims[i] : out->dims[i] != x->dims[i]) FAIL("slice: range");
        }
        break;
    case TSM_OP_CONCAT:
        if (!F32(x) || !F32(y) || !out_f32 || y->ndim != x->ndim || out->ndim != x->ndim || ia[0] < 0 || ia[0] >= x->ndim) FAIL("concat");
        for (int i = 0; i < 4; i++) {
            if (i == ia[0] ? out->dims[i] != x->dims[i] + y->dims[i] : (out->dims[i] != x->dims[i] || y->dims[i] != x->dims[i])) FAIL("concat: shapes");
        }
        break;
    case TSM_OP_EXPAND:
        if (!F32(x) || !out_f32 || !broadcasts_to(x, out)) FAIL("expand");
        break;
    case TSM_OP_MASKFILL:
        if (!F32(x) || !out_f32 || !same_shape(x, out) || !CONST_OF(y, TSM_U8) || numel(y) != (uint64_t)numel(x) * m->mask_rows) FAIL("maskfill");
        break;
    default:
        FAIL("unknown op");
    }
#undef F32
#undef CONST_OF
    return 1;
}

/* The encoder's rows, out_frames of them: what the output layer (DQL, QMATMUL, LOGSOFTMAX, the
 * last three ops) turns into log-probabilities. The arena is planned by lifetime, so the tensor
 * is only offered when none of those three writes where it lies. Called on a checked file. */
static void find_encoder(tsm_model *m) {
    m->encoder = -1;
    m->head_hash = 0;
    if (m->n_ops < 3) return;
    const tsm_op *dql = &m->ops[m->n_ops - 3], *mul = dql + 1, *soft = dql + 2;
    if (dql->opcode != TSM_OP_DQL || mul->opcode != TSM_OP_QMATMUL || soft->opcode != TSM_OP_LOGSOFTMAX) return;
    if ((uint32_t)soft->out != m->output || soft->in[0] != mul->out || mul->in[0] != dql->out || mul->in[1] < 0) return;
    const tsm_tensor *t = &m->tensors[dql->in[0]], *w = &m->tensors[mul->in[1]];
    if (t->kind != TSM_KIND_ARENA || t->dtype != TSM_F32 || numel(t) % m->out_frames || w->kind != TSM_KIND_CONST) return;
    for (const tsm_op *op = dql; op <= soft; op++) {
        const tsm_tensor *o = &m->tensors[op->out];
        if (o->kind == TSM_KIND_ARENA && o->offset < t->offset + t->bytes && t->offset < o->offset + o->bytes) return;
    }
    uint32_t hash = 2166136261u;                    /* FNV-1a of the output layer's weights */
    for (uint32_t i = 0; i < w->bytes; i++) hash = (hash ^ m->data[w->offset + i]) * 16777619u;
    m->encoder = dql->in[0];
    m->head_hash = hash;
}

static int parse(tsm_model *m, const uint8_t *file, size_t bytes, const char **error) {
    const uint16_t one = 1;
    if (*(const uint8_t *)&one != 1) FAIL("big-endian hosts are not supported");
    if (bytes < HEADER_WORDS * 4 || ((uintptr_t)file & 3)) FAIL("not a model file");
    const uint32_t *h = (const uint32_t *)file;
    if (h[0] != TSM_MAGIC) FAIL("not a model file");
    if (h[1] != TSM_FILE_VERSION) FAIL("model file version not supported");
    m->n_tensors = h[2]; m->n_ops = h[3]; m->n_states = h[4]; m->arena_bytes = h[5]; m->state_bytes = h[6];
    m->input = h[7]; m->output = h[8]; m->chunk_frames = h[9]; m->chunk_shift = h[10]; m->feature_dim = h[11];
    m->out_frames = h[12]; m->vocab = h[13]; m->mask_rows = h[14];
    const uint64_t tokens_at = h[15], tokens_bytes = h[16], tensors_at = h[17], ops_at = h[18], states_at = h[19], data_at = h[20];
    m->data_bytes = h[21];
    const uint64_t frontend_at = h[22];
    m->frontend_bytes = h[23];
    if ((frontend_at & 7) || frontend_at + (uint64_t)m->frontend_bytes > bytes) FAIL("model file truncated");
    m->frontend = file + frontend_at;
    if (m->n_tensors > 1u << 20 || m->n_ops > 1u << 20 || m->n_states > 1u << 16 || m->vocab > 1u << 16 || !m->vocab) FAIL("bad header");
    if (m->arena_bytes > 1u << 30 || m->state_bytes > 1u << 30 || !m->mask_rows || m->mask_rows > 64) FAIL("bad header");
    if ((tensors_at | ops_at | states_at | data_at) & 3) FAIL("bad header");
    if (tensors_at + (uint64_t)m->n_tensors * sizeof(tsm_tensor) > bytes || ops_at + (uint64_t)m->n_ops * sizeof(tsm_op) > bytes ||
        states_at + (uint64_t)m->n_states * 8 > bytes || tokens_at + tokens_bytes > bytes || data_at + (uint64_t)m->data_bytes > bytes)
        FAIL("model file truncated");
    m->tensors = (const tsm_tensor *)(file + tensors_at);
    m->ops = (const tsm_op *)(file + ops_at);
    m->states = (const int32_t *)(file + states_at);
    m->data = file + data_at;

    for (uint32_t i = 0; i < m->n_tensors; i++) if (!check_tensor(m, &m->tensors[i], error)) return 0;
    for (uint32_t i = 0; i < m->n_ops; i++) if (!check_op(m, &m->ops[i], error)) return 0;
    for (uint32_t i = 0; i < m->n_states; i++) {
        const int32_t s = m->states[2 * i], n = m->states[2 * i + 1];
        if (s < 0 || n < 0 || (uint32_t)s >= m->n_tensors || (uint32_t)n >= m->n_tensors) FAIL("bad state record");
        if (m->tensors[s].kind != TSM_KIND_STATE || m->tensors[n].kind == TSM_KIND_CONST || m->tensors[s].bytes != m->tensors[n].bytes) FAIL("bad state record");
    }
    if (m->input >= m->n_tensors || m->output >= m->n_tensors) FAIL("bad header");
    const tsm_tensor *in = &m->tensors[m->input], *out = &m->tensors[m->output];
    if (in->kind != TSM_KIND_ARENA || in->dtype != TSM_F32 || numel(in) != (uint64_t)m->chunk_frames * m->feature_dim) FAIL("bad input tensor");
    if (out->kind != TSM_KIND_ARENA || out->dtype != TSM_F32 || numel(out) != (uint64_t)m->out_frames * m->vocab) FAIL("bad output tensor");
    /* A model gives no more rows than it was given frames: the recognizer's buffers of kept
     * rows (tsm_recognizer.c) are sized on that. */
    if (!m->chunk_shift || m->chunk_shift > m->chunk_frames || !m->out_frames || m->out_frames > m->chunk_frames) FAIL("bad header");

    find_encoder(m);
    m->tokens = (const char **)calloc(m->vocab, sizeof(char *));
    if (!m->tokens) FAIL("out of memory");
    const char *p = (const char *)(file + tokens_at), *end = p + tokens_bytes;
    for (uint32_t i = 0; i < m->vocab; i++) {
        const char *nul = p < end ? memchr(p, 0, (size_t)(end - p)) : NULL;
        if (!nul) FAIL("bad token table");
        m->tokens[i] = p;
        p = nul + 1;
    }
    return 1;
}

tsm_model *tsm_model_from_memory(const void *data, size_t bytes, int copy, const char **error) {
    const char *ignored;
    if (!error) error = &ignored;
    *error = NULL;
    tsm_model *m = (tsm_model *)calloc(1, sizeof *m);
    if (!m || !data) { free(m); *error = "out of memory"; return NULL; }
    const uint8_t *file = (const uint8_t *)data;
    if (copy) {
        m->owned = malloc(bytes ? bytes : 1);
        if (!m->owned) { free(m); *error = "out of memory"; return NULL; }
        memcpy(m->owned, data, bytes);
        file = (const uint8_t *)m->owned;
    }
    if (!parse(m, file, bytes, error)) { tsm_model_free(m); return NULL; }
    return m;
}

tsm_model *tsm_model_adopt(void *data, size_t bytes, const char **error) {
    const char *ignored;
    if (!error) error = &ignored;
    *error = NULL;
    tsm_model *m = (tsm_model *)calloc(1, sizeof *m);
    if (!m || !data) { free(m); free(data); *error = "out of memory"; return NULL; }
    m->owned = data;
    if (!parse(m, (const uint8_t *)data, bytes, error)) { tsm_model_free(m); return NULL; }
    return m;
}

/* fopen for reading bytes. On Windows the path is UTF-8, as it is everywhere else: fopen
 * there reads it in the process's code page and cannot open a path outside it. */
static FILE *open_file(const char *path) {
#if defined(_WIN32)
    wchar_t wide[1024];
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, (int)(sizeof wide / sizeof wide[0])) > 0)
        return _wfopen(wide, L"rb");
#endif
    return fopen(path, "rb");
}

tsm_model *tsm_model_load(const char *path, const char **error) {
    const char *ignored;
    if (!error) error = &ignored;
    *error = "cannot read the model file";
    FILE *f = path ? open_file(path) : NULL;
    if (!f) return NULL;
    tsm_model *m = NULL;
    void *buf = NULL;
    if (fseek(f, 0, SEEK_END) == 0) {
        const long size = ftell(f);
        if (size > 0 && fseek(f, 0, SEEK_SET) == 0 && (buf = malloc((size_t)size)) != NULL && fread(buf, 1, (size_t)size, f) == (size_t)size) {
            m = tsm_model_adopt(buf, (size_t)size, error);
            buf = NULL;
        }
    }
    fclose(f);
    free(buf);
    return m;
}

const char *tsm_version(void) { return TSM_VERSION; }
const char *tsm_kernels(void) { return tsm_k_simd_name(tsm_k_simd_best()); }

void tsm_model_free(tsm_model *m) {
    if (!m) return;
    free((void *)m->tokens);
    free(m->owned);
    free(m);
}

int tsm_model_chunk_frames(const tsm_model *m) { return (int)m->chunk_frames; }
int tsm_model_chunk_shift(const tsm_model *m) { return (int)m->chunk_shift; }
int tsm_model_feature_dim(const tsm_model *m) { return (int)m->feature_dim; }
int tsm_model_out_frames(const tsm_model *m) { return (int)m->out_frames; }
int tsm_model_vocab(const tsm_model *m) { return (int)m->vocab; }
const char *tsm_model_token(const tsm_model *m, int id) { return id >= 0 && (uint32_t)id < m->vocab ? m->tokens[id] : ""; }
const void *tsm_model_frontend(const tsm_model *m, size_t *bytes) { *bytes = m->frontend_bytes; return m->frontend; }
int tsm_model_encoder_dim(const tsm_model *m) { return m->encoder < 0 ? 0 : (int)(numel(&m->tensors[m->encoder]) / m->out_frames); }
uint32_t tsm_model_head_hash(const tsm_model *m) { return m->head_hash; }
int tsm_model_input_id(const tsm_model *m) { return (int)m->input; }
int tsm_model_output_id(const tsm_model *m) { return (int)m->output; }
int tsm_model_op_count(const tsm_model *m) { return (int)m->n_ops; }
int tsm_model_tensor_count(const tsm_model *m) { return (int)m->n_tensors; }
const tsm_op *tsm_model_op(const tsm_model *m, int i) { return &m->ops[i]; }
const tsm_tensor *tsm_model_tensor(const tsm_model *m, int id) { return &m->tensors[id]; }

/* --- stream state ---------------------------------------------------------------------- */

static void *aligned(size_t bytes, void **base) {
    *base = malloc(bytes + ALIGN);
    if (!*base) return NULL;
    return (void *)(((uintptr_t)*base + ALIGN - 1) & ~(uintptr_t)(ALIGN - 1));
}

tsm_state *tsm_state_new(const tsm_model *m) {
    tsm_state *s = (tsm_state *)calloc(1, sizeof *s);
    if (!s) return NULL;
    s->arena = (uint8_t *)aligned(m->arena_bytes, &s->arena_base);
    s->state = (uint8_t *)aligned(m->state_bytes, &s->state_base);
    s->qscale = (float *)calloc(m->n_tensors, sizeof(float));
    s->qzero = (int32_t *)calloc(m->n_tensors, sizeof(int32_t));
    s->scratch = (float *)malloc((m->scratch_floats ? m->scratch_floats : 1) * sizeof(float));
    if (!s->arena || !s->state || !s->qscale || !s->qzero || !s->scratch) { tsm_state_free(s); return NULL; }
    memset(s->arena, 0, m->arena_bytes);
    memset(s->state, 0, m->state_bytes);
    s->simd = tsm_k_simd_pick(TSM_SIMD_BEST);    /* the CPU is asked here, once */
    return s;
}

void tsm_state_reset(const tsm_model *m, tsm_state *s) {
    memset(s->state, 0, m->state_bytes);
    s->chunk = 0;
}

void tsm_state_free(tsm_state *s) {
    if (!s) return;
    free(s->arena_base);
    free(s->state_base);
    free(s->qscale);
    free(s->qzero);
    free(s->scratch);
    free(s);
}

void tsm_state_set_chunk(tsm_state *s, int chunk) { s->chunk = (uint32_t)chunk; }
void tsm_state_set_simd(tsm_state *s, int level) { s->simd = tsm_k_simd_pick(level); }
float *tsm_state_qscale(tsm_state *s, int id) { return &s->qscale[id]; }
int32_t *tsm_state_qzero(tsm_state *s, int id) { return &s->qzero[id]; }

void *tsm_state_tensor(const tsm_model *m, tsm_state *s, int id) {
    const tsm_tensor *t = &m->tensors[id];
    switch (t->kind) {
    case TSM_KIND_ARENA: return s->arena + t->offset;
    case TSM_KIND_STATE: return s->state + t->offset;
    default: return (void *)(uintptr_t)(m->data + t->offset);    /* constants are never written */
    }
}

/* --- running --------------------------------------------------------------------------- */

static void run_op(const tsm_model *m, tsm_state *s, const tsm_op *op) {
    const tsm_tensor *ti[4] = { 0, 0, 0, 0 };
    const void *in[4] = { 0, 0, 0, 0 };
    for (int i = 0; i < op->n_in; i++) {
        if (op->in[i] < 0) continue;
        ti[i] = &m->tensors[op->in[i]];
        in[i] = tsm_state_tensor(m, s, op->in[i]);
    }
    const tsm_tensor *to = &m->tensors[op->out], *x = ti[0];
    float *out = (float *)tsm_state_tensor(m, s, op->out);
    const float *xf = (const float *)in[0];
    const int32_t *ia = op->ia;
    const size_t n = numel(to);
    switch (op->opcode) {
    case TSM_OP_CONV: {
        const int four = x->ndim == 4;
        tsm_k_conv(xf, x->dims[1], four ? x->dims[2] : 1, four ? x->dims[3] : x->dims[2], (const float *)in[1], (const float *)in[2],
                   to->dims[1], ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], ia[6],
                   four ? to->dims[2] : 1, four ? to->dims[3] : to->dims[2], out, s->scratch, s->simd);
        break;
    }
    case TSM_OP_DQL:
        tsm_k_dql(xf, n, (uint8_t *)out, &s->qscale[op->out], &s->qzero[op->out], s->simd);
        break;
    case TSM_OP_QMATMUL: {
        const int k = ti[1]->dims[1], mm = ti[1]->dims[0];
        tsm_k_qmatmul((const uint8_t *)in[0], (int)(numel(x) / (size_t)k), k, (const int8_t *)in[1], (const int32_t *)in[2],
                      (const float *)in[3], mm, s->qzero[op->in[0]], s->qscale[op->in[0]] * op->fa[0], out, s->simd);
        break;
    }
    case TSM_OP_MATMUL: {
        const int r = x->ndim, rows = x->dims[r - 2], k = x->dims[r - 1], cols = to->dims[r - 1];
        const size_t batch = numel(x) / ((size_t)rows * k);
        const float *b = (const float *)in[1];
        for (size_t i = 0; i < batch; i++) tsm_k_matmul(xf + i * rows * k, b + i * k * cols, rows, k, cols, out + i * rows * cols, s->simd);
        break;
    }
    case TSM_OP_ADD: case TSM_OP_SUB: case TSM_OP_MUL: {
        int a[4], b[4], o[4];
        right4(ti[0], a); right4(ti[1], b); right4(to, o);
        tsm_k_binary(op->opcode - TSM_OP_ADD, xf, a, (const float *)in[1], b, out, o, s->simd);
        break;
    }
    case TSM_OP_POW:
        if (op->fa[0] == 2.0f) tsm_k_square(xf, n, out); else tsm_k_rsqrt(xf, n, out);
        break;
    case TSM_OP_SWOOSH_A: tsm_k_swoosh_a(xf, n, op->fa[0], op->fa[1], op->fa[2], out, s->simd); break;
    case TSM_OP_SWOOSH_B: tsm_k_swoosh_b(xf, n, op->fa[0], op->fa[1], op->fa[2], out, s->simd); break;
    case TSM_OP_SIGMOID: tsm_k_sigmoid(xf, n, out, s->simd); break;
    case TSM_OP_TANH: tsm_k_tanh(xf, n, out, s->simd); break;
    case TSM_OP_SOFTMAX: tsm_k_softmax(xf, n / (size_t)last_dim(x), last_dim(x), out, s->simd); break;
    case TSM_OP_LOGSOFTMAX: tsm_k_logsoftmax(xf, n / (size_t)last_dim(x), last_dim(x), out); break;
    case TSM_OP_REDUCE_MEAN: case TSM_OP_REDUCE_SUM: {
        size_t outer = 1, inner = 1;
        for (int i = 0; i < ia[0]; i++) outer *= (size_t)x->dims[i];
        for (int i = ia[0] + 1; i < 4; i++) inner *= (size_t)x->dims[i];
        tsm_k_reduce(xf, outer, x->dims[ia[0]], inner, op->opcode == TSM_OP_REDUCE_MEAN, out);
        break;
    }
    case TSM_OP_GATHER_ELEMENTS:
        tsm_k_gather_elements(xf, x->dims[0], x->dims[1], (const int32_t *)in[1], to->dims[1], out);
        break;
    case TSM_OP_TRANSPOSE: {
        int xd[4], perm[4];
        const int lead = 4 - x->ndim;
        right4(x, xd);
        for (int i = 0; i < 4; i++) perm[i] = i < lead ? i : ia[i - lead] + lead;
        tsm_k_transpose(xf, xd, perm, out);
        break;
    }
    case TSM_OP_SLICE: case TSM_OP_CONCAT: {
        /* Blocks along the axis: [outer][dims[axis]][inner]. */
        size_t outer = 1, inner = sizeof(float);
        for (int i = 0; i < ia[0]; i++) outer *= (size_t)x->dims[i];
        for (int i = ia[0] + 1; i < 4; i++) inner *= (size_t)x->dims[i];
        const size_t xn = (size_t)x->dims[ia[0]] * inner, on = (size_t)to->dims[ia[0]] * inner;
        const uint8_t *src = (const uint8_t *)in[0];
        uint8_t *dst = (uint8_t *)out;
        if (op->opcode == TSM_OP_SLICE) {
            for (size_t o = 0; o < outer; o++) memcpy(dst + o * on, src + o * xn + (size_t)ia[1] * inner, on);
        } else {
            const uint8_t *src2 = (const uint8_t *)in[1];
            const size_t yn = on - xn;
            for (size_t o = 0; o < outer; o++) {
                memcpy(dst + o * on, src + o * xn, xn);
                memcpy(dst + o * on + xn, src2 + o * yn, yn);
            }
        }
        break;
    }
    case TSM_OP_EXPAND: {
        int xd[4], od[4];
        right4(x, xd); right4(to, od);
        tsm_k_expand(xf, xd, out, od);
        break;
    }
    case TSM_OP_MASKFILL: {
        const uint32_t row = s->chunk < m->mask_rows ? s->chunk : m->mask_rows - 1;
        tsm_k_maskfill(xf, (const uint8_t *)in[1] + (size_t)row * n, n, op->fa[0], out);
        break;
    }
    default: break;
    }
}

void tsm_model_run_op(const tsm_model *m, tsm_state *s, int index) { run_op(m, s, &m->ops[index]); }

const float *tsm_model_run(const tsm_model *m, tsm_state *s, const float *features) {
    memcpy(tsm_state_tensor(m, s, (int)m->input), features, (size_t)m->chunk_frames * m->feature_dim * sizeof(float));
    for (uint32_t i = 0; i < m->n_ops; i++) run_op(m, s, &m->ops[i]);
    for (uint32_t i = 0; i < m->n_states; i++) {
        const int32_t st = m->states[2 * i], next = m->states[2 * i + 1];
        memmove(tsm_state_tensor(m, s, st), tsm_state_tensor(m, s, next), m->tensors[st].bytes);
    }
    s->chunk++;
    return (const float *)tsm_state_tensor(m, s, (int)m->output);
}

const float *tsm_model_encoder(const tsm_model *m, tsm_state *s) {
    return m->encoder < 0 ? NULL : (const float *)tsm_state_tensor(m, s, m->encoder);
}
