/*
 * Checks the C model runtime against reference tensors from onnxruntime.
 *
 *     tsm_verify model.tsm reference.bin [--no-simd]
 *
 * reference.bin is written by tools/verify_model.py: for a few consecutive chunks of real
 * audio, the value onnxruntime computed for every tensor the C engine has. Two checks:
 *
 * 1. Op by op. Each op is run alone on onnxruntime's values for its inputs and its output is
 *    compared with onnxruntime's. A difference here is a difference in that one kernel.
 * 2. End to end. The chunks are run as a stream, the engine keeping its own caches, and the
 *    log-probabilities are compared.
 *
 * Exit status 1 when an integer op is not exact or a float op is beyond the tolerances below.
 */
#include "tsm_kernels.h"
#include "tsm_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Relative to max(|reference|, 1). The float kernels differ from onnxruntime only in the
 * order of sums and the last place of exp/log; convolutions sum hundreds of terms. */
#define FLOAT_TOLERANCE 2e-4

typedef struct {
    int32_t id;
    uint32_t bytes;
    float qscale;
    int32_t qzero;
    const uint8_t *data;
} record;

typedef struct {
    record *by_id;      /* indexed by tensor id; data NULL when absent */
} chunk;

static void *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc((size_t)n);
    if (buf && fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); buf = NULL; }
    fclose(f);
    *size = (size_t)n;
    return buf;
}

typedef struct { double max_abs, max_rel; long diffs, values; int ops; } stat;

static void compare(const tsm_tensor *t, const void *got, const record *ref, float got_scale, int32_t got_zero, stat *st) {
    if (t->dtype == TSM_U8) {
        const uint8_t *a = got, *b = ref->data;
        for (uint32_t i = 0; i < t->bytes; i++) {
            const double d = fabs((double)a[i] - b[i]);
            if (d > st->max_abs) st->max_abs = d;
            st->diffs += d != 0;
        }
        const double ds = fabs((double)got_scale - ref->qscale) + fabs((double)got_zero - ref->qzero);
        if (ds != 0) { st->diffs++; if (ds > st->max_abs) st->max_abs = ds; }
        st->values += t->bytes;
        if (st->max_abs > st->max_rel) st->max_rel = st->max_abs;
        return;
    }
    const float *a = got, *b = (const float *)ref->data;
    const size_t n = t->bytes / 4;
    for (size_t i = 0; i < n; i++) {
        if (a[i] == b[i] || (a[i] != a[i] && b[i] != b[i])) continue;
        const double d = fabs((double)a[i] - b[i]);
        const double scale = fabs((double)b[i]) > 1 ? fabs((double)b[i]) : 1;
        if (d > st->max_abs) st->max_abs = d;
        if (d / scale > st->max_rel || d != d) st->max_rel = d != d ? 1e30 : d / scale;
        st->diffs++;
    }
    st->values += (long)n;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: tsm_verify model.tsm reference.bin [--no-simd]\n"); return 2; }
    const int simd = argc > 3 && !strcmp(argv[3], "--no-simd") ? 0 : TSM_SIMD_BEST;
    const char *error = NULL;
    tsm_model *m = tsm_model_load(argv[1], &error);
    if (!m) { fprintf(stderr, "%s: %s\n", argv[1], error); return 2; }
    size_t size = 0;
    uint8_t *ref = read_file(argv[2], &size);
    if (!ref || size < 8 || memcmp(ref, "TSMR", 4)) { fprintf(stderr, "%s: not a reference file\n", argv[2]); return 2; }
    const int n_tensors = tsm_model_tensor_count(m), n_ops = tsm_model_op_count(m);
    uint32_t n_chunks;
    memcpy(&n_chunks, ref + 4, 4);
    chunk *chunks = calloc(n_chunks, sizeof *chunks);
    const uint8_t *p = ref + 8;
    for (uint32_t c = 0; c < n_chunks; c++) {
        chunks[c].by_id = calloc((size_t)n_tensors, sizeof(record));
        uint32_t n_records;
        memcpy(&n_records, p, 4);
        p += 4;
        for (uint32_t r = 0; r < n_records; r++) {
            record rec;
            memcpy(&rec.id, p, 4); memcpy(&rec.bytes, p + 4, 4); memcpy(&rec.qscale, p + 8, 4); memcpy(&rec.qzero, p + 12, 4);
            rec.data = p + 16;
            p += 16 + ((rec.bytes + 3) & ~3u);
            if (rec.id < 0 || rec.id >= n_tensors || rec.bytes != tsm_model_tensor(m, rec.id)->bytes || p > ref + size) {
                fprintf(stderr, "reference does not match the model (tensor %d)\n", rec.id);
                return 2;
            }
            chunks[c].by_id[rec.id] = rec;
        }
    }

    tsm_state *s = tsm_state_new(m);
    tsm_state_set_simd(s, simd);
    int failed = 0;

    /* 1. op by op */
    stat stats[TSM_OP_COUNT];
    memset(stats, 0, sizeof stats);
    for (uint32_t c = 0; c < n_chunks; c++) {
        tsm_state_set_chunk(s, (int)c);
        for (int i = 0; i < n_ops; i++) {
            const tsm_op *op = tsm_model_op(m, i);
            for (int k = 0; k < op->n_in; k++) {
                const int id = op->in[k];
                if (id < 0 || tsm_model_tensor(m, id)->kind == TSM_KIND_CONST) continue;
                const record *r = &chunks[c].by_id[id];
                if (!r->data) { fprintf(stderr, "no reference for tensor %d\n", id); return 2; }
                memcpy(tsm_state_tensor(m, s, id), r->data, r->bytes);
                *tsm_state_qscale(s, id) = r->qscale;
                *tsm_state_qzero(s, id) = r->qzero;
            }
            tsm_model_run_op(m, s, i);
            const record *r = &chunks[c].by_id[op->out];
            if (!r->data) { fprintf(stderr, "no reference for tensor %d\n", op->out); return 2; }
            stat *st = &stats[op->opcode];
            st->ops++;
            compare(tsm_model_tensor(m, op->out), tsm_state_tensor(m, s, op->out), r, *tsm_state_qscale(s, op->out), *tsm_state_qzero(s, op->out), st);
        }
    }
    printf("op by op, %u chunks, each op on onnxruntime's inputs (%s kernels):\n", n_chunks, simd ? "SIMD" : "portable");
    printf("  %-16s %6s %10s %10s %12s %12s\n", "op", "runs", "values", "differ", "max abs", "max rel");
    for (int o = 0; o < TSM_OP_COUNT; o++) {
        const stat *st = &stats[o];
        if (!st->ops) continue;
        /* Exact: data movement and everything integer. */
        const int exact = o == TSM_OP_DQL || o == TSM_OP_QMATMUL || o == TSM_OP_TRANSPOSE || o == TSM_OP_SLICE || o == TSM_OP_CONCAT ||
                          o == TSM_OP_EXPAND || o == TSM_OP_MASKFILL || o == TSM_OP_GATHER_ELEMENTS || o == TSM_OP_ADD || o == TSM_OP_SUB || o == TSM_OP_MUL;
        const int bad = exact ? st->diffs != 0 : st->max_rel > FLOAT_TOLERANCE;
        failed |= bad;
        printf("  %-16s %6d %10ld %10ld %12.3g %12.3g  %s\n", tsm_op_name(o), st->ops, st->values, st->diffs, st->max_abs, st->max_rel,
               bad ? "FAIL" : exact ? "exact" : "ok");
    }

    /* 2. end to end */
    printf("end to end, the engine keeping its own caches:\n");
    tsm_state_reset(m, s);
    const tsm_model *cm = m;
    const int frames = tsm_model_out_frames(cm), vocab = tsm_model_vocab(cm);
    const int in_id = tsm_model_input_id(cm), out_id = tsm_model_output_id(cm);
    for (uint32_t c = 0; c < n_chunks; c++) {
        const float *x = (const float *)chunks[c].by_id[in_id].data;
        const float *want = (const float *)chunks[c].by_id[out_id].data;
        const float *got = tsm_model_run(m, s, x);
        double max_abs = 0, sum_abs = 0, max_prob = 0, max_top = 0;
        int argmax_diff = 0;
        for (int t = 0; t < frames; t++) {
            int ga = 0, wa = 0;
            for (int v = 0; v < vocab; v++) {
                const double g = got[t * vocab + v], w = want[t * vocab + v], d = fabs(g - w);
                if (d > max_abs) max_abs = d;
                sum_abs += d;
                const double dp = fabs(exp(g) - exp(w));
                if (dp > max_prob) max_prob = dp;
                if (got[t * vocab + v] > got[t * vocab + ga]) ga = v;
                if (want[t * vocab + v] > want[t * vocab + wa]) wa = v;
            }
            argmax_diff += ga != wa;
            const double dt = fabs((double)got[t * vocab + wa] - want[t * vocab + wa]);
            if (dt > max_top) max_top = dt;
        }
        printf("  chunk %u: log-prob max diff %.4g, mean %.3g; probability max diff %.3g; top token log-prob max diff %.3g; frames with another top token %d of %d\n",
               c, max_abs, sum_abs / (frames * vocab), max_prob, max_top, argmax_diff, frames);
        failed |= argmax_diff != 0;
    }
    tsm_state_free(s);
    tsm_model_free(m);
    printf(failed ? "FAILED\n" : "PASSED\n");
    return failed;
}
