#include "tsm_recognizer.h"
#include "tsm_fbank.h"
#include "tsm_math.h"

#include <stdlib.h>
#include <string.h>

#define BLANK 0

struct tsm_recognizer {
    const tsm_model *model;
    tsm_state *state;
    tsm_fbank *fbank;
    float *chunk;               /* chunk_frames x feature_dim */
    int processed;              /* feature frames the stream has moved past */
    int chunks;
    int32_t *tokens;
    float *times, *confidences;
    int count, cap;
    int trailing_blanks;
    int frame_offset;           /* output frames decoded */
};

tsm_recognizer *tsm_recognizer_new(const tsm_model *m) {
    tsm_recognizer *r = (tsm_recognizer *)calloc(1, sizeof *r);
    if (!r) return NULL;
    size_t bytes = 0;
    const void *tables = tsm_model_frontend(m, &bytes);
    r->model = m;
    r->state = tsm_state_new(m);
    r->fbank = tsm_fbank_new(tables, bytes);
    r->chunk = (float *)malloc(sizeof(float) * (size_t)tsm_model_chunk_frames(m) * (size_t)tsm_model_feature_dim(m));
    if (!r->state || !r->fbank || !r->chunk || tsm_fbank_dim(r->fbank) != tsm_model_feature_dim(m)) {
        tsm_recognizer_free(r);
        return NULL;
    }
    return r;
}

void tsm_recognizer_free(tsm_recognizer *r) {
    if (!r) return;
    tsm_state_free(r->state);
    tsm_fbank_free(r->fbank);
    free(r->chunk);
    free(r->tokens);
    free(r->times);
    free(r->confidences);
    free(r);
}

void tsm_recognizer_reset(tsm_recognizer *r) {
    tsm_state_reset(r->model, r->state);
    tsm_fbank_reset(r->fbank);
    r->processed = r->chunks = r->count = r->trailing_blanks = r->frame_offset = 0;
}

void tsm_recognizer_set_simd(tsm_recognizer *r, int level) { tsm_state_set_simd(r->state, level); }
int tsm_recognizer_count(const tsm_recognizer *r) { return r->count; }
const int32_t *tsm_recognizer_tokens(const tsm_recognizer *r) { return r->tokens; }
const float *tsm_recognizer_times(const tsm_recognizer *r) { return r->times; }
const float *tsm_recognizer_confidences(const tsm_recognizer *r) { return r->confidences; }
int tsm_recognizer_trailing_blanks(const tsm_recognizer *r) { return r->trailing_blanks; }
int tsm_recognizer_chunks(const tsm_recognizer *r) { return r->chunks; }

static int push(tsm_recognizer *r, int token, int frame, float log_prob) {
    if (r->count == r->cap) {
        const int cap = r->cap ? r->cap * 2 : 256;
        int32_t *t = (int32_t *)realloc(r->tokens, sizeof(int32_t) * (size_t)cap);
        if (t) r->tokens = t;
        float *s = (float *)realloc(r->times, sizeof(float) * (size_t)cap);
        if (s) r->times = s;
        float *c = (float *)realloc(r->confidences, sizeof(float) * (size_t)cap);
        if (c) r->confidences = c;
        if (!t || !s || !c) return 0;
        r->cap = cap;
    }
    /* Seconds as sherpa-onnx computes them, in float: 10 ms frames, the model outputs one in
     * four. The engine compares differences of these with 0.2f, so the rounding is part of
     * the behaviour. */
    const float frame_seconds = (float)(10 / 1000. * 4);
    r->tokens[r->count] = token;
    r->times[r->count] = frame_seconds * (float)frame;
    r->confidences[r->count] = tsm_expf(log_prob);
    r->count++;
    return 1;
}

/* Greedy CTC over one chunk's output, carrying on from the chunk before. */
static int search(tsm_recognizer *r, const float *log_probs, int frames, int vocab) {
    int prev = -1;
    if (r->count) prev = r->trailing_blanks > 0 ? BLANK : r->tokens[r->count - 1];
    for (int t = 0; t < frames; t++, log_probs += vocab) {
        int y = 0;
        for (int v = 1; v < vocab; v++) if (log_probs[v] > log_probs[y]) y = v;     /* the first of equals */
        r->trailing_blanks = y == BLANK ? r->trailing_blanks + 1 : 0;
        if (y != BLANK && y != prev && !push(r, y, t + r->frame_offset, log_probs[y])) return 0;
        prev = y;
    }
    r->frame_offset += frames;
    return 1;
}

static int decode(tsm_recognizer *r) {
    const tsm_model *m = r->model;
    const int frames = tsm_model_chunk_frames(m), shift = tsm_model_chunk_shift(m), dim = tsm_model_feature_dim(m);
    while (r->processed + frames < tsm_fbank_frames(r->fbank)) {
        for (int i = 0; i < frames; i++)
            memcpy(r->chunk + (size_t)i * dim, tsm_fbank_frame(r->fbank, r->processed + i), sizeof(float) * (size_t)dim);
        const float *log_probs = tsm_model_run(m, r->state, r->chunk);
        r->processed += shift;
        r->chunks++;
        tsm_fbank_discard(r->fbank, r->processed);
        if (!search(r, log_probs, tsm_model_out_frames(m), tsm_model_vocab(m))) return 0;
    }
    return 1;
}

int tsm_recognizer_accept(tsm_recognizer *r, const float *samples, size_t n) {
    return tsm_fbank_accept(r->fbank, samples, n) && decode(r);
}

int tsm_recognizer_finish(tsm_recognizer *r) {
    return tsm_fbank_finish(r->fbank) && decode(r);
}
