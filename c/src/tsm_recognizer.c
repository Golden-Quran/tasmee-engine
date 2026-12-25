#include "tsm_recognizer.h"
#include "tsm_fbank.h"
#include "tsm_math.h"
#include "tsm_nasal.h"
#include "tsm_qalqalah.h"

#include <stdlib.h>
#include <string.h>

#define BLANK 0
/* The encoder rows a token is judged on: the one before its frame, its own, three after. */
#define WIN_BEFORE 1
#define WIN_AFTER 3
#define WIN (WIN_BEFORE + 1 + WIN_AFTER)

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
    /* tsm_recognizer_nasal */
    float *enc;                 /* the encoder's rows of the last two chunks; NULL = the model gives none */
    float *window;              /* WIN rows */
    float *nasal;               /* per token, with tokens */
    int enc_dim, scored;        /* tokens [0, scored) have had their window */
    bool fitted;                /* tsm_nasal.h was fitted on this model */
    bool fitted_stop;           /* and tsm_qalqalah.h */
    int32_t noon, meem, hidden; /* token ids; -1 when the model has none */
    int32_t qalqalah[5];        /* ق ط ب ج د */
    tsm_window_fn window_fn;
    void *window_ctx;
    /* tsm_recognizer_log_probs: rows [lp_first, lp_first + lp_frames) */
    float *lp;
    int lp_first, lp_frames, lp_cap;
    bool keep;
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
    r->enc_dim = tsm_model_encoder_dim(m);
    r->noon = r->meem = r->hidden = -1;
    for (int k = 0; k < 5; k++) r->qalqalah[k] = -1;
    static const char *const letters[5] = {"\xD9\x82", "\xD8\xB7", "\xD8\xA8", "\xD8\xAC", "\xD8\xAF"};
    for (int v = 0; v < tsm_model_vocab(m); v++) {
        const char *t = tsm_model_token(m, v);
        for (int k = 0; k < 5; k++) if (!strcmp(t, letters[k])) r->qalqalah[k] = v;
        if (!strcmp(t, "\xD9\x86")) r->noon = v;
        else if (!strcmp(t, "\xD9\x85")) r->meem = v;
        else if (!strcmp(t, "N")) r->hidden = v;
    }
    r->fitted = r->enc_dim == TSM_NASAL_DIM && tsm_model_head_hash(m) == TSM_NASAL_MODEL;
    r->fitted_stop = r->enc_dim == TSM_NASAL_DIM && tsm_model_head_hash(m) == TSM_QALQALAH_MODEL;
    if (r->enc_dim > 0 && tsm_model_out_frames(m) > WIN) {
        r->enc = (float *)calloc((size_t)2 * (size_t)tsm_model_out_frames(m) * (size_t)r->enc_dim, sizeof(float));
        r->window = (float *)malloc(sizeof(float) * WIN * (size_t)r->enc_dim);
        if (!r->enc || !r->window) { tsm_recognizer_free(r); return NULL; }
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
    free(r->nasal);
    free(r->enc);
    free(r->window);
    free(r->lp);
    free(r);
}

void tsm_recognizer_reset(tsm_recognizer *r) {
    tsm_state_reset(r->model, r->state);
    tsm_fbank_reset(r->fbank);
    r->processed = r->chunks = r->count = r->trailing_blanks = r->frame_offset = r->scored = 0;
    r->lp_first = r->lp_frames = 0;
}

void tsm_recognizer_set_simd(tsm_recognizer *r, int level) { tsm_state_set_simd(r->state, level); }
int tsm_recognizer_count(const tsm_recognizer *r) { return r->count; }
const int32_t *tsm_recognizer_tokens(const tsm_recognizer *r) { return r->tokens; }
const float *tsm_recognizer_times(const tsm_recognizer *r) { return r->times; }
const float *tsm_recognizer_confidences(const tsm_recognizer *r) { return r->confidences; }
int tsm_recognizer_trailing_blanks(const tsm_recognizer *r) { return r->trailing_blanks; }
int tsm_recognizer_chunks(const tsm_recognizer *r) { return r->chunks; }
const float *tsm_recognizer_nasal(const tsm_recognizer *r) { return r->nasal; }
void tsm_recognizer_keep_log_probs(tsm_recognizer *r) {
    if (r->keep) return;
    r->keep = true;
    r->lp_first = r->frame_offset;      /* the frames before this were not kept */
    r->lp_frames = 0;
}
const float *tsm_recognizer_log_probs(const tsm_recognizer *r, int *first, int *frames) {
    *first = r->lp_first;
    *frames = r->lp_frames;
    return r->keep ? r->lp : NULL;
}
bool tsm_recognizer_judges_nasals(const tsm_recognizer *r) { return r->fitted && r->enc; }
bool tsm_recognizer_judges_stops(const tsm_recognizer *r) { return r->fitted_stop && r->enc; }
void tsm_recognizer_set_window(tsm_recognizer *r, tsm_window_fn fn, void *ctx) { r->window_fn = fn; r->window_ctx = ctx; }

static int push(tsm_recognizer *r, int token, int frame, float log_prob) {
    if (r->count == r->cap) {
        const int cap = r->cap ? r->cap * 2 : 256;
        int32_t *t = (int32_t *)realloc(r->tokens, sizeof(int32_t) * (size_t)cap);
        if (t) r->tokens = t;
        float *s = (float *)realloc(r->times, sizeof(float) * (size_t)cap);
        if (s) r->times = s;
        float *c = (float *)realloc(r->confidences, sizeof(float) * (size_t)cap);
        if (c) r->confidences = c;
        float *z = (float *)realloc(r->nasal, sizeof(float) * (size_t)cap);
        if (z) r->nasal = z;
        if (!t || !s || !c || !z) return 0;
        r->cap = cap;
    }
    /* Seconds as sherpa-onnx computes them, in float: 10 ms frames, the model outputs one in
     * four. The engine compares differences of these with 0.2f, so the rounding is part of
     * the behaviour. */
    const float frame_seconds = (float)(10 / 1000. * 4);
    r->tokens[r->count] = token;
    r->times[r->count] = frame_seconds * (float)frame;
    r->confidences[r->count] = tsm_expf(log_prob);
    r->nasal[r->count] = 0;
    r->count++;
    return 1;
}

/* One chunk's rows after the ones kept; the oldest go once twice TSM_KEPT_FRAMES are held. */
static int keep_rows(tsm_recognizer *r, const float *log_probs, int frames, int vocab) {
    if (!r->keep) return 1;
    if (frames <= 0 || frames > TSM_KEPT_FRAMES) return 0;     /* the loader lets no such model in */
    if (r->lp_frames + frames > r->lp_cap) {
        /* Only what is held beyond TSM_KEPT_FRAMES can go. */
        if (r->lp_frames > TSM_KEPT_FRAMES && r->lp_frames + frames > 2 * TSM_KEPT_FRAMES) {
            const int drop = r->lp_frames - TSM_KEPT_FRAMES;
            memmove(r->lp, r->lp + (size_t)drop * (size_t)vocab, sizeof(float) * (size_t)TSM_KEPT_FRAMES * (size_t)vocab);
            r->lp_frames -= drop;
            r->lp_first += drop;
        }
        if (r->lp_frames + frames > r->lp_cap) {
            /* Until the chunk fits: one doubling is not enough for a chunk of more rows than
             * are held. At most 2 * TSM_KEPT_FRAMES are, so this ends at 4 * TSM_KEPT_FRAMES. */
            int cap = r->lp_cap ? r->lp_cap : 256;
            while (cap < r->lp_frames + frames) cap *= 2;
            float *p = (float *)realloc(r->lp, sizeof(float) * (size_t)cap * (size_t)vocab);
            if (!p) return 0;
            r->lp = p;
            r->lp_cap = cap;
        }
    }
    memcpy(r->lp + (size_t)r->lp_frames * (size_t)vocab, log_probs, sizeof(float) * (size_t)frames * (size_t)vocab);
    r->lp_frames += frames;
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

/* The windows of the tokens that have theirs whole (at the end of the audio: of all that are
 * left, the last row standing in for the rows that never came), and what tsm_nasal.h makes of a
 * noon's, a meem's or a hidden noon's, and what tsm_qalqalah.h makes of a qalqalah letter's. A sum
 * in the order written, so the same bits wherever the encoder's are the same. */
static void score(tsm_recognizer *r, bool end) {
    if (!r->enc) { r->scored = r->count; return; }
    const int dim = r->enc_dim, kept = 2 * tsm_model_out_frames(r->model), decoded = r->frame_offset;
    for (; r->scored < r->count; r->scored++) {
        const int32_t token = r->tokens[r->scored];
        const int frame = (int)(r->times[r->scored] * 25.0f + 0.5f);
        if (!end && frame + WIN_AFTER >= decoded) break;
        const float *w = !r->fitted ? NULL : token == r->hidden ? tsm_nasal_ikhfa : token == r->noon || token == r->meem ? tsm_nasal_ghunnah : NULL;
        for (int k = 0; k < 5 && r->fitted_stop; k++) if (token == r->qalqalah[k]) w = tsm_qalqalah_stop;
        if (!w && !r->window_fn) continue;
        for (int k = 0; k < WIN; k++) {
            int row = frame - WIN_BEFORE + k;
            row = row < 0 ? 0 : row >= decoded ? decoded - 1 : row;
            row -= decoded - kept;
            memcpy(r->window + (size_t)k * dim, r->enc + (size_t)(row < 0 ? 0 : row) * dim, sizeof(float) * (size_t)dim);
        }
        if (w) {
            float sum = w[0];
            for (int i = 0; i < WIN * dim; i++) sum += w[1 + i] * r->window[i];
            r->nasal[r->scored] = sum;
        }
        if (r->window_fn) r->window_fn(r->window_ctx, r->scored, r->window, WIN * dim);
    }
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
        if (r->enc) {
            const size_t rows = sizeof(float) * (size_t)tsm_model_out_frames(m) * (size_t)r->enc_dim;
            memmove(r->enc, (char *)r->enc + rows, rows);
            memcpy((char *)r->enc + rows, tsm_model_encoder(m, r->state), rows);
        }
        if (!keep_rows(r, log_probs, tsm_model_out_frames(m), tsm_model_vocab(m))) return 0;
        if (!search(r, log_probs, tsm_model_out_frames(m), tsm_model_vocab(m))) return 0;
        score(r, false);
    }
    return 1;
}

int tsm_recognizer_accept(tsm_recognizer *r, const float *samples, size_t n) {
    return tsm_fbank_accept(r->fbank, samples, n) && decode(r);
}

int tsm_recognizer_finish(tsm_recognizer *r) {
    if (!tsm_fbank_finish(r->fbank) || !decode(r)) return 0;
    score(r, true);
    return 1;
}
