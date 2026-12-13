/*
 * Times a whole-surah recitation: where each ayah ends, for a reciter's audio timings.
 *
 *     tsm_time model.tsm phonemes.txt SURA file.wav
 *     <ayah>\t<end s>\t<last sound of the ayah s>\t<first sound of the next s>
 *
 * phonemes.txt is Tests/fixtures/phonemes.txt: "sura:ayah<TAB>model tokens", one ayah a line.
 * The model runs over the whole file once (the recognizer's chunking), keeping every frame's
 * log-probabilities; then each ayah, with the next as context, is CTC force-aligned in a window
 * that starts where the ayah before it ended. A window's end is free and its start nearly so
 * (silence skips free, speech at a small cost), so speech that is not in the text (the
 * isti'adha, the basmala, a takbir, an amin) is skipped, not forced onto the ayah. The end written is in the pause after the ayah: 0.25 s into the
 * first quiet stretch after its last sound (the backend's snap rule), or halfway to the next
 * ayah's first sound when there is no quiet stretch. TSM_TIME_DEBUG=1 reports the stretches
 * where the model was run again (see "stops hearing").
 *
 * Reciter 351, all 6,236 ayat against its published (Whisper) timings: 99.3% within 1 s;
 * of the 43 ends more than 1 s apart, the published one is wrong in 42 (it cuts the ayah's
 * last words), this one in 2. About 0.02 s of CPU a second of audio on an M2 Max.
 */
#include "tsm_fbank.h"
#include "tsm_model.h"
#include "tasmee.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FRAME 0.04          /* seconds per output frame */
#define NEG (-1e30f)
#define LAG 6               /* frames the model's emissions trail the voice (median 0.24 s, reciter 351) */

static int vocab;
typedef struct { float *p; int n, cap; } rows;     /* n x vocab log-probabilities */
static float *lp;           /* the whole file's rows */
static int frames;

static void keep(rows *r, const float *p, int n) {
    if (r->n + n > r->cap) {
        r->cap = (r->n + n) * 2;
        r->p = realloc(r->p, sizeof(float) * (size_t)r->cap * (size_t)vocab);
        if (!r->p) { fprintf(stderr, "out of memory\n"); exit(2); }
    }
    memcpy(r->p + (size_t)r->n * vocab, p, sizeof(float) * (size_t)n * (size_t)vocab);
    r->n += n;
}

/* The recognizer's decode loop (tsm_recognizer.c), keeping the rows instead of searching them. */
static void run_model(const tsm_model *m, const int16_t *pcm, size_t n, rows *out) {
    size_t bytes = 0;
    const void *tables = tsm_model_frontend(m, &bytes);     /* before `bytes` is read: argument order is unspecified */
    tsm_fbank *fb = tsm_fbank_new(tables, bytes);
    tsm_state *st = tsm_state_new(m);
    if (!fb || !st) { fprintf(stderr, "out of memory\n"); exit(2); }
    const int cf = tsm_model_chunk_frames(m), shift = tsm_model_chunk_shift(m), dim = tsm_model_feature_dim(m);
    float *chunk = malloc(sizeof(float) * (size_t)cf * (size_t)dim);
    float *tail = calloc(16000, sizeof(float)), piece[1600];
    int processed = 0;
    for (size_t at = 0; at <= n; at += 1600) {
        const int len = n - at < 1600 ? (int)(n - at) : 1600;
        tsm_policy_pcm16_to_float(pcm + at, len, piece);
        if (at < n) tsm_fbank_accept(fb, piece, (size_t)len);
        else { tsm_fbank_accept(fb, tail, 16000); tsm_fbank_finish(fb); }
        while (processed + cf < tsm_fbank_frames(fb)) {
            for (int i = 0; i < cf; i++) memcpy(chunk + (size_t)i * dim, tsm_fbank_frame(fb, processed + i), sizeof(float) * (size_t)dim);
            keep(out, tsm_model_run(m, st, chunk), tsm_model_out_frames(m));
            processed += shift;
            tsm_fbank_discard(fb, processed);
        }
    }
    free(chunk); free(tail);
    tsm_state_free(st);
    tsm_fbank_free(fb);
}

/* One ayah's tokens as model ids. */
typedef struct { int *id; int n; } ayah;

static int token_id(const tsm_model *m, const char *utf8, int len) {
    for (int v = 0; v < vocab; v++) {
        const char *t = tsm_model_token(m, v);
        if ((int)strlen(t) == len && !memcmp(t, utf8, (size_t)len)) return v;
    }
    return -1;
}

static int load_surah(const tsm_model *m, const char *path, int sura, ayah *out, int max) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char line[16384];
    int count = 0;
    while (fgets(line, sizeof line, f)) {
        int s, a;
        char *tab = strchr(line, '\t');
        if (!tab || sscanf(line, "%d:%d", &s, &a) != 2 || s != sura || a < 1 || a > max) continue;
        char *p = tab + 1;
        ayah *y = &out[a - 1];
        y->id = malloc(sizeof(int) * strlen(p));
        y->n = 0;
        while (*p && *p != '\n' && *p != '\r') {
            int len = (*p & 0x80) == 0 ? 1 : (*p & 0xE0) == 0xC0 ? 2 : (*p & 0xF0) == 0xE0 ? 3 : 4;
            int id = token_id(m, p, len);
            if (id < 0) { fprintf(stderr, "%d:%d: no token for '%.*s'\n", s, a, len, p); exit(2); }
            y->id[y->n++] = id;
            p += len;
        }
        if (a > count) count = a;
    }
    fclose(f);
    return count;
}

/*
 * CTC Viterbi of tokens y[0..n) over frames [t0, t1): tokens [0, split) are the ayah, the rest
 * the next one. The end is free, the start nearly so (see skip). Inside each of the two ayat
 * the path may jump back to any earlier token, at a cost: a reciter who repeats words, or
 * starts an ayah and restarts it, reads them twice, and without the jump the second reading
 * would be pushed into the gap between the ayat. Returns the frame of the last emission of
 * token split - 1 and of the first emission of token split (split == n: -1).
 */
#define REPEAT (-10.0f)     /* log-probability cost of one jump back */
static void align(const int *y, int n, int split, int t0, int t1, int *last, int *first) {
    const int S = 2 * n + 1, W = t1 - t0, mid = 2 * split;     /* states (mid, S) are the next ayah */
    float *prev = malloc(sizeof(float) * S), *cur = malloc(sizeof(float) * S), *later = malloc(sizeof(float) * S);
    int *later_at = malloc(sizeof(int) * S);
    unsigned short *back = malloc(sizeof(unsigned short) * (size_t)W * S);   /* s - predecessor; START */
    const unsigned short START = 0xFFFF;
    float best = NEG, skip = 0; int best_t = -1, best_s = -1;
    for (int s = 0; s < S; s++) prev[s] = NEG;
    for (int t = 0; t < W; t++) {
        const float *row = lp + (size_t)(t0 + t) * vocab;
        /* later[s]: the best state after s in s's own ayah, the source of a jump back to s. */
        for (int s = S - 1; s >= 0; s--) {
            const int edge = s == S - 1 || s == mid;
            later[s] = edge ? NEG : prev[s + 1] > later[s + 1] ? prev[s + 1] : later[s + 1];
            later_at[s] = edge ? -1 : prev[s + 1] > later[s + 1] ? s + 1 : later_at[s + 1];
        }
        for (int s = 0; s < S; s++) {
            const int label = s & 1 ? y[s / 2] : 0;
            float v = prev[s]; int from = s;
            if (s >= 1 && prev[s - 1] > v) { v = prev[s - 1]; from = s - 1; }
            if (s >= 2 && (s & 1) && y[s / 2] != y[s / 2 - 1] && prev[s - 2] > v) { v = prev[s - 2]; from = s - 2; }
            if ((s & 1) && later_at[s] >= 0 && later[s] + REPEAT > v) { v = later[s] + REPEAT; from = later_at[s]; }
            unsigned short b = (unsigned short)(from > s ? S + from - s : s - from);    /* > S: a jump back */
            if (s <= 1 && v < skip) { v = skip; b = START; }   /* start here, the frames before skipped */
            cur[s] = v + row[label];
            back[(size_t)t * S + s] = b;
        }
        for (int s = S - 2; s < S; s++) if (cur[s] > best) { best = cur[s]; best_t = t; best_s = s; }
        float *sw = prev; prev = cur; cur = sw;
        /* Skipping is free over silence but costs speech: else the window's start could jump
         * over the real ayah to a later copy of the same words (Al-Qamar's refrains). */
        skip += row[0] > -1 ? row[0] : -1;
    }
    *last = *first = -1;
    for (int t = best_t, s = best_s; t >= 0; t--) {
        const unsigned short b = back[(size_t)t * S + s];
        if (s & 1) {
            const int k = s / 2;
            if (k == split - 1 && *last < 0) *last = t0 + t;
            if (k == split) *first = t0 + t;
        }
        if (b == START) break;
        s = b > S ? s + (b - S) : s - b;
    }
    free(prev); free(cur); free(later); free(later_at); free(back);
}

/* A 16 kHz mono PCM16 wav's samples, left in the file's bytes (the file is held once: two hours
 * of audio is 230 MB, as floats it would be twice that); NULL when it is anything else. */
static const int16_t *read_pcm16(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    const long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc((size_t)size + 1);
    if (!b || fread(b, 1, (size_t)size, f) != (size_t)size) { fclose(f); free(b); return NULL; }
    fclose(f);
    int fmt = 0;
    for (long at = 12; size > 12 && !memcmp(b, "RIFF", 4) && !memcmp(b + 8, "WAVE", 4) && at + 8 <= size;) {
        const unsigned long len = b[at + 4] | (b[at + 5] << 8) | (b[at + 6] << 16) | ((unsigned long)b[at + 7] << 24);
        const unsigned char *body = b + at + 8;
        if (!memcmp(b + at, "fmt ", 4) && len >= 16)
            fmt = body[0] == 1 && body[2] == 1 && (body[4] | (body[5] << 8) | (body[6] << 16)) == 16000 && body[14] == 16;
        else if (!memcmp(b + at, "data", 4) && fmt && (at + 8) % 2 == 0) {
            const unsigned long bytes = at + 8 + (long)len > size ? (unsigned long)(size - at - 8) : len;
            *n = bytes / 2;
            return (const int16_t *)body;                       /* little-endian hosts only */
        }
        at += 8 + (long)len + (len & 1);
    }
    free(b);
    return NULL;
}

static int by_value(const void *a, const void *b) {
    const float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc != 5) { fprintf(stderr, "usage: tsm_time model.tsm phonemes.txt SURA file.wav\n"); return 2; }
    const char *error = NULL;
    tsm_model *m = tsm_model_load(argv[1], &error);
    if (!m) { fprintf(stderr, "%s: %s\n", argv[1], error); return 2; }
    vocab = tsm_model_vocab(m);
    const int sura = atoi(argv[3]);
    ayah ayat[300] = {{0}};
    const int count = load_surah(m, argv[2], sura, ayat, 300);
    if (!count) { fprintf(stderr, "no ayat for sura %d\n", sura); return 2; }
    size_t n = 0;
    const int16_t *pcm = read_pcm16(argv[4], &n);
    if (!pcm) { fprintf(stderr, "%s: not a 16 kHz mono PCM16 wav\n", argv[4]); return 2; }
    rows all = {0};
    run_model(m, pcm, n, &all);
    lp = all.p; frames = all.n;

    /* Loudness per output frame (dB), and the quiet line: the median less 12 dB. */
    const int nf = (int)(n / 640);
    float *db = malloc(sizeof(float) * (nf + 1)), *sorted = malloc(sizeof(float) * (nf + 1));
    for (int f = 0; f < nf; f++) {
        double e = 0;
        for (int i = 0; i < 640; i++) e += (double)pcm[f * 640 + i] * pcm[f * 640 + i];
        db[f] = sorted[f] = (float)(10 * log10(e / 640 / (32768.0 * 32768.0) + 1e-12));
    }
    qsort(sorted, (size_t)nf, sizeof(float), by_value);
    const float quiet = sorted[nf / 2] - 12;

    /* The model now and then stops hearing: after a held madd running into the next words it
     * can emit nothing for seconds of plain speech (96:7 after 96:6, reciter 351), and started
     * fresh just before, it hears them. So where the voice is loud and the model silent for
     * 1.2 s or more, run it again from a fresh state 0.4 s earlier and keep what hears more. */
    for (int t = 0, run = 0; t < frames && t < nf; t++) {
        const float *r = lp + (size_t)t * vocab;
        int b = 0;
        for (int v = 1; v < vocab; v++) if (r[v] > r[b]) b = v;
        run = b == 0 && db[t] > quiet + 6 ? run + 1 : 0;
        if (run != 30) continue;
        int a = t - 29, z = a;                                 /* the stretch [a, z) */
        while (z < frames && z < nf && db[z] > quiet) z++;
        const int from = a > 10 ? a - 10 : 0, to = z + 25 < nf ? z + 25 : nf;
        rows again = {0};
        run_model(m, pcm + (size_t)from * 640, (size_t)(to - from) * 640, &again);
        int heard_old = 0, heard_new = 0;
        for (int f = a; f < z && f - from < again.n; f++) {
            const float *o = lp + (size_t)f * vocab, *w = again.p + (size_t)(f - from) * vocab;
            int bo = 0, bw = 0;
            for (int v = 1; v < vocab; v++) { if (o[v] > o[bo]) bo = v; if (w[v] > w[bw]) bw = v; }
            heard_old += bo != 0; heard_new += bw != 0;
        }
        if (heard_new > heard_old + 2) {
            if (getenv("TSM_TIME_DEBUG")) fprintf(stderr, "deaf %.2f-%.2f: %d -> %d tokens\n", a * FRAME, z * FRAME, heard_old, heard_new);
            for (int f = a; f < z && f - from < again.n; f++)
                memcpy(lp + (size_t)f * vocab, again.p + (size_t)(f - from) * vocab, sizeof(float) * (size_t)vocab);
        }
        free(again.p);
        t = z; run = 0;
    }

    int t0 = 0;
    for (int a = 0; a < count; a++) {
        const int has_next = a + 1 < count;
        const int len = ayat[a].n + (has_next ? ayat[a + 1].n : 0);
        int *y = malloc(sizeof(int) * len);
        memcpy(y, ayat[a].id, sizeof(int) * ayat[a].n);
        if (has_next) memcpy(y + ayat[a].n, ayat[a + 1].id, sizeof(int) * ayat[a + 1].n);
        int t1 = t0 + len * 8 + 1500;                     /* 0.32 s a token and a minute to spare */
        if (t1 > frames) t1 = frames;
        int last, first;
        align(y, len, ayat[a].n, t0, t1, &last, &first);
        free(y);
        const int next_t0 = last + 1;
        last -= LAG;
        if (has_next) first -= LAG;
        double out;
        if (!has_next) {
            /* The last ayah runs until the voice stops: the first quiet 0.3 s after its last sound. */
            int f = last + 1, run = 0;
            for (; f < nf && run < 8; f++) run = db[f] < quiet ? run + 1 : 0;
            out = (f - 8) * FRAME + 0.25;
            if (out > (double)n / 16000) out = (double)n / 16000;
        } else {
            /* The first stretch of 0.3 s under the quiet line between the two sounds. */
            int f = last + 1, run = 0, start = -1;
            for (; f < first; f++) {
                run = f < nf && db[f] < quiet ? run + 1 : 0;
                if (run == 8) { start = f - 7; break; }
            }
            out = start >= 0 ? start * FRAME + 0.25 : (last + first) / 2.0 * FRAME;
            if (out > first * FRAME) out = first * FRAME;
            t0 = next_t0;
        }
        printf("%d\t%.2f\t%.2f\t%.2f\n", a + 1, out, last * FRAME, has_next ? first * FRAME : -1.0);
    }
    return 0;
}
