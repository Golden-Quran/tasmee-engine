#include "tsm_expect.h"
#include "tasmee.h"

#include <stdlib.h>
#include <string.h>

#define BLANK 0
#define NEG (-1e30f)
#define MAX_SEG 24                  /* tokens of a stretch, on either side: more is another phrase */
#define MAX_WIN 512                 /* frames a stretch is scored over (20 s) */
/* ponytail: the alignment is a whole matrix, at most this many cells (2 MB); a take too long
 * for it keeps its oldest tokens as heard. Keep the rewritten head between calls if takes of
 * several minutes with no pause ever matter. */
#define MAX_CELLS (1 << 20)

struct tsm_expect {
    int vocab;
    int32_t *norm;                  /* per token: itself with the tajweed taken off; -1 for a doubling sign */
    tsm_cp *cp;                     /* per token: its code point, 0 when it has more than one */
    int32_t *exp;                   /* the expected tokens */
    int n_exp, cap_exp;
    int32_t *tok;                   /* the last reading */
    float *times, *nasal;
    int n, cap, rewritten;
    uint16_t *cost;                 /* scratch */
    size_t cost_cap;
    int *pair;
    int pair_cap;
    unsigned char *back;
    size_t back_cap;
};

static int32_t find(const tsm_expect *x, tsm_cp c) {
    for (int32_t v = 0; v < x->vocab; v++) if (x->cp[v] == c) return v;
    return -1;
}

tsm_expect *tsm_expect_new(const tsm_model *m) {
    tsm_expect *x = tsm_xalloc(sizeof *x);
    memset(x, 0, sizeof *x);
    x->vocab = tsm_model_vocab(m);
    x->norm = tsm_xalloc(sizeof(int32_t) * (size_t)x->vocab);
    x->cp = tsm_xalloc(sizeof(tsm_cp) * (size_t)x->vocab);
    for (int v = 0; v < x->vocab; v++) {
        const char *t = tsm_model_token(m, v);
        tsm_buf b = {0};
        tsm_utf8_decode(t, strlen(t), &b);
        x->cp[v] = b.n == 1 ? b.p[0] : 0;
        tsm_buf_free(&b);
    }
    for (int v = 0; v < x->vocab; v++) {
        const tsm_cp c = x->cp[v];
        x->norm[v] = c == ':' || c == '~' ? -1
                     : c == 'A' || (c >= '1' && c <= '9' && (c - '1') % 3 == 0) ? find(x, 'a')
                     : c == 'I' || (c >= '1' && c <= '9' && (c - '1') % 3 == 1) ? find(x, 'i')
                     : c == 'U' || (c >= '1' && c <= '9' && (c - '1') % 3 == 2) ? find(x, 'u')
                     : c == 'N' ? find(x, 0x0646) : c == 'M' ? find(x, 0x0645) : v;
    }
    return x;
}

void tsm_expect_free(tsm_expect *x) {
    if (!x) return;
    free(x->norm);
    free(x->cp);
    free(x->exp);
    free(x->tok);
    free(x->times);
    free(x->nasal);
    free(x->cost);
    free(x->pair);
    free(x->back);
    free(x);
}

void tsm_expect_set(tsm_expect *x, const uint32_t *tokens, int n) {
    if (n > x->cap_exp) {
        x->exp = tsm_xrealloc(x->exp, sizeof(int32_t) * (size_t)n);
        x->cap_exp = n;
    }
    x->n_exp = 0;
    for (int i = 0; i < n; i++) {
        const int32_t v = tokens[i] ? find(x, tokens[i]) : -1;
        if (v > BLANK) x->exp[x->n_exp++] = v;
    }
}

int tsm_expect_count(const tsm_expect *x) { return x->n_exp; }
const int32_t *tsm_expect_tokens(const tsm_expect *x) { return x->tok; }
const float *tsm_expect_times(const tsm_expect *x) { return x->times; }
const float *tsm_expect_nasal(const tsm_expect *x) { return x->nasal; }
int tsm_expect_rewritten(const tsm_expect *x) { return x->rewritten; }

static void put(tsm_expect *x, int32_t token, float time, float nasal) {
    if (x->n == x->cap) {
        x->cap = x->cap ? x->cap * 2 : 256;
        x->tok = tsm_xrealloc(x->tok, sizeof(int32_t) * (size_t)x->cap);
        x->times = tsm_xrealloc(x->times, sizeof(float) * (size_t)x->cap);
        x->nasal = tsm_xrealloc(x->nasal, sizeof(float) * (size_t)x->cap);
    }
    x->tok[x->n] = token;
    x->times[x->n] = time;
    x->nasal[x->n] = nasal;
    x->n++;
}

/* The two doubling signs are one to the comparison: the script does not keep which (tsm_script_tokens). */
static bool same(const tsm_expect *x, int32_t a, int32_t b) { return a == b || (x->norm[a] < 0 && x->norm[b] < 0); }

/* Whether two stretches differ by more than tajweed: their letters and short vowels. */
static bool differ(const tsm_expect *x, const int32_t *a, int an, const int32_t *b, int bn) {
    int i = 0, j = 0;
    for (;;) {
        while (i < an && x->norm[a[i]] < 0) i++;
        while (j < bn && x->norm[b[j]] < 0) j++;
        if (i == an || j == bn) return i != an || j != bn;
        if (x->norm[a[i]] != x->norm[b[j]]) return true;
        i++;
        j++;
    }
}

/*
 * The best CTC path that writes y over `frames` rows of lp: its log-probability, NEG when
 * there is none. pin_start: it holds y[0] in the first row; pin_end: it holds the last token
 * in the last row. With back (frames x (2L + 1) bytes), first[i] gets the row token i begins in.
 */
static float path_score(const float *lp, int vocab, const int32_t *y, int L, int frames, bool pin_start, bool pin_end,
                        unsigned char *back, int *first) {
    enum { STATES = 2 * (MAX_SEG + 2) + 1 };
    float a[STATES], b[STATES];
    float *cur = a, *next = b;
    const int S = 2 * L + 1;
    for (int s = 0; s < S; s++) cur[s] = NEG;
    if (!pin_start) cur[0] = lp[BLANK];
    cur[1] = lp[y[0]];
    for (int t = 1; t < frames; t++) {
        const float *p = lp + (size_t)t * (size_t)vocab;
        for (int s = 0; s < S; s++) {
            float v = cur[s];
            unsigned char from = 0;
            if (s >= 1 && cur[s - 1] > v) { v = cur[s - 1]; from = 1; }
            if (s >= 3 && (s & 1) && y[s / 2] != y[s / 2 - 1] && cur[s - 2] > v) { v = cur[s - 2]; from = 2; }
            next[s] = v <= NEG ? NEG : v + p[(s & 1) ? y[s / 2] : BLANK];
            if (back) back[(size_t)t * (size_t)S + (size_t)s] = from;
        }
        float *swap = cur;
        cur = next;
        next = swap;
    }
    int s = S - 2;
    if (!pin_end && cur[S - 1] > cur[S - 2]) s = S - 1;
    const float score = cur[s];
    if (back && first && score > NEG)
        for (int t = frames - 1; t >= 0; t--) {
            if (s & 1) first[s / 2] = t;
            if (t) s -= back[(size_t)t * (size_t)S + (size_t)s];
        }
    return score;
}

static int frame_of(float time) { return (int)(time * 25.0f + 0.5f); }

int tsm_expect_read(tsm_expect *x, const float *lp, int lp_first, int lp_frames, const int32_t *tok, const float *times,
                    const float *nasal, int from, int to, int count, bool final) {
    x->n = x->rewritten = 0;
    const int m = x->n_exp;
    /* The tokens from lo on are read against the expected text; a take too long for the
     * matrix keeps its head as heard. */
    int lo = from;
    if (m > 0 && (size_t)(count - lo + 1) * (size_t)(m + 1) > MAX_CELLS) lo = count + 1 - MAX_CELLS / (m + 1);
    if (count - lo > UINT16_MAX - 1) lo = count - (UINT16_MAX - 1);       /* a cost is 16 bits */
    if (m == 0 || lo >= to || !lp) lo = to;
    for (int k = from; k < lo; k++) put(x, tok[k], times[k], nasal[k]);
    if (lo >= to) return x->n;

    /* Edit distance of the heard tokens to the stretch of the expected text they fit best:
     * the expected text is free at both ends (the take holds a part of it). */
    const int n = count - lo;
    const size_t w = (size_t)m + 1, cells = ((size_t)n + 1) * w;
    if (cells > x->cost_cap) {
        x->cost = tsm_xrealloc(x->cost, sizeof(uint16_t) * cells);
        x->cost_cap = cells;
    }
    if (2 * n > x->pair_cap) {
        x->pair = tsm_xrealloc(x->pair, sizeof(int) * 2 * (size_t)n);
        x->pair_cap = 2 * n;
    }
    const int32_t *h = tok + lo, *e = x->exp;
    uint16_t *d = x->cost;
    for (int j = 0; j <= m; j++) d[j] = 0;
    for (int i = 1; i <= n; i++) {
        uint16_t *row = d + (size_t)i * w;
        const uint16_t *prev = row - w;
        row[0] = (uint16_t)i;
        for (int j = 1; j <= m; j++) {
            int c = prev[j - 1] + (same(x, h[i - 1], e[j - 1]) ? 0 : 1);
            if (prev[j] + 1 < c) c = prev[j] + 1;
            if (row[j - 1] + 1 < c) c = row[j - 1] + 1;
            row[j] = (uint16_t)c;
        }
    }
    int end = 0;
    for (int j = 1; j <= m; j++) if (d[(size_t)n * w + j] < d[(size_t)n * w + end]) end = j;     /* ties: the earliest */
    /* on[i]: the expected token heard token i stands on, -1 when it stands on none; eq[i]: they are the same. */
    int *on = x->pair, *eq = x->pair + n;
    int i = n, j = end;
    while (i > 0) {
        const uint16_t *row = d + (size_t)i * w, *prev = row - w;
        const bool is = j > 0 && same(x, h[i - 1], e[j - 1]);
        if (j > 0 && row[j] == prev[j - 1] + (is ? 0 : 1)) { on[i - 1] = j - 1; eq[i - 1] = is; i--; j--; }
        else if (row[j] == prev[j] + 1) { on[i - 1] = -1; eq[i - 1] = 0; i--; }
        else j--;
    }

    /* Each run between two tokens that are the same in both. */
    const int until = to - lo;
    int at = 0, last_h = -1, last_e = j - 1;
    for (int k = 0; k <= n; k++) {
        if (k < n && !eq[k]) continue;
        const int e_here = k < n ? on[k] : end;
        const int j0 = last_h + 1, j1 = k, i0 = last_e + 1, i1 = e_here;
        last_h = k;
        last_e = e_here;
        const int hn = j1 - j0, en = i1 - i0;
        if (hn == 0 && en == 0) continue;
        if (j1 > until) break;
        const bool before = lo + j0 > 0, after = j1 < n;
        if (hn > MAX_SEG || en > MAX_SEG || (!after && !final) || !differ(x, h + j0, hn, e + i0, en)) continue;
        const int a = before ? frame_of(times[lo + j0 - 1]) : lp_first, b = after ? frame_of(times[lo + j1]) : lp_first + lp_frames - 1;
        const int frames = b - a + 1;
        if (a < lp_first || b >= lp_first + lp_frames || frames < 1 || frames > MAX_WIN) continue;
        int32_t heard[MAX_SEG + 2], wanted[MAX_SEG + 2];
        int hl = 0, el = 0;
        if (before) heard[hl++] = wanted[el++] = tok[lo + j0 - 1];
        for (int q = j0; q < j1; q++) heard[hl++] = h[q];
        for (int q = i0; q < i1; q++) wanted[el++] = e[q];
        if (after) heard[hl++] = wanted[el++] = h[j1];
        if (hl == 0 || el == 0) continue;
        const float *rows = lp + (size_t)(a - lp_first) * (size_t)x->vocab;
        const float as_heard = path_score(rows, x->vocab, heard, hl, frames, before, after, NULL, NULL);
        if (!(as_heard > NEG)) continue;                   /* no path, or rows that are no numbers */
        const size_t bytes = (size_t)frames * (size_t)(2 * el + 1);
        if (bytes > x->back_cap) {
            x->back = tsm_xrealloc(x->back, bytes);
            x->back_cap = bytes;
        }
        int first[MAX_SEG + 2];
        const float as_wanted = path_score(rows, x->vocab, wanted, el, frames, before, after, x->back, first);
        if (!(as_wanted > NEG) || !(as_wanted - as_heard > -TSM_EXPECT_MARGIN)) continue;
        /* The expected tokens are what this stretch says. */
        for (int q = at; q < j0; q++) put(x, h[q], times[lo + q], nasal[lo + q]);
        const float frame_seconds = (float)(10 / 1000. * 4);        /* as the recognizer writes its times */
        for (int q = 0; q < en; q++) put(x, e[i0 + q], frame_seconds * (float)(a + first[q + (before ? 1 : 0)]), 0);
        at = j1;
        x->rewritten++;
    }
    for (int q = at; q < until; q++) put(x, h[q], times[lo + q], nasal[lo + q]);
    return x->n;
}
