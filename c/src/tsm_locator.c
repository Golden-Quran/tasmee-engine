/*
 * TasmeeAyahLocator: finds where in the Quran a reciter is from the phonemes heard so far,
 * so a session can start without the sura and ayah being picked first.
 *
 * The whole mushaf is one consonant skeleton (the reduction the matcher aligns on: vowels
 * and madd length are exactly what a reciter gets wrong, so they must not decide where they
 * are), and the heard skeleton is aligned against it with free ends on the mushaf side: the
 * reciter may start anywhere and run across ayah boundaries.
 *
 * A place is only reported once it is unambiguous. Quran text repeats itself, so the best
 * landing must be both close (few edits for its length) and clearly better than the best
 * landing anywhere else. Until then the caller keeps listening and asks again with more.
 *
 * Also here: the text side of TasmeeAutoDetector (tsm_heard).
 */
#include "tsm_grader.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Heard consonants before the first search; fewer match half the mushaf. */
#define MIN_PATTERN 10
/* Longest heard skeleton searched; past it, an ambiguity is given up on. */
#define MAX_PATTERN 96
/* The most recent stretch searched on its own when the head does not fit: about eight
 * words, which places all but repeated ayat, and short enough that a few words of chatter
 * before the recitation have left it after a couple of seconds. */
#define TAIL 32
#define MAX_EDIT_RATIO 0.2
#define MARGIN_RATIO 0.2
#define MIN_MARGIN 3
#define OPENING_EDIT_RATIO 0.3
/* A start opens this many exact landings back to back, on both sides. Noise does land a
 * consonant or two, but with gaps between them. */
#define RUN 4
/* How far a start inside a word may be moved to reach the word's boundary. */
#define SNAP 2

const tsm_cp TSM_ISTIADHA[] = {
    0x0621, 0x064E, 0x0639, 0x064F, 0x06E5, 0x06E5, 0x0630, 0x064F, 0x0628, 0x0650, 0x0644, 0x0644, 0x064E, 0x0627,
    0x0627, 0x0647, 0x0650, 0x0645, 0x0650, 0x0646, 0x064E, 0x0634, 0x0634, 0x064E, 0x064A, 0x0637, 0x064E, 0x0627,
    0x0627, 0x0646, 0x0650, 0x0631, 0x0631, 0x064E, 0x062C, 0x0650, 0x06E6, 0x06E6, 0x06E6, 0x06E6, 0x0645,
};
const int TSM_ISTIADHA_LEN = (int)(sizeof TSM_ISTIADHA / sizeof TSM_ISTIADHA[0]);

struct tsm_locator {
    /* The mushaf's skeleton, and the row and word each position belongs to. */
    tsm_cp *text;
    int *row_of;
    int16_t *word_of;       /* a Short in Kotlin too */
    int size;
    int *sura, *ayah;       /* per row */
    int n_rows;
    tsm_skel opening[2];    /* isti'adha, basmala (1:1; empty without that row) */
    int basmala_row;
    /*
     * The last DP row of the previous search and the pattern it was for. DP rows run over
     * the pattern, and a reciter's heard text only grows, so the next search usually starts
     * from this row and pays only for the letters added since. Two row buffers are reused.
     */
    tsm_buf cached_pattern;
    int *cached_row, *spare_row;
    /* The tail search's own buffers, kept like the cache's. */
    int *tail_row, *tail_spare;
};

static int imin(int a, int b) { return a < b ? a : b; }
static int imax(int a, int b) { return a > b ? a : b; }

tsm_locator *tsm_locator_new(const tsm_locator_row *rows, int n) {
    tsm_locator *loc = tsm_xalloc(sizeof *loc);
    memset(loc, 0, sizeof *loc);
    if (n < 0) n = 0;
    size_t total = 0;
    for (int i = 0; i < n; i++) total += (size_t)(rows[i].n > 0 ? rows[i].n : 0);
    loc->text = tsm_xalloc(total * sizeof(tsm_cp));
    loc->row_of = tsm_xalloc(total * sizeof(int));
    loc->word_of = tsm_xalloc(total * sizeof(int16_t));
    loc->sura = tsm_xalloc((size_t)n * sizeof(int));
    loc->ayah = tsm_xalloc((size_t)n * sizeof(int));
    loc->n_rows = n;
    loc->basmala_row = -1;
    int k = 0;
    for (int ri = 0; ri < n; ri++) {
        const tsm_locator_row *row = &rows[ri];
        loc->sura[ri] = row->sura;
        loc->ayah[ri] = row->ayah;
        tsm_skel sk = tsm_skeleton(row->phonemes, row->n);
        int word = 0;
        for (int i = 0; i < sk.n; i++) {
            while (word < row->n_cuts - 1 && sk.idx[i] >= row->cuts[word]) word++;
            loc->text[k] = sk.s[i];
            loc->row_of[k] = ri;
            loc->word_of[k] = (int16_t)word;
            k++;
        }
        if (loc->basmala_row < 0 && row->sura == 1 && row->ayah == 1) {
            loc->basmala_row = ri;
            loc->opening[1] = sk;
        } else {
            tsm_skel_free(&sk);
        }
    }
    loc->size = k;
    loc->opening[0] = tsm_skeleton(TSM_ISTIADHA, TSM_ISTIADHA_LEN);
    return loc;
}

tsm_locator *tsm_locator_from_table(const tsm_table *t) {
    int cap = tsm_table_size(t), n = 0;
    tsm_locator_row *rows = tsm_xalloc((size_t)cap * sizeof *rows);
    for (int sura = 1; sura <= 114; sura++) {
        tsm_span span;
        for (int ayah = 1; tsm_table_get(t, sura, ayah, &span); ayah++) {
            rows[n].sura = sura;
            rows[n].ayah = ayah;
            rows[n].phonemes = span.phonemes;
            rows[n].n = span.n;
            rows[n].cuts = span.cuts;
            rows[n].n_cuts = span.n_cuts;
            n++;
        }
    }
    tsm_locator *loc = tsm_locator_new(rows, n);
    free(rows);
    return loc;
}

void tsm_locator_free(tsm_locator *loc) {
    if (!loc) return;
    free(loc->text);
    free(loc->row_of);
    free(loc->word_of);
    free(loc->sura);
    free(loc->ayah);
    tsm_skel_free(&loc->opening[0]);
    tsm_skel_free(&loc->opening[1]);
    tsm_buf_free(&loc->cached_pattern);
    free(loc->cached_row);
    free(loc->spare_row);
    free(loc->tail_row);
    free(loc->tail_spare);
    free(loc);
}

int tsm_locator_size(const tsm_locator *loc) { return loc->size; }

static int *new_row(const tsm_locator *loc) {
    int *row = tsm_xalloc(((size_t)loc->size + 1) * sizeof(int));
    memset(row, 0, ((size_t)loc->size + 1) * sizeof(int));
    return row;
}

/* One DP row: cur from prev for pattern code point c at row i. */
static void step(const tsm_locator *loc, tsm_cp c, int i, const int *prev, int *cur) {
    const tsm_cp *text = loc->text;
    const int n = loc->size;
    cur[0] = i;
    int left = i;
    for (int j = 1; j <= n; j++) {
        int v = prev[j - 1] + (text[j - 1] == c ? 0 : 1);
        int up = prev[j] + 1;
        if (up < v) v = up;
        if (left + 1 < v) v = left + 1;
        cur[j] = v;
        left = v;
    }
}

/*
 * Semi-global edit distance: pattern in full against any stretch of the mushaf. Returns the
 * last DP row: entry j is the cost of the best alignment ending just before mushaf position
 * j. The row is the cache's own buffer: read it before the next search.
 */
static const int *search(tsm_locator *loc, const tsm_cp *pattern, int m) {
    int *cached = loc->cached_row;
    bool resume = cached != NULL && m >= loc->cached_pattern.n &&
                  tsm_cp_eq(pattern, loc->cached_pattern.n, loc->cached_pattern.p, loc->cached_pattern.n);
    int *prev = cached ? cached : new_row(loc);
    if (!resume) memset(prev, 0, ((size_t)loc->size + 1) * sizeof(int));    /* row 0: free start anywhere */
    int from = resume ? loc->cached_pattern.n : 0;
    int *cur = loc->spare_row ? loc->spare_row : new_row(loc);
    for (int i = from + 1; i <= m; i++) {
        step(loc, pattern[i - 1], i, prev, cur);
        int *t = prev;
        prev = cur;
        cur = t;
    }
    tsm_buf_set(&loc->cached_pattern, pattern, m);
    loc->cached_row = prev;
    loc->spare_row = cur;
    return prev;
}

/* search for a pattern that is not an extension of the cached one, leaving the cache alone
 * so the head search keeps resuming. */
static const int *search_once(tsm_locator *loc, const tsm_cp *pattern, int m) {
    int *prev = loc->tail_row ? loc->tail_row : new_row(loc);
    int *cur = loc->tail_spare ? loc->tail_spare : new_row(loc);
    memset(prev, 0, ((size_t)loc->size + 1) * sizeof(int));
    for (int i = 1; i <= m; i++) {
        step(loc, pattern[i - 1], i, prev, cur);
        int *t = prev;
        prev = cur;
        cur = t;
    }
    loc->tail_row = prev;
    loc->tail_spare = cur;
    return prev;
}

/* The best landing of a pattern of length m and whether it is close and found (close and
 * unique). */
typedef struct {
    int m, best;
    bool close, found;
} fit_t;

static fit_t fit(const tsm_locator *loc, int m, const int *last) {
    int best = 1;
    for (int j = 2; j <= loc->size; j++)
        if (last[j] < last[best]) best = j;
    int d1 = last[best];
    int d2 = INT_MAX;
    for (int j = 1; j <= loc->size; j++) {
        if (j > best - m && j < best + m) continue;
        if (last[j] < d2) d2 = last[j];
    }
    fit_t f;
    f.m = m;
    f.best = best;
    f.close = d1 <= m * MAX_EDIT_RATIO;
    /* Math.round: half up. In long arithmetic, as Kotlin's Int.MAX_VALUE - d1 never wraps. */
    bool unique = (long long)d2 - d1 >= imax(MIN_MARGIN, (int)floor(m * MARGIN_RATIO + 0.5));
    f.found = f.close && unique;
    return f;
}

static bool word_start(const tsm_locator *loc, int x) {
    return x == 0 || loc->row_of[x] != loc->row_of[x - 1] || loc->word_of[x] != loc->word_of[x - 1];
}

/* A diagonal landing of the traceback: pattern index, mushaf index, exact. */
typedef struct {
    int p, x;
    bool exact;
} landing_t;

/*
 * A reciter starts on a word, so a start inside one is moved to the nearer word boundary
 * the alignment passes through. Back, when the word's first letters were misheard and the
 * exact run only began a letter or two in. Forward, when the run opens in the last letter
 * or two of a word: a stray consonant that happened to equal the end of the word before.
 */
static int to_word_start(const tsm_locator *loc, const landing_t *landings, int n, int run) {
    int x0 = landings[run].x;
    if (word_start(loc, x0)) return run;
    int ws = x0;
    while (!word_start(loc, ws)) ws--;
    int next = x0 + 1;
    while (next < loc->size && !word_start(loc, next)) next++;
    int back = -1, fwd = -1;
    for (int k = run - 1; k >= 0; k--)
        if (landings[k].x == ws) {
            back = k;
            break;
        }
    for (int k = run + 1; k < n; k++)
        if (landings[k].x == next) {
            fwd = k;
            break;
        }
    int back_by = x0 - ws, fwd_by = next - x0;
    /* At the end of an ayah a tie goes forward: a recitation starts on an ayah far more
     * often than on its last word. (fwd is only set when next is inside the mushaf.) */
    bool forward_first = fwd_by < back_by || (fwd_by == back_by && fwd >= 0 && loc->row_of[next] != loc->row_of[x0]);
    if (fwd >= 0 && fwd_by <= SNAP && (forward_first || back < 0)) return fwd;
    if (back >= 0 && back_by <= SNAP) return back;
    return run;
}

/*
 * Where the recitation in the best alignment ending at `end` begins, as (mushaf position,
 * pattern index): a small traceback over a window just wide enough for the pattern.
 *
 * Not simply where the alignment begins. Whatever the mic caught before the reciter started
 * is at the head of the pattern, and the alignment lays it over the mushaf just before the
 * real start as readily as it leaves it unaligned. So the start is the first landing that
 * opens an unbroken run of RUN exact matches, and the heard text before it is dropped with
 * it; then moved to a word boundary (to_word_start).
 */
static void align_start(const tsm_locator *loc, const tsm_cp *pattern, int m, int end, int *start, int *pattern_start) {
    const tsm_cp *text = loc->text;
    int from = imax(0, end - 2 * m - 4);
    int w = end - from;
    const size_t stride = (size_t)w + 1;
    int *dp = tsm_xalloc(((size_t)m + 1) * stride * sizeof(int));
    for (int j = 0; j <= w; j++) dp[j] = 0;
    for (int i = 1; i <= m; i++) {
        int *row = dp + (size_t)i * stride;
        const int *prev = row - stride;
        tsm_cp c = pattern[i - 1];
        row[0] = i;
        for (int j = 1; j <= w; j++) {
            int v = prev[j - 1] + (text[from + j - 1] == c ? 0 : 1);
            if (prev[j] + 1 < v) v = prev[j] + 1;
            if (row[j - 1] + 1 < v) v = row[j - 1] + 1;
            row[j] = v;
        }
    }
    /* Diagonal landings, back to front, then reversed. */
    landing_t *landings = tsm_xalloc((size_t)m * sizeof(landing_t));
    int n = 0;
    int i = m, j = w;
    while (i > 0 && j > 0) {
        const int *row = dp + (size_t)i * stride;
        const int *prev = row - stride;
        bool exact = text[from + j - 1] == pattern[i - 1];
        int sub = prev[j - 1] + (exact ? 0 : 1);
        if (row[j] == sub) {
            landings[n].p = i - 1;
            landings[n].x = from + j - 1;
            landings[n].exact = exact;
            n++;
            i--;
            j--;
        } else if (row[j] == prev[j] + 1) {
            i--;
        } else {
            j--;
        }
    }
    free(dp);
    for (int a = 0, b = n - 1; a < b; a++, b--) {
        landing_t t = landings[a];
        landings[a] = landings[b];
        landings[b] = t;
    }
    if (n == 0) {
        *start = imax(0, imin(end - 1, loc->size - 1));
        *pattern_start = 0;
        free(landings);
        return;
    }
    int run = 0;
    for (int k = 0; k + RUN <= n; k++) {
        bool all = true;
        for (int t = k; t < k + RUN && all; t++) {
            all = landings[t].exact &&
                  (t == k || (landings[t].p == landings[t - 1].p + 1 && landings[t].x == landings[t - 1].x + 1));
        }
        if (all) {
            run = k;
            break;
        }
    }
    int at = to_word_start(loc, landings, n, run);
    *start = landings[at].x;
    *pattern_start = landings[at].p;
    free(landings);
}

/*
 * start is the heard-skeleton index where the recitation proper begins, or -1 while the
 * heard text is still inside an opening and the search would only be fed the isti'adha.
 * basmala_at is where a stripped basmala began, -1 if none was.
 */
typedef struct {
    int start, basmala_at;
} opening_t;

/*
 * opening aligned against the head of h: the cost of the whole opening (*full) and where in
 * h it ends (*end), and the cost of h read as the start of the opening (*partial).
 */
static void prefix_align(const tsm_skel *opening, const tsm_cp *h, int m, int *full, int *end, int *partial) {
    const int n = opening->n;
    const size_t stride = (size_t)m + 1;
    int *dp = tsm_xalloc(((size_t)n + 1) * stride * sizeof(int));
    for (int j = 0; j <= m; j++) dp[j] = j;
    for (int i = 1; i <= n; i++) {
        int *row = dp + (size_t)i * stride;
        const int *prev = row - stride;
        row[0] = i;
        for (int j = 1; j <= m; j++) {
            int v = prev[j - 1] + (opening->s[i - 1] == h[j - 1] ? 0 : 1);
            if (prev[j] + 1 < v) v = prev[j] + 1;
            if (row[j - 1] + 1 < v) v = row[j - 1] + 1;
            row[j] = v;
        }
    }
    const int *last = dp + (size_t)n * stride;
    int e = 0;
    for (int j = 1; j <= m; j++)
        if (last[j] < last[e]) e = j;
    int best = INT_MAX;
    for (int i = 0; i <= n; i++)
        if (dp[(size_t)i * stride + (size_t)m] < best) best = dp[(size_t)i * stride + (size_t)m];
    *full = last[e];
    *end = e;
    *partial = best;
    free(dp);
}

static opening_t strip_openings(const tsm_locator *loc, const tsm_cp *h, int n) {
    opening_t none = {-1, -1};
    int pos = 0, basmala_at = -1;
    for (int k = 0; k < 2; k++) {
        const tsm_skel *opening = &loc->opening[k];
        if (opening->n == 0) continue;
        int rest = n - pos;
        if (rest == 0) return none;
        int full, end, partial;
        prefix_align(opening, h + pos, rest, &full, &end, &partial);
        if (full <= opening->n * OPENING_EDIT_RATIO) {
            if (k == 1) basmala_at = pos;
            pos += end;
            continue;
        }
        /* Still saying it: wait rather than search a half opening. */
        double slack = rest * OPENING_EDIT_RATIO;
        if (rest < opening->n && partial <= (slack > 1.0 ? slack : 1.0)) return none;
    }
    opening_t o = {pos, basmala_at};
    return o;
}

/*
 * Both openings end in a meem, and a skeleton writes a run of one letter once: in front of an
 * ayah that opens on a meem (71:13) the two share it, and it went with the opening, the ayah's
 * first word after it. Give the ayah its own back: the last of the run in the text.
 */
static void unshare_letter(tsm_skel *h, const tsm_buf *text, int pos) {
    if (pos <= 0) return;
    const tsm_cp c = h->s[pos - 1];
    int at = pos < h->n ? h->idx[pos] : text->n;
    while (--at > h->idx[pos - 1] && text->p[at] != c) {}
    if (at <= h->idx[pos - 1]) return;
    /* Room for it: the skeleton has a place for every code point of the text. */
    memmove(h->s + pos + 1, h->s + pos, (size_t)(h->n - pos) * sizeof *h->s);
    memmove(h->idx + pos + 1, h->idx + pos, (size_t)(h->n - pos) * sizeof *h->idx);
    h->s[pos] = c;
    h->idx[pos] = at;
    h->n++;
}

/* The hit for the landing of f, traced back over pattern: the heard skeleton from `offset`
 * positions after the end of the opening. */
static tsm_locate_result found(const tsm_locator *loc, fit_t f, const tsm_cp *pattern, int m, opening_t opening,
                               const tsm_skel *h, int offset) {
    int start, pattern_start;
    align_start(loc, pattern, m, f.best, &start, &pattern_start);
    int row = loc->row_of[start];
    int word = loc->word_of[start];
    int heard_start = h->idx[opening.start + offset + pattern_start];
    /* Al-Fatiha's first ayah IS the basmala: having stripped it as an opening, give it back
     * when the recitation goes on into 1:2. */
    if (offset == 0 && opening.basmala_at >= 0 && loc->sura[row] == 1 && loc->ayah[row] == 2 && word == 0) {
        row = loc->basmala_row;
        heard_start = h->idx[opening.basmala_at];
    }
    tsm_locate_result r = {TSM_LOCATE_FOUND, loc->sura[row], loc->ayah[row], word, heard_start};
    return r;
}

/*
 * Search with everything heard so far. Cost is linear in the mushaf times the heard
 * skeleton, capped at MAX_PATTERN, plus TAIL once the head has not settled it.
 */
tsm_locate_result tsm_locator_locate(tsm_locator *loc, const tsm_cp *heard, int n) {
    tsm_locate_result result = {TSM_LOCATE_LISTENING, 0, 0, 0, 0};
    tsm_buf flat = {0};
    tsm_strip_whitespace(heard, n, &flat);
    tsm_skel h = tsm_skeleton(flat.p, flat.n);
    opening_t opening = strip_openings(loc, h.s, h.n);
    unshare_letter(&h, &flat, opening.start);
    const tsm_cp *content = h.s + (opening.start > 0 ? opening.start : 0);
    int content_n = h.n - opening.start;
    /* ponytail: Kotlin indexes past an empty mushaf here and throws; an empty locator just
     * keeps listening. */
    if (opening.start < 0 || content_n < MIN_PATTERN || loc->size == 0) goto done;

    /* From the head of what was heard: the common case, and cheap, since the heard text
     * only grows and the search resumes from the last row. */
    int head_n = imin(content_n, MAX_PATTERN);
    fit_t head_fit = fit(loc, head_n, search(loc, content, head_n));
    if (head_fit.found) {
        result = found(loc, head_fit, content, head_n, opening, &h, 0);
        goto done;
    }

    /* The head may be what the mic caught before the recitation, which no stretch of the
     * mushaf matches, so it sinks every alignment that has to include it. Search the most
     * recent stretch on its own as well. */
    bool ambiguous = head_fit.close;
    if (content_n > TAIL) {
        const tsm_cp *tail = content + content_n - TAIL;
        fit_t tail_fit = fit(loc, TAIL, search_once(loc, tail, TAIL));
        if (tail_fit.found) {
            /* The tail says where the reciter is; where they started may be further back
             * than its window. Trace the start over the longest stretch searched: the
             * noise in front of it is what align_start is built to skip. */
            int offset = imax(0, content_n - MAX_PATTERN);
            result = found(loc, tail_fit, content + offset, content_n - offset, opening, &h, offset);
            goto done;
        }
        ambiguous = tail_fit.close;
    }
    result.kind = ambiguous ? TSM_LOCATE_AMBIGUOUS : content_n >= MAX_PATTERN ? TSM_LOCATE_GAVE_UP : TSM_LOCATE_LISTENING;

done:
    tsm_skel_free(&h);
    tsm_buf_free(&flat);
    return result;
}

/* ---- What TasmeeAutoDetector has heard ---------------------------------------------------- */
/*
 * Text arrives as the engine's cumulative partials, cut into segments by its endpoints:
 * every final closes a segment and the next partial starts empty. The heard text is all
 * closed segments plus the open one, so a reciter who pauses for breath before the place is
 * clear loses nothing.
 */

void tsm_heard_free(tsm_heard *h) {
    tsm_buf_free(&h->closed);
    tsm_buf_free(&h->open);
}

void tsm_heard_reset(tsm_heard *h) {
    h->closed.n = 0;
    h->open.n = 0;
}

void tsm_heard_partial(tsm_heard *h, const tsm_cp *text, int n) {
    h->open.n = 0;
    tsm_strip_whitespace(text, n, &h->open);
}

void tsm_heard_final(tsm_heard *h, const tsm_cp *text, int n) {
    tsm_strip_whitespace(text, n, &h->closed);
    h->open.n = 0;
}

void tsm_heard_text(const tsm_heard *h, tsm_buf *out) {
    tsm_buf_append(out, h->closed.p, h->closed.n);
    tsm_buf_append(out, h->open.p, h->open.n);
}

/* Split everything heard at heard_start (an index into the text the hit was found in) for the
 * session to grade. That text has grown since, with one exception: a final is written with
 * its holds measured (tsm_script_convert_held) and may be a code point or two shorter than
 * the partial before it. A hit found on a partial and handed off after that take's final can
 * so start a code point or two late (ponytail: a detector that sees a final arrive after the
 * text it searched should search again; none does yet). */
tsm_handoff tsm_heard_handoff(const tsm_heard *h, int heard_start) {
    tsm_handoff o;
    if (heard_start < 0) heard_start = 0;
    bool has_final = heard_start < h->closed.n;
    o.final = has_final ? h->closed.p + heard_start : NULL;
    o.final_len = has_final ? h->closed.n - heard_start : 0;
    o.partial = h->open.p;
    o.partial_len = h->open.n;
    o.drop_prefix = heard_start > h->closed.n ? heard_start - h->closed.n : 0;
    return o;
}
