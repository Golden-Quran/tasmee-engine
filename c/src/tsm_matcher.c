/*
 * TasmeePhonemeMatcher: aligns a phoneme stream against one ayah and grades it.
 *
 * The model emits a continuous phoneme string with no word breaks. Two passes, and the
 * split between them is the whole design:
 *
 *  1. Position is decided by the consonant skeleton alone, with short vowels thrown away.
 *     A reciter who says a wrong vowel has made exactly the mistake we are here to report,
 *     and it must not cost them the cursor.
 *  2. Grading then compares the vowels inside each finished word.
 *
 * Word boundaries come from the span table: a word owns a cut point in the ayah's phoneme
 * string rather than a slice of its own.
 *
 * Madd length is reported as MADD rather than an error: free-choice madd is unreliable in
 * the token stream, because training fixed it at 4 harakat while reciters choose 2, 4 or 6.
 */
#include "tsm_grader.h"

#include <stdlib.h>
#include <string.h>

#define FATHA 0x064E
#define DAMMA 0x064F
#define KASRA 0x0650

#define MIN_ANCHOR 3
#define ANCHOR_RATIO 0.6
/* Matched consonants before a segment may write off an unfinished ayah... */
#define STRONG_MIN_ANCHOR 10
/* ...spread over at least this many words of the ayah it claims. */
#define STRONG_MIN_WORDS 2
/* Shortest stretch of consonants treated as a repeat. One or two are a breath or a
 * recognition slip, and match somewhere in any text by chance. */
#define REPEAT_MIN 3
/* Longest stretch tried as a repeat: four or five words. */
#define REPEAT_MAX 24
/* Edits allowed, per consonant, between a stretch and its repeat. */
#define TANDEM_SLACK 0.25
/* A segment read as one stretch of the ayah (tsm_align_stretch): the fewest consonants it may
 * hold, the share of them that must land on their own letter, and how far into the ayah it
 * may begin without being a strong anchor. */
#define STRETCH_MIN 6
#define STRETCH_RATIO 0.75
#define STRETCH_HEAD 2

static int imin(int a, int b) { return a < b ? a : b; }
static int imax(int a, int b) { return a > b ? a : b; }

static bool is_vowel(tsm_cp c) { return c == FATHA || c == DAMMA || c == KASRA; }
static bool is_dropped(tsm_cp c) { return c == 0x0687 || c == 0x06EA || c == 0x06DC || c == 0x0640 || c == TSM_NO_GHUNNAH || c == TSM_NO_QALQALAH || c == TSM_HEAD_HEARD; }

/*
 * Symbols that mean the same consonant on the two sides of the alignment. Long vowels are
 * written as a small waw/ya, an assimilated noon as an ikhfaa or iqlab mark; none of those
 * is a different sound from the plain letter for the purpose of finding our place.
 */
static tsm_cp fold(tsm_cp c) {
    switch (c) {
    case 0x06E5: return 0x0648;
    case 0x06E6: return 0x064A;
    case 0x06BA: return 0x0646;     /* ikhfaa */
    /* The meem sounded before a ba, from a noon (iqlab) or a meem (ikhfa shafawi). */
    case 0x06FE: return 0x0645;
    case 0x0672: return 0x0627;
    case 0x0621: return 0x0627;     /* wasl alif is written, then elided */
    default: return c;
    }
}

tsm_skel tsm_skeleton(const tsm_cp *s, int n) {
    tsm_skel k;
    if (n < 0) n = 0;
    k.s = tsm_xalloc((size_t)n * sizeof(tsm_cp));
    k.idx = tsm_xalloc((size_t)n * sizeof(int));
    k.n = 0;
    for (int i = 0; i < n; i++) {
        tsm_cp c = s[i];
        if (is_vowel(c) || is_dropped(c) || tsm_is_whitespace(c)) continue;
        tsm_cp f = fold(c);
        /* Collapse runs: gemination and madd length are not identity, and letting them in
         * makes a 6-count madd outweigh a whole short word in the alignment. */
        if (k.n > 0 && k.s[k.n - 1] == f) continue;
        k.s[k.n] = f;
        k.idx[k.n++] = i;
    }
    return k;
}

void tsm_skel_free(tsm_skel *k) {
    free(k->s);
    free(k->idx);
    k->s = NULL;
    k->idx = NULL;
    k->n = 0;
}

const char *tsm_grade_name(tsm_grade g) {
    static const char *const NAMES[] = {"CORRECT", "HARAKAT", "MADD", "WRONG", "SKIPPED", "PENDING"};
    return (unsigned)g < sizeof NAMES / sizeof NAMES[0] ? NAMES[g] : "?";
}

/* ---- AyahResult's derived values -------------------------------------------------------- */

int tsm_result_judged_words(const tsm_ayah_result *r) {
    int n = 0;
    for (int i = 0; i < r->n_words; i++)
        if (r->words[i].grade != TSM_GRADE_PENDING) n++;
    return n;
}

static bool dense(const tsm_ayah_result *r, int heard) {
    return r->matched >= MIN_ANCHOR && r->matched >= (int)(heard * ANCHOR_RATIO) &&
           r->matched >= (int)(r->span_length * ANCHOR_RATIO);
}

/* A real quantity of matched sound, over more than one word. */
static bool strong(const tsm_ayah_result *r) {
    return r->matched >= STRONG_MIN_ANCHOR && tsm_result_judged_words(r) >= STRONG_MIN_WORDS;
}

/* The prefix_length, unless a strong landing lets it go. */
static int unexplained_prefix(const tsm_ayah_result *r) {
    return strong(r) && dense(r, r->heard_length) ? 0 : r->prefix_length;
}

/*
 * Whether the segment has earned the right to mark anything. A recognizer left open on a
 * quiet room emits a trickle of stray consonants, and Levenshtein will scatter three or four
 * of them across an ayah. Real recitation matches nearly every consonant it produces, and
 * its matches sit in one dense run; noise fails on both counts. Measured over what the ayah
 * consumed, not the remainder; nor over what came before the ayah began, once the landing
 * is a strong one.
 */
bool tsm_result_anchored(const tsm_ayah_result *r) { return dense(r, r->heard_length + unexplained_prefix(r)); }

/* anchored with the remainder counted against the segment: the verdict for a tail that no
 * ayah recognizes. */
bool tsm_result_anchored_with_remainder(const tsm_ayah_result *r) {
    return dense(r, r->heard_length + unexplained_prefix(r) + r->remainder_length);
}

/* Evidence enough to write off an ayah the reciter never finished: density says nothing
 * about how MUCH was heard, so this path also asks for a real quantity of matched sound. */
bool tsm_result_strong_anchor(const tsm_ayah_result *r) { return tsm_result_anchored(r) && strong(r); }

bool tsm_result_finished(const tsm_ayah_result *r) { return r->cursor >= r->n_words; }

bool tsm_result_starts_at_first_word(const tsm_ayah_result *r) {
    if (r->n_words == 0) return false;
    tsm_grade g = r->words[0].grade;
    return g == TSM_GRADE_CORRECT || g == TSM_GRADE_HARAKAT || g == TSM_GRADE_MADD;
}

void tsm_ayah_result_free(tsm_ayah_result *r) {
    if (!r) return;
    free(r->words);
    free(r->expected);
    free(r->heard);
    free(r);
}

/* ---- Repeats ------------------------------------------------------------------------------ */

/* Cost of the free-end alignment of eSkel onto hSkel: see tsm_align_to. */
static int align_cost(const tsm_skel *e, const tsm_cp *h, int hn) { return tsm_prefix_cost(e->s, e->n, h, hn); }

/* Cost of the best alignment of ALL of hSkel against SOME prefix of eSkel: how well a
 * recitation that stops part-way reads. Unit-cost edit distance is symmetric, so this is
 * prefix_cost the other way round. */
static int prefix_align_cost(const tsm_skel *e, const tsm_skel *h) { return tsm_prefix_cost(h->s, h->n, e->s, e->n); }

/*
 * Length of the stretch of h starting at a that is said again right after itself, longest
 * first, or 0. The copies must match nearly exactly, but not necessarily in their first
 * consonant: a restart often drops its onset or has it merged into the consonant before it.
 * Every candidate is only kept if it makes the alignment cheaper.
 */
static int tandem_at(const tsm_skel *h, int a) {
    for (int len = imin(REPEAT_MAX, (h->n - a) / 2 + 1); len >= REPEAT_MIN; len--) {
        int b = a + len;
        if (h->n - b < REPEAT_MIN) continue;
        int rest = imin(h->n, b + len + 2) - b;
        if (tsm_prefix_cost(h->s + a, len, h->s + b, rest) <= (int)(len * TANDEM_SLACK)) return len;
    }
    return 0;
}

/*
 * A restart the heard text ends inside: a stretch from *a whose re-say runs to the end of h
 * but is still shorter than the stretch itself, so tandem_at cannot see it.
 */
static bool restart_in_progress(const tsm_skel *h, int *a_out, int *len_out) {
    for (int b = h->n - REPEAT_MIN; b >= 2 * REPEAT_MIN; b--) {
        int rest = h->n - b;
        for (int a = imax(0, b - REPEAT_MAX); a <= b - rest - 1; a++) {
            if (tsm_prefix_cost(h->s + b, rest, h->s + a, b - a) <= (int)(rest * TANDEM_SLACK)) {
                *a_out = a;
                *len_out = b - a;
                return true;
            }
        }
    }
    return false;
}

/* cur[0, a) + cur[b, n) as a new block. */
static tsm_cp *without(const tsm_cp *cur, int n, int a, int b, int *out_n) {
    tsm_cp *c = tsm_xalloc((size_t)(a + n - b) * sizeof(tsm_cp));
    if (a > 0) memcpy(c, cur, (size_t)a * sizeof(tsm_cp));
    if (n > b) memcpy(c + a, cur + b, (size_t)(n - b) * sizeof(tsm_cp));
    *out_n = a + n - b;
    return c;
}

/*
 * heard with the reciter's repeats set aside (a malloc'd copy, *out_n long), and how many
 * consonants that was (*repeated). Two kinds, in this order:
 *
 *  1. A stretch said twice in a row: the first copy goes, so the second attempt is the one
 *     graded. Also catches a word restarted and a repeat still in progress on a partial.
 *  2. A leading run-up: a prefix that is a copy of something in `before`.
 *
 * Each is kept only if aligning the reduced string to eSkel costs no more than aligning the
 * full one, and a tie goes to the full string on a final: the text itself can say a thing
 * twice (94:5-6), and then the second copy is the next ayah. On a partial the tie goes the
 * other way, since the second copy may simply not have got past the first yet. A run-up
 * must pay for itself outright.
 */
static tsm_cp *reduce_repeats(const tsm_skel *e, const tsm_cp *heard, int n_heard, const tsm_cp *before,
                              int n_before, bool complete, int *out_n, int *repeated_out) {
    tsm_cp *cur = tsm_cp_dup(heard, n_heard);
    int cur_n = n_heard < 0 ? 0 : n_heard;
    tsm_skel ck = tsm_skeleton(cur, cur_n);
    int repeated = 0;
    *repeated_out = 0;
    *out_n = cur_n;
    if (ck.n < 2 * REPEAT_MIN) {
        tsm_skel_free(&ck);
        return cur;
    }
    int cost = align_cost(e, ck.s, ck.n);

    /* Of every stretch that reads as said twice, take out the one that leaves the cheapest
     * alignment, and go again: a word said three times, or two different words each said
     * twice. Chosen over all of them rather than the first found, because a repeat offset
     * by a consonant also passes the test, and taking THAT out loses a letter. */
    for (;;) {
        tsm_cp *best = NULL;
        int best_n = 0, best_len = 0, best_vowels = 0, best_cost = cost;
        for (int a = 0; a + 2 * REPEAT_MIN <= ck.n; a++) {
            int len = tandem_at(&ck, a);
            if (len == 0) continue;
            int cut = a + len < ck.n ? ck.idx[a + len] : cur_n;
            int cand_n;
            tsm_cp *cand = without(cur, cur_n, ck.idx[a], cut, &cand_n);
            tsm_skel cs = tsm_skeleton(cand, cand_n);
            int c = align_cost(e, cs.s, cs.n);
            tsm_skel_free(&cs);
            /* Two rotations of the same repeat leave the same consonants; the one whose
             * copy also agrees on the vowels is the one that starts on a word. */
            int removed = cut - ck.idx[a];
            int vowels = tsm_prefix_cost(cur + ck.idx[a], removed, cur + cut, imin(cur_n, cut + removed + 4) - cut);
            bool better = c < best_cost ||
                          (c == best_cost &&
                           (best == NULL ? !complete : (len > best_len || (len == best_len && vowels < best_vowels))));
            if (better) {
                best_cost = c;
                free(best);
                best = cand;
                best_n = cand_n;
                best_len = len;
                best_vowels = vowels;
            } else {
                free(cand);
            }
        }
        if (!best) break;
        cost = best_cost;
        free(cur);
        cur = best;
        cur_n = best_n;
        tsm_skel_free(&ck);
        ck = tsm_skeleton(cur, cur_n);
        repeated += best_len;
    }

    /* A restart still being said. Partials only: the reciter has gone back and the second
     * attempt has not caught up with the first, and graded as one pass the surplus read as
     * "moved on". A partial is re-judged on the next chunk, so a wrong guess does not stick. */
    int ra = 0, rlen = 0;
    if (!complete && restart_in_progress(&ck, &ra, &rlen)) {
        int cut = ra + rlen < ck.n ? ck.idx[ra + rlen] : cur_n;
        int cand_n;
        tsm_cp *cand = without(cur, cur_n, ck.idx[ra], cut, &cand_n);
        tsm_skel cs = tsm_skeleton(cand, cand_n);
        if (prefix_align_cost(e, &cs) < prefix_align_cost(e, &ck)) {
            free(cur);
            cur = cand;
            cur_n = cand_n;
            tsm_skel_free(&ck);
            ck = cs;
            cost = align_cost(e, ck.s, ck.n);
            repeated += rlen;
        } else {
            free(cand);
            tsm_skel_free(&cs);
        }
    }

    /* The run-up: the shortest prefix that is a copy of earlier text and leaves the
     * cheapest alignment. Shortest, because a longer copy can only be the run-up plus the
     * start of the ayah itself. */
    if (n_before > 0) {
        tsm_skel bk = tsm_skeleton(before, n_before);
        int best_p = 0;
        int *from_p = NULL;            /* align_cost(e, ck.s + p, ck.n - p) for every p, once one is asked for */
        for (int p = REPEAT_MIN; p <= imin(REPEAT_MAX, ck.n - REPEAT_MIN); p++) {
            if (tsm_substring_cost(ck.s, p, bk.s, bk.n) > (int)(p * TANDEM_SLACK)) continue;
            if (!from_p) {
                from_p = tsm_xalloc(((size_t)ck.n + 1) * sizeof(int));
                tsm_prefix_costs_from(e->s, e->n, ck.s, ck.n, from_p);
            }
            int c = from_p[p];
            if (c < cost) {
                cost = c;
                best_p = p;
            }
        }
        free(from_p);
        if (best_p > 0) {
            repeated += best_p;
            int from = ck.idx[best_p];
            memmove(cur, cur + from, (size_t)(cur_n - from) * sizeof(tsm_cp));
            cur_n -= from;
        }
        tsm_skel_free(&bk);
    }
    tsm_skel_free(&ck);
    *out_n = cur_n;
    *repeated_out = repeated;
    return cur;
}

/* How far the reciter got, as a SKELETON position: a word's span ends after its final
 * short vowel, which is not in the skeleton. Only exact landings count for anchoring,
 * and the span runs between exact ones. */
typedef struct {
    int first_landed, last_matched, matched, span;
} landing_t;

static landing_t landing(const tsm_skel *e, const tsm_skel *h, const int *land) {
    landing_t l = {-1, -1, 0, 0};
    int first_matched = -1, last_exact = -1;
    for (int k = 0; k < e->n; k++) {
        int at = land[k];
        if (at < 0) continue;
        if (l.first_landed < 0) l.first_landed = k;
        l.last_matched = k;
        if (at < h->n && e->s[k] == h->s[at]) {
            l.matched++;
            last_exact = k;
            if (first_matched < 0) first_matched = k;
        }
    }
    l.span = first_matched < 0 ? 0 : last_exact - first_matched + 1;
    return l;
}

/* ---- grade -------------------------------------------------------------------------------- */

/* s, of n consonants, is somewhere in text as it stands. */
static bool within(const tsm_cp *s, int n, const tsm_cp *text, int m) {
    for (int at = 0; at + n <= m; at++) {
        int k = 0;
        while (k < n && s[k] == text[at + k]) k++;
        if (k == n) return true;
    }
    return false;
}

static bool passed(tsm_grade g) { return g == TSM_GRADE_CORRECT || g == TSM_GRADE_MADD; }

/*
 * Heard consonants from skeleton position `from` to `to` that no expected consonant landed
 * on and that were said with a vowel: syllables the ayah does not have there. Not a long
 * vowel (a short one the model wrote long), nor a letter the model was not sure of.
 */
static int added(const tsm_cp *heard, int n_heard, const tsm_skel *h, const bool *taken, int from, int to) {
    int n = 0;
    for (int j = from; j <= to && j < h->n; j++) {
        const tsm_cp c = heard[h->idx[j]];
        if (taken[j] || c == 0x0627 || c == 0x06E6 || c == 0x06E5) continue;
        int i = h->idx[j] + 1;
        if (i < n_heard && heard[i] == 0x0640) continue;
        while (i < n_heard && (heard[i] == c || (is_dropped(heard[i]) && heard[i] != 0x0640))) i++;
        if (i < n_heard && (is_vowel(heard[i]) || heard[i] == 0x0627 || heard[i] == 0x06E6 || heard[i] == 0x06E5)) n++;
    }
    return n;
}

/*
 * Grade heard against one ayah.
 *
 * cuts: end offset in expected of each word. complete: true once the segment is final;
 * until then the last word the reciter is still inside stays PENDING rather than being
 * judged on a half-spoken hypothesis. before: the phonemes said before expected (the ayah
 * up to the cursor and the ayah before it), which a reciter's run-up repeats.
 *
 * Repeats: a reciter goes back, and Levenshtein has no notion of that; it scatters the extra
 * consonants over the ayah as substitutions, the density test then reads the segment as
 * noise and the reciter's progress is lost. So before alignment reduce_repeats sets aside a
 * stretch said twice in a row and a leading run-up, and only when the alignment is cheaper
 * without them.
 */
tsm_ayah_result *tsm_matcher_grade(const tsm_cp *expected, int n_expected, const int *cuts, int n_cuts,
                                   const tsm_cp *heard_in, int n_heard_in, bool complete,
                                   const tsm_cp *before, int n_before) {
    tsm_ayah_result *r = tsm_xalloc(sizeof *r);
    /* The engine's word that the take's first sound is the first one written (TSM_HEAD_HEARD). */
    const bool head_heard = n_heard_in > 0 && heard_in[0] == TSM_HEAD_HEARD;
    memset(r, 0, sizeof *r);
    if (n_expected < 0) n_expected = 0;
    r->expected = tsm_cp_dup(expected, n_expected);
    r->expected_len = n_expected;
    r->heard = tsm_cp_dup(NULL, 0);

    tsm_skel e = tsm_skeleton(expected, n_expected);
    if (e.n == 0) {
        tsm_skel_free(&e);
        return r;
    }
    free(r->heard);
    r->heard = reduce_repeats(&e, heard_in, n_heard_in, before, n_before, complete, &r->heard_len, &r->repeated);
    const tsm_cp *heard = r->heard;
    const int n_heard = r->heard_len;
    tsm_skel h = tsm_skeleton(heard, n_heard);

    tsm_alignment al = tsm_align_to(e.s, e.n, h.s, h.n);
    landing_t at = landing(&e, &h, al.land);
    /* Landed, but spread too thin over the ayah to anchor: read again as one stretch of it
     * (tsm_align_stretch), and taken that way when nearly all of it then lands in one place.
     * A stretch that begins past the first words must be a strong one, as any reading that
     * writes words off has to be. Only what the reciter has finished saying: a partial that
     * does not anchor yet waits, as it did. */
    if (complete && at.matched >= MIN_ANCHOR && at.matched < (int)(at.span * ANCHOR_RATIO)) {
        tsm_alignment st = tsm_align_stretch(e.s, e.n, h.s, h.n);
        const landing_t sl = landing(&e, &h, st.land);
        const int took = st.end - st.start;
        if (took >= STRETCH_MIN && sl.matched >= (int)(took * STRETCH_RATIO) && sl.matched >= (int)(sl.span * ANCHOR_RATIO) &&
            (sl.first_landed <= STRETCH_HEAD || sl.matched >= STRONG_MIN_ANCHOR)) {
            free(al.land);
            al = st;
            at = sl;
        } else {
            free(st.land);
        }
    }
    const int *land = al.land;
    const int end = al.end;
    r->remainder_start = end < h.n ? h.idx[end] : n_heard;
    r->remainder_length = h.n - end;

    /* A consonant sounded after the last one that landed means the reciter has left the
     * word they were in, partial or not: there is nothing left to wait for on it. */
    const bool spoken = complete || r->remainder_length > 0;

    const int last_matched = at.last_matched, matched = at.matched, span_length = at.span;

    /* Skeleton range each word covers, and the heard positions its consonants landed on. */
    if (n_cuts < 0) n_cuts = 0;
    int *ranges = tsm_xalloc((size_t)n_cuts * 4 * sizeof(int));
    int *los = ranges, *his = ranges + n_cuts, *first_land = ranges + 2 * n_cuts, *last_land = ranges + 3 * n_cuts;
    for (int i = 0; i < 4 * n_cuts; i++) ranges[i] = -1;
    {
        int from = 0;
        for (int w = 0; w < n_cuts; w++) {
            int to = cuts[w];
            /* e.idx is strictly increasing, so the skeleton positions in [from, to) are one
             * contiguous run: start at its head (lower bound of `from`). */
            int lo = 0, hi = e.n;
            while (lo < hi) {
                int mid = lo + (hi - lo) / 2;
                if (e.idx[mid] < from) lo = mid + 1;
                else hi = mid;
            }
            for (int k = lo; k < e.n && e.idx[k] < to; k++) {
                if (los[w] < 0) los[w] = k;
                his[w] = k;
                int at = land[k];
                if (at >= 0) {
                    if (first_land[w] < 0) first_land[w] = at;
                    last_land[w] = at;
                }
            }
            from = to;
        }
    }

    /* The heard consonants an expected one landed on. */
    bool *taken = tsm_xalloc(((size_t)h.n + 1) * sizeof(bool));
    for (int j = 0; j <= h.n; j++) taken[j] = false;
    for (int k = 0; k < e.n; k++)
        if (land[k] >= 0 && land[k] < h.n) taken[land[k]] = true;

    r->words = tsm_xalloc((size_t)n_cuts * sizeof(tsm_word_result));
    r->n_words = n_cuts;
    int cursor = n_cuts;
    int from = 0;
    /* The first slot starts where the ayah began in the heard stream, not at whatever was
     * said before it. */
    int prev_last = al.start - 1;
    for (int w = 0; w < n_cuts; w++) {
        tsm_word_result *word = &r->words[w];
        int to = cuts[w];
        word->word_index = w;
        word->reason = TSM_REASON_NONE;
        word->exp_from = imax(0, imin(from, n_expected));
        word->exp_to = imax(word->exp_from, imin(to, n_expected));
        int lo = los[w], hi = his[w];

        /* What was heard in this word's slot: from after the previous word's last landed
         * consonant through this word's own last one, or, when nothing landed, up to the
         * next word's first. A slot owns the consonants before it that nobody matched: the
         * onset of a wrong word used to fall into the correct word before it. */
        int slot_end = -1;
        if (last_land[w] >= 0) {
            slot_end = last_land[w] + 1;
        } else {
            for (int k = w + 1; k < n_cuts; k++) {
                if (first_land[k] >= 0) {
                    slot_end = first_land[k];
                    break;
                }
            }
        }
        tsm_heard_slice(&h, n_heard, prev_last, slot_end, &word->heard_from, &word->heard_to);
        /* The first word looks at the whole of what was heard before it. */
        const int prev = w == 0 ? -1 : prev_last;
        const int slot_first = prev_last + 1;
        if (last_land[w] >= 0) prev_last = last_land[w];

        tsm_grade grade;
        bool replaced = false;
        if (lo < 0) {
            grade = TSM_GRADE_CORRECT;                 /* no skeleton (marks only) */
        } else if (lo > last_matched) {
            grade = TSM_GRADE_PENDING;                 /* not reached yet */
        } else if (!spoken && hi >= last_matched) {
            /* Still inside the word being spoken: judging a half-said word paints it red
             * for the length of a breath. */
            grade = TSM_GRADE_PENDING;
        } else if (word->heard_from == word->heard_to) {
            grade = TSM_GRADE_SKIPPED;
        } else {
            /* The ayah's last word, with nothing heard after it in a complete segment: a stop. */
            const bool at_stop = complete && r->remainder_length == 0 && w == n_cuts - 1;
            grade = tsm_align_compare(expected, n_expected, heard, n_heard, &e, &h, land, lo, hi, prev, at_stop,
                                      w == 0 && complete && al.start == 0 && r->repeated == 0 && head_heard, &word->reason);
            /* A syllable that is in none of the ayah's words. Inside this word, the word is
             * another (صَلَوَاتِهِمۡ for صَلَاتِهِمۡ, مَاذَا for مَا). Between the word before, heard
             * to its last letter, and this one, heard from its first, with a second sound
             * beside it, it is an ending the word before does not have (عَلَيۡهِمَا for عَلَيۡهِ,
             * وَأَبۡصِرۡهُمۡ for وَأَبۡصِرۡ): the share test counts only the letters a word has, and
             * passed both. A lone letter with no vowel is a sound the model made up; one
             * before the word is a وَ or فَ (conjunction_slip), or a breath; and letters the
             * two words have are the reciter saying part of them again. Finals only. */
            if (complete && passed(grade) && first_land[w] >= 0) {
                if (added(heard, n_heard, &h, taken, first_land[w], last_land[w]) > 0) {
                    grade = TSM_GRADE_WRONG;
                } else if (w > 0 && passed(r->words[w - 1].grade) && r->words[w - 1].end_heard && first_land[w] - slot_first >= 2 &&
                           e.s[lo] == h.s[first_land[w]] && added(heard, n_heard, &h, taken, slot_first, first_land[w] - 1) > 0 &&
                           !within(h.s + slot_first, first_land[w] - slot_first, e.s + los[w - 1], hi - los[w - 1] + 1)) {
                    tsm_word_result *before_it = &r->words[w - 1];
                    before_it->grade = TSM_GRADE_WRONG;
                    before_it->reason = TSM_REASON_NONE;
                    before_it->heard_to = word->heard_from = h.idx[first_land[w]];
                }
            }
            /* The segment ends inside this word: a pause for breath, or the one consonant
             * two words share. Not a wrong word: it stays open, and the lane carries what
             * was heard of it into the next segment. */
            if (grade == TSM_GRADE_WRONG && r->remainder_length == 0 && hi > last_matched) {
                grade = TSM_GRADE_PENDING;
                /* A word the reciter is inside has its first consonants and nothing else. A
                 * consonant in the slot that none of the word's landed on, or one of the
                 * word's that landed on another letter, or one left out before the last
                 * that landed, is not that: it is the sound of another word. */
                int landed = 0;
                bool whole = true, gap = false;
                for (int k = lo; k <= hi; k++) {
                    if (land[k] < 0) {
                        gap = true;
                    } else {
                        landed++;
                        if (gap || land[k] >= h.n || e.s[k] != h.s[land[k]]) whole = false;
                    }
                }
                replaced = complete && (!whole || last_land[w] - slot_first + 1 > landed);
            }
        }
        if (grade == TSM_GRADE_PENDING && cursor == n_cuts) cursor = w;
        if (grade != TSM_GRADE_HARAKAT) word->reason = TSM_REASON_NONE;
        word->grade = grade;
        word->replaced = replaced;
        word->end_heard = hi >= 0 && land[hi] >= 0 && land[hi] < h.n && e.s[hi] == h.s[land[hi]];
        from = to;
    }

    r->cursor = cursor;
    r->matched = matched;
    r->heard_length = end - al.start;
    r->span_length = span_length;
    r->prefix_length = al.start;

    free(taken);
    free(ranges);
    free(al.land);
    tsm_skel_free(&h);
    tsm_skel_free(&e);
    return r;
}
