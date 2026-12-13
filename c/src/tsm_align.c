/*
 * TasmeePhonemeAlignment: the two halves of the matcher's grade that work on raw indices:
 * landing the heard skeleton on the expected one, and comparing the vowels and madd of a
 * word once its consonants have landed.
 */
#include "tsm_grader.h"

#include <stdlib.h>

#define FATHA 0x064E
#define DAMMA 0x064F
#define KASRA 0x0650
#define UNSURE 0x0640

static bool is_vowel(tsm_cp c) { return c == FATHA || c == DAMMA || c == KASRA; }
/* Tajweed-only marks: qalqalah, the two small positional signs, and UNSURE. */
static bool is_dropped(tsm_cp c) { return c == 0x0687 || c == 0x06EA || c == 0x06DC || c == 0x0640; }
/* The long-vowel letters of the phoneme script: a madd, never a consonant. */
static bool is_long(tsm_cp c) { return c == 0x0627 || c == 0x06E6 || c == 0x06E5; }

static int min3(int a, int b, int c) {
    int m = a < b ? a : b;
    return m < c ? m : c;
}

/*
 * Monotone alignment of heard onto expected: plain Levenshtein traceback (both strings are
 * one ayah, so the matrix is at most about 1100 x 1100).
 *
 * Free at both ends of heard. At the far end expected may finish anywhere in heard, and
 * what follows costs nothing: a segment is not bounded by the ayah it started in, and a
 * global alignment reached for the ayah's last consonant anywhere in that surplus and
 * dragged the next ayah into the last word. Ties go to the earliest end. At the near end,
 * what heard has before expected begins costs nothing either: a reciter talks, or reads
 * from the wrong page, and then finds their place without a pause. Whether the skipped
 * stretch may be let go is the matcher's call (anchored); here it is reported as start.
 *
 * Ties inside the traceback go the same way: a heard consonant that could land in two
 * places at equal cost lands on the EARLIER one (the deletion is checked before the match).
 * The other order put the last consonant of a partial on the last such consonant of the
 * ayah, and the word being spoken was judged as if the reciter had passed it.
 */
tsm_alignment tsm_align_to(const tsm_cp *expected, int n, const tsm_cp *heard, int m) {
    /* The Levenshtein matrix, expected in rows. Row 0 stays at zero: a heard prefix is free. */
    const size_t w = (size_t)m + 1;
    int *dp = tsm_xalloc(((size_t)n + 1) * w * sizeof(int));
    for (int j = 0; j <= m; j++) dp[j] = 0;
    for (int i = 1; i <= n; i++) {
        int *row = dp + (size_t)i * w;
        const int *prev = row - w;
        const tsm_cp e = expected[i - 1];
        row[0] = i;
        for (int j = 1; j <= m; j++) row[j] = min3(prev[j - 1] + (e == heard[j - 1] ? 0 : 1), prev[j] + 1, row[j - 1] + 1);
    }

    /* The cheapest point in heard for expected to end; ties to the earliest. */
    const int *last = dp + (size_t)n * w;
    int end = 0;
    for (int j = 1; j <= m; j++)
        if (last[j] < last[end]) end = j;

    tsm_alignment a;
    a.n = n;
    a.land = tsm_xalloc((size_t)n * sizeof(int));
    for (int k = 0; k < n; k++) a.land[k] = -1;
    int i = n, j = end;
    while (i > 0 && j > 0) {
        const int *row = dp + (size_t)i * w;
        const int *prev = row - w;
        if (row[j] == prev[j] + 1) {
            i--;                                       /* expected, not said */
        } else if (row[j] == prev[j - 1] + (expected[i - 1] == heard[j - 1] ? 0 : 1)) {
            a.land[i - 1] = j - 1;
            i--;
            j--;
        } else {
            j--;                                       /* said, not expected */
        }
    }
    /* Out of expected consonants at column j: what heard has before it was never reached
     * for. (Out of heard first: it starts at 0.) */
    a.start = j;
    a.end = end;
    free(dp);
    return a;
}

/* Two rolling rows of the edit-distance matrix; row 0 is zeros (free) or 0..m (anchored). */
static int rolling_cost(const tsm_cp *pattern, int n, const tsm_cp *text, int m, bool anchored) {
    int *prev = tsm_xalloc(((size_t)m + 1) * 2 * sizeof(int));
    int *row = prev + m + 1;
    int *block = prev;
    for (int j = 0; j <= m; j++) prev[j] = anchored ? j : 0;
    for (int i = 1; i <= n; i++) {
        row[0] = i;
        const tsm_cp p = pattern[i - 1];
        for (int j = 1; j <= m; j++) row[j] = min3(prev[j - 1] + (p == text[j - 1] ? 0 : 1), prev[j] + 1, row[j - 1] + 1);
        int *t = prev;
        prev = row;
        row = t;
    }
    int best = prev[0];
    for (int j = 1; j <= m; j++)
        if (prev[j] < best) best = prev[j];
    free(block);
    return best;
}

/*
 * Edit distance of pattern to its best-matching substring of text: free at both ends of
 * text, so a reciter's repeat of a few words is found wherever in the ayah those words sit.
 */
int tsm_substring_cost(const tsm_cp *pattern, int n, const tsm_cp *text, int m) {
    if (n == 0) return 0;
    return rolling_cost(pattern, n, text, m, false);
}

/*
 * Edit distance of pattern to the best-matching PREFIX of text: anchored at the start of
 * both, free at the end of text. Whether a stretch is said again right after itself, the
 * second time possibly running on into what follows.
 */
int tsm_prefix_cost(const tsm_cp *pattern, int n, const tsm_cp *text, int m) {
    return rolling_cost(pattern, n, text, m, true);
}

/*
 * The stretch of heard from the skeleton position after prev_last up to the one before end
 * (-1 for the end of the string). Runs to the code point before that consonant, so the
 * vowels and madd marks after the last one are included: they are what is graded.
 */
void tsm_heard_slice(const tsm_skel *h, int n_heard, int prev_last, int end, int *from, int *to) {
    *from = *to = 0;
    int first = prev_last + 1;
    if (first >= h->n) return;
    int start = h->idx[first];
    int stop = end >= 0 && end < h->n ? h->idx[end] : n_heard;
    if (stop <= start) return;
    *from = start < n_heard ? start : n_heard;
    *to = stop < n_heard ? stop : n_heard;
}

/*
 * Letters a phone mic and the model trade for each other without the reciter having said a
 * different word: a letter and its heavy twin, and neighbours in the throat. And the ta
 * marbuta, a ha when stopped on and a ta when joined to what follows.
 * ponytail: a list by ear, not measured; replace with the model's own confusion counts once
 * there are recordings of mistakes to take them from.
 */
static bool near_twin(tsm_cp a, tsm_cp b) {
    static const tsm_cp NEAR[][2] = {
        {0x0633, 0x0635}, {0x062A, 0x0637}, {0x062F, 0x0636}, {0x0630, 0x0638}, {0x0630, 0x0632},
        {0x0632, 0x0638}, {0x0636, 0x0638}, {0x062B, 0x0633}, {0x062B, 0x062A}, {0x0643, 0x0642},
        {0x0647, 0x062D}, {0x062D, 0x062E}, {0x063A, 0x062E}, {0x0627, 0x0639}, {0x0647, 0x062A},
    };
    for (size_t i = 0; i < sizeof NEAR / sizeof NEAR[0]; i++)
        if ((NEAR[i][0] == a && NEAR[i][1] == b) || (NEAR[i][0] == b && NEAR[i][1] == a)) return true;
    return false;
}

/*
 * The short vowel written on the consonant at `at`, or 0 for a sukun.
 *
 * Steps over a repeat run first: the skeleton collapses gemination to a single position, so
 * it points at the first of two letters while the vowel being graded sits on the second.
 */
static tsm_cp vowel_after(const tsm_cp *s, int n, int at) {
    if (at < 0 || at >= n) return 0;
    const tsm_cp c0 = s[at];
    int i = at + 1;
    while (i < n && s[i] == c0) i++;
    while (i < n) {
        tsm_cp c = s[i];
        if (is_vowel(c)) return c;
        if (is_dropped(c)) { i++; continue; }          /* qalqalah sits before the vowel */
        return 0;
    }
    return 0;
}

/* Length of the madd run starting at `at`: the harakat count the model transcribed. */
static int madd_run(const tsm_cp *s, int n, int at) {
    if (at < 0 || at >= n) return 0;
    const tsm_cp c = s[at];
    if (!is_long(c)) return 0;
    int k = 0;
    for (int i = at; i < n && s[i] == c; i++) k++;
    return k;
}

static bool still_noon_before_waw(const tsm_cp *s, int n, int at) {
    return s[at] == 0x0646 && at + 1 < n && s[at + 1] == 0x0648;
}

tsm_grade tsm_align_compare(const tsm_cp *expected, int n_expected, const tsm_cp *heard, int n_heard,
                            const tsm_skel *e, const tsm_skel *h, const int *land, int lo, int hi) {
    int matched = 0, total = 0, madd_dropped = 0;
    bool harakat = false, madd = false;

    /* Position by position, pairing each expected consonant with the heard consonant the
     * alignment matched it to. Comparing the two word SLICES looks simpler and is wrong: a
     * slice boundary drifts by a symbol wherever speech merges a word into its neighbour,
     * and every drift read as a harakat error. Pairing by consonant has no boundary. */
    for (int k = lo; k <= hi; k++) {
        total++;
        int at = k >= 0 && k < e->n ? land[k] : -1;
        if (at < 0 || at >= h->n) {
            if (is_long(expected[e->idx[k]])) madd_dropped++;
            /* A still noon before a waw, not heard, is not a missing letter: everywhere else
             * in the Quran that noon merges into the waw, so the model drops the few that
             * stay clear (the end of نٓ before وَٱلۡقَلَمِ) once the reading is quick. */
            else if (still_noon_before_waw(expected, n_expected, e->idx[k])) total--;
            continue;
        }
        if (e->s[k] != h->s[at]) {
            /* Another letter in this one's place is another word (the commonest slip of
             * memory there is). A letter the model did not hear, heard as its near twin, or
             * was not sure of is still left to the share test below. */
            int after = h->idx[at] + 1;
            bool unsure = after < n_heard && heard[after] == UNSURE;
            if (!near_twin(e->s[k], h->s[at]) && !unsure) return TSM_GRADE_WRONG;
            continue;
        }
        matched++;
        tsm_cp ev = vowel_after(expected, n_expected, e->idx[k]);
        tsm_cp hv = vowel_after(heard, n_heard, h->idx[at]);
        /* A wrong vowel is one that was heard. None heard is a stop on the word, or a short
         * vowel the model let slip. Nor is the vowel that joins the ayah's last word to the
         * next ayah a mistake, where the table has the stop. */
        bool joined = ev == 0 && k == hi && hi == e->n - 1;
        if (hv != 0 && ev != hv && !joined) harakat = true;
        if (madd_run(expected, n_expected, e->idx[k]) != madd_run(heard, n_heard, h->idx[at])) madd = true;
    }

    /* A madd not said at all is a vowel cut short, not another word: in Hafs that is a clear
     * mistake whatever its length, unlike a madd held 2 counts for 4, which stays MADD. A
     * word of only its madd and one letter would otherwise fail the share test as WRONG. */
    if (madd_dropped > 0 && matched + madd_dropped == total) return TSM_GRADE_HARAKAT;
    /* A word whose consonants mostly did not land is a different word. */
    if (total > 0 && (double)matched / total < 0.75) return TSM_GRADE_WRONG;
    if (harakat || madd_dropped > 0) return TSM_GRADE_HARAKAT;
    if (madd) return TSM_GRADE_MADD;
    return TSM_GRADE_CORRECT;
}
