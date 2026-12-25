/*
 * TasmeePhonemeAlignment: the two halves of the matcher's grade that work on raw indices:
 * landing the heard skeleton on the expected one, and comparing the vowels and madd of a
 * word once its consonants have landed.
 */
#include "tsm_grader.h"

#include <stdint.h>
#include <stdlib.h>

#define FATHA 0x064E
#define DAMMA 0x064F
#define KASRA 0x0650
#define UNSURE 0x0640

static bool is_vowel(tsm_cp c) { return c == FATHA || c == DAMMA || c == KASRA; }
/* Tajweed-only marks: qalqalah, the two small positional signs, UNSURE, no ghunnah and no qalqalah. */
static bool is_dropped(tsm_cp c) {
    return c == 0x0687 || c == 0x06EA || c == 0x06DC || c == 0x0640 || c == TSM_NO_GHUNNAH || c == TSM_NO_QALQALAH || c == TSM_HEAD_HEARD;
}
static bool is_qalqalah(tsm_cp c) { return c == 0x0642 || c == 0x0637 || c == 0x0628 || c == 0x062C || c == 0x062F; }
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
    if ((size_t)n + 1 > SIZE_MAX / sizeof(int) / w) abort();        /* as out of memory */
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

/*
 * heard read as ONE stretch of expected, for the segment tsm_align_to scatters.
 *
 * tsm_align_to charges every expected consonant that was not said the same, wherever it is,
 * so the ones a take never reached are paid for whatever the alignment does, and a heard
 * consonant with no place of its own (a short vowel the model wrote long, a letter it heard
 * as another) lands for nothing on the next such letter of the ayah, however far on, and
 * takes what follows it along: a take that read thirteen words of a long ayah had its last
 * word spread over the eleven after it, and a take that began after words left out had its
 * head spread back over them. Either way the landing is not dense, and the take was dropped.
 *
 * Here the stretch may begin anywhere in expected and stop anywhere in it, for nothing, and
 * only what lies between costs: heard is paid for from its first consonant, and ends where
 * heard does, or where expected does when heard runs on past it.
 * Inside, a consonant lands where the letter is the same before anything else is tried, so
 * the stretch stays whole up to the consonants after it.
 */
tsm_alignment tsm_align_stretch(const tsm_cp *expected, int n, const tsm_cp *heard, int m) {
    const size_t w = (size_t)m + 1;
    if ((size_t)n + 1 > SIZE_MAX / sizeof(int) / w) abort();        /* as out of memory */
    int *dp = tsm_xalloc(((size_t)n + 1) * w * sizeof(int));
    for (int j = 0; j <= m; j++) dp[j] = j;
    for (int i = 1; i <= n; i++) {
        int *row = dp + (size_t)i * w;
        const int *prev = row - w;
        const tsm_cp e = expected[i - 1];
        row[0] = 0;
        for (int j = 1; j <= m; j++) row[j] = min3(prev[j - 1] + (e == heard[j - 1] ? 0 : 1), prev[j] + 1, row[j - 1] + 1);
    }
    /* All of heard, stopping somewhere in expected; or expected to its end, and heard up to
     * there. The best is the one that explains the most of heard, each consonant of it worth
     * one and each edit costing two: with nothing to pay for what heard has left over, the
     * cheapest end alone would be the empty stretch. Ties to the earliest end. */
    int i = 0, j = m, best = m - 2 * dp[m];
    for (int k = 1; k <= n; k++) {
        const int score = m - 2 * dp[(size_t)k * w + (size_t)m];
        if (score > best) best = score, i = k;
    }
    for (int k = 0; k < m; k++) {
        const int score = k - 2 * dp[(size_t)n * w + (size_t)k];
        if (score > best) best = score, i = n, j = k;
    }

    tsm_alignment a;
    a.n = n;
    a.land = tsm_xalloc((size_t)n * sizeof(int));
    for (int k = 0; k < n; k++) a.land[k] = -1;
    a.end = j;
    while (i > 0 && j > 0) {
        const int *row = dp + (size_t)i * w;
        const int *prev = row - w;
        if (expected[i - 1] == heard[j - 1] && row[j] == prev[j - 1]) {
            a.land[i - 1] = j - 1;
            i--;
            j--;
        } else if (row[j] == prev[j] + 1) {
            i--;                                       /* expected, not said */
        } else if (row[j] == prev[j - 1] + 1) {
            a.land[i - 1] = j - 1;                     /* another letter in its place */
            i--;
            j--;
        } else {
            j--;                                       /* said, not expected */
        }
    }
    a.start = j;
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
 * out[p] = tsm_prefix_cost(pattern, n, text + p, m - p) for every p in [0, m], in one pass
 * instead of one pass a p: edit distance is the same read backwards, so both strings are
 * taken from their ends, free at the start of (reversed) text, and read off at each column.
 */
void tsm_prefix_costs_from(const tsm_cp *pattern, int n, const tsm_cp *text, int m, int *out) {
    int *prev = tsm_xalloc(((size_t)m + 1) * 2 * sizeof(int));
    int *row = prev + m + 1;
    int *block = prev;
    for (int j = 0; j <= m; j++) prev[j] = 0;
    for (int i = 1; i <= n; i++) {
        row[0] = i;
        const tsm_cp p = pattern[n - i];
        for (int j = 1; j <= m; j++) row[j] = min3(prev[j - 1] + (p == text[m - j] ? 0 : 1), prev[j] + 1, row[j - 1] + 1);
        int *t = prev;
        prev = row;
        row = t;
    }
    for (int p = 0; p <= m; p++) out[p] = prev[m - p];
    free(block);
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
    static const tsm_cp NEAR_TWINS[][2] = {
        {0x0633, 0x0635}, {0x062A, 0x0637}, {0x062F, 0x0636}, {0x0630, 0x0638}, {0x0630, 0x0632},
        {0x0632, 0x0638}, {0x0636, 0x0638}, {0x062B, 0x0633}, {0x062B, 0x062A}, {0x0643, 0x0642},
        {0x0647, 0x062D}, {0x062D, 0x062E}, {0x063A, 0x062E}, {0x0627, 0x0639}, {0x0647, 0x062A},
    };
    for (size_t i = 0; i < sizeof NEAR_TWINS / sizeof NEAR_TWINS[0]; i++)
        if ((NEAR_TWINS[i][0] == a && NEAR_TWINS[i][1] == b) || (NEAR_TWINS[i][0] == b && NEAR_TWINS[i][1] == a)) return true;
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

/* The short vowel the stretch [from, to) of s ends on, or 0 when it ends on a letter. Not vowel_after: the skeleton makes
 * one place of a letter said twice with a vowel between (عَدَدَا), and vowel_after reads the vowel of the first of the two. */
static tsm_cp vowel_at_end(const tsm_cp *s, int from, int to) {
    tsm_cp v = 0;
    for (int i = from; i < to; i++) {
        if (is_vowel(s[i])) v = s[i];
        else if (!is_dropped(s[i])) v = 0;
    }
    return v;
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

static bool is_conjunction(tsm_cp c) { return c == 0x0648 || c == 0x0641; }

static bool unsure_at(const tsm_cp *heard, int n_heard, const tsm_skel *h, int at) {
    const int after = h->idx[at] + 1;
    return after < n_heard && heard[after] == UNSURE;
}

/* Expected consonant k landed on the same letter. */
static bool exact(const tsm_skel *e, const tsm_skel *h, const int *land, int k) {
    return k >= 0 && k < e->n && land[k] >= 0 && land[k] < h->n && e->s[k] == h->s[land[k]];
}

/*
 * A و or ف with a fatha at the head of a word is a word of its own ("and", "so"). Said where
 * the ayah has none, left out, or one said for the other, it is the slip into a similar ayah
 * (وَإِنَّ for إِنَّ, فَأُلۡقِيَ for وَأُلۡقِيَ). The share test forgives one in any word of four
 * consonants, and never sees a letter that was added.
 *
 * prev is the heard consonant the word before last landed on (-1 at the start of what was
 * heard). One stray consonant directly before the word is all that counts: more is a run-up
 * or another word, and those have their own rules. A letter the model was not sure of does
 * not count. Nor does one left out where the heard text begins: a take that starts late, or
 * a run-up taken off, loses it the same way and may leave any sound in its place, so there
 * only the other of the two counts.
 *
 * The letters are read from the text, not the skeleton, which folds a long vowel into its
 * consonant and a run into one position.
 */
static bool conjunction_slip(const tsm_cp *expected, int n_expected, const tsm_cp *heard, int n_heard,
                             const tsm_skel *e, const tsm_skel *h, const int *land, int lo, int hi, int prev, bool from_start) {
    const int at = land[lo];
    if (at >= 0 && at < h->n && e->s[lo] == h->s[at]) {
        /* Added: the word is whole, and one و or ف stands before it. */
        const int stray = at - 1;
        return stray >= 0 && stray == prev + 1 && is_conjunction(heard[h->idx[stray]]) &&
               !unsure_at(heard, n_heard, h, stray) && vowel_after(heard, n_heard, h->idx[stray]) == FATHA;
    }
    const tsm_cp own = expected[e->idx[lo]];
    if (at >= 0 || hi <= lo || !is_conjunction(own) || vowel_after(expected, n_expected, e->idx[lo]) != FATHA) return false;
    const int next = land[lo + 1];
    if (next < 0 || next >= h->n || e->s[lo + 1] != h->s[next]) return false;
    /* It may be there after all, inside the run the skeleton made one position of. */
    for (int i = prev < 0 ? 0 : h->idx[prev]; i < h->idx[next]; i++)
        if (heard[i] == own) return false;
    if (next - prev - 1 == 1) {
        /* One other letter said in its place. */
        const tsm_cp other = heard[h->idx[next - 1]];
        if (unsure_at(heard, n_heard, h, next - 1) || is_long(other)) return false;
        return prev >= 0 || is_conjunction(other);
    }
    /* Left out: the rest of the word follows the word before. */
    return next - prev - 1 == 0 && (next > 0 || from_start);
}

tsm_grade tsm_align_compare(const tsm_cp *expected, int n_expected, const tsm_cp *heard, int n_heard,
                            const tsm_skel *e, const tsm_skel *h, const int *land, int lo, int hi, int prev,
                            bool at_stop, bool from_start, tsm_reason *why) {
    int matched = 0, total = 0, madd_dropped = 0;
    bool harakat = false, madd = false, cut_short = false, no_ghunnah = false, no_qalqalah = false;
    *why = TSM_REASON_NONE;

    if (conjunction_slip(expected, n_expected, heard, n_heard, e, h, land, lo, hi, prev, from_start)) return TSM_GRADE_WRONG;

    /* Position by position, pairing each expected consonant with the heard consonant the
     * alignment matched it to. Comparing the two word SLICES looks simpler and is wrong: a
     * slice boundary drifts by a symbol wherever speech merges a word into its neighbour,
     * and every drift read as a harakat error. Pairing by consonant has no boundary. */
    for (int k = lo; k <= hi; k++) {
        total++;
        int at = k >= 0 && k < e->n ? land[k] : -1;
        /* The ayah's last letter, a qalqalah letter, not heard after a word heard whole up to
         * it: at a stop that letter is a closure and its release, and with no release the
         * closure is quiet. The model then writes the word without it, and the word was left
         * unjudged (three letters of three, two heard) or passed (more). */
        if (at_stop && k == hi && hi > lo && (at < 0 || at >= h->n) && is_qalqalah(expected[e->idx[k]]) &&
            exact(e, h, land, k - 1)) {
            total--;
            no_qalqalah = true;
            continue;
        }
        /* The ayah's last letter, a long vowel, heard as its short vowel after a word heard whole.
         * At a stop: nobody stops on a short vowel, so the madd was said and the model wrote the
         * voice dying away as a short one (قَلِيلَا heard قَلِيلَ, also from studio reciters).
         * Read on into the next ayah: the table has the stop and the reciter read the tanween it
         * stands for (ثُبُورَا heard ثُبُورَ وَيَصلَى). Heard with no vowel at all, the stop was
         * made on the letter before: that stays a madd left out. */
        if (k == hi && hi > lo && hi == e->n - 1 && (at < 0 || at >= h->n) && is_long(expected[e->idx[k]]) && exact(e, h, land, k - 1) &&
            vowel_at_end(heard, h->idx[land[k - 1]], land[k - 1] + 1 < h->n ? h->idx[land[k - 1] + 1] : n_heard) == (expected[e->idx[k]] == 0x0627 ? FATHA : expected[e->idx[k]] == 0x06E6 ? KASRA : DAMMA)) {
            total--;
            continue;
        }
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
        const int want = madd_run(expected, n_expected, e->idx[k]), got = madd_run(heard, n_heard, h->idx[at]);
        if (want != got) madd = true;
        /* Muttasil (5) and lazim (6): no reading of Hafs holds them for less than four
         * counts. A run of three is a madd the engine measured as held no longer than a
         * natural one (tsm_script_convert_held). */
        if (want >= 5 && got == 3) cut_short = true;
        /* A doubled noon or meem always has its ghunnah. TSM_NO_GHUNNAH after it: it was
         * measured as held too briefly for one. */
        const int el = e->idx[k], hl = h->idx[at];
        if ((expected[el] == 0x0646 || expected[el] == 0x0645) && el + 1 < n_expected && expected[el + 1] == expected[el] &&
            hl + 2 < n_heard && heard[hl] == expected[el] && heard[hl + 1] == heard[hl] && heard[hl + 2] == TSM_NO_GHUNNAH) no_ghunnah = true;
        /* So has a hidden noon: the sign after it, the encoder heard a plain noon (tsm_recognizer_nasal). */
        if (expected[el] == 0x06BA && heard[hl] == 0x06BA && hl + 1 < n_heard && heard[hl + 1] == TSM_NO_GHUNNAH) no_ghunnah = true;
        /* The word's last letter, where the reciter stopped: TSM_NO_QALQALAH after it, the
         * encoder heard no release (tsm_qalqalah.h). */
        if (k == hi && is_qalqalah(expected[el]) && heard[hl] == expected[el] && hl + 1 < n_heard && heard[hl + 1] == TSM_NO_QALQALAH)
            no_qalqalah = true;
    }

    /* A madd not said at all is a vowel cut short, not another word: in Hafs that is a clear
     * mistake whatever its length. So is a muttasil or lazim madd held no longer than a
     * natural one, a doubled noon or meem said with no ghunnah, and a stop on a qalqalah letter
     * said with no qalqalah. A munfasil, or a madd
     * before a stop, held 2 counts for 4 is a reading and stays MADD, and so does a long madd
     * the model itself wrote as natural: it does that to a fast reader's. A word of only its
     * madd and one letter would otherwise fail the share test as WRONG. */
    const tsm_reason reason = harakat                         ? TSM_REASON_VOWEL
                              : madd_dropped > 0 || cut_short ? TSM_REASON_MADD
                              : no_ghunnah                    ? TSM_REASON_GHUNNAH
                                                              : TSM_REASON_QALQALAH;
    if (madd_dropped > 0 && matched + madd_dropped == total) {
        *why = reason;
        return TSM_GRADE_HARAKAT;
    }
    /* A word whose consonants mostly did not land is a different word. */
    if (total > 0 && (double)matched / total < 0.75) return TSM_GRADE_WRONG;
    if (harakat || madd_dropped > 0 || cut_short || no_ghunnah || no_qalqalah) {
        *why = reason;
        return TSM_GRADE_HARAKAT;
    }
    if (madd) return TSM_GRADE_MADD;
    return TSM_GRADE_CORRECT;
}
