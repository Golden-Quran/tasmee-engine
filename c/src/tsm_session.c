/*
 * TrackedSession: a mutable working copy of a session's ayahs. The lane writes verdicts and
 * moves the cursor through this; the app snapshots it and, on finals, keeps it as the
 * committed baseline.
 */
#include "tsm_grader.h"

#include <stdlib.h>
#include <string.h>

tsm_session *tsm_session_new(void) {
    tsm_session *s = tsm_xalloc(sizeof *s);
    s->ayahs = NULL;
    s->n = 0;
    return s;
}

int tsm_session_add_ayah(tsm_session *s, int number, int n_words) {
    if (n_words < 0) n_words = 0;
    s->ayahs = tsm_xrealloc(s->ayahs, ((size_t)s->n + 1) * sizeof(tsm_ayah));
    tsm_ayah *a = &s->ayahs[s->n];
    a->number = number;
    a->complete = false;
    a->n_words = n_words;
    a->words = tsm_xalloc((size_t)n_words * sizeof(tsm_word));
    memset(a->words, 0, (size_t)n_words * sizeof(tsm_word));    /* PENDING, no spoken text */
    return s->n++;
}

tsm_session *tsm_session_of(tsm_spans_fn spans, void *ctx, int sura, int from_ayah, int to_ayah) {
    tsm_session *s = tsm_session_new();
    /* No sura is longer than al-Baqara: a caller's `to` of a billion is not a billion lookups. */
    if (from_ayah < 1) from_ayah = 1;
    if (to_ayah > TSM_LONGEST_SURA) to_ayah = TSM_LONGEST_SURA;
    for (int a = from_ayah; a <= to_ayah; a++) {
        tsm_span span;
        if (spans(ctx, sura, a, &span)) tsm_session_add_ayah(s, a, span.n_cuts);
    }
    if (s->n > 0 && s->ayahs[0].n_words > 0) s->ayahs[0].words[0].status = TSM_WORD_CURRENT;
    return s;
}

void tsm_word_set_spoken(tsm_word *w, const tsm_cp *spoken, int n) {
    tsm_cp *copy = n > 0 ? tsm_cp_dup(spoken, n) : NULL;       /* spoken may be w's own text */
    free(w->spoken);
    w->spoken = copy;
    w->spoken_len = n > 0 ? n : 0;
}

tsm_session *tsm_session_copy(const tsm_session *s) {
    tsm_session *c = tsm_session_new();
    for (int i = 0; i < s->n; i++) {
        const tsm_ayah *a = &s->ayahs[i];
        int idx = tsm_session_add_ayah(c, a->number, a->n_words);     /* moves c->ayahs */
        tsm_ayah *b = &c->ayahs[idx];
        b->complete = a->complete;
        for (int w = 0; w < a->n_words; w++) {
            b->words[w] = a->words[w];
            b->words[w].spoken = NULL;
            b->words[w].spoken_len = 0;
            tsm_word_set_spoken(&b->words[w], a->words[w].spoken, a->words[w].spoken_len);
        }
    }
    return c;
}

void tsm_session_free(tsm_session *s) {
    if (!s) return;
    for (int i = 0; i < s->n; i++) {
        for (int w = 0; w < s->ayahs[i].n_words; w++) free(s->ayahs[i].words[w].spoken);
        free(s->ayahs[i].words);
    }
    free(s->ayahs);
    free(s);
}

static bool unjudged(tsm_word_status st) { return st == TSM_WORD_PENDING || st == TSM_WORD_CURRENT; }

int tsm_ayah_cursor_index(const tsm_ayah *a) {
    for (int w = 0; w < a->n_words; w++)
        if (a->words[w].status == TSM_WORD_CURRENT) return w;
    return -1;
}

int tsm_ayah_first_unjudged_index(const tsm_ayah *a) {
    for (int w = 0; w < a->n_words; w++)
        if (unjudged(a->words[w].status)) return w;
    return -1;
}

bool tsm_session_all_complete(const tsm_session *s) { return tsm_session_first_incomplete_index(s) < 0; }

int tsm_session_first_incomplete_index(const tsm_session *s) {
    for (int i = 0; i < s->n; i++)
        if (!s->ayahs[i].complete) return i;
    return -1;
}

bool tsm_session_find_cursor(const tsm_session *s, tsm_word_ref *out) {
    for (int i = 0; i < s->n; i++) {
        int w = tsm_ayah_cursor_index(&s->ayahs[i]);
        if (w >= 0) {
            if (out) {
                out->ayah_idx = i;
                out->word_idx = w;
            }
            return true;
        }
    }
    return false;
}

/*
 * The ayah the reciter is on. The CURRENT word is the truth. When no ayah carries one, fall
 * back to the first unjudged ayah, NOT to the end of the list: a lane that has just closed
 * an ayah without seeding the next cursor would otherwise flash the counter to the last
 * verse for one hypothesis, then snap back.
 */
int tsm_session_current_ayah_index(const tsm_session *s) {
    tsm_word_ref ref;
    if (tsm_session_find_cursor(s, &ref)) return ref.ayah_idx;
    int first = tsm_session_first_incomplete_index(s);
    return first >= 0 ? first : s->n - 1;
}

void tsm_session_mark(tsm_session *s, tsm_word_ref ref, const tsm_cp *spoken, int n, tsm_word_status status) {
    tsm_word *w = &s->ayahs[ref.ayah_idx].words[ref.word_idx];
    tsm_word_set_spoken(w, spoken, n);
    w->status = status;
    w->reason = TSM_REASON_NONE;
}

/* Pass over the word at ref ungraded: it was never heard. */
void tsm_session_exclude(tsm_session *s, tsm_word_ref ref) {
    tsm_word *w = &s->ayahs[ref.ayah_idx].words[ref.word_idx];
    tsm_word_set_spoken(w, NULL, 0);
    w->status = TSM_WORD_CORRECT;
    w->reason = TSM_REASON_NONE;
    w->excluded = true;
}

/* Move the cursor to the word after ref within its ayah, or, when that was the ayah's last
 * word, close the ayah and seed the cursor on the first word of the next one. */
void tsm_session_advance_cursor_after(tsm_session *s, tsm_word_ref ref) {
    tsm_ayah *a = &s->ayahs[ref.ayah_idx];
    int next = ref.word_idx + 1;
    if (next < a->n_words) {
        a->words[next].status = TSM_WORD_CURRENT;
    } else {
        a->complete = true;
        tsm_session_seed_cursor(s, ref.ayah_idx + 1);
    }
}

/*
 * Place the cursor on the first word of ayah_idx, if that ayah exists and its first word is
 * still PENDING. Closing an ayah must hand the cursor to the next one: an ayah list with no
 * CURRENT word reads downstream as "nothing is being recited".
 */
void tsm_session_seed_cursor(tsm_session *s, int ayah_idx) {
    if (ayah_idx < 0 || ayah_idx >= s->n || s->ayahs[ayah_idx].n_words == 0) return;
    tsm_word *first = &s->ayahs[ayah_idx].words[0];
    if (first->status == TSM_WORD_PENDING) first->status = TSM_WORD_CURRENT;
}

/* Flag fully-judged ayahs in [from_ayah, to_ayah) complete after a cross-ayah jump. */
void tsm_session_complete_crossed_ayahs(tsm_session *s, int from_ayah, int to_ayah) {
    if (to_ayah > s->n) to_ayah = s->n;
    for (int a = from_ayah; a < to_ayah; a++) {
        tsm_ayah *ayah = &s->ayahs[a];
        if (!ayah->complete && tsm_ayah_first_unjudged_index(ayah) < 0) ayah->complete = true;
    }
}

/* Up to span judged word positions immediately before cursor, nearest first. */
int tsm_session_refs_before(const tsm_session *s, tsm_word_ref cursor, int span, tsm_word_ref *out) {
    int n = 0;
    int ai = cursor.ayah_idx, wi = cursor.word_idx - 1;
    while (n < span && ai >= 0) {
        if (wi >= 0) {
            out[n].ayah_idx = ai;
            out[n++].word_idx = wi--;
        } else {
            ai--;
            if (ai >= 0) wi = s->ayahs[ai].n_words - 1;
        }
    }
    return n;
}

/* Up to span word positions following ref, crossing into subsequent ayahs. */
int tsm_session_refs_after(const tsm_session *s, tsm_word_ref ref, int span, tsm_word_ref *out) {
    int n = 0;
    int ai = ref.ayah_idx, wi = ref.word_idx + 1;
    while (n < span && ai < s->n) {
        if (wi < s->ayahs[ai].n_words) {
            out[n].ayah_idx = ai;
            out[n++].word_idx = wi++;
        } else {
            ai++;
            wi = 0;
        }
    }
    return n;
}

/* ref itself followed by up to span words after it. */
int tsm_session_window(const tsm_session *s, tsm_word_ref ref, int span, tsm_word_ref *out) {
    out[0] = ref;
    return 1 + tsm_session_refs_after(s, ref, span, out + 1);
}
