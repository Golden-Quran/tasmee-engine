/*
 * TasmeePhonemeLane: grades the recognizer's text against a session.
 *
 * A segment is whatever the recognizer produced between two endpoints, and an endpoint is a
 * second of silence, which a reciter takes to breathe in the middle of a long ayah as
 * readily as between ayat. So a segment is NOT one ayah's worth of phonemes: words judged by
 * an earlier final are settled, and each segment is graded against the ayah from the
 * committed cursor onward.
 *
 * A segment must also be anchored (tsm_result_anchored) before it may mark anything;
 * otherwise the stray consonants a quiet room produces turn an unread verse red. When the
 * tail does not anchor, two other readings are tried before the segment is dropped as
 * noise: the ayah from its first word (the reciter went back and re-read it) and the next
 * ayah from its first word, on stronger evidence (they skipped the rest of this one).
 *
 * Nor is a segment bounded by the ayah it started in: whatever is left past the end of an
 * ayah is graded against the one after it (chain).
 */
#include "tsm_grader.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Consonants past the end of an ayah that may go unexplained: a breath or a stray sound at
 * a verse boundary is that long; the head of the next ayah anchors by the third or fourth. */
#define REMAINDER_SLACK 2
/* Longest stretch, in consonants, a final hands on to the next segment: one long word. */
#define CARRY_MAX 10
/* Partials in a row that may be held back for taking a read word back: about two seconds. */
#define HOLD_PARTIALS 4
/* Matched consonants before an ayah the reciter left early gets its first words graded. */
#define OWN_MIN 3
/* Consonants a final must go on for, past the last word it matched, before they count as a
 * word said in place of the next one. Fewer are a breath or a stray sound (REMAINDER_SLACK). */
#define SAID_INSTEAD_MIN 3

/* How the span table ends an ayah whose last word is a ta marbuta with tanween fath. */
static const tsm_cp TA_FATH[] = {0x062A, 0x064E, 0x0627, 0x0627};
#define TA_FATH_LEN 4

struct tsm_lane {
    tsm_spans_fn spans;
    void *spans_ctx;
    bool (*available)(void *ctx);
    void *available_ctx;
    tsm_log_fn log;
    void *log_ctx;
    bool debug;
    /*
     * What the last final heard and could not settle: the start of a word the segment ended
     * inside, or a whole segment too short to place. The reciter said it, and the next
     * segment starts after it, so dropping it marked the word wrong as soon as that segment
     * landed. It leads the next segment instead.
     */
    tsm_buf carry;
    /*
     * The words as the last partial of this take left them: partials held back in a row
     * since, the number of ayat, then every word's status. A partial takes no word back: one that marks a word the last
     * one showed as read is a guess the matcher made on a text still arriving (a few
     * consonants that also fit a place further back read as the reciter starting again),
     * and it was gone by the next partial; the page showed read words wrong for an instant.
     * The final may take a word back, and so may partials that keep saying so.
     */
    int *shown;
    int shown_n;
};

/* One ayah's share of a segment: result grades ayah_idx from word `from`. */
typedef struct {
    int ayah_idx, from;
    tsm_ayah_result *result;
} link_t;

typedef struct {
    link_t *v;
    int n;
} links_t;

typedef enum { ACCEPT_ANCHORED, ACCEPT_ANCHORED_FIRST, ACCEPT_STRONG_FIRST, ACCEPT_STRONG_SECOND } accept_t;

tsm_lane *tsm_lane_new(tsm_spans_fn spans, void *spans_ctx) {
    tsm_lane *lane = tsm_xalloc(sizeof *lane);
    memset(lane, 0, sizeof *lane);
    lane->spans = spans;
    lane->spans_ctx = spans_ctx;
    return lane;
}

static void forget_shown(tsm_lane *lane) {
    free(lane->shown);
    lane->shown = NULL;
    lane->shown_n = 0;
}

const int *tsm_lane_shown(const tsm_lane *lane, int *n) {
    *n = lane->shown_n;
    return lane->shown;
}

void tsm_lane_set_shown(tsm_lane *lane, const int *shown, int n) {
    forget_shown(lane);
    if (!shown || n < 2) return;
    lane->shown = tsm_xalloc((size_t)n * sizeof(int));
    memcpy(lane->shown, shown, (size_t)n * sizeof(int));
    lane->shown_n = n;
}

void tsm_lane_free(tsm_lane *lane) {
    if (!lane) return;
    forget_shown(lane);
    tsm_buf_free(&lane->carry);
    free(lane);
}

void tsm_lane_set_available(tsm_lane *lane, bool (*available)(void *ctx), void *ctx) {
    lane->available = available;
    lane->available_ctx = ctx;
}

void tsm_lane_set_log(tsm_lane *lane, tsm_log_fn log, void *ctx, bool debug) {
    lane->log = log;
    lane->log_ctx = ctx;
    lane->debug = debug;
}

void tsm_lane_reset(tsm_lane *lane) {
    lane->carry.n = 0;
    forget_shown(lane);
}

const tsm_cp *tsm_lane_carry(const tsm_lane *lane, int *n) {
    *n = lane->carry.n;
    return lane->carry.p;
}

void tsm_lane_set_carry(tsm_lane *lane, const tsm_cp *carry, int n) { tsm_buf_set(&lane->carry, carry, n); }

/* ---- logging ------------------------------------------------------------------------------ */

typedef struct {
    char *p;
    size_t n, cap;
} line_t;

static void line_bytes(line_t *l, const char *s, size_t n) {
    if (l->n + n + 1 > l->cap) {
        l->cap = (l->n + n + 1) * 2;
        l->p = tsm_xrealloc(l->p, l->cap);
    }
    memcpy(l->p + l->n, s, n);
    l->n += n;
    l->p[l->n] = '\0';
}

static void line_fmt(line_t *l, const char *fmt, ...) {
    char tmp[128];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (n > 0) line_bytes(l, tmp, (size_t)n < sizeof tmp ? (size_t)n : sizeof tmp - 1);
}

static void line_cps(line_t *l, const tsm_cp *s, int n) {
    size_t bytes;
    char *u = tsm_utf8_encode(s, n, &bytes);
    line_bytes(l, u, bytes);
    free(u);
}

static void line_send(tsm_lane *lane, int level, line_t *l) {
    if (l->p) lane->log(lane->log_ctx, level, l->p);
    free(l->p);
}

/*
 * One machine-readable line per graded segment; an evaluation script parses these, so keep
 * the shape stable: "grades <sura>:<ayah> cursor=<n> <G,G,G>". The cursor and the grade list
 * are ayah-absolute; words before `from` are the ones an earlier final settled.
 */
static void log_grades(tsm_lane *lane, int sura, int ayah_number, int from, int cursor, const tsm_ayah_result *g,
                       bool is_final) {
    if (is_final) {
        line_t l = {0};
        line_fmt(&l, "grades %d:%d cursor=%d ", sura, ayah_number, cursor);
        bool first = true;
        for (int i = 0; i < from; i++, first = false) line_fmt(&l, "%sSETTLED", first ? "" : ",");
        for (int i = 0; i < g->n_words; i++, first = false)
            line_fmt(&l, "%s%s", first ? "" : ",", tsm_grade_name(g->words[i].grade));
        line_send(lane, 0, &l);
    }
    line_t l = {0};
    for (int i = 0; i < g->n_words; i++) {
        const tsm_word_result *w = &g->words[i];
        if (w->grade != TSM_GRADE_HARAKAT && w->grade != TSM_GRADE_MADD) continue;
        line_fmt(&l, "%s%s expected=", l.p ? ", " : "phoneme notes: ", tsm_grade_name(w->grade));
        line_cps(&l, g->expected + w->exp_from, w->exp_to - w->exp_from);
        line_fmt(&l, " heard=");
        line_cps(&l, g->heard + w->heard_from, w->heard_to - w->heard_from);
    }
    if (l.p) line_send(lane, 0, &l);
}

/* ---- grading one ayah --------------------------------------------------------------------- */

static int skeleton_length(const tsm_cp *s, int n) {
    tsm_skel k = tsm_skeleton(s, n);
    int len = k.n;
    tsm_skel_free(&k);
    return len;
}

/*
 * Grade heard against ayah from word `from` onward, or NULL when the span table cannot
 * supply a row that agrees with the session on word count: grading the wrong word is worse
 * than not grading.
 */
static tsm_ayah_result *grade(tsm_lane *lane, int sura, const tsm_ayah *ayah, int from, const tsm_cp *heard,
                              int n_heard, bool complete) {
    tsm_span span;
    if (!lane->spans(lane->spans_ctx, sura, ayah->number, &span)) return NULL;
    if (span.n_cuts != ayah->n_words) {
        if (lane->log) {
            line_t l = {0};
            line_fmt(&l, "phoneme span/word mismatch at %d:%d: %d vs %d", sura, ayah->number, span.n_cuts, ayah->n_words);
            line_send(lane, 1, &l);
        }
        return NULL;
    }
    if (from >= span.n_cuts) return NULL;

    /* The table writes a ta marbuta with tanween fath at the end of an ayah as a ta and the
     * alif of the tanween. It is stopped on as any ta marbuta is: with a ha. */
    bool stops_on_ta = span.n >= TA_FATH_LEN && tsm_cp_eq(span.phonemes + span.n - TA_FATH_LEN, TA_FATH_LEN, TA_FATH, TA_FATH_LEN) &&
                       ayah->words[ayah->n_words - 1].ta_end;
    tsm_buf phonemes = {0};
    if (stops_on_ta) {
        tsm_buf_append(&phonemes, span.phonemes, span.n - TA_FATH_LEN);
        tsm_buf_push(&phonemes, 0x0647);
    } else {
        tsm_buf_append(&phonemes, span.phonemes, span.n);
    }
    /* Cuts are the caller's (tsm_spans_fn): held to the row before anything is subtracted. */
    int start = from == 0 ? 0 : span.cuts[from - 1];
    start = start < 0 ? 0 : start > phonemes.n ? phonemes.n : start;
    const int exp_from = start;
    int n_cuts = span.n_cuts - from;
    int *cuts = tsm_xalloc((size_t)n_cuts * sizeof(int));
    for (int i = 0; i < n_cuts; i++) {
        int c = span.cuts[from + i];
        c = c < 0 ? 0 : c > phonemes.n ? phonemes.n : c;
        cuts[i] = c - start;
    }
    /* What a run-up repeats: the words before the cursor, in this ayah and the one before
     * it, so going back over a settled word or over the boundary still reads as recitation.
     * (The row is copied before the callback is asked for the previous ayah.) */
    int head = start < span.n ? start : span.n;
    if (head < 0) head = 0;
    tsm_buf own_head = {0};
    tsm_buf_append(&own_head, span.phonemes, head);
    tsm_buf before = {0};
    tsm_span prev;
    if (lane->spans(lane->spans_ctx, sura, ayah->number - 1, &prev)) tsm_buf_append(&before, prev.phonemes, prev.n);
    tsm_buf_append(&before, own_head.p, own_head.n);

    tsm_ayah_result *r = tsm_matcher_grade(phonemes.p + exp_from, phonemes.n - exp_from, cuts, n_cuts, heard, n_heard,
                                           complete, before.p, before.n);
    tsm_buf_free(&before);
    tsm_buf_free(&own_head);
    free(cuts);
    tsm_buf_free(&phonemes);
    return r;
}

/*
 * What a segment has left after prev, as the head of next (appended to out).
 *
 * The skeleton keeps one place for a run of one letter, and a hamza is an alif in it. So
 * when prev ends on the letter next begins with, the first letter of next went to prev with
 * the run, and the short first word after it was marked wrong for the lack of it. It is
 * given back.
 */
static void hand_on(tsm_lane *lane, int sura, const tsm_ayah *prev, const tsm_ayah *next, const tsm_cp *remainder,
                    int n, tsm_buf *out) {
    tsm_span span;
    if (lane->spans(lane->spans_ctx, sura, next->number, &span) && span.n > 0) {
        tsm_cp first = span.phonemes[0];
        tsm_skel fk = tsm_skeleton(&first, 1);
        bool has_first = fk.n > 0;
        tsm_cp first_skel = has_first ? fk.s[0] : 0;
        tsm_skel_free(&fk);
        if (has_first && lane->spans(lane->spans_ctx, sura, prev->number, &span)) {
            tsm_skel pk = tsm_skeleton(span.phonemes, span.n);
            if (pk.n > 0 && pk.s[pk.n - 1] == first_skel) tsm_buf_push(out, first);
            tsm_skel_free(&pk);
        }
    }
    tsm_buf_append(out, remainder, n);
}

static bool said(tsm_grade g) { return g == TSM_GRADE_CORRECT || g == TSM_GRADE_HARAKAT || g == TSM_GRADE_MADD; }

/* text without a leading isti'adha and basmala (appended to out). 1:1 is the basmala itself
 * and keeps it. */
static void strip_openings(tsm_lane *lane, int sura, int ayah_number, const tsm_cp *text, int n, tsm_buf *out) {
    tsm_buf rest = {0};
    tsm_buf_append(&rest, text, n);
    for (int k = 0; k < 2; k++) {
        tsm_buf opening = {0};
        if (k == 0) {
            tsm_buf_append(&opening, TSM_ISTIADHA, TSM_ISTIADHA_LEN);
        } else {
            tsm_span basmala;
            if ((sura == 1 && ayah_number == 1) || !lane->spans(lane->spans_ctx, 1, 1, &basmala)) continue;
            tsm_buf_append(&opening, basmala.phonemes, basmala.n);
        }
        int cut = opening.n;
        tsm_ayah_result *r = tsm_matcher_grade(opening.p, opening.n, &cut, 1, rest.p, rest.n, true, NULL, 0);
        if (r->n_words == 1 && said(r->words[0].grade) && r->prefix_length == 0)
            tsm_buf_set(&rest, r->heard + r->remainder_start, r->heard_len - r->remainder_start);
        tsm_ayah_result_free(r);
        tsm_buf_free(&opening);
    }
    tsm_buf_append(out, rest.p, rest.n);
    tsm_buf_free(&rest);
}

/* ---- chain -------------------------------------------------------------------------------- */

static void links_free(links_t *links) {
    for (int i = 0; i < links->n; i++) tsm_ayah_result_free(links->v[i].result);
    free(links->v);
    links->v = NULL;
    links->n = 0;
}

/* Every word of the ayah has a verdict and none is against it: the ayah was read, whatever
 * came after it. The first word may be against it when there are more: it is the head of an
 * ayah the reciter may have joined to the one before (heard badly, see follows_on), and the
 * word furthest from the next ayah, so it cannot have taken that ayah's head. In hadr read
 * with no breath every ayah is joined, and holding its first word against it dropped the
 * whole take from the second such ayah on: the session stopped following the reciter. */
static bool read_whole(const tsm_ayah_result *r) {
    if (!tsm_result_finished(r)) return false;
    for (int i = r->n_words > 1 ? 1 : 0; i < r->n_words; i++)
        if (!said(r->words[i].grade)) return false;
    return true;
}

/* A later link: the ayah from its first word, or from its second when the first went
 * unheard. A reciter who joins two ayat gives the first word of the second no onset of its
 * own, and a short one (عَنِ after يَتَسَاءَلُونَ) is then heard a consonant short. */
static bool follows_on(const tsm_ayah_result *r) {
    if (!tsm_result_anchored(r)) return false;
    return tsm_result_starts_at_first_word(r) || (r->n_words > 1 && said(r->words[1].grade));
}

static bool accepts(accept_t accept, const tsm_ayah_result *r) {
    switch (accept) {
    case ACCEPT_ANCHORED: return tsm_result_anchored(r);
    case ACCEPT_ANCHORED_FIRST: return tsm_result_anchored(r) && tsm_result_starts_at_first_word(r);
    case ACCEPT_STRONG_FIRST: return tsm_result_strong_anchor(r) && tsm_result_starts_at_first_word(r);
    /* The ayah from its second word, its first one heard as something else. */
    default: return tsm_result_strong_anchor(r) && r->n_words > 1 && said(r->words[1].grade);
    }
}

/*
 * Grade heard against ayah_idx from word `from`, then whatever it leaves past the end of
 * that ayah against the next, and so on while it keeps reading as recitation.
 *
 * The per-ayah stream reset waits for a gap between words, and a reciter who runs one ayah
 * straight into the next gives it none for seconds, so both the partials and the final of
 * the first ayah carry the head of the second.
 *
 * The first link must pass `accept`; every later one must anchor and start at its first
 * word, and a link only hands its remainder on when its own ayah is finished. A remainder
 * nobody recognizes is let go when short and otherwise counted against the segment, so a
 * long unmatched tail cannot get the words before it marked. Empty when not even the first
 * link holds.
 *
 * run_on is the reading for a take that went on past an ayah into audio the model heard
 * badly: an ayah read whole is kept whatever its remainder, and the ayah after it may start
 * at its second word (see follows_on).
 */
static links_t chain(tsm_lane *lane, const tsm_session *session, int sura, int ayah_idx, int from, const tsm_cp *heard,
                     int n_heard, bool judge_tail, accept_t accept, bool run_on, bool *refused) {
    links_t links = {NULL, 0};
    int idx = ayah_idx, start = from;
    /* *refused: the first link itself did not hold (no row, or not accepted), whatever run_on. */
    if (refused) *refused = true;
    tsm_ayah_result *result = grade(lane, sura, &session->ayahs[idx], start, heard, n_heard, judge_tail);
    if (!result) return links;
    for (;;) {
        /* A later link was held to its own rule before it became `result`. */
        if (links.n == 0 && !accepts(accept, result)) break;
        if (refused) *refused = false;
        int next_idx = idx + 1;
        tsm_ayah_result *next = NULL;
        if (tsm_result_finished(result) && result->remainder_length > 0 && next_idx < session->n) {
            tsm_buf handed = {0};
            hand_on(lane, sura, &session->ayahs[idx], &session->ayahs[next_idx], result->heard + result->remainder_start,
                    result->heard_len - result->remainder_start, &handed);
            next = grade(lane, sura, &session->ayahs[next_idx], 0, handed.p, handed.n, judge_tail);
            tsm_buf_free(&handed);
            /* Only an ayah read whole lets the next one start a word late: where it has a
             * word against it, that word may have taken the head of the next ayah for its
             * own, and the next ayah's first word would be marked for it. */
            if (next && !(run_on && read_whole(result) ? follows_on(next) : accepts(ACCEPT_ANCHORED_FIRST, next))) {
                tsm_ayah_result_free(next);
                next = NULL;
            }
        }
        if (!next && result->remainder_length > REMAINDER_SLACK && !tsm_result_anchored_with_remainder(result) &&
            !(run_on && read_whole(result))) break;
        links.v = tsm_xrealloc(links.v, ((size_t)links.n + 1) * sizeof(link_t));
        links.v[links.n].ayah_idx = idx;
        links.v[links.n].from = start;
        links.v[links.n].result = result;
        links.n++;
        result = NULL;
        if (!next) break;
        idx = next_idx;
        start = 0;
        result = next;
    }
    tsm_ayah_result_free(result);
    return links;
}

/* ---- writing verdicts --------------------------------------------------------------------- */

static tsm_word_status to_status(tsm_grade g) {
    switch (g) {
    case TSM_GRADE_CORRECT: return TSM_WORD_CORRECT;
    /* Madd length is informational, so it is not allowed to mark a word wrong. */
    case TSM_GRADE_MADD: return TSM_WORD_CORRECT;
    case TSM_GRADE_HARAKAT: return TSM_WORD_HARAKAT;
    case TSM_GRADE_WRONG: case TSM_GRADE_SKIPPED: return TSM_WORD_WRONG;
    default: return TSM_WORD_PENDING;
    }
}

/* A correct word is shown as written; only a verdict against it needs what was actually
 * heard, in readable Arabic. */
static void set_graded(tsm_word *w, const tsm_ayah_result *g, const tsm_word_result *r) {
    w->status = to_status(r->grade);
    w->reason = r->reason;
    if (w->status == TSM_WORD_CORRECT) {
        tsm_word_set_spoken(w, NULL, 0);
    } else {
        tsm_buf readable = {0};
        tsm_text_readable(g->heard + r->heard_from, r->heard_to - r->heard_from, &readable);
        tsm_word_set_spoken(w, readable.p, readable.n);
        tsm_buf_free(&readable);
    }
}

/*
 * Write graded (whose word 0 is `from`) onto ayah_idx.
 *
 * With tentative_tail the tail word was judged on a settled partial rather than a final. A
 * CORRECT tail is shown at once (that is the point), but a WRONG or SKIPPED one is left
 * PENDING: the reciter may simply be pausing inside the word. So is a tail whose last
 * consonant has not been heard, whatever its grade: the grader passes a word on three
 * consonants in four, which is right for a final with a recognition error in it and wrong
 * for a partial that has stopped growing because the reciter is holding a madd.
 */
static void apply_one(tsm_lane *lane, tsm_session *session, int sura, int ayah_idx, int from, const tsm_ayah_result *g,
                      bool is_final, bool tentative_tail) {
    tsm_ayah *ayah = &session->ayahs[ayah_idx];
    int tail_idx = -1;
    if (tentative_tail)
        for (int i = g->n_words - 1; i >= 0; i--)
            if (g->words[i].grade != TSM_GRADE_PENDING) {
                tail_idx = i;
                break;
            }
    int withheld_tail = -1;
    for (int i = 0; i < g->n_words; i++) {
        const tsm_word_result *r = &g->words[i];
        tsm_word *w = &ayah->words[from + r->word_index];
        if (r->word_index == tail_idx && (r->grade == TSM_GRADE_WRONG || r->grade == TSM_GRADE_SKIPPED || !r->end_heard)) {
            withheld_tail = r->word_index;
            w->status = TSM_WORD_PENDING;
            w->reason = TSM_REASON_NONE;
            tsm_word_set_spoken(w, NULL, 0);
            continue;
        }
        set_graded(w, g, r);
    }
    int cursor = from + (withheld_tail >= 0 && withheld_tail < g->cursor ? withheld_tail : g->cursor);
    if (cursor >= 0 && cursor < ayah->n_words) ayah->words[cursor].status = TSM_WORD_CURRENT;
    bool done = cursor >= ayah->n_words;
    ayah->complete = done;
    /* Closing an ayah must hand the cursor to the next one; the grader has none left to place. */
    if (done) tsm_session_seed_cursor(session, ayah_idx + 1);

    if (lane->log && lane->debug) log_grades(lane, sura, ayah->number, from, cursor, g, is_final);
}

/*
 * The last word of a session, when a final matches everything before it and then goes on
 * with something else: the reciter said another word in its place, and it is WRONG.
 *
 * Anywhere else such a word waits. It is written off when the next ayah lands (judge_text,
 * step 3) or graded when the reciter goes back to it. After the last word of the session
 * nothing follows, so it stayed pending for good: a wrong last word was never marked.
 */
static void close_last_word(const tsm_session *session, links_t *links) {
    link_t *last = &links->v[links->n - 1];
    tsm_ayah_result *r = last->result;
    if (last->ayah_idx != session->n - 1 || r->n_words == 0 || r->cursor != r->n_words - 1) return;
    tsm_word_result *w = &r->words[r->n_words - 1];
    if (w->grade != TSM_GRADE_PENDING) return;
    if (r->remainder_length == 0) {
        /* Or the final ends inside it, on a word that shares a letter or two with it
         * (تَجَلَّىٰ for جَلَّىٰهَا, ٱلۡمَسَاقُ for ٱلۡمُسۡتَقَرُّ): the matcher leaves such a word open,
         * for the reciter who breathes inside a word and goes on. That reciter has said the
         * word's beginning and nothing else; here something else was heard (replaced), a
         * whole word's worth of it, and nothing can follow the last word of the session. */
        if (!w->replaced || skeleton_length(r->heard + w->heard_from, w->heard_to - w->heard_from) < SAID_INSTEAD_MIN) return;
        w->grade = TSM_GRADE_WRONG;
        r->cursor = r->n_words;
        return;
    }
    if (r->remainder_length < SAID_INSTEAD_MIN) return;
    w->grade = TSM_GRADE_WRONG;
    w->heard_from = r->remainder_start;
    w->heard_to = r->heard_len;
    r->cursor = r->n_words;
}

/*
 * A final that reads every word of the session's last ayah but the last, and then goes on with
 * a word's worth of something else: chain counts what it cannot place against the segment,
 * and a short ayah (three words, one of them wrong) then has too little matched to carry
 * it; the whole take was dropped, and the words read right stayed unmarked with the wrong one.
 * Only a remainder no longer than one long word: more is not a word said in place of another.
 */
static links_t last_word_replaced(tsm_lane *lane, const tsm_session *session, int sura, int ayah_idx, int from,
                                  const tsm_cp *heard, int n_heard) {
    links_t links = {NULL, 0};
    if (ayah_idx != session->n - 1) return links;
    tsm_ayah_result *r = grade(lane, sura, &session->ayahs[ayah_idx], from, heard, n_heard, true);
    if (!r) return links;
    bool holds = r->n_words >= 2 && r->cursor == r->n_words - 1 && tsm_result_anchored(r) &&
                 r->remainder_length >= SAID_INSTEAD_MIN && r->remainder_length <= CARRY_MAX;
    for (int i = 0; holds && i < r->n_words - 1; i++) holds = said(r->words[i].grade);
    if (!holds) {
        tsm_ayah_result_free(r);
        return links;
    }
    links.v = tsm_xalloc(sizeof(link_t));
    links.v[0] = (link_t){ayah_idx, from, r};
    links.n = 1;
    return links;
}

static void set_carry(tsm_lane *lane, const tsm_cp *s, int n) {
    if (s && skeleton_length(s, n) <= CARRY_MAX) tsm_buf_set(&lane->carry, s, n);
    else lane->carry.n = 0;
}

/*
 * Write every link of a chain onto the session. Only the last link can carry a tentative
 * tail: the ones before it were finished by the reciter going on to the next ayah.
 *
 * rest receives what a final leaves past the last ayah it finished when that is too long to
 * carry: more recitation that did not follow on as a link, for judge_text to take as a
 * segment of its own.
 */
static tsm_outcome apply(tsm_lane *lane, tsm_session *session, int sura, links_t *links, bool is_final,
                         bool tentative_tail, tsm_buf *rest) {
    for (int i = 0; i < links->n; i++)
        apply_one(lane, session, sura, links->v[i].ayah_idx, links->v[i].from, links->v[i].result, is_final,
                  tentative_tail && i == links->n - 1);
    if (is_final) {
        /* The word the segment ended inside: what was heard of it leads the next segment.
         * So does what was heard past the end of the last ayah and not placed: the ayah
         * reset cuts at a pause between two consonants, and after an ayah that ends in a
         * vowel the first one is inside the next ayah, too short there to anchor alone. */
        const tsm_ayah_result *last = links->v[links->n - 1].result;
        int last_idx = links->v[links->n - 1].ayah_idx;
        const tsm_cp *remainder = last->heard + last->remainder_start;
        int n_remainder = last->heard_len - last->remainder_start;
        if (last->remainder_length == 0) {
            if (last->cursor >= 0 && last->cursor < last->n_words) {
                const tsm_word_result *w = &last->words[last->cursor];
                set_carry(lane, last->heard + w->heard_from, w->heard_to - w->heard_from);
            } else {
                set_carry(lane, NULL, 0);
            }
        } else if (!tsm_result_finished(last)) {
            set_carry(lane, NULL, 0);
        } else if (last_idx + 1 < session->n) {
            tsm_buf handed = {0};
            hand_on(lane, sura, &session->ayahs[last_idx], &session->ayahs[last_idx + 1], remainder, n_remainder, &handed);
            set_carry(lane, handed.p ? handed.p : remainder, handed.n);
            if (lane->carry.n == 0) tsm_buf_set(rest, handed.p, handed.n);
            tsm_buf_free(&handed);
        } else {
            set_carry(lane, remainder, n_remainder);
        }
    } else {
        /* A partial keeps no carry, and it must not wait for the final to place what it has
         * past the last ayah it finished: a reciter who does not stop for a second gets no
         * final, and the page stood still behind them, verse after verse, until they did. */
        const tsm_ayah_result *last = links->v[links->n - 1].result;
        int last_idx = links->v[links->n - 1].ayah_idx;
        if (tsm_result_finished(last) && last->remainder_length > 0 && last_idx + 1 < session->n) {
            tsm_buf handed = {0};
            hand_on(lane, sura, &session->ayahs[last_idx], &session->ayahs[last_idx + 1], last->heard + last->remainder_start,
                    last->heard_len - last->remainder_start, &handed);
            if (skeleton_length(handed.p, handed.n) > CARRY_MAX) tsm_buf_set(rest, handed.p, handed.n);
            tsm_buf_free(&handed);
        }
    }
    links_free(links);
    return TSM_OUTCOME_GRADED;
}

/* ---- judge -------------------------------------------------------------------------------- */

/*
 * The next ayah from its head, when the reciter has left this one: the chain from there, and
 * the words of this ayah that the segment did not say written off. Empty, and nothing
 * written, when the next ayah does not pass `accept`.
 */
static links_t moved_on(tsm_lane *lane, tsm_session *session, int sura, int ayah_idx, int from, const tsm_buf *heard_buf,
                        bool judge_tail, accept_t accept) {
    const tsm_buf heard = *heard_buf;
    links_t links = chain(lane, session, sura, ayah_idx + 1, 0, heard.p, heard.n, judge_tail, accept, false, NULL);
    if (links.n > 0) {
        tsm_ayah *current = &session->ayahs[ayah_idx];
        /* The segment may hold words of this ayah too, said before the reciter moved
         * on: those are graded as said. Only the words after them were left out. */
        tsm_ayah_result *own = grade(lane, sura, current, from, heard.p, heard.n, false);
        if (own && own->matched >= OWN_MIN) {
            for (int i = 0; i < own->n_words && said(own->words[i].grade); i++)
                set_graded(&current->words[from + own->words[i].word_index], own, &own->words[i]);
        }
        tsm_ayah_result_free(own);
        for (int w = 0; w < current->n_words; w++) {
            tsm_word *word = &current->words[w];
            if (word->status == TSM_WORD_PENDING || word->status == TSM_WORD_CURRENT) {
                word->status = TSM_WORD_WRONG;
                word->reason = TSM_REASON_NONE;
                tsm_word_set_spoken(word, NULL, 0);
            }
        }
        current->complete = true;
    }
    return links;
}

static tsm_outcome judge_text(tsm_lane *lane, tsm_session *session, int sura, int ayah_idx, const tsm_cp *text, int n,
                              bool is_final, bool judge_tail) {
    int from = tsm_ayah_first_unjudged_index(&session->ayahs[ayah_idx]);
    if (from < 0) from = 0;
    /* Before the first word of a session a reciter says the isti'adha and the basmala. A
     * long first ayah anchors past them; a short one does not, and stayed unmarked until
     * the next ayah's final wrote it off. */
    tsm_buf heard = {0};
    if (ayah_idx == 0 && from == 0) strip_openings(lane, sura, session->ayahs[0].number, text, n, &heard);
    else tsm_buf_append(&heard, text, n);
    if (heard.n == 0) {
        tsm_buf_free(&heard);
        return TSM_OUTCOME_UNCHANGED;
    }

    /* A tail judged before the final says so is provisional: the reciter has only gone
     * quiet, so a bad verdict on the word they just said is withheld. */
    bool tentative_tail = judge_tail && !is_final;
    tsm_outcome out = TSM_OUTCOME_UNCHANGED;
    tsm_buf rest = {0};

    /* 1. Continue from where the last final left off. */
    bool refused = false;
    links_t links = chain(lane, session, sura, ayah_idx, from, heard.p, heard.n, judge_tail, ACCEPT_ANCHORED, false, &refused);
    if (links.n > 0) {
        if (is_final) close_last_word(session, &links);
        out = apply(lane, session, sura, &links, is_final, tentative_tail, &rest);
        goto done;
    }

    /* 2. Re-read from the top of the ayah. */
    if (from > 0) {
        links = chain(lane, session, sura, ayah_idx, 0, heard.p, heard.n, judge_tail, ACCEPT_ANCHORED_FIRST, false, NULL);
        if (links.n > 0) {
            if (is_final) close_last_word(session, &links);
            out = apply(lane, session, sura, &links, is_final, tentative_tail, &rest);
            goto done;
        }
    }

    /* 3. Moved on to the next ayah, leaving the rest of this one unsaid. A short burst that
     *    merely lands densely is not evidence enough to write off the words still expected
     *    here: this is the one branch that marks words the reciter never reached, so it asks
     *    for the stronger anchor. A partial that has it is believed as a final is: it used
     *    to wait, and with it every ayah after, for as long as the reciter did not pause. */
    int next = ayah_idx + 1;
    if (next < session->n) {
        links = moved_on(lane, session, sura, ayah_idx, from, &heard, is_final || judge_tail, ACCEPT_STRONG_FIRST);
        if (links.n > 0) {
            out = apply(lane, session, sura, &links, is_final, tentative_tail, &rest);
            goto done;
        }
    }

    /* 4. Ran on past the end of this ayah into something no reading above places: the next
     *    ayah heard from its second word, or not recognized at all. The model is trained on
     *    single ayat and hears the head of a joined one badly, so the ayah that was read
     *    whole keeps its verdict whatever came after it. Last, because it lets a tail go
     *    that every reading above counts against the segment. */
    /* The same first link as step 1 (nothing was written since): where that one did not hold,
     * this cannot either, and grading it again is the dearest thing a dropped segment does. */
    if (!refused) links = chain(lane, session, sura, ayah_idx, from, heard.p, heard.n, judge_tail, ACCEPT_ANCHORED, true, NULL);
    if (links.n > 0) {
        if (is_final) close_last_word(session, &links);
        out = apply(lane, session, sura, &links, is_final, tentative_tail, &rest);
        goto done;
    }

    /* 4b. Moved on, and the next ayah's first word was not heard as itself: a short take, or
     *     one that starts on it, is heard worst at its head. Step 3 then refuses the segment,
     *     and so did every segment after it, each an ayah further from the one the session
     *     was waiting on: nothing more was placed to the end of the session. On the same
     *     strong anchor, from the second word, and only on a final: a partial waits. */
    if (is_final && next < session->n) {
        links = moved_on(lane, session, sura, ayah_idx, from, &heard, true, ACCEPT_STRONG_SECOND);
        if (links.n > 0) {
            out = apply(lane, session, sura, &links, is_final, tentative_tail, &rest);
            goto done;
        }
    }

    /* 4c. The last ayah of the session, read up to its last word, and another word said there. */
    if (is_final) {
        links = last_word_replaced(lane, session, sura, ayah_idx, from, heard.p, heard.n);
        if (links.n > 0) {
            close_last_word(session, &links);
            out = apply(lane, session, sura, &links, is_final, tentative_tail, &rest);
            goto done;
        }
    }

    /* 5. Noise. The page stays as it is. */
    if (lane->log && lane->debug && is_final) {
        line_t l = {0};
        line_fmt(&l, "phoneme segment dropped at %d:%d from=%d: \"", sura, session->ayahs[ayah_idx].number, from);
        line_cps(&l, heard.p, heard.n);
        line_fmt(&l, "\"");
        line_send(lane, 0, &l);
    }

done:
    /* A take that ran on: the reciter went on past an ayah this segment finished, and the
     * rest did not start where a link must. It is no less a recitation for that: it gets
     * every reading a segment of its own would, from the ayah the session is now on. Losing
     * it left the session an ayah or more behind the reciter, with nothing after it placed. */
    if (rest.n > 0) {
        int at = tsm_session_first_incomplete_index(session);
        if (at >= 0) judge_text(lane, session, sura, at, rest.p, rest.n, is_final, judge_tail);
    }
    tsm_buf_free(&rest);
    tsm_buf_free(&heard);
    return out;
}

static int word_count(const tsm_session *s) {
    int n = 0;
    for (int a = 0; a < s->n; a++) n += s->ayahs[a].n_words;
    return n;
}

/* A word the last partial showed as read is marked now. */
static bool takes_back(const tsm_lane *lane, const tsm_session *now) {
    if (!lane->shown || lane->shown[1] != now->n || lane->shown_n != 2 + word_count(now)) return false;
    const int *before = lane->shown + 2;
    for (int a = 0; a < now->n; a++)
        for (int w = 0; w < now->ayahs[a].n_words; w++, before++)
            if ((*before == TSM_WORD_CORRECT || *before == TSM_WORD_HARAKAT) && now->ayahs[a].words[w].status == TSM_WORD_WRONG)
                return true;
    return false;
}

static void remember_shown(tsm_lane *lane, const tsm_session *now) {
    forget_shown(lane);
    lane->shown_n = 2 + word_count(now);
    lane->shown = tsm_xalloc((size_t)lane->shown_n * sizeof(int));
    lane->shown[0] = 0;
    lane->shown[1] = now->n;
    int *at = lane->shown + 2;
    for (int a = 0; a < now->n; a++)
        for (int w = 0; w < now->ayahs[a].n_words; w++) *at++ = (int)now->ayahs[a].words[w].status;
}

tsm_outcome tsm_lane_judge(tsm_lane *lane, tsm_session *session, int sura, const tsm_cp *full_text, int n,
                           bool is_final, bool judge_tail) {
    if (is_final) forget_shown(lane);
    if (lane->available && !lane->available(lane->available_ctx)) return TSM_OUTCOME_NOT_APPLICABLE;
    int ayah_idx = tsm_session_first_incomplete_index(session);
    if (ayah_idx < 0) return TSM_OUTCOME_NOT_APPLICABLE;

    tsm_buf said_text = {0};
    tsm_strip_whitespace(full_text, n, &said_text);
    if (said_text.n == 0) {
        tsm_buf_free(&said_text);
        return TSM_OUTCOME_UNCHANGED;
    }

    /* With what was carried first; when that does not read as recitation, without it, so a
     * carried stray sound can never cost the segment after it. */
    tsm_outcome out = TSM_OUTCOME_UNCHANGED;
    bool graded = false;
    if (lane->carry.n > 0) {
        tsm_buf with = {0};
        tsm_buf_append(&with, lane->carry.p, lane->carry.n);
        tsm_buf_append(&with, said_text.p, said_text.n);
        graded = judge_text(lane, session, sura, ayah_idx, with.p, with.n, is_final, judge_tail) == TSM_OUTCOME_GRADED;
        tsm_buf_free(&with);
        if (graded) out = TSM_OUTCOME_GRADED;
    }
    if (!graded) {
        out = judge_text(lane, session, sura, ayah_idx, said_text.p, said_text.n, is_final, judge_tail);
        if (is_final && out == TSM_OUTCOME_UNCHANGED) set_carry(lane, said_text.p, said_text.n);
    }
    tsm_buf_free(&said_text);
    if (!is_final && out == TSM_OUTCOME_GRADED) {
        if (takes_back(lane, session) && lane->shown[0] < HOLD_PARTIALS) {
            lane->shown[0]++;
            return TSM_OUTCOME_UNCHANGED;
        }
        remember_shown(lane, session);
    }
    return out;
}
