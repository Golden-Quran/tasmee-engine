/*
 * The Tasmee grader: everything between the recognizer's phoneme text and the verdict on
 * each mushaf word. A line-for-line port of the Kotlin in android/tasmee (v0.1), which stays
 * the reference: same constants, same order of operations, same tie-breaks.
 *
 * Strings are Unicode code points (tsm_cp), pointer + length, never bytes and never
 * NUL-terminated. Every offset (cuts, heard_start, drop_prefix, ...) counts code points.
 * Every character the grader meets is in the BMP, so these equal Kotlin's UTF-16 offsets.
 *
 * No global state. No object here is thread-safe: one thread at a time per lane, session,
 * locator (its search keeps row caches) and heard buffer. A parsed table is read-only and
 * may be shared.
 *
 * ponytail: out of memory aborts (tsm_xalloc). The largest blocks are one alignment matrix
 * (ayah x heard, a few MB at most) and the locator's rows (4 x 1.2 MB for the whole mushaf);
 * return codes through every call if a host ever needs to survive that.
 */
#ifndef TSM_GRADER_H
#define TSM_GRADER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint32_t tsm_cp;

/* ---- tsm_str.c: code-point strings ---------------------------------------------------- */

void *tsm_xalloc(size_t bytes);                 /* malloc or abort; bytes == 0 is fine */
void *tsm_xrealloc(void *p, size_t bytes);

/* A growable string. Zero-initialise ({0}); free with tsm_buf_free. */
typedef struct {
    tsm_cp *p;
    int n, cap;
} tsm_buf;

void tsm_buf_free(tsm_buf *b);
void tsm_buf_push(tsm_buf *b, tsm_cp c);
void tsm_buf_append(tsm_buf *b, const tsm_cp *s, int n);
void tsm_buf_set(tsm_buf *b, const tsm_cp *s, int n);        /* s may point into b */

tsm_cp *tsm_cp_dup(const tsm_cp *s, int n);                   /* never NULL */
bool tsm_cp_eq(const tsm_cp *a, int an, const tsm_cp *b, int bn);

/* Appends the code points of UTF-8 text to out; a malformed byte becomes U+FFFD. */
void tsm_utf8_decode(const char *s, size_t bytes, tsm_buf *out);
/* A malloc'd, NUL-terminated UTF-8 copy; *bytes (may be NULL) gets its length. */
char *tsm_utf8_encode(const tsm_cp *s, int n, size_t *bytes);

/*
 * Kotlin's Char.isWhitespace() on the JVM (Character.isWhitespace || isSpaceChar):
 * U+0009..000D, U+001C..001F, U+0020, U+00A0, U+1680, U+2000..200A, U+2028, U+2029,
 * U+202F, U+205F, U+3000.
 */
bool tsm_is_whitespace(tsm_cp c);
/* Appends s without its whitespace. */
void tsm_strip_whitespace(const tsm_cp *s, int n, tsm_buf *out);

/* ---- tsm_script.c: TasmeeScript -------------------------------------------------------- */

/* The model's tokens (one code point each) appended to out in the span table's script. */
void tsm_script_convert(const tsm_cp *tokens, int n, tsm_buf *out);
/* A letter or a hidden nasal: where an ayah-reset cut between two tokens may fall. */
bool tsm_script_is_consonant(const tsm_cp *token, int n);

/* ---- tsm_text.c: TasmeePhonemeText ----------------------------------------------------- */

/* Phoneme script as Arabic a reciter can read, appended to out. */
void tsm_text_readable(const tsm_cp *phonemes, int n, tsm_buf *out);
/* Whether the last Arabic letter (U+0621..U+064A) of a word's mushaf text is a ta marbuta:
 * what the lane reads from a word's display text (tsm_word.ta_end). */
bool tsm_text_ends_in_ta_marbuta(const tsm_cp *text, int n);

/* ---- tsm_spans.c: TasmeePhonemeSpans --------------------------------------------------- */

/* One ayah's row: its expected phonemes and the offset at which each mushaf word ends. */
typedef struct {
    const tsm_cp *phonemes;
    int n;
    const int *cuts;
    int n_cuts;
} tsm_span;

/*
 * Span lookup. Returns false when there is no row. What *out points at must stay valid
 * until the next call with the same ctx; the grader copies before it calls again.
 */
typedef bool (*tsm_spans_fn)(void *ctx, int sura, int ayah, tsm_span *out);

typedef struct tsm_table tsm_table;

/* Parses word_spans.json ({"1:2": {"p": "...", "cuts": [8,17,22,36]}, ...}); NULL if malformed. */
tsm_table *tsm_table_parse(const char *json, size_t bytes);
void tsm_table_free(tsm_table *t);
int tsm_table_size(const tsm_table *t);
bool tsm_table_get(const tsm_table *t, int sura, int ayah, tsm_span *out);
/* Row i in (sura, ayah) order. */
void tsm_table_row(const tsm_table *t, int i, int *sura, int *ayah, tsm_span *out);
/* A tsm_spans_fn over a table: pass the table as ctx. */
bool tsm_table_spans(void *table, int sura, int ayah, tsm_span *out);

/* ---- tsm_align.c + tsm_matcher.c: TasmeePhonemeMatcher --------------------------------- */

typedef enum {                 /* Kotlin's Grade, in its order */
    TSM_GRADE_CORRECT,
    TSM_GRADE_HARAKAT,         /* right consonants, wrong short vowel, or a madd not said */
    TSM_GRADE_MADD,            /* madd length differs: informational */
    TSM_GRADE_WRONG,
    TSM_GRADE_SKIPPED,
    TSM_GRADE_PENDING,
} tsm_grade;

const char *tsm_grade_name(tsm_grade g);        /* "CORRECT", ... */

/* One graded word. expected is result->expected[exp_from, exp_to), heard is
 * result->heard[heard_from, heard_to). */
typedef struct {
    int word_index;
    tsm_grade grade;
    int exp_from, exp_to;
    int heard_from, heard_to;
    bool end_heard;            /* the word's last consonant was heard */
} tsm_word_result;

/* Kotlin's AyahResult. Owns everything; free with tsm_ayah_result_free. */
typedef struct {
    int cursor;                /* word the reciter is on; n_words when done */
    tsm_word_result *words;
    int n_words;
    int matched, heard_length, span_length, remainder_length, prefix_length, repeated;
    tsm_cp *expected;          /* copy of the expected phonemes */
    int expected_len;
    tsm_cp *heard;             /* what was heard, repeats set aside */
    int heard_len;
    int remainder_start;       /* remainder = heard[remainder_start, heard_len) */
} tsm_ayah_result;

/* Grade heard against one ayah; before = the phonemes said before expected (may be empty). */
tsm_ayah_result *tsm_matcher_grade(const tsm_cp *expected, int n_expected, const int *cuts, int n_cuts,
                                   const tsm_cp *heard, int n_heard, bool complete,
                                   const tsm_cp *before, int n_before);
void tsm_ayah_result_free(tsm_ayah_result *r);

bool tsm_result_anchored(const tsm_ayah_result *r);
bool tsm_result_anchored_with_remainder(const tsm_ayah_result *r);
bool tsm_result_strong_anchor(const tsm_ayah_result *r);
bool tsm_result_finished(const tsm_ayah_result *r);
bool tsm_result_starts_at_first_word(const tsm_ayah_result *r);
int tsm_result_judged_words(const tsm_ayah_result *r);

/* The consonant skeleton of s and, for each kept code point, its index in s. */
typedef struct {
    tsm_cp *s;
    int *idx;
    int n;
} tsm_skel;

tsm_skel tsm_skeleton(const tsm_cp *s, int n);
void tsm_skel_free(tsm_skel *k);

/* Internal to the matcher (TasmeePhonemeAlignment). */
typedef struct {
    int *land;                 /* per expected index, the heard index it consumed, or -1 */
    int n;
    int start, end;            /* the stretch of heard that expected covers */
} tsm_alignment;

tsm_alignment tsm_align_to(const tsm_cp *expected, int n, const tsm_cp *heard, int m);
int tsm_substring_cost(const tsm_cp *pattern, int n, const tsm_cp *text, int m);
int tsm_prefix_cost(const tsm_cp *pattern, int n, const tsm_cp *text, int m);
/* The heard slice as [*from, *to) offsets into heard; empty when *from == *to. */
void tsm_heard_slice(const tsm_skel *h, int n_heard, int prev_last, int end, int *from, int *to);
tsm_grade tsm_align_compare(const tsm_cp *expected, int n_expected, const tsm_cp *heard, int n_heard,
                            const tsm_skel *e, const tsm_skel *h, const int *land, int lo, int hi);

/* ---- tsm_session.c: TrackedSession ----------------------------------------------------- */

typedef enum {                 /* Kotlin's WordMatchStatus, in its order */
    TSM_WORD_PENDING,
    TSM_WORD_CURRENT,
    TSM_WORD_CORRECT,
    TSM_WORD_HARAKAT,
    TSM_WORD_WRONG,
} tsm_word_status;

typedef struct {
    tsm_word_status status;
    bool excluded;             /* before where a session started, mid-ayah */
    bool ta_end;               /* tsm_text_ends_in_ta_marbuta(the word's mushaf text) */
    tsm_cp *spoken;            /* what was heard instead, readable Arabic; owned */
    int spoken_len;
} tsm_word;

typedef struct {
    int number;                /* ayah number */
    bool complete;
    tsm_word *words;
    int n_words;
} tsm_ayah;

/* A mutable working copy of a session's ayahs. Fields may be read and written directly;
 * set spoken text with tsm_word_set_spoken. */
typedef struct {
    tsm_ayah *ayahs;
    int n;
} tsm_session;

typedef struct {
    int ayah_idx, word_idx;
} tsm_word_ref;

tsm_session *tsm_session_new(void);
/* Appends an ayah of n_words PENDING words and returns its index. */
int tsm_session_add_ayah(tsm_session *s, int number, int n_words);
/* TrackedSession.ayahs: ayat from..to of sura, one word per cut of the table row (an ayah
 * without a row is left out), cursor on the very first word. */
tsm_session *tsm_session_of(tsm_spans_fn spans, void *ctx, int sura, int from_ayah, int to_ayah);
tsm_session *tsm_session_copy(const tsm_session *s);
void tsm_session_free(tsm_session *s);
void tsm_word_set_spoken(tsm_word *w, const tsm_cp *spoken, int n);

int tsm_ayah_cursor_index(const tsm_ayah *a);          /* first CURRENT word, or -1 */
int tsm_ayah_first_unjudged_index(const tsm_ayah *a);  /* first PENDING or CURRENT, or -1 */

bool tsm_session_all_complete(const tsm_session *s);
int tsm_session_first_incomplete_index(const tsm_session *s);       /* or -1 */
bool tsm_session_find_cursor(const tsm_session *s, tsm_word_ref *out);
int tsm_session_current_ayah_index(const tsm_session *s);
void tsm_session_mark(tsm_session *s, tsm_word_ref ref, const tsm_cp *spoken, int n, tsm_word_status status);
void tsm_session_exclude(tsm_session *s, tsm_word_ref ref);
void tsm_session_advance_cursor_after(tsm_session *s, tsm_word_ref ref);
void tsm_session_seed_cursor(tsm_session *s, int ayah_idx);
void tsm_session_complete_crossed_ayahs(tsm_session *s, int from_ayah, int to_ayah);
/* These three write up to span (window: span + 1) refs to out and return how many. */
int tsm_session_refs_before(const tsm_session *s, tsm_word_ref cursor, int span, tsm_word_ref *out);
int tsm_session_refs_after(const tsm_session *s, tsm_word_ref ref, int span, tsm_word_ref *out);
int tsm_session_window(const tsm_session *s, tsm_word_ref ref, int span, tsm_word_ref *out);

/* ---- tsm_lane.c: TasmeePhonemeLane ----------------------------------------------------- */

typedef enum {                 /* Kotlin's Outcome, in its order */
    TSM_OUTCOME_NOT_APPLICABLE,
    TSM_OUTCOME_UNCHANGED,     /* handled, nothing on the page changed (empty, or noise) */
    TSM_OUTCOME_GRADED,        /* verdicts were written into the session */
} tsm_outcome;

typedef struct tsm_lane tsm_lane;

/* level 0 = debug (Tasmee.debugLogging lines, tag "Tasmee"), 1 = warning. line is UTF-8. */
typedef void (*tsm_log_fn)(void *ctx, int level, const char *line);

tsm_lane *tsm_lane_new(tsm_spans_fn spans, void *spans_ctx);
void tsm_lane_free(tsm_lane *lane);
/* Whether the lane grades at all; NULL (the default) means always. */
void tsm_lane_set_available(tsm_lane *lane, bool (*available)(void *ctx), void *ctx);
/* Warnings always go to log; the debug lines only while debug is true. NULL turns both off. */
void tsm_lane_set_log(tsm_lane *lane, tsm_log_fn log, void *ctx, bool debug);
/* The mic stopped, or a new session began: nothing heard before carries over. */
void tsm_lane_reset(tsm_lane *lane);
tsm_outcome tsm_lane_judge(tsm_lane *lane, tsm_session *session, int sura, const tsm_cp *full_text, int n,
                           bool is_final, bool judge_tail);

/* ---- tsm_locator.c: TasmeeAyahLocator, and the text side of TasmeeAutoDetector --------- */

typedef struct {
    int sura, ayah;
    const tsm_cp *phonemes;
    int n;
    const int *cuts;
    int n_cuts;
} tsm_locator_row;

typedef struct tsm_locator tsm_locator;

/* Rows in mushaf order; copied. */
tsm_locator *tsm_locator_new(const tsm_locator_row *rows, int n);
/* TasmeeAyahLocator.get: suras 1..114, each from ayah 1 up to the first one missing. */
tsm_locator *tsm_locator_from_table(const tsm_table *t);
void tsm_locator_free(tsm_locator *loc);
int tsm_locator_size(const tsm_locator *loc);   /* skeleton length of the whole mushaf */

typedef enum {
    TSM_LOCATE_FOUND,
    TSM_LOCATE_LISTENING,      /* not enough heard yet; ask again with more */
    TSM_LOCATE_AMBIGUOUS,      /* fits closely in more than one place */
    TSM_LOCATE_GAVE_UP,        /* heard as much as is ever searched */
} tsm_locate_kind;

typedef struct {
    tsm_locate_kind kind;
    /* FOUND only: word (0-based) of sura:ayah, and the index in the whitespace-free heard
     * text at which the recitation begins. */
    int sura, ayah, word, heard_start;
} tsm_locate_result;

/* Search with everything heard so far (whitespace ignored). Run it off the main thread. */
tsm_locate_result tsm_locator_locate(tsm_locator *loc, const tsm_cp *heard, int n);

/* أعوذ بالله من الشيطان الرجيم in the phoneme script. */
extern const tsm_cp TSM_ISTIADHA[];
extern const int TSM_ISTIADHA_LEN;

/* What TasmeeAutoDetector has heard: all closed segments plus the open one. Zero-initialise. */
typedef struct {
    tsm_buf closed, open;
} tsm_heard;

void tsm_heard_free(tsm_heard *h);
void tsm_heard_reset(tsm_heard *h);
void tsm_heard_partial(tsm_heard *h, const tsm_cp *text, int n);
void tsm_heard_final(tsm_heard *h, const tsm_cp *text, int n);
/* closed + open, appended to out. */
void tsm_heard_text(const tsm_heard *h, tsm_buf *out);

/* What a session started from a detection is handed. Pointers are into the tsm_heard. */
typedef struct {
    const tsm_cp *final;       /* closed text to grade at once; NULL when there is none */
    int final_len;
    const tsm_cp *partial;     /* the open segment */
    int partial_len;
    int drop_prefix;           /* leading code points of partial that came before the recitation */
} tsm_handoff;

tsm_handoff tsm_heard_handoff(const tsm_heard *h, int heard_start);

#ifdef __cplusplus
}
#endif

#endif
