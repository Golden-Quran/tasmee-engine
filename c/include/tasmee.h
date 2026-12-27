/*
 * Tasmee: offline checking of Quran recitation. One library, two halves:
 *
 *   recognition  16 kHz PCM in, the reciter's phonemes out (tsm_model, tsm_engine);
 *   grading      phonemes against the expected text of an ayah, a verdict per mushaf word
 *                (tsm_table, tsm_session, tsm_lane, tsm_matcher_grade, tsm_locator);
 *
 * and tsm_checker, which joins the two for one passage.
 *
 *     tsm_model *model = tsm_model_load("model.tsm", NULL);
 *     tsm_engine *engine = tsm_engine_new(model);
 *     tsm_table *table = tsm_table_parse(json, bytes);            // word_spans.json
 *     tsm_session *session = tsm_session_of(tsm_table_spans, table, 1, 1, 7);
 *     tsm_lane *lane = tsm_lane_new(tsm_table_spans, table);
 *     while (more audio) {
 *         tsm_engine_feed(engine, pcm, 1600);                     // 100 ms
 *         tsm_event ev;
 *         while (tsm_engine_poll(engine, &ev))
 *             if (ev.kind == TSM_EVENT_PARTIAL || ev.kind == TSM_EVENT_FINAL)
 *                 tsm_lane_judge(lane, session, 1, ev.text, ev.n, ev.kind == TSM_EVENT_FINAL, false);
 *     }
 *     tsm_engine_end(engine);                                     // then poll the last final
 *
 * (A real checker grades partials on a copy of the session and keeps only what a final
 * wrote, as tsm_checker below does, and TasmeeChecker in the Kotlin and Swift wrappers.)
 *
 * Strings are Unicode code points (tsm_cp), pointer + length, never bytes and never
 * NUL-terminated; tsm_utf8_decode / tsm_utf8_encode convert. Every offset (cuts,
 * heard_start, drop_prefix, ...) counts code points. Every character the grader meets is in
 * the BMP, so these equal UTF-16 offsets.
 *
 * Threads. There is no global state. A loaded tsm_model and a parsed tsm_table are read-only
 * and may be shared by any number of threads. Every other object (engine, lane, session,
 * locator, heard buffer) is for one thread at a time: either keep each on one thread or
 * lock around it. Nothing here starts a thread, reads a microphone or waits.
 *
 * Memory. The grader aborts when malloc fails (ponytail: tsm_xalloc; its largest blocks are
 * one alignment matrix, a few MB at most, and the locator's rows, 4 x 1.2 MB for the whole
 * mushaf), and so does the engine for its own small buffers (the event queue, the text of a
 * take, twenty seconds of audio). Loading a model and creating an engine return NULL, and
 * the recognizer running out of memory in the middle of a take is an "engine-crashed" event.
 */
#ifndef TASMEE_H
#define TASMEE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TSM_VERSION "0.8.1"

/*
 * Linkage. Nothing to define when the sources are compiled into the program or linked as a
 * static library. For a shared library (c/CMakeLists.txt: TASMEE_BUILD_SHARED) define
 * TSM_SHARED when building it and when using it, and TSM_BUILD while building it: the public
 * functions below are then exported and everything else stays inside.
 */
#if defined(TSM_SHARED) && defined(_WIN32)
#if defined(TSM_BUILD)
#define TSM_API __declspec(dllexport)
#else
#define TSM_API __declspec(dllimport)
#endif
#elif defined(TSM_SHARED) && (defined(__GNUC__) || defined(__clang__))
#define TSM_API __attribute__((visibility("default")))
#else
#define TSM_API
#endif

/* TSM_VERSION, as the library that is running was built with. */
TSM_API const char *tsm_version(void);
/* The kernels the engine runs on this CPU: "portable", "sse2", "avx2", "avx2-vnni", "neon",
 * "neon-dotprod" or "simd128". Every one gives the same results; this is for a log line. */
TSM_API const char *tsm_kernels(void);

typedef uint32_t tsm_cp;

/* ---- tsm_str.c: code-point strings ---------------------------------------------------- */

TSM_API void *tsm_xalloc(size_t bytes);                 /* malloc or abort; bytes == 0 is fine */
TSM_API void *tsm_xrealloc(void *p, size_t bytes);

/* A growable string. Zero-initialise ({0}); free with tsm_buf_free. */
typedef struct {
    tsm_cp *p;
    int n, cap;
} tsm_buf;

TSM_API void tsm_buf_free(tsm_buf *b);
TSM_API void tsm_buf_push(tsm_buf *b, tsm_cp c);
TSM_API void tsm_buf_append(tsm_buf *b, const tsm_cp *s, int n);
TSM_API void tsm_buf_set(tsm_buf *b, const tsm_cp *s, int n);        /* s may point into b */

TSM_API tsm_cp *tsm_cp_dup(const tsm_cp *s, int n);                   /* never NULL */
TSM_API bool tsm_cp_eq(const tsm_cp *a, int an, const tsm_cp *b, int bn);

/* Appends the code points of UTF-8 text to out; a malformed byte becomes U+FFFD. */
TSM_API void tsm_utf8_decode(const char *s, size_t bytes, tsm_buf *out);
/* A malloc'd, NUL-terminated UTF-8 copy; *bytes (may be NULL) gets its length. */
TSM_API char *tsm_utf8_encode(const tsm_cp *s, int n, size_t *bytes);

/*
 * Kotlin's Char.isWhitespace() on the JVM (Character.isWhitespace || isSpaceChar):
 * U+0009..000D, U+001C..001F, U+0020, U+00A0, U+1680, U+2000..200A, U+2028, U+2029,
 * U+202F, U+205F, U+3000.
 */
TSM_API bool tsm_is_whitespace(tsm_cp c);
/* Appends s without its whitespace. */
TSM_API void tsm_strip_whitespace(const tsm_cp *s, int n, tsm_buf *out);

/* ---- tsm_model.c: the recognition model ----------------------------------------------- */

typedef struct tsm_model tsm_model;

/*
 * A model over `bytes` of memory holding a model.tsm (written by tools/convert_model.py).
 * With copy = 0 the memory is used in place, must outlive the model and must start at a
 * multiple of 4 (malloc, mmap and every platform's byte buffers do). Everything a kernel
 * will index is checked here, so a damaged file fails to load instead of misbehaving later.
 * NULL on any problem; *error, if given, then points at a static description.
 */
TSM_API tsm_model *tsm_model_from_memory(const void *data, size_t bytes, int copy, const char **error);
/* The same, taking ownership of a malloc'd buffer with no copy (freed on failure and by tsm_model_free). */
TSM_API tsm_model *tsm_model_adopt(void *data, size_t bytes, const char **error);
/* The same from a file, read whole. The path is UTF-8, on Windows too. */
TSM_API tsm_model *tsm_model_load(const char *path, const char **error);
TSM_API void tsm_model_free(tsm_model *model);

/* ---- tsm_engine.c: TasmeeEngine without the microphone and the threads ----------------- */

/*
 * The recognizer and its take rules. Audio is 16 kHz mono, -1..1. A take opens on the first
 * chunk fed and ends after about a second of quiet following text once the model has
 * also stopped emitting phonemes. Its text then arrives as a final. While the take is
 * open every change arrives as a cumulative partial in the span table's phoneme script.
 */
typedef struct tsm_engine tsm_engine;

typedef enum {
    TSM_EVENT_PARTIAL,         /* text: the open take so far */
    TSM_EVENT_FINAL,           /* text: a finished take, or the part an ayah reset cut off */
    TSM_EVENT_LEVEL,           /* level 0..1 and whether the gate hears a voice */
    TSM_EVENT_ERROR,           /* reason: "mic-silent" (ten seconds of near-silence from the
                                  start: a capture problem) or "engine-crashed" (out of memory) */
} tsm_event_kind;

typedef struct {
    tsm_event_kind kind;
    const tsm_cp *text;        /* PARTIAL, FINAL */
    int n;
    float level;               /* LEVEL */
    bool speech;
    const char *reason;        /* ERROR; a static string */
} tsm_event;

/* Whether the reciter stopped on a qalqalah letter with no qalqalah, by the loudness alone: the
 * voice fades and no release follows the closure. The engine asks the encoder instead
 * (tsm_qalqalah.h) and no longer calls this: it marked 29% of the correct stops of 384 ordinary
 * readers of Al-Ikhlas and one studio ق in five. pcm is 16 kHz audio and at the letter's token time in seconds
 * from pcm[0], as tsm_recognizer_times gives it. False where it cannot be told. */
TSM_API bool tsm_qalqalah_missing(const float *pcm, size_t n, double at);

/* The model must outlive the engine. NULL when out of memory. */
TSM_API tsm_engine *tsm_engine_new(const tsm_model *model);
TSM_API void tsm_engine_free(tsm_engine *engine);

/*
 * One chunk of audio. The engine counts its rules in chunks of 100 ms, as a microphone
 * delivers them: feed 1600 samples a call (the last chunk of a file may be shorter).
 * Whatever this leads to waits in the queue for tsm_engine_poll.
 */
TSM_API void tsm_engine_feed(tsm_engine *engine, const float *samples, size_t n);
/* The same from PCM16. */
TSM_API void tsm_engine_feed_pcm16(tsm_engine *engine, const int16_t *samples, size_t n);
/* The audio source closed: the open take, if any, is padded, finished and queued as a final. */
TSM_API void tsm_engine_end(tsm_engine *engine);
/*
 * The reciter moved on to the next ayah: what was said up to the latest pause between two
 * consonants becomes a final as soon as such a pause is heard, and the take goes on after it.
 */
TSM_API void tsm_engine_reset_ayah(tsm_engine *engine);
/*
 * The next queued event, oldest first; false when there is none. Its text stays valid
 * until the next feed, end or free on this engine.
 */
TSM_API bool tsm_engine_poll(tsm_engine *engine, tsm_event *out);

/* The mic rules as plain decisions (TasmeeStreamingPolicy). */
TSM_API int tsm_policy_chunk_samples(int rate);                                   /* 100 ms */
TSM_API bool tsm_policy_report_due(int64_t fed, int64_t last_report, int rate);   /* every 5 s */
TSM_API bool tsm_policy_mic_looks_silent(float session_peak);                     /* peak < 0.005 */
TSM_API bool tsm_policy_silent_long_enough(int64_t fed, int rate);                /* 10 s of it */
/* max(count, 0) PCM16 samples into out as -1..1. */
TSM_API void tsm_policy_pcm16_to_float(const int16_t *in, int count, float *out);

/* ---- tsm_script.c: TasmeeScript -------------------------------------------------------- */

/* The model's tokens (one code point each) appended to out in the span table's script. */
TSM_API void tsm_script_convert(const tsm_cp *tokens, int n, tsm_buf *out);
/* How long each token was held: the time from the token before it to the token after it
 * (times as tsm_recognizer_times gives them), in the take's own short syllables: a letter, a
 * short vowel, the next letter when it is not doubled; the median of them all. A shadda or
 * ghunnah sign is measured with its letter: from the token before the letter. A natural madd
 * comes out near 1.3, a madd of four counts near 3.5, of six near 6.5. 0 where it cannot be
 * told: the last token, one measured from the first TSM_HOLD_LEAD tokens (a take's first
 * tokens come late), and every token of a take with fewer than TSM_HOLD_MIN_SYLLABLES. */
#define TSM_HOLD_MIN_SYLLABLES 4
#define TSM_HOLD_LEAD 4
TSM_API void tsm_script_hold(const tsm_cp *tokens, const float *times, int n, float *hold);
/* tsm_script_convert for a take with its times: a free, muttasil or lazim madd held for less
 * than TSM_HOLD_SHORT is written as a run of three. What the engine's finals are; its partials
 * are tsm_script_convert, since the pace is not known until the take is whole. */
#define TSM_HOLD_SHORT 1.5f
/* And a doubled noon or meem after a short vowel held for less than this is followed by
 * TSM_NO_GHUNNAH: said with no ghunnah. The sign is no letter and no vowel to the grader. */
#define TSM_HOLD_GHUNNAH 1.3f
#define TSM_NO_GHUNNAH 0x06E1
/* tsm_script_convert_held with what the recognizer made of each noon and meem (one float a
 * token: below 0, said with no ghunnah; NULL for none): TSM_NO_GHUNNAH then also follows such a
 * doubled noon or meem, however long it was held, and such a hidden noon (ikhfa). What the
 * engine's finals are. */
TSM_API void tsm_script_convert_heard(const tsm_cp *tokens, const float *times, const float *nasal, int n, tsm_buf *out);
/* And a final that ends where the reciter stopped, on ق ط ب ج or د, is followed by
 * TSM_NO_QALQALAH when the encoder's rows around the letter say it was not released
 * (tsm_qalqalah.h; never with a model those weights do not belong to).
 * No letter and no vowel to the grader either. */
#define TSM_NO_QALQALAH 0x06E0
/* And a final whose take began in quiet starts with TSM_HEAD_HEARD: the model had the room
 * to start from, so the first sound said is the first it wrote. One that began on the voice,
 * or was cut from a stream that ran on, has none: of those the model may lose the first
 * sound (a وَ or فَ before the first word goes first). To the grader no letter and no vowel:
 * only after it is a first word that lacks its وَ or فَ held against the reciter. */
#define TSM_HEAD_HEARD 0x06DF
TSM_API void tsm_script_convert_held(const tsm_cp *tokens, const float *times, int n, tsm_buf *out);
/* A letter or a hidden nasal: where an ayah-reset cut between two tokens may fall. */
TSM_API bool tsm_script_is_consonant(const tsm_cp *token, int n);

/* ---- tsm_text.c: TasmeePhonemeText ----------------------------------------------------- */

/* Phoneme script as Arabic a reciter can read, appended to out. */
TSM_API void tsm_text_readable(const tsm_cp *phonemes, int n, tsm_buf *out);
/* Whether the last Arabic letter (U+0621..U+064A) of a word's mushaf text is a ta marbuta:
 * what the lane reads from a word's display text (tsm_word.ta_end). */
TSM_API bool tsm_text_ends_in_ta_marbuta(const tsm_cp *text, int n);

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

/* The model's tokens for a row, one code point each, appended to out: tsm_script_convert the
 * other way. The script does not keep whether a doubled waw or ya has a ghunnah; this takes
 * one that begins a word as having it, which is right for 97 in 100. */
TSM_API void tsm_script_tokens(const tsm_span *row, tsm_buf *out);

/*
 * What the reciter is expected to say from here: the rows of the ayah they are on and its
 * neighbours, in order (the ayah before, the ayah, the two after it are enough; call it again
 * when they move on to another ayah). The engine then reads each take against it: where the
 * model's own scores make the expected letters nearly as likely as the ones it wrote, the
 * partials and finals have the expected ones, and where they do not, what it wrote stands. A
 * letter truly said for another, a word said for another or left out, and every difference of
 * tajweed alone are written as heard. Nothing is expected until this is called; n = 0 turns
 * it off again. On the thread that feeds the engine. The rows are copied.
 */
TSM_API void tsm_engine_expect(tsm_engine *engine, const tsm_span *rows, int n);

/* Parses word_spans.json ({"1:2": {"p": "...", "cuts": [8,17,22,36]}, ...}); NULL if malformed. */
TSM_API tsm_table *tsm_table_parse(const char *json, size_t bytes);
TSM_API void tsm_table_free(tsm_table *t);
TSM_API int tsm_table_size(const tsm_table *t);
TSM_API bool tsm_table_get(const tsm_table *t, int sura, int ayah, tsm_span *out);
/* Row i in (sura, ayah) order. */
TSM_API void tsm_table_row(const tsm_table *t, int i, int *sura, int *ayah, tsm_span *out);
/* A tsm_spans_fn over a table: pass the table as ctx. */
TSM_API bool tsm_table_spans(void *table, int sura, int ayah, tsm_span *out);

/* ---- tsm_align.c + tsm_matcher.c: TasmeePhonemeMatcher --------------------------------- */

typedef enum {                 /* Kotlin's Grade, in its order */
    TSM_GRADE_CORRECT,
    TSM_GRADE_HARAKAT,         /* right consonants, and a mistake a tsm_reason names */
    TSM_GRADE_MADD,            /* madd length differs: informational */
    TSM_GRADE_WRONG,
    TSM_GRADE_SKIPPED,
    TSM_GRADE_PENDING,
} tsm_grade;

TSM_API const char *tsm_grade_name(tsm_grade g);        /* "CORRECT", ... */

/* Why a word is HARAKAT; TSM_REASON_NONE for every other verdict. The first that holds: a
 * wrong short vowel shows in what was heard, the others do not. */
typedef enum {
    TSM_REASON_NONE,
    TSM_REASON_VOWEL,          /* a wrong short vowel */
    TSM_REASON_MADD,           /* a madd not said, or a muttasil or lazim madd cut short */
    TSM_REASON_GHUNNAH,        /* a doubled noon or meem, or a hidden noon (ikhfa), said with no ghunnah */
    TSM_REASON_QALQALAH,       /* a stop on ق ط ب ج د said with no qalqalah */
} tsm_reason;

/* One graded word. expected is result->expected[exp_from, exp_to), heard is
 * result->heard[heard_from, heard_to). */
typedef struct {
    int word_index;
    tsm_grade grade;
    tsm_reason reason;
    int exp_from, exp_to;
    int heard_from, heard_to;
    bool end_heard;            /* the word's last consonant was heard */
    bool replaced;             /* PENDING at the end of a final, and what was heard there is not the word's beginning */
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
TSM_API tsm_ayah_result *tsm_matcher_grade(const tsm_cp *expected, int n_expected, const int *cuts, int n_cuts,
                                   const tsm_cp *heard, int n_heard, bool complete,
                                   const tsm_cp *before, int n_before);
TSM_API void tsm_ayah_result_free(tsm_ayah_result *r);

TSM_API bool tsm_result_anchored(const tsm_ayah_result *r);
TSM_API bool tsm_result_anchored_with_remainder(const tsm_ayah_result *r);
TSM_API bool tsm_result_strong_anchor(const tsm_ayah_result *r);
TSM_API bool tsm_result_finished(const tsm_ayah_result *r);
TSM_API bool tsm_result_starts_at_first_word(const tsm_ayah_result *r);
TSM_API int tsm_result_judged_words(const tsm_ayah_result *r);

/* The consonant skeleton of s and, for each kept code point, its index in s. */
typedef struct {
    tsm_cp *s;
    int *idx;
    int n;
} tsm_skel;

TSM_API tsm_skel tsm_skeleton(const tsm_cp *s, int n);
TSM_API void tsm_skel_free(tsm_skel *k);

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
    tsm_reason reason;         /* of a HARAKAT word, as the lane wrote it */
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

TSM_API tsm_session *tsm_session_new(void);
/* Appends an ayah of n_words PENDING words and returns its index. The ayahs array may
 * move: read s->ayahs again after this call. */
TSM_API int tsm_session_add_ayah(tsm_session *s, int number, int n_words);
/* TrackedSession.ayahs: ayat from..to of sura, one word per cut of the table row (an ayah
 * without a row is left out), cursor on the very first word. Numbers outside
 * 1..TSM_LONGEST_SURA are not looked up. */
#define TSM_LONGEST_SURA 286
TSM_API tsm_session *tsm_session_of(tsm_spans_fn spans, void *ctx, int sura, int from_ayah, int to_ayah);
TSM_API tsm_session *tsm_session_copy(const tsm_session *s);
TSM_API void tsm_session_free(tsm_session *s);
TSM_API void tsm_word_set_spoken(tsm_word *w, const tsm_cp *spoken, int n);

TSM_API int tsm_ayah_cursor_index(const tsm_ayah *a);          /* first CURRENT word, or -1 */
TSM_API int tsm_ayah_first_unjudged_index(const tsm_ayah *a);  /* first PENDING or CURRENT, or -1 */

TSM_API bool tsm_session_all_complete(const tsm_session *s);
TSM_API int tsm_session_first_incomplete_index(const tsm_session *s);       /* or -1 */
TSM_API bool tsm_session_find_cursor(const tsm_session *s, tsm_word_ref *out);
TSM_API int tsm_session_current_ayah_index(const tsm_session *s);
TSM_API void tsm_session_mark(tsm_session *s, tsm_word_ref ref, const tsm_cp *spoken, int n, tsm_word_status status);
TSM_API void tsm_session_exclude(tsm_session *s, tsm_word_ref ref);
TSM_API void tsm_session_advance_cursor_after(tsm_session *s, tsm_word_ref ref);
TSM_API void tsm_session_seed_cursor(tsm_session *s, int ayah_idx);
TSM_API void tsm_session_complete_crossed_ayahs(tsm_session *s, int from_ayah, int to_ayah);
/* These three write up to span (window: span + 1) refs to out and return how many. */
TSM_API int tsm_session_refs_before(const tsm_session *s, tsm_word_ref cursor, int span, tsm_word_ref *out);
TSM_API int tsm_session_refs_after(const tsm_session *s, tsm_word_ref ref, int span, tsm_word_ref *out);
TSM_API int tsm_session_window(const tsm_session *s, tsm_word_ref ref, int span, tsm_word_ref *out);

/* ---- tsm_lane.c: TasmeePhonemeLane ----------------------------------------------------- */

typedef enum {                 /* Kotlin's Outcome, in its order */
    TSM_OUTCOME_NOT_APPLICABLE,
    TSM_OUTCOME_UNCHANGED,     /* handled, nothing on the page changed (empty, or noise) */
    TSM_OUTCOME_GRADED,        /* verdicts were written into the session */
} tsm_outcome;

typedef struct tsm_lane tsm_lane;

/* level 0 = debug (Tasmee.debugLogging lines, tag "Tasmee"), 1 = warning. line is UTF-8. */
typedef void (*tsm_log_fn)(void *ctx, int level, const char *line);

TSM_API tsm_lane *tsm_lane_new(tsm_spans_fn spans, void *spans_ctx);
TSM_API void tsm_lane_free(tsm_lane *lane);
/* Whether the lane grades at all; NULL (the default) means always. */
TSM_API void tsm_lane_set_available(tsm_lane *lane, bool (*available)(void *ctx), void *ctx);
/* Warnings always go to log; the debug lines only while debug is true. NULL turns both off. */
TSM_API void tsm_lane_set_log(tsm_lane *lane, tsm_log_fn log, void *ctx, bool debug);
/* The mic stopped, or a new session began: nothing heard before carries over. */
TSM_API void tsm_lane_reset(tsm_lane *lane);
TSM_API tsm_outcome tsm_lane_judge(tsm_lane *lane, tsm_session *session, int sura, const tsm_cp *full_text, int n,
                           bool is_final, bool judge_tail);
/* What the last final could not settle and the next segment will lead with. A wrapper that
 * keeps no lane between calls carries it across with these two. */
TSM_API const tsm_cp *tsm_lane_carry(const tsm_lane *lane, int *n);
TSM_API void tsm_lane_set_carry(tsm_lane *lane, const tsm_cp *carry, int n);
/* What the last partial of the take showed, which the next partial may not take back (a
 * partial that marks a word shown as read is UNCHANGED, and the session it was given is
 * then not to be shown). Opaque numbers, for the same kind of wrapper. */
TSM_API const int *tsm_lane_shown(const tsm_lane *lane, int *n);
TSM_API void tsm_lane_set_shown(tsm_lane *lane, const int *shown, int n);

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
TSM_API tsm_locator *tsm_locator_new(const tsm_locator_row *rows, int n);
/* TasmeeAyahLocator.get: suras 1..114, each from ayah 1 up to the first one missing. */
TSM_API tsm_locator *tsm_locator_from_table(const tsm_table *t);
TSM_API void tsm_locator_free(tsm_locator *loc);
TSM_API int tsm_locator_size(const tsm_locator *loc);   /* skeleton length of the whole mushaf */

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
TSM_API tsm_locate_result tsm_locator_locate(tsm_locator *loc, const tsm_cp *heard, int n);

/* أعوذ بالله من الشيطان الرجيم in the phoneme script. */
TSM_API extern const tsm_cp TSM_ISTIADHA[];
TSM_API extern const int TSM_ISTIADHA_LEN;

/* What TasmeeAutoDetector has heard: all closed segments plus the open one. Zero-initialise. */
typedef struct {
    tsm_buf closed, open;
} tsm_heard;

TSM_API void tsm_heard_free(tsm_heard *h);
TSM_API void tsm_heard_reset(tsm_heard *h);
TSM_API void tsm_heard_partial(tsm_heard *h, const tsm_cp *text, int n);
TSM_API void tsm_heard_final(tsm_heard *h, const tsm_cp *text, int n);
/* closed + open, appended to out. */
TSM_API void tsm_heard_text(const tsm_heard *h, tsm_buf *out);

/* What a session started from a detection is handed. Pointers are into the tsm_heard. */
typedef struct {
    const tsm_cp *final;       /* closed text to grade at once; NULL when there is none */
    int final_len;
    const tsm_cp *partial;     /* the open segment */
    int partial_len;
    int drop_prefix;           /* leading code points of partial that came before the recitation */
} tsm_handoff;

TSM_API tsm_handoff tsm_heard_handoff(const tsm_heard *h, int heard_start);

/* ---- tsm_checker.c: TasmeeChecker without the microphone and the timer ------------------ */

/*
 * The whole checker for one passage: an engine listening, a lane grading and what joins them
 * (a hypothesis is graded on a copy of the session and only a final is kept, a partial that
 * stays unchanged for 0.4 s of audio has its tail judged, the take is cut where the reciter
 * moves on to the next ayah, and the session completes on the final of its last take). Passive
 * like the engine: one thread feeds it and reads the session after each call.
 *
 *     tsm_checker *c = tsm_checker_new(model, table, 1, 1, 7);
 *     while (more audio && !tsm_checker_done(c))
 *         if (tsm_checker_feed(c, pcm, n)) show(tsm_checker_session(c));
 *     tsm_checker_end(c);
 */
typedef struct tsm_checker tsm_checker;

/* Ayat first..last of sura; last <= 0 means up to the end of the sura. The model and the table
 * must outlive the checker. model may be NULL for a checker that only hears text
 * (tsm_checker_hear). NULL when the table has none of the ayat. */
TSM_API tsm_checker *tsm_checker_new(const tsm_model *model, const tsm_table *table, int sura, int first, int last);
TSM_API void tsm_checker_free(tsm_checker *c);
/* The mushaf text of an ayah's last word, before any audio: the grader reads it only to know
 * that the word ends in a ta marbuta, which is stopped on with a ha. Optional. */
TSM_API void tsm_checker_set_last_word(tsm_checker *c, int ayah_idx, const tsm_cp *mushaf_text, int n);

/* Audio as it arrives, any amount (16 kHz mono; the engine is given it 100 ms at a time). Each
 * of these four returns whether the session changed. A whole recording needs a second of
 * silence fed first: one cut right at the first sound gives the voice gate no room noise to
 * measure, as a microphone always does. */
TSM_API bool tsm_checker_feed(tsm_checker *c, const float *samples, size_t n);
TSM_API bool tsm_checker_feed_pcm16(tsm_checker *c, const int16_t *samples, size_t n);
/* The audio is over: the open take is finished and judged. Audio fed after this is a new
 * microphone session going on with the same passage (the apps' stop() and start()). */
TSM_API bool tsm_checker_end(tsm_checker *c);
/* A transcript in the phoneme script (a partial or a final) in place of audio. */
TSM_API bool tsm_checker_hear(tsm_checker *c, const tsm_cp *phonemes, int n, bool final);

/* The session as it stands; valid until the next call that feeds, ends, hears or frees. */
TSM_API const tsm_session *tsm_checker_session(const tsm_checker *c);
/* Every ayah is complete: nothing fed after this is heard. */
TSM_API bool tsm_checker_done(const tsm_checker *c);
TSM_API int tsm_checker_sura(const tsm_checker *c);
/* The index, in the session, of the ayah the reciter is on. */
TSM_API int tsm_checker_current_ayah(const tsm_checker *c);
/* NULL, "mic-silent" (ten seconds of near-silence from the start: a capture problem) or
 * "engine-crashed" (out of memory: the checker hears nothing more). */
TSM_API const char *tsm_checker_error(const tsm_checker *c);
/* The latest level 0..1 and, in *speech (may be NULL), whether the gate hears a voice. */
TSM_API float tsm_checker_level(const tsm_checker *c, bool *speech);
/* A word as the span table writes it, readable Arabic; NULL and 0 outside the session. */
TSM_API const tsm_cp *tsm_checker_expected(const tsm_checker *c, int ayah_idx, int word_idx, int *n);

/* ---- tsm_audio.c: resampling, PCM16 and WAV helpers ----------------------------------- */

/*
 * Streaming Blackman-windowed sinc resampler: converts mono float audio from any positive
 * sample rate to another (typically to 16000 Hz) with zero group delay and >80 dB stopband
 * rejection. When from_rate == to_rate it acts as a zero-latency passthrough.
 */
typedef struct tsm_resampler tsm_resampler;

/* NULL on non-positive rates, extreme ratios, or out of memory. */
TSM_API tsm_resampler *tsm_resampler_new(int from_rate, int to_rate);
TSM_API void tsm_resampler_free(tsm_resampler *r);
/* Discards queued audio and resets to the initial silence history. */
TSM_API void tsm_resampler_reset(tsm_resampler *r);
/* Exact output sample count a process(r, ..., in_n, ...) or flush() call can produce. */
TSM_API size_t tsm_resampler_out_max(const tsm_resampler *r, size_t in_n);
TSM_API size_t tsm_resampler_flush_max(const tsm_resampler *r);
/* Appends in_n samples and writes up to out_cap resampled samples; returns how many were
 * written. Pass out_cap >= tsm_resampler_out_max(r, in_n) to drain everything at once, or
 * call again with in_n = 0 to drain remaining output. */
TSM_API size_t tsm_resampler_process(tsm_resampler *r, const float *in, size_t in_n, float *out, size_t out_cap);
/* Feeds the trailing half-kernel of silence and drains up to out_cap final samples. */
TSM_API size_t tsm_resampler_flush(tsm_resampler *r, float *out, size_t out_cap);

/* Clamps -1..1 floats (NaN to 0) to signed PCM16 (-32767..32767). */
TSM_API void tsm_float_to_pcm16(const float *in, size_t n, int16_t *out);
/* The same written as little-endian bytes (2 * n bytes), ready for a WAV body or file. */
TSM_API void tsm_float_to_pcm16_le(const float *in, size_t n, uint8_t *out);
/* Writes a 44-byte RIFF/WAVE header for mono 16-bit PCM at sample_rate Hz. */
TSM_API void tsm_wav_header(uint8_t header[44], int sample_rate, uint32_t data_bytes);
/* Parses a RIFF/WAVE PCM buffer (skipping extra chunks). Any output pointer may be NULL. */
TSM_API bool tsm_wav_parse(const uint8_t *data, size_t bytes, int *sample_rate, int *channels, int *bits,
                           size_t *data_offset, size_t *data_bytes);

#ifdef __cplusplus
}
#endif

#endif
