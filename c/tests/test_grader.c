/*
 * The grader's tests. Run from the repository root:
 *
 *   1. The public Kotlin tests, ported: TasmeeScriptTest, TasmeePhonemeTextTest and
 *      TasmeeAyahLocatorTest (its two whole-mushaf tests only when TASMEE_SPANS is set, as
 *      in Kotlin; they take java.util.Random's numbers so the samples are the same).
 *   2. c/tests/fixtures/grader_vectors.txt replayed: inputs built from our own span table,
 *      outputs written by the v0.1 Kotlin grader. The format is documented in
 *      android/tasmee/src/test/java/org/goldenquran/tasmee/TasmeeGraderVectorsTest.kt, which
 *      replays the same file through the Kotlin API.
 *   3. A few checks of what neither covers: UTF-8, the table reader, the lane's switches.
 */
#include "tsm_grader.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SPANS_PATH "Sources/TasmeeEngine/Resources/tasmee/word_spans.json"
#define PHONEMES_PATH "Tests/fixtures/phonemes.txt"
#define VECTORS_PATH "c/tests/fixtures/grader_vectors.txt"

static int failures = 0;
static int checks = 0;

#define CHECK(cond) \
    do { \
        checks++; \
        if (!(cond)) { \
            failures++; \
            if (failures <= 20) fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        } \
    } while (0)

/* ---- helpers ------------------------------------------------------------------------------ */

static char *read_file(const char *path, size_t *bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *p = tsm_xalloc((size_t)n + 1);
    if (fread(p, 1, (size_t)n, f) != (size_t)n) n = 0;
    fclose(f);
    p[n] = '\0';
    *bytes = (size_t)n;
    return p;
}

static tsm_buf cps(const char *utf8) {
    tsm_buf b = {0};
    tsm_utf8_decode(utf8, strlen(utf8), &b);
    return b;
}

static tsm_buf cps_n(const char *utf8, size_t n) {
    tsm_buf b = {0};
    tsm_utf8_decode(utf8, n, &b);
    return b;
}

/* A growing UTF-8 line. */
typedef struct {
    char *p;
    size_t n, cap;
} sb_t;

static void sb_bytes(sb_t *s, const char *b, size_t n) {
    if (s->n + n + 1 > s->cap) {
        s->cap = (s->n + n + 1) * 2;
        s->p = tsm_xrealloc(s->p, s->cap);
    }
    memcpy(s->p + s->n, b, n);
    s->n += n;
    s->p[s->n] = '\0';
}

static void sb_fmt(sb_t *s, const char *fmt, ...) {
    char tmp[256];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (n > 0) sb_bytes(s, tmp, (size_t)n < sizeof tmp ? (size_t)n : sizeof tmp - 1);
}

static void sb_cps(sb_t *s, const tsm_cp *c, int n) {
    size_t bytes;
    char *u = tsm_utf8_encode(c, n, &bytes);
    sb_bytes(s, u, bytes);
    free(u);
}

/* ---- 3. odds and ends --------------------------------------------------------------------- */

static void test_strings(void) {
    /* 1 to 4 byte sequences survive the round trip. */
    const char *s = "a\xD8\xA8\xE2\x80\x83\xF0\x9F\x99\x82";
    tsm_buf b = cps(s);
    CHECK(b.n == 4 && b.p[0] == 'a' && b.p[1] == 0x0628 && b.p[2] == 0x2003 && b.p[3] == 0x1F642);
    size_t bytes;
    char *back = tsm_utf8_encode(b.p, b.n, &bytes);
    CHECK(bytes == strlen(s) && strcmp(back, s) == 0);
    free(back);
    tsm_buf_free(&b);
    /* Malformed bytes become U+FFFD, one each, and never read past the end. */
    b = cps_n("\xD8", 1);
    CHECK(b.n == 1 && b.p[0] == 0xFFFD);
    tsm_buf_free(&b);
    b = cps_n("\xC0\xAF\xED\xA0\x80x", 6);
    CHECK(b.n == 6 && b.p[0] == 0xFFFD && b.p[5] == 'x');
    tsm_buf_free(&b);

    static const tsm_cp WS[] = {0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0xA0, 0x1680, 0x2000,
                                0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000};
    for (size_t i = 0; i < sizeof WS / sizeof WS[0]; i++) CHECK(tsm_is_whitespace(WS[i]));
    static const tsm_cp NOT_WS[] = {0x08, 0x0E, 0x1B, 0x21, 0x85, 0x180E, 0x200B, 0x200C, 0x2060, 0xFEFF, 0x0640, 0x0627};
    for (size_t i = 0; i < sizeof NOT_WS / sizeof NOT_WS[0]; i++) CHECK(!tsm_is_whitespace(NOT_WS[i]));

    b = cps("حَامِيَةً");
    CHECK(tsm_text_ends_in_ta_marbuta(b.p, b.n));
    tsm_buf_free(&b);
    b = cps("نَبَاتًا");
    CHECK(!tsm_text_ends_in_ta_marbuta(b.p, b.n));
    CHECK(!tsm_text_ends_in_ta_marbuta(b.p, 0));
    tsm_buf_free(&b);
}

static void test_table_reader(void) {
    /* Whitespace, escapes, a surrogate pair, unknown members, members in any order. */
    const char *json =
        " {\n \"2:1\" : { \"x\": [1, {\"y\": \"}\"}, null], \"cuts\" : [ 3 ,\t6 ], \"p\": \"\\u0628\\u064e\\u0628\\ud83d\\ude42\\\"z\" },\n"
        "  \"1:1\":{\"p\":\"\xD8\xA8\",\"cuts\":[]}, \"01:2\": {\"p\": \"q\", \"cuts\": [1]},\n"
        "  \"1:1\":{\"p\":\"\xD9\x85\xD9\x85\",\"cuts\":[2]} } ";
    tsm_table *t = tsm_table_parse(json, strlen(json));
    CHECK(t != NULL);
    if (t) {
        CHECK(tsm_table_size(t) == 2);              /* "01:2" can never be looked up; the later 1:1 wins */
        tsm_span s;
        CHECK(tsm_table_get(t, 2, 1, &s) && s.n == 6 && s.phonemes[0] == 0x0628 && s.phonemes[3] == 0x1F642 &&
              s.phonemes[4] == '"' && s.n_cuts == 2 && s.cuts[1] == 6);
        CHECK(tsm_table_get(t, 1, 1, &s) && s.n == 2 && s.phonemes[0] == 0x0645 && s.n_cuts == 1);
        CHECK(!tsm_table_get(t, 1, 2, &s) && !tsm_table_get(t, 3, 1, &s) && !tsm_table_get(t, 0, 0, &s));
        int sura, ayah;
        tsm_table_row(t, 0, &sura, &ayah, &s);
        CHECK(sura == 1 && ayah == 1);
        tsm_table_free(t);
    }
    static const char *const BAD[] = {"", "[]", "{", "{\"1:1\": {\"p\": \"x\"}}", "{\"1:1\": {\"cuts\": [1]}}",
                                      "{\"1:1\": {\"p\": \"x\", \"cuts\": [1,]}}", "{\"1:1\": {\"p\": \"x\", \"cuts\": [1]}} x",
                                      "{\"1:1\": {\"p\": \"\\u12\", \"cuts\": []}}", "{\"1:1\": {\"p\": \"x, \"cuts\": []}}"};
    for (size_t i = 0; i < sizeof BAD / sizeof BAD[0]; i++) {
        tsm_table *bad = tsm_table_parse(BAD[i], strlen(BAD[i]));
        CHECK(bad == NULL);
        tsm_table_free(bad);
    }
    t = tsm_table_parse("{}", 2);
    CHECK(t != NULL && tsm_table_size(t) == 0);
    tsm_table_free(t);
}

static bool never(void *ctx) {
    (void)ctx;
    return false;
}

typedef struct {
    sb_t lines;
    int warnings;
} log_t;

static void on_log(void *ctx, int level, const char *line) {
    log_t *l = ctx;
    if (level == 1) l->warnings++;
    sb_fmt(&l->lines, "%d|", level);
    sb_bytes(&l->lines, line, strlen(line));
    sb_bytes(&l->lines, "\n", 1);
}

/*
 * A wrong last word. 37:48 and 38:52 differ in their last word only, so 37:48 read where
 * 38:52 is expected is that mistake. When the session ends there the word is marked; when
 * another ayah follows it waits, as it always did, for the reciter to go on or go back.
 */
static void test_lane_last_word(const tsm_table *table) {
    tsm_span span;
    CHECK(tsm_table_get(table, 37, 48, &span));
    tsm_buf heard = {0};
    tsm_buf_append(&heard, span.phonemes, span.n);

    tsm_lane *lane = tsm_lane_new(tsm_table_spans, (void *)table);
    tsm_session *s = tsm_session_of(tsm_table_spans, (void *)table, 38, 52, 52);
    CHECK(s->n == 1 && s->ayahs[0].n_words == 4);
    /* A partial that has only gone quiet does not mark it yet. */
    CHECK(tsm_lane_judge(lane, s, 38, heard.p, heard.n, false, true) == TSM_OUTCOME_GRADED);
    CHECK(s->ayahs[0].words[3].status != TSM_WORD_WRONG && !s->ayahs[0].complete);
    CHECK(tsm_lane_judge(lane, s, 38, heard.p, heard.n, true, true) == TSM_OUTCOME_GRADED);
    CHECK(s->ayahs[0].words[0].status == TSM_WORD_CORRECT && s->ayahs[0].words[2].status == TSM_WORD_CORRECT &&
          s->ayahs[0].words[3].status == TSM_WORD_WRONG && s->ayahs[0].words[3].spoken_len > 0 &&
          s->ayahs[0].complete && tsm_session_all_complete(s));
    tsm_session_free(s);

    /* A stray sound after the third word is not a word said in its place. */
    tsm_lane_reset(lane);
    s = tsm_session_of(tsm_table_spans, (void *)table, 38, 52, 52);
    tsm_buf stray = {0};
    tsm_buf_append(&stray, span.phonemes, span.cuts[2]);
    tsm_buf_push(&stray, 0x0647);
    CHECK(tsm_lane_judge(lane, s, 38, stray.p, stray.n, true, true) == TSM_OUTCOME_GRADED);
    CHECK(s->ayahs[0].words[2].status == TSM_WORD_CORRECT && s->ayahs[0].words[3].status != TSM_WORD_WRONG &&
          !s->ayahs[0].complete);
    tsm_buf_free(&stray);
    tsm_session_free(s);

    tsm_lane_reset(lane);
    s = tsm_session_of(tsm_table_spans, (void *)table, 38, 52, 53);
    CHECK(tsm_lane_judge(lane, s, 38, heard.p, heard.n, true, true) == TSM_OUTCOME_GRADED);
    CHECK(s->ayahs[0].words[2].status == TSM_WORD_CORRECT && s->ayahs[0].words[3].status != TSM_WORD_WRONG &&
          !s->ayahs[0].complete);
    tsm_session_free(s);
    tsm_lane_free(lane);
    tsm_buf_free(&heard);
}

/* The status of word `w` of ayah `expected` after a final of ayah `said` (less `short_by` code points), the session's only ayah. */
static tsm_word_status final_status(const tsm_table *table, int es, int ea, int ss, int sa, int short_by, int w, bool *complete) {
    tsm_span said;
    CHECK(tsm_table_get(table, ss, sa, &said) && said.n > short_by);
    tsm_lane *lane = tsm_lane_new(tsm_table_spans, (void *)table);
    tsm_session *s = tsm_session_of(tsm_table_spans, (void *)table, es, ea, ea);
    tsm_lane_judge(lane, s, es, said.phonemes, said.n - short_by, true, true);
    CHECK(s->n == 1 && w < s->ayahs[0].n_words);
    const tsm_word_status status = s->ayahs[0].words[w].status;
    if (complete) *complete = s->ayahs[0].complete;
    tsm_session_free(s);
    tsm_lane_free(lane);
    return status;
}

/*
 * A wrong last word that shares its first letters with the right one, at the end of the
 * session. The matcher leaves a word open when the final ends inside it (a breath), and it
 * stayed open for good: تَجَلَّىٰ (92:2) for جَلَّىٰهَا (91:3), ٱلۡمَسَاقُ (75:30) for ٱلۡمُسۡتَقَرُّ (75:12).
 * And in an ayah of three words the take was dropped whole: ٱلۡمُسَبِّحُونَ (37:166) for
 * ٱلصَّآفُّونَ (37:165), nothing marked, the two words read right neither.
 */
static void test_lane_last_word_replaced(const tsm_table *table) {
    bool complete = false;
    CHECK(final_status(table, 91, 3, 92, 2, 0, 2, &complete) == TSM_WORD_WRONG && complete);
    CHECK(final_status(table, 91, 3, 92, 2, 0, 0, NULL) == TSM_WORD_CORRECT && final_status(table, 91, 3, 92, 2, 0, 1, NULL) == TSM_WORD_CORRECT);
    CHECK(final_status(table, 75, 12, 75, 30, 0, 3, &complete) == TSM_WORD_WRONG && complete);
    CHECK(final_status(table, 37, 165, 37, 166, 0, 2, &complete) == TSM_WORD_WRONG && complete);
    CHECK(final_status(table, 37, 165, 37, 166, 0, 0, NULL) == TSM_WORD_CORRECT && final_status(table, 37, 165, 37, 166, 0, 1, NULL) == TSM_WORD_CORRECT);
    /* The word's own beginning and nothing else is a breath inside it, or an ending the model
     * did not write (تَنَاصَر of تَنَاصَرُونَ, 37:25): it stays open. */
    CHECK(final_status(table, 37, 25, 37, 25, 5, 3, &complete) != TSM_WORD_WRONG && !complete);
    CHECK(final_status(table, 37, 25, 37, 25, 5, 2, NULL) == TSM_WORD_CORRECT);
    /* Read as written, nothing is marked. */
    static const int own[][3] = {{91, 3, 3}, {92, 2, 3}, {75, 12, 4}, {75, 30, 4}, {37, 165, 3}, {37, 166, 3}};
    for (size_t i = 0; i < sizeof own / sizeof own[0]; i++)
        for (int w = 0; w < own[i][2]; w++) CHECK(final_status(table, own[i][0], own[i][1], own[i][0], own[i][1], 0, w, NULL) == TSM_WORD_CORRECT);
}

/* The grade of word `w` when ayah `said` is read where `expected` is. */
static tsm_grade grade_read_as(const tsm_table *table, int es, int ea, int ss, int sa, int w) {
    tsm_span expected, said;
    CHECK(tsm_table_get(table, es, ea, &expected) && tsm_table_get(table, ss, sa, &said));
    tsm_ayah_result *r = tsm_matcher_grade(expected.phonemes, expected.n, expected.cuts, expected.n_cuts,
                                           said.phonemes, said.n, true, NULL, 0);
    tsm_grade g = r->words[w].grade;
    tsm_ayah_result_free(r);
    return g;
}

/*
 * A take that runs on. The model is trained on single ayat, and of an ayah joined to the
 * one before it it hears the head badly or not at all. The ayah that was read whole keeps
 * its verdict. 0.4.0 dropped the whole segment for the tail nobody recognized: the session
 * stayed on an ayah the page had shown as read, and the next final wrote it off as unsaid.
 */
static void test_lane_run_on(const tsm_table *table) {
    tsm_span first, second;
    CHECK(tsm_table_get(table, 36, 8, &first) && tsm_table_get(table, 36, 9, &second));
    tsm_lane *lane = tsm_lane_new(tsm_table_spans, (void *)table);

    /* 36:8, then 36:9 from its second word. */
    tsm_buf heard = {0};
    tsm_buf_append(&heard, first.phonemes, first.n);
    tsm_buf_append(&heard, second.phonemes + second.cuts[0], second.n - second.cuts[0]);
    for (int is_final = 0; is_final <= 1; is_final++) {
        tsm_session *s = tsm_session_of(tsm_table_spans, (void *)table, 36, 8, 10);
        tsm_lane_reset(lane);
        CHECK(s->n == 3);
        CHECK(tsm_lane_judge(lane, s, 36, heard.p, heard.n, is_final, true) == TSM_OUTCOME_GRADED);
        CHECK(s->ayahs[0].complete && s->ayahs[1].complete && tsm_session_current_ayah_index(s) == 2);
        for (int w = 0; w < s->ayahs[0].n_words; w++) CHECK(s->ayahs[0].words[w].status == TSM_WORD_CORRECT);
        CHECK(s->ayahs[1].words[0].status == TSM_WORD_WRONG && s->ayahs[1].words[1].status == TSM_WORD_CORRECT);
        tsm_session_free(s);
    }

    /* 36:8, then a sound that is no ayah's: 36:9 backwards. */
    heard.n = 0;
    tsm_buf_append(&heard, first.phonemes, first.n);
    for (int i = second.n - 1; i >= 0; i--) tsm_buf_push(&heard, second.phonemes[i]);
    tsm_session *s = tsm_session_of(tsm_table_spans, (void *)table, 36, 8, 10);
    tsm_lane_reset(lane);
    CHECK(tsm_lane_judge(lane, s, 36, heard.p, heard.n, true, true) == TSM_OUTCOME_GRADED);
    CHECK(s->ayahs[0].complete && tsm_session_current_ayah_index(s) == 1);
    for (int w = 0; w < s->ayahs[0].n_words; w++) CHECK(s->ayahs[0].words[w].status == TSM_WORD_CORRECT);
    for (int w = 0; w < s->ayahs[1].n_words; w++) CHECK(s->ayahs[1].words[w].status != TSM_WORD_WRONG);
    tsm_session_free(s);

    /* An ayah with a word against it gets no such leave: the reciter who skips the end of
     * 1:4 and goes on is read as before, 1:5 from its first word. */
    tsm_span four, five;
    CHECK(tsm_table_get(table, 1, 4, &four) && tsm_table_get(table, 1, 5, &five));
    heard.n = 0;
    tsm_buf_append(&heard, four.phonemes, four.cuts[0]);
    tsm_buf_append(&heard, five.phonemes, five.n);
    s = tsm_session_of(tsm_table_spans, (void *)table, 1, 4, 5);
    tsm_lane_reset(lane);
    CHECK(tsm_lane_judge(lane, s, 1, heard.p, heard.n, true, true) == TSM_OUTCOME_GRADED);
    CHECK(s->ayahs[0].words[0].status == TSM_WORD_CORRECT && s->ayahs[0].words[1].status == TSM_WORD_WRONG &&
          s->ayahs[0].words[2].status == TSM_WORD_WRONG && s->ayahs[1].words[0].status == TSM_WORD_CORRECT &&
          s->ayahs[1].words[3].status == TSM_WORD_CORRECT);
    tsm_session_free(s);

    /* Hadr with no breath: every ayah joined to the one before, and each heard with its
     * first word wrong (إِنَّا as إِمَّا, as the model wrote 18:7 and 18:8 at 1.5x). The take
     * is followed through all three; 0.4.8 dropped it and left the rest of the session
     * unplaced. */
    tsm_span a7, a8, a9;
    CHECK(tsm_table_get(table, 18, 7, &a7) && tsm_table_get(table, 18, 8, &a8) && tsm_table_get(table, 18, 9, &a9));
    heard.n = 0;
    const tsm_span *joined[] = {&a7, &a8, &a9};
    for (int j = 0; j < 3; j++)
        for (int i = 0; i < joined[j]->n; i++) {
            tsm_cp c = joined[j]->phonemes[i];
            tsm_buf_push(&heard, j < 2 && i < joined[j]->cuts[0] && c == 0x0646 ? 0x0645 : c);
        }
    for (int is_final = 0; is_final <= 1; is_final++) {
        s = tsm_session_of(tsm_table_spans, (void *)table, 18, 7, 10);
        tsm_lane_reset(lane);
        CHECK(tsm_lane_judge(lane, s, 18, heard.p, heard.n, is_final, true) == TSM_OUTCOME_GRADED);
        CHECK(s->ayahs[0].complete && s->ayahs[1].complete && tsm_session_current_ayah_index(s) >= 2);
        CHECK(s->ayahs[0].words[0].status == TSM_WORD_WRONG && s->ayahs[1].words[0].status == TSM_WORD_WRONG);
        for (int a = 0; a < 3; a++)
            for (int w = 1; w < s->ayahs[a].n_words; w++) CHECK(s->ayahs[a].words[w].status == TSM_WORD_CORRECT);
        tsm_session_free(s);
    }
    tsm_lane_free(lane);
    tsm_buf_free(&heard);
}

/*
 * A partial takes no word back. Of 2:255 the model heard يَؤُودُهُ and حِفظُهُمَا a letter wrong
 * each, and when وَهُ came after them those consonants also fit السَّمَاوَاتِ three words back:
 * the matcher read a reciter starting again, set twenty consonants aside, and for one
 * partial the page showed three words that had been read as wrong. That partial is held
 * back; the final, which makes no such guess, is not.
 */
static void test_lane_partial_keeps(const tsm_table *table) {
    tsm_span span;
    CHECK(tsm_table_get(table, 2, 255, &span) && span.n_cuts == 50);
    tsm_buf heard = {0};
    tsm_buf_append(&heard, span.phonemes, span.cuts[46]);
    for (int i = span.cuts[44]; i < span.cuts[46]; i++) {
        if (heard.p[i] == 0x062F) heard.p[i] = 0x062C;       /* د heard as ج */
        if (heard.p[i] == 0x0641) heard.p[i] = 0x0638;       /* ف heard as ظ */
    }
    tsm_lane *lane = tsm_lane_new(tsm_table_spans, (void *)table);
    tsm_session *s = tsm_session_of(tsm_table_spans, (void *)table, 2, 255, 255);
    CHECK(tsm_lane_judge(lane, s, 2, heard.p, heard.n, false, false) == TSM_OUTCOME_GRADED);
    CHECK(s->ayahs[0].words[42].status == TSM_WORD_CORRECT && s->ayahs[0].words[44].status == TSM_WORD_CORRECT);
    tsm_session_free(s);

    tsm_buf_append(&heard, span.phonemes + span.cuts[46], 4);                  /* وَهُ */
    s = tsm_session_of(tsm_table_spans, (void *)table, 2, 255, 255);
    CHECK(tsm_lane_judge(lane, s, 2, heard.p, heard.n, false, false) == TSM_OUTCOME_UNCHANGED);
    tsm_session_free(s);

    s = tsm_session_of(tsm_table_spans, (void *)table, 2, 255, 255);
    CHECK(tsm_lane_judge(lane, s, 2, heard.p, heard.n, true, true) == TSM_OUTCOME_GRADED);
    CHECK(s->ayahs[0].words[42].status == TSM_WORD_CORRECT && s->ayahs[0].words[44].status == TSM_WORD_CORRECT);
    tsm_session_free(s);
    tsm_lane_free(lane);
    tsm_buf_free(&heard);
}

/*
 * A و or ف added, left out or swapped at the head of a word: the slip between ayat that
 * differ in nothing else. Each pair below is two such ayat, one read where the other is.
 */
/* grade_read_as for a final the engine says began in quiet (TSM_HEAD_HEARD). */
static tsm_grade grade_heard_as(const tsm_table *table, int es, int ea, int ss, int sa, int w) {
    tsm_span expected, said;
    CHECK(tsm_table_get(table, es, ea, &expected) && tsm_table_get(table, ss, sa, &said));
    tsm_buf heard = {0};
    tsm_buf_push(&heard, TSM_HEAD_HEARD);
    tsm_buf_append(&heard, said.phonemes, said.n);
    tsm_ayah_result *r = tsm_matcher_grade(expected.phonemes, expected.n, expected.cuts, expected.n_cuts, heard.p, heard.n, true, NULL, 0);
    tsm_grade g = r->words[w].grade;
    tsm_ayah_result_free(r);
    tsm_buf_free(&heard);
    return g;
}

/*
 * A syllable the ayah does not have: inside a word, or after one as an ending it has not.
 * The share test counts the letters a word has, and passed every one of these.
 */
static void test_added(const tsm_table *table) {
    /* عَلَيۡهِمَا (37:119) for عَلَيۡهِ (37:78): the word it was added to, and not the one after. */
    CHECK(grade_read_as(table, 37, 78, 37, 119, 1) == TSM_GRADE_WRONG);
    CHECK(grade_read_as(table, 37, 78, 37, 119, 2) == TSM_GRADE_CORRECT);
    /* وَأَبۡصِرۡهُمۡ (37:175) for وَأَبۡصِرۡ (37:179). */
    CHECK(grade_read_as(table, 37, 179, 37, 175, 0) == TSM_GRADE_WRONG);
    /* صَلَوَٰتِهِمۡ (23:9) for صَلَاتِهِمۡ (70:34), مَاذَا (37:85) for مَا (26:70). */
    CHECK(grade_read_as(table, 70, 34, 23, 9, 3) == TSM_GRADE_WRONG);
    CHECK(grade_read_as(table, 26, 70, 37, 85, 4) == TSM_GRADE_WRONG);
    /* The head of a word said twice is the reciter starting it again, not an ending. */
    tsm_span span;
    CHECK(tsm_table_get(table, 37, 179, &span) && span.n_cuts == 3);
    tsm_buf heard = {0};
    tsm_buf_append(&heard, span.phonemes, span.cuts[0] + 4);
    tsm_buf_append(&heard, span.phonemes + span.cuts[0], span.n - span.cuts[0]);
    tsm_ayah_result *r = tsm_matcher_grade(span.phonemes, span.n, span.cuts, span.n_cuts, heard.p, heard.n, true, NULL, 0);
    for (int w = 0; w < r->n_words; w++) CHECK(r->words[w].grade == TSM_GRADE_CORRECT);
    tsm_ayah_result_free(r);
    /* A partial marks none of it: the text is still arriving. */
    tsm_span said;
    CHECK(tsm_table_get(table, 37, 119, &said) && tsm_table_get(table, 37, 78, &span));
    r = tsm_matcher_grade(span.phonemes, span.n, span.cuts, span.n_cuts, said.phonemes, said.n, false, NULL, 0);
    CHECK(r->words[1].grade != TSM_GRADE_WRONG);
    tsm_ayah_result_free(r);
    tsm_buf_free(&heard);
    /* Read as written, nothing is marked. */
    static const int own[][3] = {{37, 78, 4}, {37, 119, 4}, {37, 179, 3}, {37, 175, 3}, {70, 34, 5}, {23, 9, 5}, {26, 70, 6}, {37, 85, 6}};
    for (size_t i = 0; i < sizeof own / sizeof own[0]; i++)
        for (int w = 0; w < own[i][2]; w++) CHECK(grade_read_as(table, own[i][0], own[i][1], own[i][0], own[i][1], w) == TSM_GRADE_CORRECT);
}

static void test_conjunction(const tsm_table *table) {
    /* Added at the start of the take: فَإِنَّكَ (30:52) for إِنَّكَ (27:80). */
    CHECK(grade_read_as(table, 27, 80, 30, 52, 0) == TSM_GRADE_WRONG);
    /* Left out there, a take that starts late loses it the same way: not marked. */
    CHECK(grade_read_as(table, 30, 52, 27, 80, 0) != TSM_GRADE_WRONG);
    /* Where the engine says the take began in quiet it was not lost: it was not said. فَوَيۡلٞ
     * (52:11) read وَيۡلٞ (77:15) is the same slip. Read as written, the sign marks nothing. */
    CHECK(grade_heard_as(table, 30, 52, 27, 80, 0) == TSM_GRADE_WRONG);
    CHECK(grade_heard_as(table, 52, 11, 77, 15, 0) == TSM_GRADE_WRONG);
    CHECK(grade_heard_as(table, 30, 52, 30, 52, 0) == TSM_GRADE_CORRECT && grade_heard_as(table, 77, 15, 77, 15, 0) == TSM_GRADE_CORRECT);
    CHECK(grade_heard_as(table, 27, 80, 30, 52, 0) == TSM_GRADE_WRONG);
    /* One for the other: وَأُلۡقِيَ (7:120) for فَأُلۡقِيَ (26:46), and back. */
    CHECK(grade_read_as(table, 26, 46, 7, 120, 0) == TSM_GRADE_WRONG);
    CHECK(grade_read_as(table, 7, 120, 26, 46, 0) == TSM_GRADE_WRONG);
    /* In the middle of a take, both ways: قَالَ إِنَّكَ (7:15) and قَالَ فَإِنَّكَ (15:37). */
    CHECK(grade_read_as(table, 15, 37, 7, 15, 1) == TSM_GRADE_WRONG);
    CHECK(grade_read_as(table, 7, 15, 15, 37, 1) == TSM_GRADE_WRONG);
    /* Read as written, nothing is marked. */
    static const int own[][2] = {{27, 80}, {30, 52}, {26, 46}, {7, 120}, {15, 37}, {7, 15}};
    for (size_t i = 0; i < sizeof own / sizeof own[0]; i++)
        for (int w = 0; w < 2; w++) CHECK(grade_read_as(table, own[i][0], own[i][1], own[i][0], own[i][1], w) == TSM_GRADE_CORRECT);
}

/* Why the word the two helpers below last graded is HARAKAT. */
static tsm_reason last_reason;

/* The grade of word `w` of an ayah read as written but for the first doubled `letter` of that
 * word, heard with the sign of no ghunnah after it. */
static tsm_grade grade_with_no_ghunnah(const tsm_table *table, int sura, int ayah, int w, tsm_cp letter) {
    tsm_span e;
    CHECK(tsm_table_get(table, sura, ayah, &e));
    int at = w ? e.cuts[w - 1] : 0;
    while (at + 1 < e.cuts[w] && !(e.phonemes[at] == letter && e.phonemes[at + 1] == letter)) at++;
    CHECK(at + 1 < e.cuts[w]);
    tsm_buf heard = {0};
    tsm_buf_append(&heard, e.phonemes, at + 2);
    tsm_buf_push(&heard, TSM_NO_GHUNNAH);
    tsm_buf_append(&heard, e.phonemes + at + 2, e.n - at - 2);
    tsm_ayah_result *r = tsm_matcher_grade(e.phonemes, e.n, e.cuts, e.n_cuts, heard.p, heard.n, true, NULL, 0);
    tsm_grade g = r->words[w].grade;
    last_reason = r->words[w].reason;
    tsm_ayah_result_free(r);
    tsm_buf_free(&heard);
    return g;
}

/* The same for the first hidden noon of the word: heard with the sign of no ghunnah after it. */
static tsm_grade grade_with_noon_not_hidden(const tsm_table *table, int sura, int ayah, int w) {
    tsm_span e;
    CHECK(tsm_table_get(table, sura, ayah, &e));
    int at = w ? e.cuts[w - 1] : 0;
    while (at < e.cuts[w] && e.phonemes[at] != 0x06BA) at++;
    CHECK(at < e.cuts[w]);
    tsm_buf heard = {0};
    tsm_buf_append(&heard, e.phonemes, at + 1);
    tsm_buf_push(&heard, TSM_NO_GHUNNAH);
    tsm_buf_append(&heard, e.phonemes + at + 1, e.n - at - 1);
    tsm_ayah_result *r = tsm_matcher_grade(e.phonemes, e.n, e.cuts, e.n_cuts, heard.p, heard.n, true, NULL, 0);
    tsm_grade g = r->words[w].grade;
    last_reason = r->words[w].reason;
    tsm_ayah_result_free(r);
    tsm_buf_free(&heard);
    return g;
}

/* The grade of word `w` of an ayah read as written but for the first long madd of that word
 * (a run of four or more), heard as a run of `to`. */
static tsm_grade grade_with_madd_cut(const tsm_table *table, int sura, int ayah, int w, int to) {
    tsm_span e;
    CHECK(tsm_table_get(table, sura, ayah, &e));
    int at = w ? e.cuts[w - 1] : 0, run = 0;
    for (; at < e.cuts[w]; at++) {
        for (run = 1; at + run < e.cuts[w] && e.phonemes[at + run] == e.phonemes[at]; run++) {}
        if (run >= 4) break;
    }
    CHECK(run >= 4);
    tsm_buf heard = {0};
    tsm_buf_append(&heard, e.phonemes, at + to);
    tsm_buf_append(&heard, e.phonemes + at + run, e.n - at - run);
    tsm_ayah_result *r = tsm_matcher_grade(e.phonemes, e.n, e.cuts, e.n_cuts, heard.p, heard.n, true, NULL, 0);
    tsm_grade g = r->words[w].grade;
    last_reason = r->words[w].reason;
    tsm_ayah_result_free(r);
    tsm_buf_free(&heard);
    return g;
}

/*
 * Madd length. The engine measures how long a madd was held from the times of the tokens and
 * writes a long one that was not held as a natural one; the grader marks it where no reading
 * of Hafs allows two counts.
 */
static void test_madd_held(const tsm_table *table) {
    /* Four short syllables of 0.2 s, then a muttasil madd: from its ج to its hamza. */
    tsm_buf take = cps("بaتaكaمaج1ءa");
    float times[12], hold[12];
    for (int i = 0; i < 12; i++) times[i] = 0.1f * (float)i;
    for (int i = 10; i < 12; i++) times[i] += 0.6f;                 /* held: 0.8 s, four syllables */
    tsm_script_hold(take.p, times, take.n, hold);
    CHECK(hold[0] == 0 && hold[11] == 0 && hold[1] == 0 && hold[5] > 0.99f && hold[5] < 1.01f && hold[9] > 3.99f && hold[9] < 4.01f);
    tsm_buf text = {0}, held = cps("بَتَكَمَجَاااااءَ"), cut = cps("بَتَكَمَجَاااءَ");
    tsm_script_convert_held(take.p, times, take.n, &text);
    CHECK(tsm_cp_eq(text.p, text.n, held.p, held.n));                /* a muttasil is a run of five */
    for (int i = 10; i < 12; i++) times[i] -= 0.56f;                /* 0.24 s: no longer than a short syllable */
    text.n = 0;
    tsm_script_convert_held(take.p, times, take.n, &text);
    CHECK(tsm_cp_eq(text.p, text.n, cut.p, cut.n));                  /* measured short: three */
    /* Nor is a madd after a doubled letter measured: مَّآءٍ. */
    {
        tsm_buf after = cps("دaبaتaكaمaج:1ءa"), plain = {0};       /* four syllables, and one closed by جّ */
        float t[15];
        for (int i = 0; i < 15; i++) t[i] = 0.1f * (float)i;        /* the madd: 0.2 s, one syllable */
        text.n = 0;
        tsm_script_convert_held(after.p, t, after.n, &text);
        tsm_script_convert(after.p, after.n, &plain);
        CHECK(tsm_cp_eq(text.p, text.n, plain.p, plain.n));
        tsm_buf_free(&after); tsm_buf_free(&plain);
    }
    /* With fewer than four syllables to go by, nothing is said about it. */
    tsm_script_hold(take.p + 2, times + 2, take.n - 2, hold);
    CHECK(hold[7] == 0);
    text.n = 0;
    tsm_script_convert_held(take.p + 2, times + 2, take.n - 2, &text);
    CHECK(tsm_cp_eq(text.p, text.n, held.p + 2, held.n - 2));
    tsm_buf_free(&take); tsm_buf_free(&text); tsm_buf_free(&held); tsm_buf_free(&cut);

    /* Ghunnah. إِنَّكَ after four plain syllables of 0.24 s: the noon held for 0.84 s is written
     * as it is, for 0.28 s with the sign of no ghunnah. A doubled lam is never measured. */
    take = cps("بaتaكaمaجaءiن~aكa");
    float nasal[17];
    for (int i = 0; i < 14; i++) nasal[i] = 0.12f * (float)i;             /* i 1.32, ن 1.44, ~ 1.56 */
    for (int i = 14; i < 17; i++) nasal[i] = 0.12f * (float)i + 0.48f;   /* a 2.16 */
    held = cps("بَتَكَمَجَءِننَكَ"); cut = (tsm_buf){0};
    text = (tsm_buf){0};
    tsm_script_convert_held(take.p, nasal, take.n, &text);
    CHECK(tsm_cp_eq(text.p, text.n, held.p, held.n));
    for (int i = 14; i < 17; i++) nasal[i] -= 0.56f;                     /* a 1.60 */
    text.n = 0;
    tsm_script_convert_held(take.p, nasal, take.n, &text);
    CHECK(text.n == held.n + 1 && text.p[13] == 0x0646 && text.p[14] == TSM_NO_GHUNNAH);
    take.p[12] = 0x0644;
    text.n = 0;
    tsm_script_convert_held(take.p, nasal, take.n, &text);
    CHECK(text.n == held.n);
    tsm_buf_free(&take); tsm_buf_free(&text); tsm_buf_free(&held); tsm_buf_free(&cut);

    /* What the encoder made of a noon counts however long it was held (tsm_script_convert_heard):
     * below 0, the sign follows the doubled noon of إِنَّكَ, and the hidden noon of أَنتَ; above 0 or
     * not judged, nothing does. A plain meem's score is never read. */
    {
        tsm_buf slow = cps("بaتaكaمaجaءiن~aكaءaNتa"), plain = {0}, out = {0};
        float t[22], heard[22] = {0};
        for (int i = 0; i < 22; i++) t[i] = 0.5f * (float)i;
        tsm_script_convert(slow.p, slow.n, &plain);
        heard[6] = -5.f;                                                 /* the م of مَ */
        tsm_script_convert_heard(slow.p, t, heard, slow.n, &out);
        CHECK(tsm_cp_eq(out.p, out.n, plain.p, plain.n));
        heard[12] = 3.f; heard[19] = 2.f;
        out.n = 0;
        tsm_script_convert_heard(slow.p, t, heard, slow.n, &out);
        CHECK(tsm_cp_eq(out.p, out.n, plain.p, plain.n));
        heard[12] = -1.f;
        out.n = 0;
        tsm_script_convert_heard(slow.p, t, heard, slow.n, &out);
        CHECK(out.n == plain.n + 1 && out.p[13] == 0x0646 && out.p[14] == TSM_NO_GHUNNAH);
        heard[12] = 1.f; heard[19] = -0.5f;
        out.n = 0;
        tsm_script_convert_heard(slow.p, t, heard, slow.n, &out);
        CHECK(out.n == plain.n + 1 && out.p[out.n - 4] == 0x06BA && out.p[out.n - 3] == TSM_NO_GHUNNAH);
        out.n = 0;
        tsm_script_convert_heard(slow.p, t, NULL, slow.n, &out);
        CHECK(tsm_cp_eq(out.p, out.n, plain.p, plain.n));
        tsm_buf_free(&slow); tsm_buf_free(&plain); tsm_buf_free(&out);
    }

    /* Muttasil, أُو۟لَٰٓئِكَ (2:5), and lazim, ٱلضَّآلِّينَ (1:7), measured short: a mistake. */
    CHECK(grade_with_madd_cut(table, 2, 5, 0, 3) == TSM_GRADE_HARAKAT && last_reason == TSM_REASON_MADD);
    CHECK(grade_with_madd_cut(table, 1, 7, 8, 3) == TSM_GRADE_HARAKAT && last_reason == TSM_REASON_MADD);
    /* Written as natural by the model itself, as it does to a fast reader: not marked. */
    CHECK(grade_with_madd_cut(table, 2, 5, 0, 2) == TSM_GRADE_MADD);
    /* Munfasil, مَاذَآ أُجِبۡتُمۡ (5:109), يَٰٓأَيُّهَا (2:21) though it is written as one word, and the
     * madd at the stop of نَسۡتَعِينُ (1:5): two counts are a reading. */
    CHECK(grade_with_madd_cut(table, 5, 109, 5, 3) == TSM_GRADE_MADD);
    CHECK(grade_with_madd_cut(table, 2, 21, 0, 3) == TSM_GRADE_MADD);
    CHECK(grade_with_madd_cut(table, 1, 5, 3, 3) == TSM_GRADE_MADD);

    /* إِنَّكَ (5:109) with the sign after its noon is a mistake; after a lam it is nothing. */
    CHECK(grade_with_no_ghunnah(table, 5, 109, 11, 0x0646) == TSM_GRADE_HARAKAT && last_reason == TSM_REASON_GHUNNAH);
    CHECK(grade_with_no_ghunnah(table, 5, 109, 13, 0x0644) == TSM_GRADE_CORRECT && last_reason == TSM_REASON_NONE);
    /* So is أَنتَ, the word after it, with the sign after its hidden noon. */
    CHECK(grade_with_noon_not_hidden(table, 5, 109, 12) == TSM_GRADE_HARAKAT && last_reason == TSM_REASON_GHUNNAH);
    CHECK(grade_with_madd_cut(table, 5, 109, 5, 3) == TSM_GRADE_MADD && last_reason == TSM_REASON_NONE);

    /* The reason reaches the session, a wrong vowel comes before the others, and going back
     * over the word right clears it. إِنَّكَ is word 11 of 5:109. */
    tsm_span e;
    CHECK(tsm_table_get(table, 5, 109, &e));
    int at = e.cuts[10];
    while (!(e.phonemes[at] == 0x0646 && e.phonemes[at + 1] == 0x0646)) at++;
    tsm_buf said = {0};
    tsm_buf_append(&said, e.phonemes, at + 2);
    tsm_buf_push(&said, TSM_NO_GHUNNAH);
    tsm_buf_append(&said, e.phonemes + at + 2, e.n - at - 2);
    tsm_lane *lane = tsm_lane_new(tsm_table_spans, (void *)table);
    tsm_session *s = tsm_session_of(tsm_table_spans, (void *)table, 5, 109, 109);
    CHECK(tsm_lane_judge(lane, s, 5, said.p, said.n, true, true) == TSM_OUTCOME_GRADED);
    CHECK(s->ayahs[0].words[11].status == TSM_WORD_HARAKAT && s->ayahs[0].words[11].reason == TSM_REASON_GHUNNAH);
    CHECK(s->ayahs[0].words[10].status == TSM_WORD_CORRECT && s->ayahs[0].words[10].reason == TSM_REASON_NONE);
    said.p[at + 3] = 0x064F;                                        /* إِنُّكَ */
    tsm_session_free(s);
    s = tsm_session_of(tsm_table_spans, (void *)table, 5, 109, 109);
    CHECK(tsm_lane_judge(lane, s, 5, said.p, said.n, true, true) == TSM_OUTCOME_GRADED);
    CHECK(s->ayahs[0].words[11].status == TSM_WORD_HARAKAT && s->ayahs[0].words[11].reason == TSM_REASON_VOWEL);
    tsm_session_free(s); tsm_lane_free(lane); tsm_buf_free(&said);
}

static void test_lane_switches(const tsm_table *table) {
    tsm_lane *lane = tsm_lane_new(tsm_table_spans, (void *)table);
    tsm_session *s = tsm_session_of(tsm_table_spans, (void *)table, 1, 2, 3);
    CHECK(s->n == 2 && s->ayahs[0].n_words == 4 && s->ayahs[0].words[0].status == TSM_WORD_CURRENT);
    tsm_span span;
    CHECK(tsm_table_get(table, 1, 2, &span));

    tsm_lane_set_available(lane, never, NULL);
    CHECK(tsm_lane_judge(lane, s, 1, span.phonemes, span.n, true, true) == TSM_OUTCOME_NOT_APPLICABLE);
    tsm_lane_set_available(lane, NULL, NULL);
    CHECK(tsm_lane_judge(lane, s, 1, span.phonemes, 0, true, true) == TSM_OUTCOME_UNCHANGED);

    /* The debug lines keep their shape; a word-count mismatch warns whether or not debug is on. */
    log_t log = {{0}, 0};
    tsm_lane_set_log(lane, on_log, &log, true);
    tsm_buf heard = {0};
    tsm_buf_append(&heard, span.phonemes, span.n);
    heard.p[6] = 0x064E;                       /* al-hamda for al-hamdu */
    CHECK(tsm_lane_judge(lane, s, 1, heard.p, heard.n, true, true) == TSM_OUTCOME_GRADED);
    CHECK(s->ayahs[0].complete && s->ayahs[0].words[0].status == TSM_WORD_HARAKAT && s->ayahs[0].words[0].spoken_len > 0 &&
          s->ayahs[0].words[1].status == TSM_WORD_CORRECT && s->ayahs[1].words[0].status == TSM_WORD_CURRENT);
    CHECK(log.lines.p && strstr(log.lines.p, "0|grades 1:2 cursor=4 HARAKAT,CORRECT,CORRECT,CORRECT\n") != NULL);
    CHECK(log.lines.p && strstr(log.lines.p, "0|phoneme notes: HARAKAT expected=") != NULL);
    tsm_buf junk = cps("كَشتَتحَمُدَن");
    CHECK(tsm_lane_judge(lane, s, 1, junk.p, junk.n, true, true) == TSM_OUTCOME_UNCHANGED);
    CHECK(strstr(log.lines.p, "0|phoneme segment dropped at 1:3 from=0: \"") != NULL);
    tsm_buf_free(&junk);

    tsm_session *wrong = tsm_session_new();
    tsm_session_add_ayah(wrong, 2, 5);
    tsm_lane_set_log(lane, on_log, &log, false);
    CHECK(tsm_lane_judge(lane, wrong, 1, heard.p, heard.n, true, true) == TSM_OUTCOME_UNCHANGED);
    CHECK(log.warnings >= 1 && strstr(log.lines.p, "1|phoneme span/word mismatch at 1:2: 4 vs 5\n") != NULL);
    tsm_session_free(wrong);

    CHECK(tsm_session_all_complete(s) == false && tsm_session_current_ayah_index(s) == 1);
    tsm_session *empty = tsm_session_new();
    CHECK(tsm_session_all_complete(empty) && tsm_session_current_ayah_index(empty) == -1 &&
          tsm_lane_judge(lane, empty, 1, heard.p, heard.n, true, true) == TSM_OUTCOME_NOT_APPLICABLE);
    tsm_session_free(empty);

    free(log.lines.p);
    tsm_buf_free(&heard);
    tsm_session_free(s);
    tsm_lane_free(lane);
}

/* ---- 1. TasmeeScriptTest ------------------------------------------------------------------ */

/* The model's text on the device and the table it is graded against go through the same rules. */
static void test_script(const tsm_table *table) {
    /* An opening letter is read by its name and owns all of it: نٓ in 68:1 is نُۥۥۥۥۥۥن (9
     * code points), not its first letter, or the rest is graded as the start of وَٱلۡقَلَمِ. */
    tsm_span nun;
    CHECK(tsm_table_get(table, 68, 1, &nun) && nun.n_cuts == 4 && nun.cuts[0] == 9);
    /* Read quickly, the model drops that name's last noon before the waw: still نٓ, and
     * وَٱلۡقَلَمِ is not shown with the rest of the name in front of it. */
    tsm_buf quick = cps("نُۥۥوَلقَلَمِوَمَاايَسطُرُۥۥۥۥن");
    tsm_ayah_result *g = tsm_matcher_grade(nun.phonemes, nun.n, nun.cuts, nun.n_cuts, quick.p, quick.n, true, NULL, 0);
    CHECK(g->words[0].grade == TSM_GRADE_MADD && g->words[1].grade == TSM_GRADE_CORRECT);
    tsm_ayah_result_free(g);
    tsm_buf_free(&quick);
    size_t bytes;
    char *text = read_file(PHONEMES_PATH, &bytes);
    CHECK(text != NULL);
    if (!text) return;
    int n = 0;
    tsm_buf out = {0};
    for (char *line = text; line < text + bytes;) {
        char *eol = memchr(line, '\n', (size_t)(text + bytes - line));
        if (!eol) eol = text + bytes;
        char *tab = memchr(line, '\t', (size_t)(eol - line));
        if (tab) {
            int sura = 0, ayah = 0;
            CHECK(sscanf(line, "%d:%d", &sura, &ayah) == 2);
            tsm_buf own = cps_n(tab + 1, (size_t)(eol - tab - 1));
            out.n = 0;
            tsm_script_convert(own.p, own.n, &out);
            tsm_span span;
            bool same = tsm_table_get(table, sura, ayah, &span) && tsm_cp_eq(out.p, out.n, span.phonemes, span.n);
            if (!same && failures < 5) fprintf(stderr, "converter differs from the table at %d:%d\n", sura, ayah);
            CHECK(same);
            tsm_buf_free(&own);
            n++;
        }
        line = eol + 1;
    }
    CHECK(n == 6236);
    tsm_buf_free(&out);
    free(text);

    tsm_buf t = cps("بNءa:5");
    CHECK(tsm_script_is_consonant(t.p, 1) && tsm_script_is_consonant(t.p + 1, 1) && tsm_script_is_consonant(t.p + 2, 1));
    CHECK(!tsm_script_is_consonant(t.p + 3, 1) && !tsm_script_is_consonant(t.p + 4, 1) && !tsm_script_is_consonant(t.p + 5, 1));
    CHECK(!tsm_script_is_consonant(t.p, 2) && !tsm_script_is_consonant(t.p, 0));
    tsm_buf_free(&t);
}

/* ---- 1. TasmeePhonemeTextTest ------------------------------------------------------------- */

/* Shadda and a short vowel render the same in either order; compare canonically (the
 * harakat's combining classes rise with their code points, U+064B..U+0652). */
static void canonical(tsm_buf *b) {
    for (int i = 1; i < b->n; i++)
        for (int j = i; j > 0 && b->p[j] >= 0x064B && b->p[j] <= 0x0652 && b->p[j - 1] >= 0x064B && b->p[j - 1] <= 0x0652 &&
                        b->p[j - 1] > b->p[j]; j--) {
            tsm_cp t = b->p[j];
            b->p[j] = b->p[j - 1];
            b->p[j - 1] = t;
        }
}

static void reads(const char *expected, const char *phonemes, int line) {
    tsm_buf e = cps(expected), p = cps(phonemes), out = {0};
    tsm_text_readable(p.p, p.n, &out);
    canonical(&e);
    canonical(&out);
    checks++;
    if (!tsm_cp_eq(e.p, e.n, out.p, out.n)) {
        failures++;
        char *got = tsm_utf8_encode(out.p, out.n, NULL);
        fprintf(stderr, "FAIL %s:%d: readable(%s) = %s, expected %s\n", __FILE__, line, phonemes, got, expected);
        free(got);
    }
    tsm_buf_free(&e);
    tsm_buf_free(&p);
    tsm_buf_free(&out);
}
#define READS(expected, phonemes) reads(expected, phonemes, __LINE__)

static void test_text(void) {
    /* fatiha words read as arabic */
    READS("الحَمدُ", "ءَلحَمدُ");
    READS("لِلَّاهِ", "لِللَااهِ");
    READS("رَبِّ", "رَببِ");
    READS("لعَالَمِين", "لعَاالَمِۦۦۦۦن");
    READS("الرَّحمَانِ", "ءَررَحمَاانِ");
    READS("مَالِكِ", "مَاالِكِ");
    READS("نَستَعِين", "نَستَعِۦۦۦۦن");
    /* hamza keeps its seat when it is not the article */
    READS("إِيَّاكَ", "ءِييَااكَ");
    READS("أَنعَمتَ", "ءَنعَمتَ");
    READS("أَلَم", "ءَلَم");
    /* tajweed marks and nasal signs are folded away */
    READS("أَحَد", "ءَحَدڇ");
    READS("مِن", "مِں");
    READS("", "");
}

/* ---- 1. TasmeeAyahLocatorTest ------------------------------------------------------------- */

/* The locator over a small mushaf: Al-Fatiha, Al-Ikhlas and 55:12-17, which holds one
 * repeated ayah twice. Rows as in the span table. */
typedef struct {
    int sura, ayah;
    const char *p;
    int cuts[10];
    int n_cuts;
} small_row;

static const small_row SMALL[] = {
    {1, 1, "بِسمِللَااهِررَحمَاانِررَحِۦۦۦۦم", {5, 12, 22, 32}, 4},
    {1, 2, "ءَلحَمدُلِللَااهِرَببِلعَاالَمِۦۦۦۦن", {8, 17, 22, 36}, 4},
    {1, 3, "ءَررَحمَاانِررَحِۦۦۦۦم", {12, 22}, 2},
    {1, 4, "مَاالِكِيَومِددِۦۦۦۦن", {8, 13, 21}, 3},
    {1, 5, "ءِييَااكَنَعبُدُوَءِييَااكَنَستَعِۦۦۦۦن", {9, 16, 27, 39}, 4},
    {1, 6, "ءِهدِنَصصِرَااطَلمُستَقِۦۦۦۦم", {7, 16, 29}, 3},
    {1, 7, "صِرَااطَللَذِۦۦنَءَنعَمتَعَلَيهِمغَيرِلمَغضُۥۥبِعَلَيهِموَلَضضَااااااللِۦۦۦۦن", {8, 17, 25, 33, 38, 48, 56, 58, 77}, 9},
    {55, 12, "وَلحَببُذُلعَصفِوَررَيحَاااان", {8, 10, 16, 29}, 4},
    {55, 13, "فَبِءَييِءَاالَااااءِرَببِكُمَااتُكَذذِبَاااان", {9, 21, 32, 46}, 4},
    {55, 14, "خَلَقَلءِںںںسَاانَمِںںںصَلصَاالِںںںكَلفَخخَاااار", {6, 18, 23, 32, 48}, 5},
    {55, 15, "وَخَلَقَلجَااااااننننَمِممممَاارِجِممممِننننَاااار", {8, 17, 22, 35, 40, 50}, 6},
    {55, 16, "فَبِءَييِءَاالَااااءِرَببِكُمَااتُكَذذِبَاااان", {9, 21, 32, 46}, 4},
    {55, 17, "رَببُلمَشرِقَينِوَرَببُلمَغرِبَييين", {5, 16, 23, 35}, 4},
    {112, 1, "قُلهُوَللَااهُءَحَدڇ", {3, 7, 14, 20}, 4},
    {112, 2, "ءَللَااهُصصَمَدڇ", {9, 16}, 2},
    {112, 3, "لَميَلِدڇوَلَميُۥۥلَدڇ", {3, 9, 14, 22}, 4},
    {112, 4, "وَلَميَكُللَهُۥۥكُفُوَنءَحَدڇ", {5, 9, 14, 23, 29}, 5},
};
#define N_SMALL ((int)(sizeof SMALL / sizeof SMALL[0]))

static const char *small_p(int sura, int ayah) {
    for (int i = 0; i < N_SMALL; i++)
        if (SMALL[i].sura == sura && SMALL[i].ayah == ayah) return SMALL[i].p;
    return "";
}

/* locate() over the concatenation of up to four UTF-8 pieces. */
static tsm_locate_result locate(tsm_locator *loc, const char *a, const char *b, const char *c, const char *d) {
    tsm_buf h = cps(a);
    const char *more[] = {b, c, d};
    for (int i = 0; i < 3; i++)
        if (more[i]) tsm_utf8_decode(more[i], strlen(more[i]), &h);
    tsm_locate_result r = tsm_locator_locate(loc, h.p, h.n);
    tsm_buf_free(&h);
    return r;
}

static int cp_len(const char *utf8) {
    tsm_buf b = cps(utf8);
    int n = b.n;
    tsm_buf_free(&b);
    return n;
}

static bool hit_is(tsm_locate_result r, int sura, int ayah, int word, int heard_start) {
    return r.kind == TSM_LOCATE_FOUND && r.sura == sura && r.ayah == ayah && r.word == word && r.heard_start == heard_start;
}

static void test_locator_small(void) {
    tsm_buf texts[sizeof SMALL / sizeof SMALL[0]];
    tsm_locator_row rows[sizeof SMALL / sizeof SMALL[0]];
    for (int i = 0; i < N_SMALL; i++) {
        texts[i] = cps(SMALL[i].p);
        rows[i].sura = SMALL[i].sura;
        rows[i].ayah = SMALL[i].ayah;
        rows[i].phonemes = texts[i].p;
        rows[i].n = texts[i].n;
        rows[i].cuts = SMALL[i].cuts;
        rows[i].n_cuts = SMALL[i].n_cuts;
    }
    tsm_locator *loc = tsm_locator_new(rows, N_SMALL);
    for (int i = 0; i < N_SMALL; i++) tsm_buf_free(&texts[i]);
    CHECK(tsm_locator_size(loc) > 0);
    tsm_locate_result r;

    /* a couple of words are not enough */
    CHECK(locate(loc, "قُلهُو", NULL, NULL, NULL).kind == TSM_LOCATE_LISTENING);

    /* ikhlas from its first word */
    CHECK(hit_is(locate(loc, small_p(112, 1), small_p(112, 2), NULL, NULL), 112, 1, 0, 0));

    /* istiadha before the recitation is skipped, not graded */
    const char *istiadha = "ءَعُۥۥذُبِللَااهِمِنَششَيطَاانِررَجِۦۦۦۦم";
    tsm_buf ist = cps(istiadha);
    CHECK(tsm_cp_eq(ist.p, ist.n, TSM_ISTIADHA, TSM_ISTIADHA_LEN));
    CHECK(hit_is(locate(loc, istiadha, small_p(112, 1), small_p(112, 2), NULL), 112, 1, 0, ist.n));
    tsm_buf_free(&ist);

    /* still inside the istiadha keeps listening */
    CHECK(locate(loc, "ءَعُۥۥذُبِللَااهِمِنَشش", NULL, NULL, NULL).kind == TSM_LOCATE_LISTENING);

    /* basmala then al-hamd starts al-fatiha at its first ayah */
    CHECK(hit_is(locate(loc, small_p(1, 1), small_p(1, 2), small_p(1, 3), NULL), 1, 1, 0, 0));

    /* basmala before another sura is an opening */
    r = locate(loc, small_p(1, 1), small_p(55, 14), NULL, NULL);
    CHECK(r.kind == TSM_LOCATE_FOUND && r.sura == 55 && r.ayah == 14 && r.heard_start == cp_len(small_p(1, 1)));

    /* an ayah opening on the letter the opening ends with keeps its first word */
    CHECK(hit_is(locate(loc, small_p(1, 1), small_p(1, 4), small_p(1, 5), NULL), 1, 4, 0, cp_len(small_p(1, 1))));
    CHECK(hit_is(locate(loc, istiadha, small_p(1, 4), small_p(1, 5), NULL), 1, 4, 0, cp_len(istiadha)));
    CHECK(hit_is(locate(loc, istiadha, small_p(1, 1), small_p(1, 4), small_p(1, 5)), 1, 4, 0,
                 cp_len(istiadha) + cp_len(small_p(1, 1))));
    /* the opening's own last letter, held, is not one */
    CHECK(hit_is(locate(loc, small_p(1, 1), "مم", small_p(112, 1), small_p(112, 2)), 112, 1, 0, cp_len(small_p(1, 1)) + 2));

    /* mid-ayah start reports the word: the third word of 1:2, then 1:3 */
    {
        tsm_buf h = cps(small_p(1, 2));
        tsm_buf tail = {0};
        tsm_buf_append(&tail, h.p + 17, h.n - 17);
        tsm_utf8_decode(small_p(1, 3), strlen(small_p(1, 3)), &tail);
        tsm_utf8_decode(small_p(1, 4), strlen(small_p(1, 4)), &tail);
        r = tsm_locator_locate(loc, tail.p, tail.n);
        CHECK(r.kind == TSM_LOCATE_FOUND && r.sura == 1 && r.ayah == 2 && r.word == 2);
        tsm_buf_free(&h);
        tsm_buf_free(&tail);
    }

    /* noise before the recitation is not where it starts: what the emulator mic produced
     * before an 18:10 clip, ahead of 112:2 */
    const char *noise = "كَشتَتحَمُدَن";
    CHECK(hit_is(locate(loc, noise, small_p(112, 2), small_p(112, 3), small_p(112, 4)), 112, 2, 0, cp_len(noise)));

    /* AU-TASMEEMATCH-K2-902 talk before the recitation does not stop it being found */
    const char *talk = "كَيفَحَالُكَيَاأَخِيتَعَالَهُنَاشُوفهَذَاالصَّوت";
    CHECK(hit_is(locate(loc, talk, small_p(55, 14), small_p(55, 15), NULL), 55, 14, 0, cp_len(talk)));

    /* AU-TASMEEMATCH-K2-903 a stray consonant matching the ayah before does not start there:
     * noise ending in the last letter of 112:1, ahead of 112:2 */
    const char *stray = "كَشتَتسُد";
    CHECK(hit_is(locate(loc, stray, small_p(112, 2), small_p(112, 3), small_p(112, 4)), 112, 2, 0, cp_len(stray)));

    /* AU-TASMEEMATCH-K2-903 a misheard first letter still starts on its word: the exact run
     * only begins a letter in */
    CHECK(hit_is(locate(loc, "كُلهُوَللَااهُءَحَدڇ", small_p(112, 2), small_p(112, 3), NULL), 112, 1, 0, 0));

    /* AU-TASMEEMATCH-K2-904 repeated ayah waits for what follows it */
    CHECK(locate(loc, small_p(55, 13), NULL, NULL, NULL).kind == TSM_LOCATE_AMBIGUOUS);
    CHECK(hit_is(locate(loc, small_p(55, 13), small_p(55, 14), NULL, NULL), 55, 13, 0, 0));
    r = locate(loc, small_p(55, 16), small_p(55, 17), NULL, NULL);
    CHECK(r.kind == TSM_LOCATE_FOUND && r.ayah == 16);

    /* a misread word does not stop the search: one word's last letter changed, plus a
     * dropped consonant in the next */
    r = locate(loc, "ءَللَااهُصصَمَت", "لَمیَلِدوَلَمیُۥۥلَدڇ", small_p(112, 4), NULL);
    CHECK(r.kind == TSM_LOCATE_FOUND && r.sura == 112 && r.ayah == 2);

    tsm_locator_free(loc);
}

/* java.util.Random, so the whole-mushaf tests sample the ayat the Kotlin ones do. */
typedef struct {
    uint64_t seed;
} jrandom;

static jrandom jrandom_new(int64_t seed) {
    jrandom r = {((uint64_t)seed ^ 0x5DEECE66DULL) & ((1ULL << 48) - 1)};
    return r;
}

static int32_t jnext(jrandom *r, int bits) {
    r->seed = (r->seed * 0x5DEECE66DULL + 0xBULL) & ((1ULL << 48) - 1);
    return (int32_t)(int64_t)(r->seed >> (48 - bits));
}

static int jnext_int(jrandom *r, int bound) {
    if ((bound & -bound) == bound) return (int)(((int64_t)bound * (int64_t)jnext(r, 31)) >> 31);
    for (;;) {
        int32_t bits = jnext(r, 31);
        int32_t val = bits % bound;
        if ((int64_t)bits - val + (bound - 1) <= INT32_MAX) return val;
    }
}

static double jnext_double(jrandom *r) {
    int64_t hi = jnext(r, 26), lo = jnext(r, 27);
    return (double)((hi << 27) + lo) * (1.0 / (double)(1LL << 53));
}

static void test_locator_whole_mushaf(void) {
    const char *path = getenv("TASMEE_SPANS");
    if (!path) return;
    size_t bytes;
    char *json = read_file(path, &bytes);
    CHECK(json != NULL);
    if (!json) return;
    tsm_table *all = tsm_table_parse(json, bytes);
    free(json);
    CHECK(all != NULL);
    if (!all) return;
    const int size = tsm_table_size(all);
    tsm_locator *big = tsm_locator_from_table(all);
    int sura, ayah, s2, a2;
    tsm_span span;

    /* whole mushaf finds every sampled ayah */
    jrandom random = jrandom_new(5);
    for (int trial = 0; trial < 30; trial++) {
        int i = jnext_int(&random, size - 3);
        tsm_buf heard = {0};
        for (int k = i; k < i + 3; k++) {
            tsm_table_row(all, k, &s2, &a2, &span);
            tsm_buf_append(&heard, span.phonemes, span.n);
        }
        tsm_table_row(all, i, &sura, &ayah, &span);
        tsm_locate_result r = {TSM_LOCATE_LISTENING, 0, 0, 0, 0};
        for (int len = 8; r.kind != TSM_LOCATE_FOUND && len <= heard.n; len += 6) r = tsm_locator_locate(big, heard.p, len);
        if (r.kind != TSM_LOCATE_FOUND) fprintf(stderr, "no hit for %d:%d\n", sura, ayah);
        CHECK(r.kind == TSM_LOCATE_FOUND);
        CHECK(r.kind != TSM_LOCATE_FOUND || (r.sura == sura && r.ayah == ayah));
        tsm_buf_free(&heard);
    }

    /* AU-TASMEEMATCH-K2-902 whole mushaf finds the ayah behind chatter and mishearing: word
     * by word as the engine delivers it, behind a few words of chatter and with one consonant
     * in seven misheard. Never the wrong ayah; nearly always found. */
    random = jrandom_new(11);
    tsm_buf consonants = cps("بتثجحخدذرزسشصضطظعغفقكلمنهوي");
    int found = 0;
    const int trials = 60;
    for (int trial = 0; trial < trials; trial++) {
        int i = jnext_int(&random, size - 3);
        tsm_buf heard = {0};
        for (int k = 0; k < 30; k++) {
            tsm_buf_push(&heard, consonants.p[jnext_int(&random, consonants.n)]);
            tsm_buf_push(&heard, 0x064E);
        }
        /* The words of the three ayat, misheard, all drawn before the search starts. */
        tsm_buf words = {0};
        int ends[1024], n_words = 0;
        for (int k = i; k < i + 3; k++) {
            tsm_table_row(all, k, &s2, &a2, &span);
            int prev = 0;
            for (int c = 0; c < span.n_cuts && n_words < 1024; c++) {
                for (int x = prev; x < span.cuts[c]; x++) {
                    tsm_cp ch = span.phonemes[x];
                    bool is_consonant = false;
                    for (int q = 0; q < consonants.n; q++) is_consonant |= consonants.p[q] == ch;
                    if (is_consonant && jnext_double(&random) < 0.15) ch = consonants.p[jnext_int(&random, consonants.n)];
                    tsm_buf_push(&words, ch);
                }
                prev = span.cuts[c];
                ends[n_words++] = words.n;
            }
        }
        tsm_table_row(all, i, &sura, &ayah, &span);
        tsm_locate_result r = {TSM_LOCATE_LISTENING, 0, 0, 0, 0};
        for (int w = 0, from = 0; w < n_words; from = ends[w], w++) {
            tsm_buf_append(&heard, words.p + from, ends[w] - from);
            r = tsm_locator_locate(big, heard.p, heard.n);
            if (r.kind == TSM_LOCATE_FOUND || r.kind == TSM_LOCATE_GAVE_UP) break;
        }
        if (r.kind == TSM_LOCATE_FOUND) {
            CHECK(r.sura == sura && r.ayah == ayah);
            found++;
        }
        tsm_buf_free(&words);
        tsm_buf_free(&heard);
    }
    if (found < trials * 9 / 10) fprintf(stderr, "found %d of %d\n", found, trials);
    CHECK(found >= trials * 9 / 10);
    tsm_buf_free(&consonants);
    tsm_locator_free(big);
    tsm_table_free(all);
}

/* ---- 2. The shared vectors ---------------------------------------------------------------- */

typedef struct {
    const tsm_table *table;
    int hidden[8];
    int n_hidden;
} lookup_t;

/* The table without the session's hidden ayat. */
static bool lookup(void *ctx, int sura, int ayah, tsm_span *out) {
    lookup_t *l = ctx;
    for (int i = 0; i < l->n_hidden; i++)
        if (l->hidden[i] == ayah) return false;
    return tsm_table_get(l->table, sura, ayah, out);
}

typedef struct {
    char **v;       /* expected output lines, as produced */
    int n, cap;
} lines_t;

static void emit(lines_t *l, sb_t *s) {
    if (l->n == l->cap) {
        l->cap = l->cap ? l->cap * 2 : 16;
        l->v = tsm_xrealloc(l->v, (size_t)l->cap * sizeof(char *));
    }
    l->v[l->n++] = s->p ? s->p : strcpy(tsm_xalloc(1), "");
    s->p = NULL;
    s->n = s->cap = 0;
}

static const char STATUS_LETTERS[] = "PCKHW";     /* tsm_word_status order */
static char status_letter(tsm_word_status s) { return STATUS_LETTERS[s]; }

static void dump(lines_t *out, const tsm_session *s) {
    for (int i = 0; i < s->n; i++) {
        const tsm_ayah *a = &s->ayahs[i];
        sb_t line = {0};
        sb_fmt(&line, "a\t%d %d", a->number, a->complete ? 1 : 0);
        for (int w = 0; w < a->n_words; w++) {
            sb_fmt(&line, "\t%c%s:", status_letter(a->words[w].status), a->words[w].excluded ? "x" : "");
            sb_cps(&line, a->words[w].spoken, a->words[w].spoken_len);
        }
        emit(out, &line);
    }
}

static void emit_refs(sb_t *line, const tsm_word_ref *refs, int n) {
    for (int i = 0; i < n; i++) sb_fmt(line, "%s%d.%d", i ? " " : "", refs[i].ayah_idx, refs[i].word_idx);
}

/* Splits a line at tabs, in place; returns the field count. */
static int fields(char *line, char **f, int max) {
    int n = 0;
    f[n++] = line;
    for (char *p = line; *p && n < max; p++)
        if (*p == '\t') {
            *p = '\0';
            f[n++] = p + 1;
        }
    return n;
}

static void test_vectors(const tsm_table *table) {
    size_t bytes;
    char *text = read_file(VECTORS_PATH, &bytes);
    CHECK(text != NULL);
    if (!text) return;

    /* Lines, in place. */
    int n_lines = 0, cap = 1 << 16;
    char **lines = tsm_xalloc((size_t)cap * sizeof(char *));
    for (char *p = text; p < text + bytes;) {
        char *eol = memchr(p, '\n', (size_t)(text + bytes - p));
        if (!eol) eol = text + bytes;
        *eol = '\0';
        if (n_lines == cap) lines = tsm_xrealloc(lines, (size_t)(cap *= 2) * sizeof(char *));
        lines[n_lines++] = p;
        p = eol + 1;
    }

    int sura = 0;
    lookup_t look = {table, {0}, 0};
    tsm_session *committed = tsm_session_new();
    tsm_lane *lane = tsm_lane_new(lookup, &look);
    tsm_locator *locator = NULL;
    tsm_heard heard = {{0}, {0}};
    tsm_buf ta_text = cps("حَامِيَةً");
    int counts[26] = {0}, bad = 0;

    for (int li = 0; li < n_lines; li++) {
        char *line = lines[li];
        if (line[0] == '\0' || line[0] == '#') continue;
        if (line[0] < 'A' || line[0] > 'Z') {
            /* An output line no input claimed. */
            if (bad++ < 10) fprintf(stderr, "vectors line %d: unexpected output line\n", li + 1);
            continue;
        }
        const char kind = line[0];
        counts[kind - 'A']++;
        char *copy = strcpy(tsm_xalloc(strlen(line) + 1), line);
        char *f[8] = {0};
        int nf = fields(copy, f, 8);
        lines_t out = {NULL, 0, 0};
        sb_t sb = {0};
        bool dump_committed = false;

        switch (kind) {
        case 'T': {
            tsm_buf p = cps(f[1]), r = {0};
            tsm_text_readable(p.p, p.n, &r);
            sb_fmt(&sb, "=\t");
            sb_cps(&sb, r.p, r.n);
            emit(&out, &sb);
            tsm_buf_free(&p);
            tsm_buf_free(&r);
            break;
        }
        case 'M': {
            int cuts[512], n_cuts = 0;
            for (char *p = f[2]; *p && n_cuts < 512;) {
                cuts[n_cuts++] = (int)strtol(p, &p, 10);
                if (*p == ',') p++;
            }
            tsm_buf expected = cps(f[3]), h = cps(f[4]), before = cps(nf > 5 ? f[5] : "");
            tsm_ayah_result *r = tsm_matcher_grade(expected.p, expected.n, cuts, n_cuts, h.p, h.n, f[1][0] == '1', before.p, before.n);
            sb_fmt(&sb, "=\t%d %d %d %d %d %d %d %d %d %d %d %d %d\t", r->cursor, r->matched, r->heard_length, r->span_length,
                   r->remainder_length, r->prefix_length, r->repeated, tsm_result_anchored(r), tsm_result_anchored_with_remainder(r),
                   tsm_result_strong_anchor(r), tsm_result_finished(r), tsm_result_starts_at_first_word(r), tsm_result_judged_words(r));
            sb_cps(&sb, r->heard + r->remainder_start, r->heard_len - r->remainder_start);
            emit(&out, &sb);
            for (int w = 0; w < r->n_words; w++) {
                const tsm_word_result *word = &r->words[w];
                /* The word's expected text is the slice its cuts give. */
                int from = w == 0 ? 0 : cuts[w - 1];
                CHECK(word->exp_from == (from < expected.n ? from : expected.n) &&
                      word->exp_to == (cuts[w] < expected.n ? cuts[w] : expected.n) &&
                      tsm_cp_eq(r->expected + word->exp_from, word->exp_to - word->exp_from, expected.p + word->exp_from,
                                word->exp_to - word->exp_from));
                sb_fmt(&sb, "w\t%d %s %d %d\t", word->word_index, tsm_grade_name(word->grade), word->end_heard ? 1 : 0,
                       word->exp_to - word->exp_from);
                sb_cps(&sb, r->heard + word->heard_from, word->heard_to - word->heard_from);
                emit(&out, &sb);
            }
            tsm_ayah_result_free(r);
            tsm_buf_free(&expected);
            tsm_buf_free(&h);
            tsm_buf_free(&before);
            break;
        }
        case 'S': {
            sura = atoi(f[1]);
            tsm_session_free(committed);
            committed = tsm_session_new();
            for (char *p = f[2]; *p;) {
                int number = (int)strtol(p, &p, 10);
                int words = (int)strtol(p + 1, &p, 10);
                int ta = (int)strtol(p + 1, &p, 10);
                int idx = tsm_session_add_ayah(committed, number, words);
                if (ta && words > 0) committed->ayahs[idx].words[words - 1].ta_end = tsm_text_ends_in_ta_marbuta(ta_text.p, ta_text.n);
                if (idx == 0 && words > 0) committed->ayahs[0].words[0].status = TSM_WORD_CURRENT;
                if (*p == ' ') p++;
            }
            look.n_hidden = 0;
            for (char *p = nf > 3 ? f[3] : ""; *p && look.n_hidden < 8;) {
                look.hidden[look.n_hidden++] = (int)strtol(p, &p, 10);
                if (*p == ',') p++;
            }
            tsm_lane_free(lane);
            lane = tsm_lane_new(lookup, &look);
            dump_committed = true;
            break;
        }
        case 'E': case 'A': case 'X': case 'Q': {
            char *p = f[1];
            tsm_word_ref ref;
            ref.ayah_idx = (int)strtol(p, &p, 10);
            ref.word_idx = (int)strtol(p, &p, 10);
            if (kind == 'E') {
                tsm_session_exclude(committed, ref);
            } else if (kind == 'A') {
                tsm_session_advance_cursor_after(committed, ref);
            } else if (kind == 'X') {
                while (*p == ' ') p++;
                const char *letter = strchr(STATUS_LETTERS, *p);
                tsm_word_status st = (tsm_word_status)(letter ? letter - STATUS_LETTERS : 0);
                tsm_buf spoken = cps(nf > 2 ? f[2] : "");
                tsm_session_mark(committed, ref, spoken.p, spoken.n, st);
                tsm_buf_free(&spoken);
            } else {
                int span = (int)strtol(p, &p, 10);
                tsm_word_ref *refs = tsm_xalloc(((size_t)span + 1) * sizeof *refs);
                sb_fmt(&sb, "=\t");
                emit_refs(&sb, refs, tsm_session_refs_before(committed, ref, span, refs));
                sb_fmt(&sb, "\t");
                emit_refs(&sb, refs, tsm_session_refs_after(committed, ref, span, refs));
                sb_fmt(&sb, "\t");
                emit_refs(&sb, refs, tsm_session_window(committed, ref, span, refs));
                emit(&out, &sb);
                free(refs);
            }
            dump_committed = kind != 'Q';
            break;
        }
        case 'D':
            tsm_session_seed_cursor(committed, atoi(f[1]));
            dump_committed = true;
            break;
        case 'C': {
            char *p = f[1];
            int from = (int)strtol(p, &p, 10);
            tsm_session_complete_crossed_ayahs(committed, from, (int)strtol(p, &p, 10));
            dump_committed = true;
            break;
        }
        case 'R':
            tsm_lane_reset(lane);
            break;
        case 'J': {
            bool is_final = f[1][0] == '1', judge_tail = f[1][2] == '1';
            tsm_buf said = cps(nf > 2 ? f[2] : "");
            tsm_session *session = tsm_session_copy(committed);
            tsm_outcome outcome = tsm_lane_judge(lane, session, sura, said.p, said.n, is_final, judge_tail);
            static const char *const OUTCOMES[] = {"NOT_APPLICABLE", "UNCHANGED", "GRADED"};
            sb_fmt(&sb, "=\t%s %d %d ", OUTCOMES[outcome], tsm_session_current_ayah_index(session), tsm_session_all_complete(session));
            tsm_word_ref cursor;
            if (tsm_session_find_cursor(session, &cursor)) sb_fmt(&sb, "%d.%d", cursor.ayah_idx, cursor.word_idx);
            else sb_fmt(&sb, "-");
            emit(&out, &sb);
            dump(&out, session);
            if (is_final && outcome == TSM_OUTCOME_GRADED) {
                tsm_session_free(committed);
                committed = session;
            } else {
                tsm_session_free(session);
            }
            tsm_buf_free(&said);
            break;
        }
        case 'B': {
            char *p = f[1];
            int s = (int)strtol(p, &p, 10);
            int from = (int)strtol(p, &p, 10);
            tsm_session *built = tsm_session_of(tsm_table_spans, (void *)table, s, from, (int)strtol(p, &p, 10));
            dump(&out, built);
            tsm_session_free(built);
            break;
        }
        case 'N':
            tsm_locator_free(locator);
            locator = tsm_locator_from_table(table);
            break;
        case 'L': {
            tsm_buf h = cps(nf > 1 ? f[1] : "");
            tsm_locate_result r = tsm_locator_locate(locator, h.p, h.n);
            if (r.kind == TSM_LOCATE_FOUND) sb_fmt(&sb, "=\tFOUND %d %d %d %d", r.sura, r.ayah, r.word, r.heard_start);
            else sb_fmt(&sb, "=\t%s", r.kind == TSM_LOCATE_LISTENING ? "LISTENING" : r.kind == TSM_LOCATE_AMBIGUOUS ? "AMBIGUOUS" : "GAVE_UP");
            emit(&out, &sb);
            tsm_buf_free(&h);
            break;
        }
        case 'G':
            tsm_heard_reset(&heard);
            break;
        case 'P': case 'F': {
            tsm_buf t = cps(nf > 1 ? f[1] : "");
            if (kind == 'P') tsm_heard_partial(&heard, t.p, t.n);
            else tsm_heard_final(&heard, t.p, t.n);
            t.n = 0;
            tsm_heard_text(&heard, &t);
            sb_fmt(&sb, "=\t");
            sb_cps(&sb, t.p, t.n);
            emit(&out, &sb);
            tsm_buf_free(&t);
            break;
        }
        case 'O': {
            tsm_handoff h = tsm_heard_handoff(&heard, atoi(f[1]));
            sb_fmt(&sb, "=\t%d %d\t", h.final != NULL, h.drop_prefix);
            sb_cps(&sb, h.final, h.final_len);
            sb_fmt(&sb, "\t");
            sb_cps(&sb, h.partial, h.partial_len);
            emit(&out, &sb);
            break;
        }
        default:
            if (bad++ < 10) fprintf(stderr, "vectors line %d: unknown record %c\n", li + 1, kind);
        }
        if (dump_committed) dump(&out, committed);

        /* The lines that follow are this record's output, exactly. */
        for (int k = 0; k < out.n; k++) {
            const char *want = li + 1 + k < n_lines ? lines[li + 1 + k] : "<end of file>";
            if (strcmp(want, out.v[k]) != 0 && bad++ < 10)
                fprintf(stderr, "vectors line %d (%c record at line %d):\nexpected: %s\n  actual: %s\n", li + 2 + k, kind, li + 1, want, out.v[k]);
            free(out.v[k]);
        }
        li += out.n;
        free(out.v);
        free(sb.p);
        free(copy);
    }
    checks++;
    if (bad) failures++;
    printf("vectors:");
    for (int k = 0; k < 26; k++)
        if (counts[k]) printf(" %c=%d", 'A' + k, counts[k]);
    printf(" (%d lines), %d mismatched\n", n_lines, bad);
    CHECK(counts['M' - 'A'] > 1000 && counts['J' - 'A'] > 1000 && counts['L' - 'A'] > 50);

    tsm_buf_free(&ta_text);
    tsm_heard_free(&heard);
    tsm_locator_free(locator);
    tsm_lane_free(lane);
    tsm_session_free(committed);
    free(lines);
    free(text);
}

/* The grade of word `w` of an ayah read as written, its last letter followed by the sign of
 * no qalqalah. */
static tsm_grade grade_with_no_qalqalah(const tsm_table *table, int sura, int ayah, int w) {
    tsm_span e;
    CHECK(tsm_table_get(table, sura, ayah, &e));
    int at = e.cuts[w] - 1;
    while (at > 0 && !tsm_script_is_consonant(&e.phonemes[at], 1)) at--;
    tsm_buf heard = {0};
    tsm_buf_append(&heard, e.phonemes, at + 1);
    tsm_buf_push(&heard, TSM_NO_QALQALAH);
    tsm_buf_append(&heard, e.phonemes + at + 1, e.n - at - 1);
    tsm_ayah_result *r = tsm_matcher_grade(e.phonemes, e.n, e.cuts, e.n_cuts, heard.p, heard.n, true, NULL, 0);
    tsm_grade g = r->words[w].grade;
    last_reason = r->words[w].reason;
    tsm_ayah_result_free(r);
    tsm_buf_free(&heard);
    return g;
}

/* The last word of an ayah read as written up to its last letter, then `after` (a NUL-ended
 * string of code points, "" for nothing): its grade when the segment is `complete`. */
static tsm_grade grade_without_last_letter(const tsm_table *table, int sura, int ayah, bool complete, const tsm_cp *after) {
    tsm_span e;
    CHECK(tsm_table_get(table, sura, ayah, &e));
    int at = e.n - 1;
    while (at > 0 && !tsm_script_is_consonant(&e.phonemes[at], 1)) at--;
    tsm_buf heard = {0};
    tsm_buf_append(&heard, e.phonemes, at);
    while (*after) tsm_buf_push(&heard, *after++);
    tsm_ayah_result *r = tsm_matcher_grade(e.phonemes, e.n, e.cuts, e.n_cuts, heard.p, heard.n, complete, NULL, 0);
    const tsm_word_result *w = &r->words[e.n_cuts - 1];
    tsm_grade g = w->grade;
    last_reason = w->reason;
    CHECK(!w->end_heard);
    tsm_ayah_result_free(r);
    tsm_buf_free(&heard);
    return g;
}

/* 16 kHz audio of a vowel that stops at 0.5 s, then quiet; with a release 60 ms into the
 * closure when `release`. The letter's token time is 0.7 s, as late as the model writes it. */
static float *stop_audio(bool release, size_t n) {
    float *pcm = tsm_xalloc(sizeof(float) * n);
    uint32_t seed = 12345;
    for (size_t i = 0; i < n; i++) {
        seed = seed * 1664525u + 1013904223u;
        const float noise = ((float)(seed >> 8) / 16777216.0f - 0.5f) * 0.002f;
        const double t = (double)i / 16000;
        float v = t < 0.5 ? 0.3f * (float)sin(2 * 3.14159265358979 * 180 * t) : 0.0f;
        if (t >= 0.45 && t < 0.5) v *= (float)((0.5 - t) / 0.05);                  /* the closure */
        if (release && t >= 0.56 && t < 0.62) v = noise * 60.0f * (float)((0.62 - t) / 0.06);   /* burst */
        pcm[i] = v + noise;
    }
    return pcm;
}

/*
 * Qalqalah at a stop. The engine writes the sign of no qalqalah after a final's last letter
 * when the audio shows no release; the grader marks the word where that letter ends it.
 */
static void test_qalqalah(const tsm_table *table) {
    float *with = stop_audio(true, 24000), *without = stop_audio(false, 24000);
    CHECK(!tsm_qalqalah_missing(with, 24000, 0.7));
    CHECK(tsm_qalqalah_missing(without, 24000, 0.7));
    /* Audio that ends at the letter cannot tell. */
    CHECK(!tsm_qalqalah_missing(without, 12000, 0.7));
    free(with);
    free(without);

    /* ٱلۡغُيُوبِ, the last word of 5:109, is marked; عَلَّٰمُ before it, which ends on a meem, is not. */
    CHECK(grade_with_no_qalqalah(table, 5, 109, 14) == TSM_GRADE_HARAKAT && last_reason == TSM_REASON_QALQALAH);
    CHECK(grade_with_no_qalqalah(table, 5, 109, 13) == TSM_GRADE_CORRECT && last_reason == TSM_REASON_NONE);

    /* With no release the closure is quiet, and the model often writes the word without the
     * letter: at the end of a segment that is the same mistake. أَحَدٌ (112:1) heard as
     * ءَحَ was left unjudged, ٱلۡفَلَقِ (113:1) heard as ٱلۡفَلَ passed. */
    static const tsm_cp none[] = {0}, other[] = {0x0636, 0};
    CHECK(grade_without_last_letter(table, 112, 1, true, none) == TSM_GRADE_HARAKAT && last_reason == TSM_REASON_QALQALAH);
    CHECK(grade_without_last_letter(table, 113, 1, true, none) == TSM_GRADE_HARAKAT && last_reason == TSM_REASON_QALQALAH);
    /* Not while the reciter may still be saying it, nor with another letter said after it. */
    CHECK(grade_without_last_letter(table, 112, 1, false, none) == TSM_GRADE_PENDING);
    CHECK(grade_without_last_letter(table, 112, 1, true, other) != TSM_GRADE_HARAKAT);
    /* A last letter that is no qalqalah letter: the meem of 1:1. */
    CHECK(grade_without_last_letter(table, 1, 1, true, none) != TSM_GRADE_HARAKAT);
}

int main(void) {
    size_t bytes;
    char *json = read_file(SPANS_PATH, &bytes);
    if (!json) {
        fprintf(stderr, "cannot read %s: run from the repository root\n", SPANS_PATH);
        return 2;
    }
    tsm_table *table = tsm_table_parse(json, bytes);
    free(json);
    CHECK(table != NULL);
    if (!table) return 1;
    CHECK(tsm_table_size(table) == 6236);

    test_strings();
    test_table_reader();
    test_script(table);
    test_text();
    test_lane_switches(table);
    test_lane_last_word(table);
    test_lane_last_word_replaced(table);
    test_added(table);
    test_lane_run_on(table);
    test_lane_partial_keeps(table);
    test_conjunction(table);
    test_madd_held(table);
    test_qalqalah(table);
    test_locator_small();
    test_locator_whole_mushaf();
    test_vectors(table);

    tsm_table_free(table);
    printf("%s: %d checks, %d failed\n", failures ? "FAILED" : "ok", checks, failures);
    return failures ? 1 : 0;
}
