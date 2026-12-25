/*
 * tsm_checker. Run from the repository root (it reads the shipped model and span table):
 *
 *   1. The Python package's GradeTest, ported: transcripts graded through the checker.
 *   2. Audio: silence is heard as nothing; a session is the same however the audio is cut
 *      into pieces, as floats or as PCM16; nothing is heard once it is done.
 */
#include "tsm_grader.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SPANS_PATH "Sources/TasmeeEngine/Resources/tasmee/word_spans.json"
#define MODEL_PATH "Sources/TasmeeEngine/Model/tasmee/model.tsm"

static int failures = 0, checks = 0;

#define CHECK(cond) \
    do { \
        checks++; \
        if (!(cond)) { \
            failures++; \
            if (failures <= 20) fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        } \
    } while (0)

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

/* The table's phonemes of ayat from..to, one after another. */
static tsm_buf passage(const tsm_table *table, int sura, int from, int to) {
    tsm_buf b = {0};
    for (int a = from; a <= to; a++) {
        tsm_span span;
        if (tsm_table_get(table, sura, a, &span)) tsm_buf_append(&b, span.phonemes, span.n);
    }
    return b;
}

/* The first place `what` starts in s at or after `from`, or -1. */
static int find(const tsm_buf *s, const tsm_buf *what, int from) {
    for (int i = from; i + what->n <= s->n; i++)
        if (tsm_cp_eq(s->p + i, what->n, what->p, what->n)) return i;
    return -1;
}

/* s with its first `what` replaced by `with`. */
static tsm_buf replaced(const tsm_buf *s, const char *what, const char *with) {
    tsm_buf w = cps(what), r = cps(with), out = {0};
    const int at = find(s, &w, 0);
    CHECK(at >= 0);
    if (at >= 0) {
        tsm_buf_append(&out, s->p, at);
        tsm_buf_append(&out, r.p, r.n);
        tsm_buf_append(&out, s->p + at + w.n, s->n - at - w.n);
    }
    tsm_buf_free(&w);
    tsm_buf_free(&r);
    return out;
}

static bool all_status(const tsm_ayah *a, int from, int to, tsm_word_status status) {
    for (int i = from; i < to; i++) if (a->words[i].status != status) return false;
    return true;
}

static void test_text(const tsm_table *table) {
    /* A reading as written is all correct. */
    tsm_checker *c = tsm_checker_new(NULL, table, 1, 1, 0);
    CHECK(c != NULL);
    tsm_buf said = passage(table, 1, 1, 7);
    CHECK(!tsm_checker_done(c));
    CHECK(tsm_checker_hear(c, said.p, said.n, true));
    CHECK(tsm_checker_done(c));
    const tsm_session *s = tsm_checker_session(c);
    CHECK(s->n == 7);
    for (int a = 0; a < s->n; a++) CHECK(s->ayahs[a].complete && all_status(&s->ayahs[a], 0, s->ayahs[a].n_words, TSM_WORD_CORRECT));
    int n = 0;
    const tsm_cp *word = tsm_checker_expected(c, 0, 0, &n);
    tsm_buf bism = cps("بِسمِ");
    CHECK(tsm_cp_eq(word, n, bism.p, bism.n));
    CHECK(tsm_checker_expected(c, 7, 0, &n) == NULL && n == 0);
    CHECK(tsm_checker_expected(c, 0, 99, &n) == NULL && n == 0);
    CHECK(tsm_checker_sura(c) == 1);
    /* Done: nothing more is heard, and audio without a model is nothing. */
    CHECK(!tsm_checker_hear(c, said.p, said.n, true));
    const float quiet[160] = {0};
    CHECK(!tsm_checker_feed(c, quiet, 160));
    CHECK(!tsm_checker_end(c));
    tsm_buf_free(&bism);
    tsm_checker_free(c);

    /* A lazim madd cut short is a madd mistake. */
    tsm_buf cut = replaced(&said, "ضضَاااااال", "ضضَااال");
    c = tsm_checker_new(NULL, table, 1, 1, 0);
    tsm_checker_hear(c, cut.p, cut.n, true);
    const tsm_ayah *last = &tsm_checker_session(c)->ayahs[6];
    CHECK(last->n_words == 9 && last->words[8].status == TSM_WORD_HARAKAT && last->words[8].reason == TSM_REASON_MADD);
    CHECK(all_status(last, 0, 8, TSM_WORD_CORRECT));
    tsm_buf_free(&cut);
    tsm_buf_free(&said);
    tsm_checker_free(c);

    /* A ghunnah left out is a ghunnah mistake: 5:109 as written, but for the engine's sign of
     * no ghunnah after the noon of إِنَّكَ, word 11. */
    tsm_span span;
    CHECK(tsm_table_get(table, 5, 109, &span));
    tsm_buf whole = {0}, noon = cps("نن"), sign = {0};
    tsm_buf_append(&whole, span.phonemes, span.n);
    const int at = find(&whole, &noon, span.cuts[10]);
    CHECK(at >= 0);
    tsm_buf_append(&sign, whole.p, at + 2);
    tsm_buf_push(&sign, TSM_NO_GHUNNAH);
    tsm_buf_append(&sign, whole.p + at + 2, whole.n - at - 2);
    c = tsm_checker_new(NULL, table, 5, 109, 109);
    tsm_checker_hear(c, sign.p, sign.n, true);
    const tsm_ayah *ayah = &tsm_checker_session(c)->ayahs[0];
    CHECK(ayah->words[11].status == TSM_WORD_HARAKAT && ayah->words[11].reason == TSM_REASON_GHUNNAH);
    CHECK(ayah->words[10].status == TSM_WORD_CORRECT && ayah->words[10].reason == TSM_REASON_NONE);
    tsm_buf_free(&noon);
    tsm_buf_free(&sign);
    tsm_checker_free(c);

    /* A stop with no qalqalah: the same ayah ends on the ب of الغيوب, word 14, and the engine
     * writes its sign of no qalqalah after it. */
    tsm_buf_push(&whole, TSM_NO_QALQALAH);
    c = tsm_checker_new(NULL, table, 5, 109, 109);
    tsm_checker_hear(c, whole.p, whole.n, true);
    ayah = &tsm_checker_session(c)->ayahs[0];
    CHECK(ayah->words[14].status == TSM_WORD_HARAKAT && ayah->words[14].reason == TSM_REASON_QALQALAH);
    CHECK(ayah->words[13].status == TSM_WORD_CORRECT && ayah->words[13].reason == TSM_REASON_NONE);
    tsm_buf_free(&whole);
    tsm_checker_free(c);

    /* A wrong word says what was heard. */
    said = passage(table, 114, 1, 1);
    tsm_buf wrong = replaced(&said, "قُل", "كُل");
    c = tsm_checker_new(NULL, table, 114, 1, 1);
    tsm_checker_hear(c, wrong.p, wrong.n, true);
    ayah = &tsm_checker_session(c)->ayahs[0];
    CHECK(ayah->n_words == 4 && ayah->words[0].status == TSM_WORD_WRONG && ayah->words[0].spoken_len > 0);
    bool lam = false;
    for (int i = 0; i < ayah->words[0].spoken_len; i++) lam |= ayah->words[0].spoken[i] == 0x0644;
    CHECK(lam);
    CHECK(all_status(ayah, 1, 4, TSM_WORD_CORRECT));
    tsm_buf_free(&wrong);
    tsm_buf_free(&said);
    tsm_checker_free(c);

    /* The range defaults to the end of the sura. */
    c = tsm_checker_new(NULL, table, 114, 1, 0);
    s = tsm_checker_session(c);
    CHECK(s->n == 6 && s->ayahs[0].number == 1 && s->ayahs[5].number == 6);
    CHECK(tsm_checker_current_ayah(c) == 0);
    tsm_checker_free(c);
    c = tsm_checker_new(NULL, table, 114, 3, 4);
    s = tsm_checker_session(c);
    CHECK(s->n == 2 && s->ayahs[0].number == 3 && s->ayahs[1].number == 4);
    tsm_checker_free(c);
    /* A range wider than any sura is the ayat there are, found at once. */
    c = tsm_checker_new(NULL, table, 114, INT_MIN, INT_MAX);
    s = tsm_checker_session(c);
    CHECK(s->n == 6 && s->ayahs[0].number == 1 && s->ayahs[5].number == 6);
    tsm_checker_free(c);
    CHECK(tsm_checker_new(NULL, table, 115, 1, 0) == NULL);
    CHECK(tsm_checker_new(NULL, NULL, 1, 1, 0) == NULL);

    /* A partial shows and does not commit: the final after it decides. */
    said = passage(table, 114, 1, 1);
    c = tsm_checker_new(NULL, table, 114, 1, 2);
    CHECK(tsm_checker_hear(c, said.p, said.n, false));
    CHECK(!tsm_checker_done(c));
    CHECK(tsm_checker_hear(c, said.p, said.n, true));
    CHECK(tsm_checker_session(c)->ayahs[0].complete && !tsm_checker_session(c)->ayahs[1].complete);
    CHECK(tsm_checker_current_ayah(c) == 1);
    tsm_buf_free(&said);

    /* The last word's mushaf text: a ta marbuta is stopped on with a ha. */
    tsm_buf ta = cps("ٱلۡجِنَّةِ");
    tsm_checker_set_last_word(c, 1, ta.p, ta.n);
    CHECK(tsm_checker_session(c)->ayahs[1].words[tsm_checker_session(c)->ayahs[1].n_words - 1].ta_end);
    tsm_checker_set_last_word(c, 9, ta.p, ta.n);          /* outside the session: ignored */
    tsm_buf_free(&ta);
    tsm_checker_free(c);
    tsm_checker_free(NULL);
}

/* What a session came to, for comparing two of them. */
static uint64_t session_hash(const tsm_session *s) {
    uint64_t h = 14695981039346656037ull;
    for (int a = 0; a < s->n; a++) {
        h = (h ^ (uint64_t)s->ayahs[a].complete) * 1099511628211ull;
        for (int i = 0; i < s->ayahs[a].n_words; i++) {
            const tsm_word *w = &s->ayahs[a].words[i];
            h = (h ^ (uint64_t)w->status) * 1099511628211ull;
            h = (h ^ (uint64_t)w->reason) * 1099511628211ull;
            for (int k = 0; k < w->spoken_len; k++) h = (h ^ w->spoken[k]) * 1099511628211ull;
        }
    }
    return h;
}

/* test_engine's made-up voice: integer arithmetic only, so the samples are the same everywhere. */
static float *voice(size_t n) {
    float *pcm = malloc(sizeof(float) * n);
    uint32_t lcg = 12345;
    for (size_t i = 0; i < n; i++) {
        const size_t t = i % 48000;
        int v = 0;
        if (t < 32000) {
            const int pitch = 90 + (int)((i / 4000) % 7) * 11;
            for (int h = 1; h <= 5; h++) {
                const int phase = (int)((i * (size_t)h) % (size_t)pitch);
                const int tri = phase * 2 < pitch ? phase * 4 - pitch : 3 * pitch - phase * 4;
                v += tri * 6000 / (pitch * h);
            }
            const int env = (int)(t % 4000) < 400 ? (int)(t % 4000) : 400;
            v = v * env / 400;
        }
        lcg = lcg * 1664525u + 1013904223u;
        v += (int)(lcg >> 24) - 128;
        pcm[i] = (float)v / 32768.0f;
    }
    return pcm;
}

static void test_audio(const tsm_model *model, const tsm_table *table) {
    /* Silence is heard as nothing: the cursor waits on the first word. */
    tsm_checker *c = tsm_checker_new(model, table, 114, 1, 1);
    float *quiet = calloc(48000, sizeof(float));
    CHECK(!tsm_checker_feed(c, quiet, 48000));
    CHECK(!tsm_checker_end(c));
    const tsm_ayah *ayah = &tsm_checker_session(c)->ayahs[0];
    CHECK(ayah->words[0].status == TSM_WORD_CURRENT && all_status(ayah, 1, 4, TSM_WORD_PENDING));
    CHECK(tsm_checker_error(c) == NULL && !tsm_checker_done(c));
    bool speech = true;
    CHECK(tsm_checker_level(c, &speech) == 0.0f && !speech);
    tsm_checker_free(c);
    free(quiet);

    /* A microphone closed and opened again goes on with the passage, and its silence is
     * counted from where it opened: six quiet seconds, closed, then ten more. */
    c = tsm_checker_new(model, table, 114, 1, 1);
    quiet = calloc(160000, sizeof(float));
    tsm_checker_feed(c, quiet, 96000);
    tsm_checker_end(c);
    tsm_checker_feed(c, quiet, 158400);
    CHECK(tsm_checker_error(c) == NULL);
    tsm_checker_feed(c, quiet, 1600);
    CHECK(tsm_checker_error(c) && !strcmp(tsm_checker_error(c), "mic-silent"));
    tsm_checker_end(c);
    CHECK(tsm_checker_error(c) != NULL);                   /* it stands until the next audio */
    tsm_checker_feed(c, quiet, 1600);
    CHECK(tsm_checker_error(c) == NULL);
    tsm_checker_free(c);
    free(quiet);

    /* A session is the same however the audio arrives: whole, in uneven pieces, as PCM16.
     * The voice is a buzz, not a recitation: what it is graded as does not matter here, only
     * that it is graded the same. */
    const size_t n = 9 * 16000;
    float *pcm = voice(n);
    int16_t *ints = malloc(sizeof(int16_t) * n);
    for (size_t i = 0; i < n; i++) ints[i] = (int16_t)(pcm[i] * 32768.0f);       /* exact: voice() made them of ints */
    uint64_t want = 0;
    for (int form = 0; form < 3; form++) {
        c = tsm_checker_new(model, table, 1, 1, 0);
        if (form == 0) tsm_checker_feed(c, pcm, n);
        else if (form == 1) for (size_t at = 0, step = 37; at < n; at += step, step = step * 7 % 4001 + 1) tsm_checker_feed(c, pcm + at, at + step > n ? n - at : step);
        else for (size_t at = 0; at < n; at += 333) tsm_checker_feed_pcm16(c, ints + at, at + 333 > n ? n - at : 333);
        tsm_checker_end(c);
        CHECK(tsm_checker_error(c) == NULL);
        CHECK(tsm_checker_level(c, NULL) >= 0.0f && tsm_checker_level(c, NULL) <= 1.0f);
        const uint64_t got = session_hash(tsm_checker_session(c));
        if (form == 0) want = got;
        CHECK(got == want);
        tsm_checker_free(c);
    }
    free(ints);
    free(pcm);
}

/* A table whose cuts do not lie in its rows is no table: up to 0.6.0 it was parsed, and the
 * checker read a word's letters from past the end of the row (or from before it). */
static void test_bad_cuts(const tsm_table *table) {
    static const char *const bad[] = {
        "{\"1:1\":{\"p\":\"\\u0628\\u064e\",\"cuts\":[100000]}}",    /* past the row */
        "{\"1:1\":{\"p\":\"\\u0628\\u064e\",\"cuts\":[-5,2]}}",      /* before it */
        "{\"1:1\":{\"p\":\"\\u0628\\u064e\",\"cuts\":[2,1]}}",       /* backwards */
        "{\"1:1\":{\"cuts\":[3],\"p\":\"\\u0628\\u064e\"}}",          /* the cuts before the text they cut */
    };
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) CHECK(tsm_table_parse(bad[i], strlen(bad[i])) == NULL);
    static const char good[] = "{\"1:1\":{\"cuts\":[1,2],\"p\":\"\\u0628\\u064e\"}}";
    tsm_table *t = tsm_table_parse(good, strlen(good));
    CHECK(t != NULL);
    tsm_checker *c = t ? tsm_checker_new(NULL, t, 1, 1, 1) : NULL;
    int n = 0;
    CHECK(c && tsm_checker_expected(c, 0, 1, &n) && n == 1);
    tsm_checker_free(c);
    tsm_table_free(t);
    /* An ayah number no sura has, at the end of what an int holds. */
    CHECK(tsm_checker_new(NULL, table, 1, INT_MAX, 0) == NULL);
    tsm_checker *low = tsm_checker_new(NULL, table, 1, -7, 3);
    CHECK(low && tsm_checker_session(low)->n == 3);
    tsm_checker_free(low);
}

int main(void) {
    size_t bytes = 0;
    char *json = read_file(SPANS_PATH, &bytes);
    if (!json) { fprintf(stderr, "%s: cannot read (run from the repository root)\n", SPANS_PATH); return 1; }
    tsm_table *table = tsm_table_parse(json, bytes);
    free(json);
    if (!table) { fprintf(stderr, "%s: malformed\n", SPANS_PATH); return 1; }
    const char *error = NULL;
    tsm_model *model = tsm_model_load(MODEL_PATH, &error);
    if (!model) { fprintf(stderr, "%s: %s\n", MODEL_PATH, error); return 1; }
    test_text(table);
    test_bad_cuts(table);
    test_audio(model, table);
    tsm_model_free(model);
    tsm_table_free(table);
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
