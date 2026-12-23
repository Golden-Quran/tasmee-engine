/*
 * tsm_expect. Run from the repository root (it reads the shipped model for its tokens).
 * A take whose rows are written by hand: the heard letter and the expected one a set gap apart.
 */
#include "tsm_expect.h"
#include "tasmee.h"

#include <stdio.h>
#include <string.h>

#define MODEL_PATH "Sources/TasmeeEngine/Model/tasmee/model.tsm"

static int failures = 0, checks = 0;
#define CHECK(cond) \
    do { \
        checks++; \
        if (!(cond)) { failures++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
    } while (0)

static const tsm_model *model;
static int32_t id(const char *token) {
    for (int32_t v = 0; v < tsm_model_vocab(model); v++) if (!strcmp(tsm_model_token(model, v), token)) return v;
    return -1;
}

enum { T = 20, STEP = 4, N = 4 };
/* A take of four tokens, token k written at frame 4k + 2; at token `at` the token `other` is
 * `gap` less likely than the one written. */
static int read_take(tsm_expect *x, const int32_t *heard, int at, int32_t other, float gap, bool final) {
    static float lp[T * 64];
    const int vocab = tsm_model_vocab(model);
    float times[N], nasal[N] = {0};
    for (int i = 0; i < T * vocab; i++) lp[i] = -20;
    for (int t = 0; t < T; t++) lp[t * vocab] = -0.01f;
    for (int k = 0; k < N; k++) {
        float *row = lp + (k * STEP + 2) * vocab;
        row[0] = -6;
        row[heard[k]] = -0.1f;
        if (k == at) row[other] = -0.1f - gap;
        times[k] = 0.04f * (float)(k * STEP + 2);
    }
    return tsm_expect_read(x, lp, 0, T, heard, times, nasal, 0, N, N, final);
}

int main(void) {
    const char *error = NULL;
    tsm_model *m = tsm_model_load(MODEL_PATH, &error);
    if (!m) { fprintf(stderr, "%s: %s\n", MODEL_PATH, error); return 1; }
    model = m;
    const int32_t ba = id("\xD8\xA8"), ta = id("\xD8\xAA"), dal = id("\xD8\xAF"), a = id("a"), A = id("A");
    CHECK(ba > 0 && ta > 0 && dal > 0 && a > 0 && A > 0 && tsm_model_vocab(m) <= 64);
    tsm_expect *x = tsm_expect_new(m);
    const uint32_t want[] = {0x0628, 'a', 0x062F, 'a'};          /* ba a dal a */
    tsm_expect_set(x, want, 4);
    CHECK(tsm_expect_count(x) == 4);

    const int32_t heard[N] = {ba, a, ta, a};                      /* ta written for dal */
    /* the dal nearly as likely: it is what the take says, at the frame the ta was written */
    CHECK(read_take(x, heard, 2, dal, 1.5f, true) == 4 && tsm_expect_rewritten(x) == 1);
    CHECK(tsm_expect_tokens(x)[2] == dal && tsm_expect_tokens(x)[1] == a && tsm_expect_tokens(x)[3] == a);
    CHECK(tsm_expect_times(x)[2] == 0.04f * 10);
    /* the dal far less likely: the ta stands */
    CHECK(read_take(x, heard, 2, dal, 9.0f, true) == 4 && tsm_expect_rewritten(x) == 0 && tsm_expect_tokens(x)[2] == ta);
    /* just inside and just outside the margin */
    CHECK(read_take(x, heard, 2, dal, TSM_EXPECT_MARGIN - 0.1f, true) == 4 && tsm_expect_rewritten(x) == 1);
    CHECK(read_take(x, heard, 2, dal, TSM_EXPECT_MARGIN + 0.1f, true) == 4 && tsm_expect_rewritten(x) == 0);

    /* a madd for a short vowel is tajweed: left as heard however close */
    const int32_t long_a[N] = {ba, A, dal, a};
    CHECK(read_take(x, long_a, 1, a, 0.5f, true) == 4 && tsm_expect_rewritten(x) == 0 && tsm_expect_tokens(x)[1] == A);

    /* a ta the text does not have, silence nearly as likely there: the take's last stretch
     * waits for the final, and then the ta is gone */
    const int32_t last[N] = {ba, a, dal, ta};
    CHECK(read_take(x, last, 3, 0, 1.0f, false) == 4 && tsm_expect_rewritten(x) == 0 && tsm_expect_tokens(x)[3] == ta);
    CHECK(read_take(x, last, 3, 0, 1.0f, true) == 3 && tsm_expect_rewritten(x) == 1 && tsm_expect_tokens(x)[2] == dal);
    CHECK(read_take(x, last, 3, 0, 9.0f, true) == 4 && tsm_expect_rewritten(x) == 0);

    /* nothing expected, or no rows kept: the take as it is */
    CHECK(tsm_expect_read(x, NULL, 0, 0, heard, (float[N]){0}, (float[N]){0}, 0, N, N, true) == 4 && tsm_expect_tokens(x)[2] == ta);
    tsm_expect_set(x, NULL, 0);
    CHECK(read_take(x, heard, 2, dal, 1.5f, true) == 4 && tsm_expect_rewritten(x) == 0 && tsm_expect_tokens(x)[2] == ta);

    tsm_expect_free(x);
    tsm_model_free(m);
    printf("test_expect: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
