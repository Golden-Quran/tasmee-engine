/*
 * A wav through the whole engine, as a microphone would deliver it (100 ms chunks):
 *
 *     tsm_listen model.tsm [--quiet] [--lead SECONDS] [--reset-at SECONDS] a.wav b.wav ...
 *
 * prints every partial (P) and final (F) and, per file, whether the finals joined are what
 * the bare recognizer gives for the whole file ("same" is expected whenever the reciter did
 * not pause for a second inside the file; a pause ends a take, and the next one starts
 * without the context). --lead puts silence before the file: a recording cut right at the
 * first sound gives the gate no room noise to measure, and it then hears the opening as
 * quiet, as v0.1 did. --reset-at asks for an ayah reset at that time. Exit code 0.
 */
#include "tsm_grader.h"
#include "tsm_recognizer.h"
#include "wav.h"

#include <time.h>

static void print(const char *tag, const tsm_cp *s, int n) {
    char *utf8 = tsm_utf8_encode(s, n, NULL);
    printf("%s\t%s\n", tag, utf8);
    free(utf8);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: tsm_listen model.tsm [--quiet] [--lead SECONDS] [--reset-at SECONDS] file.wav ...\n"); return 2; }
    const char *error = NULL;
    tsm_model *m = tsm_model_load(argv[1], &error);
    if (!m) { fprintf(stderr, "%s: %s\n", argv[1], error); return 2; }
    int first = 2, quiet = 0, same = 0, one_take = 0, files = 0;
    double reset_at = -1, audio = 0;
    size_t lead = 0;
    for (; first < argc && argv[first][0] == '-'; first++) {
        if (!strcmp(argv[first], "--quiet")) quiet = 1;
        else if (!strcmp(argv[first], "--lead") && first + 1 < argc) lead = (size_t)(atof(argv[++first]) * 16000);
        else if (!strcmp(argv[first], "--reset-at") && first + 1 < argc) reset_at = atof(argv[++first]);
    }
    tsm_recognizer *r = tsm_recognizer_new(m);
    static float silence[16000];
    const clock_t t0 = clock();
    for (int i = first; i < argc; i++) {
        size_t n = 0;
        float *pcm = read_wav(argv[i], &n);
        if (!pcm) { fprintf(stderr, "%s: not a 16 kHz mono PCM16 wav\n", argv[i]); continue; }
        if (lead) {
            float *padded = calloc(lead + n, sizeof(float));
            memcpy(padded + lead, pcm, sizeof(float) * n);
            free(pcm);
            pcm = padded;
            n += lead;
        }
        /* A fresh engine per file: its gate and counters start as on a fresh launch. */
        tsm_engine *e = tsm_engine_new(m);
        tsm_buf finals = {0}, whole = {0}, tokens = {0};
        int n_finals = 0, asked = 0;
        tsm_event ev;
        for (size_t at = 0, ended = 0; !ended; at += 1600) {
            if (at < n) tsm_engine_feed(e, pcm + at, n - at < 1600 ? n - at : 1600);
            else { tsm_engine_end(e); ended = 1; }
            if (reset_at >= 0 && !asked && (double)at / 16000 >= reset_at) { tsm_engine_reset_ayah(e); asked = 1; }
            while (tsm_engine_poll(e, &ev)) {
                if (ev.kind == TSM_EVENT_PARTIAL && !quiet) print("P", ev.text, ev.n);
                if (ev.kind == TSM_EVENT_FINAL) {
                    if (!quiet) print("F", ev.text, ev.n);
                    tsm_buf_append(&finals, ev.text, ev.n);
                    n_finals++;
                }
                if (ev.kind == TSM_EVENT_ERROR) printf("E\t%s\n", ev.reason);
            }
        }
        tsm_recognizer_reset(r);
        tsm_recognizer_accept(r, pcm, n);
        tsm_recognizer_accept(r, silence, 16000);
        tsm_recognizer_finish(r);
        for (int t = 0; t < tsm_recognizer_count(r); t++) {
            const char *token = tsm_model_token(m, tsm_recognizer_tokens(r)[t]);
            tsm_utf8_decode(token, strlen(token), &tokens);
        }
        if (tokens.n == tsm_recognizer_count(r)) tsm_script_convert_heard(tokens.p, tsm_recognizer_times(r), tsm_recognizer_nasal(r), tokens.n, &whole);
        else tsm_script_convert(tokens.p, tokens.n, &whole);
        const int eq = tsm_cp_eq(finals.p, finals.n, whole.p, whole.n);
        printf("%s\t%d finals\t%s\n", argv[i], n_finals, eq ? "same" : "differs");
        files++;
        same += eq;
        one_take += n_finals == 1;
        audio += (double)n / 16000;
        tsm_buf_free(&finals); tsm_buf_free(&whole); tsm_buf_free(&tokens);
        tsm_engine_free(e);
        free(pcm);
    }
    fprintf(stderr, "%d files, %d in one take, %d same as the bare recognizer; %.1f s of audio in %.1f s (twice over)\n",
            files, one_take, same, audio, (double)(clock() - t0) / CLOCKS_PER_SEC);
    tsm_recognizer_free(r);
    tsm_model_free(m);
    return 0;
}
