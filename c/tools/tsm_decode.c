/*
 * Decodes 16 kHz mono PCM16 wav files with the C engine's recognizer, one line per file:
 *
 *     tsm_decode model.tsm [--no-simd] [--tail SECONDS] [--features OUT.f32] [--windows OUT.bin] a.wav b.wav ...
 *     <path>\t<tokens>\t<audio seconds>\t<decode seconds>
 *
 * --tail pads silence before the end, as the engine does for a take (default 1.0).
 * --features writes the first file's feature frames (80 float32 each) for comparison with
 * kaldi-native-fbank. tools/compare_engines.py runs this next to sherpa-onnx.
 * --windows writes, for every noon, meem, hidden noon and qalqalah letter the model wrote, a record of int32
 * file (0 = the first), token index, frame and count, then count float32: the encoder rows
 * tsm_recognizer_nasal judges it on. What tools/fit_nasal.py and tools/fit_qalqalah.py are fitted on.
 */
#include "tsm_fbank.h"
#include "tsm_kernels.h"
#include "tsm_recognizer.h"
#include "wav.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { FILE *out; tsm_recognizer *r; const tsm_model *m; int32_t file; } dump;

static void write_window(void *ctx, int index, const float *window, int n) {
    dump *d = ctx;
    const char *t = tsm_model_token(d->m, tsm_recognizer_tokens(d->r)[index]);
    if (strcmp(t, "N") && strcmp(t, "\xD9\x86") && strcmp(t, "\xD9\x85") &&      /* ن م, and ق ط ب ج د for fit_qalqalah */
        strcmp(t, "\xD9\x82") && strcmp(t, "\xD8\xB7") && strcmp(t, "\xD8\xA8") && strcmp(t, "\xD8\xAC") && strcmp(t, "\xD8\xAF")) return;
    const int32_t head[4] = {d->file, index, (int32_t)(tsm_recognizer_times(d->r)[index] * 25.0f + 0.5f), n};
    fwrite(head, sizeof head, 1, d->out);
    fwrite(window, sizeof(float), (size_t)n, d->out);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: tsm_decode model.tsm [--no-simd] [--tail SECONDS] [--features OUT.f32] file.wav ...\n"); return 2; }
    const char *error = NULL, *features_path = NULL, *windows_path = NULL;
    tsm_model *m = tsm_model_load(argv[1], &error);
    if (!m) { fprintf(stderr, "%s: %s\n", argv[1], error); return 2; }
    if (argc == 3 && !strcmp(argv[2], "--head-hash")) { printf("%u\n", (unsigned)tsm_model_head_hash(m)); return 0; }   /* for fit_nasal */
    int simd = TSM_SIMD_BEST, first = 2;
    double tail = 1.0;
    for (; first < argc && argv[first][0] == '-'; first++) {
        if (!strcmp(argv[first], "--no-simd")) simd = 0;
        else if (!strcmp(argv[first], "--tail") && first + 1 < argc) tail = atof(argv[++first]);
        else if (!strcmp(argv[first], "--features") && first + 1 < argc) features_path = argv[++first];
        else if (!strcmp(argv[first], "--windows") && first + 1 < argc) windows_path = argv[++first];
    }
    if (features_path && first < argc) {
        size_t n = 0, bytes = 0;
        float *pcm = read_wav(argv[first], &n);
        tsm_fbank *fb = tsm_fbank_new(tsm_model_frontend(m, &bytes), bytes);
        if (!pcm || !fb) { fprintf(stderr, "cannot read %s\n", argv[first]); return 2; }
        /* In uneven pieces, to show that the result does not depend on how audio arrives. */
        for (size_t at = 0, step = 37; at < n; at += step, step = step * 7 % 4001 + 1) tsm_fbank_accept(fb, pcm + at, at + step > n ? n - at : step);
        tsm_fbank_finish(fb);
        FILE *out = fopen(features_path, "wb");
        if (!out) { fprintf(stderr, "cannot write %s\n", features_path); return 2; }
        for (int i = 0; i < tsm_fbank_frames(fb); i++) fwrite(tsm_fbank_frame(fb, i), sizeof(float), (size_t)tsm_fbank_dim(fb), out);
        fclose(out);
        tsm_fbank_free(fb);
        free(pcm);
    }
    tsm_recognizer *r = tsm_recognizer_new(m);
    if (!r) { fprintf(stderr, "out of memory\n"); return 2; }
    tsm_recognizer_set_simd(r, simd);
    dump d = {windows_path ? fopen(windows_path, "wb") : NULL, r, m, 0};
    if (windows_path && !d.out) { fprintf(stderr, "cannot write %s\n", windows_path); return 2; }
    if (d.out) tsm_recognizer_set_window(r, write_window, &d);
    const size_t tail_n = (size_t)(tail * 16000);
    float *silence = calloc(tail_n ? tail_n : 1, sizeof(float));
    int failed = 0;
    for (int i = first; i < argc; i++) {
        size_t n = 0;
        float *pcm = read_wav(argv[i], &n);
        if (!pcm) { fprintf(stderr, "%s: not a 16 kHz mono PCM16 wav\n", argv[i]); failed = 1; continue; }
        d.file = i - first;
        const clock_t t0 = clock();
        tsm_recognizer_reset(r);
        for (size_t at = 0; at < n; at += 1600) tsm_recognizer_accept(r, pcm + at, n - at < 1600 ? n - at : 1600);
        tsm_recognizer_accept(r, silence, tail_n);
        tsm_recognizer_finish(r);
        const double seconds = (double)(clock() - t0) / CLOCKS_PER_SEC;
        printf("%s\t", argv[i]);
        for (int t = 0; t < tsm_recognizer_count(r); t++) fputs(tsm_model_token(m, tsm_recognizer_tokens(r)[t]), stdout);
        printf("\t%.3f\t%.3f\n", (double)n / 16000, seconds);
        free(pcm);
    }
    if (d.out) fclose(d.out);
    free(silence);
    tsm_recognizer_free(r);
    tsm_model_free(m);
    return failed;
}
