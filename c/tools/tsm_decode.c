/*
 * Decodes 16 kHz mono PCM16 wav files with the C engine's recognizer, one line per file:
 *
 *     tsm_decode model.tsm [--no-simd] [--tail SECONDS] [--features OUT.f32] a.wav b.wav ...
 *     <path>\t<tokens>\t<audio seconds>\t<decode seconds>
 *
 * --tail pads silence before the end, as the engine does for a take (default 1.0).
 * --features writes the first file's feature frames (80 float32 each) for comparison with
 * kaldi-native-fbank. tools/compare_engines.py runs this next to sherpa-onnx.
 */
#include "tsm_fbank.h"
#include "tsm_kernels.h"
#include "tsm_recognizer.h"
#include "wav.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: tsm_decode model.tsm [--no-simd] [--tail SECONDS] [--features OUT.f32] file.wav ...\n"); return 2; }
    const char *error = NULL, *features_path = NULL;
    tsm_model *m = tsm_model_load(argv[1], &error);
    if (!m) { fprintf(stderr, "%s: %s\n", argv[1], error); return 2; }
    int simd = TSM_SIMD_BEST, first = 2;
    double tail = 1.0;
    for (; first < argc && argv[first][0] == '-'; first++) {
        if (!strcmp(argv[first], "--no-simd")) simd = 0;
        else if (!strcmp(argv[first], "--tail") && first + 1 < argc) tail = atof(argv[++first]);
        else if (!strcmp(argv[first], "--features") && first + 1 < argc) features_path = argv[++first];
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
    const size_t tail_n = (size_t)(tail * 16000);
    float *silence = calloc(tail_n ? tail_n : 1, sizeof(float));
    int failed = 0;
    for (int i = first; i < argc; i++) {
        size_t n = 0;
        float *pcm = read_wav(argv[i], &n);
        if (!pcm) { fprintf(stderr, "%s: not a 16 kHz mono PCM16 wav\n", argv[i]); failed = 1; continue; }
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
    free(silence);
    tsm_recognizer_free(r);
    tsm_model_free(m);
    return failed;
}
