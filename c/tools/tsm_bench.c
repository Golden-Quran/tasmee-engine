/*
 * How fast this machine runs the model:
 *
 *     tsm_bench model.tsm [--no-simd | --neon | --simd LEVEL] [SECONDS of audio, default 60]
 *
 * prints the load time, the time of one model step (0.64 s of audio) and the real-time
 * factor of the whole recognizer (front end, model, search) on a made-up signal, one thread.
 * LEVEL is a kernel level (tsm_kernels.h): 0 plain C, 1 the family's SIMD (NEON, SSE2), 2 the
 * arm64 dot product or AVX2, 3 AVX2 with VNNI; the default is the best the CPU has.
 */
#include "tsm_kernels.h"
#include "tsm_recognizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* CPU time of this one thread: what the model costs, whatever else the machine is doing. */
static double now(void) { return (double)clock() / CLOCKS_PER_SEC; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: tsm_bench model.tsm [--no-simd | --neon | --simd LEVEL] [SECONDS]\n"); return 2; }
    int simd = TSM_SIMD_BEST, seconds = 60;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--no-simd")) simd = 0;
        else if (!strcmp(argv[i], "--neon")) simd = 1;     /* as a CPU without dot product */
        else if (!strcmp(argv[i], "--simd") && i + 1 < argc) simd = atoi(argv[++i]);
        else seconds = atoi(argv[i]);
    }
    const char *error = NULL;
    double t0 = now();
    tsm_model *m = tsm_model_load(argv[1], &error);
    if (!m) { fprintf(stderr, "%s: %s\n", argv[1], error); return 2; }
    tsm_recognizer *r = tsm_recognizer_new(m);
    if (!r) { fprintf(stderr, "out of memory\n"); return 2; }
    const double load = now() - t0;
    tsm_recognizer_set_simd(r, simd);

    /* Noise shaped by a slow envelope: the model's cost does not depend on what it hears. */
    const size_t n = (size_t)seconds * 16000;
    float *pcm = malloc(sizeof(float) * n);
    uint32_t lcg = 1;
    for (size_t i = 0; i < n; i++) {
        lcg = lcg * 1664525u + 1013904223u;
        pcm[i] = (float)((int)(lcg >> 16) - 32768) / 32768.0f * (float)(i % 16000) / 64000.0f;
    }
    t0 = now();
    for (size_t at = 0; at < n; at += 1600) tsm_recognizer_accept(r, pcm + at, n - at < 1600 ? n - at : 1600);
    tsm_recognizer_finish(r);
    const double took = now() - t0;
    const int chunks = tsm_recognizer_chunks(r);
    printf("load %.0f ms; %d steps of 0.64 s in %.2f s: %.1f ms a step, real-time factor %.4f (kernels: %s)\n",
           load * 1e3, chunks, took, took * 1e3 / (chunks ? chunks : 1), took / seconds, tsm_k_simd_name(simd < tsm_k_simd_best() ? simd : tsm_k_simd_best()));
    free(pcm);
    tsm_recognizer_free(r);
    tsm_model_free(m);
    return 0;
}
