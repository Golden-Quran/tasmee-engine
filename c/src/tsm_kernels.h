/*
 * The compute kernels behind the model's ops. Plain functions over raw pointers and sizes;
 * tsm_model.c checks every size when the model loads, so nothing here re-checks.
 */
#ifndef TSM_KERNELS_H
#define TSM_KERNELS_H

#include <stddef.h>
#include <stdint.h>

/*
 * Kernel levels. 0 is plain C. 1 is the SIMD every build of the CPU family has: NEON on ARM,
 * SSE2 on x86-64, SIMD128 in a WebAssembly build made with it. Above that come instructions
 * found on the CPU when asked: 2 is the dot product on arm64 and AVX2 on x86-64, 3 is AVX2
 * with VNNI. Every level gives the same bits as level 0 (c/NOTES.md, "Arithmetic").
 *
 * A kernel's `simd` argument is what tsm_k_simd_pick returned, and nothing else: the kernels
 * do not ask the CPU again.
 */
#define TSM_SIMD_BEST 99
int tsm_k_simd_best(void);                 /* the highest level this CPU runs */
int tsm_k_simd_pick(int level);            /* what to hand the kernels to run at `level`, or at the best below it */
const char *tsm_k_simd_name(int level);    /* "portable", "neon-dotprod", "avx2", ... */

/* Columns the convolution kernel works on at a time. */
#define TSM_GEMM_COLS 16

/* Convolution, batch 1, NCHW. group is 1 (full) or channels (depthwise). For the full case
 * `scratch` holds channels * kh * kw * (TSM_GEMM_COLS + oh * ow) floats (no oh * ow for a 1x1
 * stride-1 convolution). */
void tsm_k_conv(const float *x, int channels, int h, int w, const float *weight, const float *bias,
                int out_channels, int group, int kh, int kw, int sh, int sw, int pad_top, int pad_left,
                int oh, int ow, float *out, float *scratch, int simd);

/* ONNX DynamicQuantizeLinear as onnxruntime computes it. */
void tsm_k_dql(const float *x, size_t n, uint8_t *q, float *scale, int32_t *zero, int simd);

/*
 * A quantized linear layer: out[r][m] = bias[m] + (float)(sum_k (q[r][k] - zero) * wt[m][k]) * scale.
 * wt is the weight matrix transposed ([m][k]); wsum[m] = sum_k wt[m][k]. bias may be NULL.
 * The integer sum is exact, so the portable and the SIMD kernels give the same bits.
 */
void tsm_k_qmatmul(const uint8_t *q, int rows, int k, const int8_t *wt, const int32_t *wsum,
                   const float *bias, int m, int32_t zero, float scale, float *out, int simd);

/* out[n][m] = a[n][k] x b[k][m], sums in ascending k. */
void tsm_k_matmul(const float *a, const float *b, int n, int k, int m, float *out, int simd);

/* op: 0 add, 1 sub, 2 mul, with numpy broadcasting; shapes right-aligned to four dimensions. */
void tsm_k_binary(int op, const float *a, const int ad[4], const float *b, const int bd[4], float *out, const int od[4], int simd);

void tsm_k_square(const float *x, size_t n, float *out);
void tsm_k_rsqrt(const float *x, size_t n, float *out);
/* ((max(0, s) + log(1 + exp(-|0 - s|))) - x * slope) - c, s = x - b. */
void tsm_k_swoosh_a(const float *x, size_t n, float b, float slope, float c, float *out, int simd);
/* l = log(exp(s) + 1); ((isinf(l) ? s : l) - x * slope) - c, s = x - b. */
void tsm_k_swoosh_b(const float *x, size_t n, float b, float slope, float c, float *out, int simd);
void tsm_k_sigmoid(const float *x, size_t n, float *out, int simd);
void tsm_k_tanh(const float *x, size_t n, float *out, int simd);
void tsm_k_softmax(const float *x, size_t rows, int n, float *out, int simd);
void tsm_k_logsoftmax(const float *x, size_t rows, int n, float *out);
/* Sum (mean = 0) or mean over the middle dimension of [outer][n][inner]. */
void tsm_k_reduce(const float *x, size_t outer, int n, size_t inner, int mean, float *out);
void tsm_k_gather_elements(const float *x, int rows, int cols, const int32_t *index, int picks, float *out);
/* out dimension i is x dimension perm[i]; xd is x's shape. */
void tsm_k_transpose(const float *x, const int xd[4], const int perm[4], float *out);
void tsm_k_expand(const float *x, const int xd[4], float *out, const int od[4]);
void tsm_k_maskfill(const float *x, const uint8_t *mask, size_t n, float value, float *out);

#endif
