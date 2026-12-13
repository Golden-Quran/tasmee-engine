/*
 * Compute kernels. Portable C11; the float kernels fix the order of every sum, and the file
 * is compiled without fused multiply-add (tsm_math.h), so a given input gives the same bits
 * on every CPU. Loops are written so the compiler can vectorize them without reordering:
 * "axpy" form (out[j] += a * x[j]) for the float sums, explicit lanes for min/max.
 * Only the integer dot product has hand-written SIMD (tsm_qdot_*): it is exact either way.
 */
#include "tsm_kernels.h"
#include "tsm_math.h"

#include <math.h>
#include <string.h>

/* --- convolution ---------------------------------------------------------------------- */

/* out[j] += a * x[j] */
static inline void axpy(float *restrict out, const float *restrict x, float a, int n) {
    for (int j = 0; j < n; j++) out[j] += a * x[j];
}

/* Four rows of `out` at once from one row of x: one pass over x instead of four. */
static inline void axpy4(float *restrict o0, float *restrict o1, float *restrict o2, float *restrict o3,
                         const float *restrict x, const float a[4], int n) {
    const float a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
    for (int j = 0; j < n; j++) {
        const float v = x[j];
        o0[j] += a0 * v;
        o1[j] += a1 * v;
        o2[j] += a2 * v;
        o3[j] += a3 * v;
    }
}

/* out[m][:] = bias[m] + sum_j weight[m][j] * cols[j][:], j ascending. */
static void gemm_rows(const float *cols, int rows, int n, const float *weight, const float *bias, int m_count, float *out) {
    int m = 0;
    for (; m + 4 <= m_count; m += 4) {
        float *o0 = out + (size_t)m * n, *o1 = o0 + n, *o2 = o1 + n, *o3 = o2 + n;
        for (int j = 0; j < n; j++) { o0[j] = bias[m]; o1[j] = bias[m + 1]; o2[j] = bias[m + 2]; o3[j] = bias[m + 3]; }
        const float *w0 = weight + (size_t)m * rows, *w1 = w0 + rows, *w2 = w1 + rows, *w3 = w2 + rows;
        for (int r = 0; r < rows; r++) {
            const float a[4] = { w0[r], w1[r], w2[r], w3[r] };
            axpy4(o0, o1, o2, o3, cols + (size_t)r * n, a, n);
        }
    }
    for (; m < m_count; m++) {
        float *o = out + (size_t)m * n;
        for (int j = 0; j < n; j++) o[j] = bias[m];
        const float *w = weight + (size_t)m * rows;
        for (int r = 0; r < rows; r++) axpy(o, cols + (size_t)r * n, w[r], n);
    }
}

void tsm_k_conv(const float *x, int channels, int h, int w, const float *weight, const float *bias,
                int out_channels, int group, int kh, int kw, int sh, int sw, int pad_top, int pad_left,
                int oh, int ow, float *out, float *scratch) {
    const int n = oh * ow;
    if (group == 1) {
        if (kh == 1 && kw == 1 && sh == 1 && sw == 1 && pad_top == 0 && pad_left == 0) {
            gemm_rows(x, channels, n, weight, bias, out_channels, out);
            return;
        }
        /* im2col: row (c, ky, kx) holds that tap of every output position. */
        float *col = scratch;
        for (int c = 0; c < channels; c++) {
            const float *plane = x + (size_t)c * h * w;
            for (int ky = 0; ky < kh; ky++) {
                for (int kx = 0; kx < kw; kx++, col += n) {
                    for (int oy = 0; oy < oh; oy++) {
                        const int iy = oy * sh + ky - pad_top;
                        float *dst = col + (size_t)oy * ow;
                        if (iy < 0 || iy >= h) {
                            memset(dst, 0, (size_t)ow * sizeof(float));
                            continue;
                        }
                        const float *src = plane + (size_t)iy * w;
                        for (int ox = 0; ox < ow; ox++) {
                            const int ix = ox * sw + kx - pad_left;
                            dst[ox] = ix >= 0 && ix < w ? src[ix] : 0.0f;
                        }
                    }
                }
            }
        }
        gemm_rows(scratch, channels * kh * kw, n, weight, bias, out_channels, out);
        return;
    }
    /* Depthwise: one kernel per channel. Taps in ascending (ky, kx); a tap that falls in the
     * padding adds nothing. */
    for (int c = 0; c < channels; c++) {
        const float *plane = x + (size_t)c * h * w;
        const float *k = weight + (size_t)c * kh * kw;
        float *o = out + (size_t)c * n;
        for (int j = 0; j < n; j++) o[j] = bias[c];
        for (int ky = 0; ky < kh; ky++) {
            for (int kx = 0; kx < kw; kx++) {
                const float a = k[ky * kw + kx];
                /* ox with 0 <= ox * sw + kx - pad_left < w */
                int lo = pad_left - kx > 0 ? (pad_left - kx + sw - 1) / sw : 0;
                int hi = (w - 1 + pad_left - kx) / sw + 1;
                if (w - 1 + pad_left - kx < 0) hi = 0;
                if (hi > ow) hi = ow;
                if (lo >= hi) continue;
                for (int oy = 0; oy < oh; oy++) {
                    const int iy = oy * sh + ky - pad_top;
                    if (iy < 0 || iy >= h) continue;
                    const float *row = plane + (size_t)iy * w;
                    float *dst = o + (size_t)oy * ow;
                    if (sw == 1) {
                        axpy(dst + lo, row + (lo + kx - pad_left), a, hi - lo);
                    } else {
                        for (int ox = lo; ox < hi; ox++) dst[ox] += a * row[ox * sw + kx - pad_left];
                    }
                }
            }
        }
    }
}

/* --- quantization ---------------------------------------------------------------------- */

void tsm_k_dql(const float *x, size_t n, uint8_t *q, float *scale_out, int32_t *zero_out) {
    /* min and max with zero included; eight lanes so the loop vectorizes as it stands. */
    float lo8[8] = { 0, 0, 0, 0, 0, 0, 0, 0 }, hi8[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        for (int l = 0; l < 8; l++) {
            const float v = x[i + l];
            lo8[l] = v < lo8[l] ? v : lo8[l];
            hi8[l] = v > hi8[l] ? v : hi8[l];
        }
    }
    float lo = 0.0f, hi = 0.0f;
    for (int l = 0; l < 8; l++) {
        lo = lo8[l] < lo ? lo8[l] : lo;
        hi = hi8[l] > hi ? hi8[l] : hi;
    }
    for (; i < n; i++) {
        lo = x[i] < lo ? x[i] : lo;
        hi = x[i] > hi ? x[i] : hi;
    }
    const float scale = hi == lo ? 1.0f : (hi - lo) / 255.0f;
    float zf = 0.0f - lo / scale;
    zf = zf < 0.0f ? 0.0f : zf;
    zf = zf > 255.0f ? 255.0f : zf;
    const int32_t zero = (int32_t)nearbyintf(zf);
    /* q = clamp(round_half_even(x / scale) + zero, 0, 255). Clamping before rounding is the
     * same thing (the bounds are whole numbers) and keeps the value small enough for the
     * add-and-subtract rounding trick, which rounds half to even like nearbyint. */
    const float low = (float)-zero, high = (float)(255 - zero);
    const float magic = 12582912.0f;        /* 1.5 * 2^23 */
    for (i = 0; i < n; i++) {
        float t = x[i] / scale;
        t = !(t >= low) ? low : t;          /* a NaN lands on the lower bound */
        t = t > high ? high : t;
        const float r = (t + magic) - magic;
        q[i] = (uint8_t)((int32_t)r + zero);
    }
    *scale_out = scale;
    *zero_out = zero;
}

/* sum_k q[k] * w[k], exact. */
static inline int32_t qdot_c(const uint8_t *restrict q, const int8_t *restrict w, int k) {
    int32_t acc = 0;
    for (int i = 0; i < k; i++) acc += (int32_t)q[i] * (int32_t)w[i];
    return acc;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define TSM_HAVE_NEON 1

/* Signed bytes on both sides: q - 128 fits int8, and sum (q-128)*w = sum q*w - 128*wsum. */
static inline int32_t qdot_neon(const uint8_t *restrict q, const int8_t *restrict w, int k) {
    const uint8x16_t flip = vdupq_n_u8(0x80);
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    int i = 0;
    for (; i + 16 <= k; i += 16) {
        const int8x16_t a = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(q + i), flip));
        const int8x16_t b = vld1q_s8(w + i);
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(a), vget_low_s8(b)));
        acc1 = vpadalq_s16(acc1, vmull_high_s8(a, b));
    }
    int32_t acc = vaddvq_s32(vaddq_s32(acc0, acc1));
    for (; i < k; i++) acc += ((int32_t)q[i] - 128) * (int32_t)w[i];
    return acc;
}

#if defined(__clang__) || defined(__GNUC__)
#define TSM_HAVE_DOTPROD 1
/* Armv8.2 dot product: four int8 products summed into each int32 lane. Two outputs at a time. */
__attribute__((target("dotprod")))
static void qdot2_dotprod(const uint8_t *restrict q, const int8_t *restrict w0, const int8_t *restrict w1, int k, int32_t out[2]) {
    const uint8x16_t flip = vdupq_n_u8(0x80);
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0);
    int i = 0;
    for (; i + 32 <= k; i += 32) {
        const int8x16_t x0 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(q + i), flip));
        const int8x16_t x1 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(q + i + 16), flip));
        a0 = vdotq_s32(a0, x0, vld1q_s8(w0 + i));
        a1 = vdotq_s32(a1, x1, vld1q_s8(w0 + i + 16));
        b0 = vdotq_s32(b0, x0, vld1q_s8(w1 + i));
        b1 = vdotq_s32(b1, x1, vld1q_s8(w1 + i + 16));
    }
    for (; i + 16 <= k; i += 16) {
        const int8x16_t x0 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(q + i), flip));
        a0 = vdotq_s32(a0, x0, vld1q_s8(w0 + i));
        b0 = vdotq_s32(b0, x0, vld1q_s8(w1 + i));
    }
    int32_t s0 = vaddvq_s32(vaddq_s32(a0, a1)), s1 = vaddvq_s32(vaddq_s32(b0, b1));
    for (; i < k; i++) {
        const int32_t v = (int32_t)q[i] - 128;
        s0 += v * (int32_t)w0[i];
        s1 += v * (int32_t)w1[i];
    }
    out[0] = s0;
    out[1] = s1;
}

#if defined(__APPLE__)
#include <sys/sysctl.h>
static int cpu_has_dotprod(void) {
    int value = 0;
    size_t size = sizeof value;
    return sysctlbyname("hw.optional.arm.FEAT_DotProd", &value, &size, NULL, 0) == 0 && value;
}
#elif defined(__linux__)
#include <sys/auxv.h>
static int cpu_has_dotprod(void) { return (getauxval(AT_HWCAP) & (1UL << 20)) != 0; }   /* HWCAP_ASIMDDP */
#else
static int cpu_has_dotprod(void) { return 0; }
#endif
#endif /* dotprod */
#endif /* aarch64 */

const char *tsm_k_simd_name(void) {
#if defined(TSM_HAVE_DOTPROD)
    if (cpu_has_dotprod()) return "neon-dotprod";
#endif
#if defined(TSM_HAVE_NEON)
    return "neon";
#else
    return "none";
#endif
}

void tsm_k_qmatmul(const uint8_t *q, int rows, int k, const int8_t *wt, const int32_t *wsum,
                   const float *bias, int m, int32_t zero, float scale, float *out, int simd) {
    /* The SIMD kernels sum (q - 128) * w, so their correction is (128 - zero) * wsum. */
    int mode = 0;
#if defined(TSM_HAVE_NEON)
    if (simd) mode = 1;
#endif
#if defined(TSM_HAVE_DOTPROD)
    if (simd && cpu_has_dotprod()) mode = 2;
#endif
    (void)simd;
    (void)mode;
    for (int r = 0; r < rows; r++) {
        const uint8_t *x = q + (size_t)r * k;
        float *o = out + (size_t)r * m;
        int j = 0;
#if defined(TSM_HAVE_DOTPROD)
        if (mode == 2) {
            for (; j + 2 <= m; j += 2) {
                int32_t acc[2];
                qdot2_dotprod(x, wt + (size_t)j * k, wt + (size_t)(j + 1) * k, k, acc);
                for (int t = 0; t < 2; t++) {
                    const float v = (float)(acc[t] + (128 - zero) * wsum[j + t]) * scale;
                    o[j + t] = bias ? bias[j + t] + v : v;
                }
            }
        }
#endif
        for (; j < m; j++) {
            int32_t acc;
#if defined(TSM_HAVE_NEON)
            if (mode) acc = qdot_neon(x, wt + (size_t)j * k, k) + (128 - zero) * wsum[j];
            else
#endif
            acc = qdot_c(x, wt + (size_t)j * k, k) - zero * wsum[j];
            const float v = (float)acc * scale;
            o[j] = bias ? bias[j] + v : v;
        }
    }
}

/* --- float matrices and elementwise ---------------------------------------------------- */

void tsm_k_matmul(const float *a, const float *b, int n, int k, int m, float *out) {
    for (int i = 0; i < n; i++) {
        float *o = out + (size_t)i * m;
        for (int j = 0; j < m; j++) o[j] = 0.0f;
        for (int t = 0; t < k; t++) axpy(o, b + (size_t)t * m, a[(size_t)i * k + t], m);
    }
}

#define BINARY_ROW(EXPR)                                                                   \
    do {                                                                                   \
        if (an == 1) { const float u = pa[0]; for (int j = 0; j < n; j++) { const float v = pb[j]; po[j] = EXPR; } } \
        else if (bn == 1) { const float v = pb[0]; for (int j = 0; j < n; j++) { const float u = pa[j]; po[j] = EXPR; } } \
        else { for (int j = 0; j < n; j++) { const float u = pa[j], v = pb[j]; po[j] = EXPR; } } \
    } while (0)

void tsm_k_binary(int op, const float *a, const int ad[4], const float *b, const int bd[4], float *out, const int od[4]) {
    const int n = od[3], an = ad[3], bn = bd[3];
    /* An operand of n = 1 broadcast against a longer row reads one value. */
    const size_t as2 = (size_t)ad[3], as1 = as2 * ad[2], as0 = as1 * ad[1];
    const size_t bs2 = (size_t)bd[3], bs1 = bs2 * bd[2], bs0 = bs1 * bd[1];
    float *po = out;
    for (int i0 = 0; i0 < od[0]; i0++) {
        for (int i1 = 0; i1 < od[1]; i1++) {
            for (int i2 = 0; i2 < od[2]; i2++, po += n) {
                const float *pa = a + (ad[0] == 1 ? 0 : i0) * as0 + (ad[1] == 1 ? 0 : i1) * as1 + (ad[2] == 1 ? 0 : i2) * as2;
                const float *pb = b + (bd[0] == 1 ? 0 : i0) * bs0 + (bd[1] == 1 ? 0 : i1) * bs1 + (bd[2] == 1 ? 0 : i2) * bs2;
                if (an == 1 && bn == 1 && n != 1) { /* both broadcast along the row */
                    const float u = pa[0], v = pb[0];
                    const float r = op == 0 ? u + v : op == 1 ? u - v : u * v;
                    for (int j = 0; j < n; j++) po[j] = r;
                } else if (op == 0) BINARY_ROW(u + v);
                else if (op == 1) BINARY_ROW(u - v);
                else BINARY_ROW(u * v);
            }
        }
    }
}

void tsm_k_square(const float *x, size_t n, float *out) {
    for (size_t i = 0; i < n; i++) out[i] = x[i] * x[i];
}

void tsm_k_rsqrt(const float *x, size_t n, float *out) {
    for (size_t i = 0; i < n; i++) out[i] = 1.0f / sqrtf(x[i]);
}

void tsm_k_swoosh_a(const float *x, size_t n, float b, float slope, float c, float *out) {
    for (size_t i = 0; i < n; i++) {
        const float s = x[i] - b;
        const float pos = s > 0.0f ? s : 0.0f;
        const float t = 0.0f - s;
        const float l = tsm_logf(1.0f + tsm_expf(-(t < 0.0f ? -t : t)));
        out[i] = ((pos + l) - x[i] * slope) - c;
    }
}

void tsm_k_swoosh_b(const float *x, size_t n, float b, float slope, float c, float *out) {
    for (size_t i = 0; i < n; i++) {
        const float s = x[i] - b;
        const float l = tsm_logf(tsm_expf(s) + 1.0f);
        const float w = l > 3.40282347e38f ? s : l;
        out[i] = (w - x[i] * slope) - c;
    }
}

void tsm_k_sigmoid(const float *x, size_t n, float *out) {
    for (size_t i = 0; i < n; i++) out[i] = tsm_sigmoidf(x[i]);
}

void tsm_k_tanh(const float *x, size_t n, float *out) {
    for (size_t i = 0; i < n; i++) out[i] = tsm_tanhf(x[i]);
}

static float row_max(const float *x, int n) {
    float m = x[0];
    for (int j = 1; j < n; j++) m = x[j] > m ? x[j] : m;
    return m;
}

void tsm_k_softmax(const float *x, size_t rows, int n, float *out) {
    for (size_t r = 0; r < rows; r++, x += n, out += n) {
        const float m = row_max(x, n);
        for (int j = 0; j < n; j++) out[j] = tsm_expf(x[j] - m);
        float sum = 0.0f;
        for (int j = 0; j < n; j++) sum += out[j];
        for (int j = 0; j < n; j++) out[j] = out[j] / sum;
    }
}

void tsm_k_logsoftmax(const float *x, size_t rows, int n, float *out) {
    for (size_t r = 0; r < rows; r++, x += n, out += n) {
        const float m = row_max(x, n);
        float sum = 0.0f;
        for (int j = 0; j < n; j++) sum += tsm_expf(x[j] - m);
        const float l = tsm_logf(sum);
        for (int j = 0; j < n; j++) out[j] = (x[j] - m) - l;
    }
}

void tsm_k_reduce(const float *x, size_t outer, int n, size_t inner, int mean, float *out) {
    for (size_t o = 0; o < outer; o++, x += (size_t)n * inner, out += inner) {
        for (size_t i = 0; i < inner; i++) out[i] = 0.0f;
        for (int j = 0; j < n; j++) {
            const float *row = x + (size_t)j * inner;
            for (size_t i = 0; i < inner; i++) out[i] += row[i];
        }
        if (mean) for (size_t i = 0; i < inner; i++) out[i] = out[i] / (float)n;
    }
}

void tsm_k_gather_elements(const float *x, int rows, int cols, const int32_t *index, int picks, float *out) {
    for (int r = 0; r < rows; r++) {
        const float *row = x + (size_t)r * cols;
        for (int j = 0; j < picks; j++) out[(size_t)r * picks + j] = row[index[(size_t)r * picks + j]];
    }
}

void tsm_k_transpose(const float *x, const int xd[4], const int perm[4], float *out) {
    const size_t stride[4] = { (size_t)xd[1] * xd[2] * xd[3], (size_t)xd[2] * xd[3], (size_t)xd[3], 1 };
    const int od[4] = { xd[perm[0]], xd[perm[1]], xd[perm[2]], xd[perm[3]] };
    const size_t s0 = stride[perm[0]], s1 = stride[perm[1]], s2 = stride[perm[2]], s3 = stride[perm[3]];
    for (int i0 = 0; i0 < od[0]; i0++)
        for (int i1 = 0; i1 < od[1]; i1++)
            for (int i2 = 0; i2 < od[2]; i2++) {
                const float *src = x + i0 * s0 + i1 * s1 + i2 * s2;
                for (int i3 = 0; i3 < od[3]; i3++) *out++ = src[i3 * s3];
            }
}

void tsm_k_expand(const float *x, const int xd[4], float *out, const int od[4]) {
    const size_t s2 = (size_t)xd[3], s1 = s2 * xd[2], s0 = s1 * xd[1];
    for (int i0 = 0; i0 < od[0]; i0++)
        for (int i1 = 0; i1 < od[1]; i1++)
            for (int i2 = 0; i2 < od[2]; i2++) {
                const float *src = x + (xd[0] == 1 ? 0 : i0) * s0 + (xd[1] == 1 ? 0 : i1) * s1 + (xd[2] == 1 ? 0 : i2) * s2;
                if (xd[3] == 1) for (int i3 = 0; i3 < od[3]; i3++) *out++ = src[0];
                else for (int i3 = 0; i3 < od[3]; i3++) *out++ = src[i3];
            }
}

void tsm_k_maskfill(const float *x, const uint8_t *mask, size_t n, float value, float *out) {
    for (size_t i = 0; i < n; i++) out[i] = mask[i] ? value : x[i];
}
