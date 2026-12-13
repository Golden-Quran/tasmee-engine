/*
 * Compute kernels. Portable C11. The float kernels fix the order of every sum and say where
 * a product and a sum fuse (tsm_madd in tsm_math.h), so a given input gives the same bits on
 * every CPU of a family. Loops are written so the compiler can vectorize them without
 * reordering: each output element is its own chain of sums, and the vector runs across
 * elements. The integer product has hand-written SIMD (qmatmul_dotprod, qmatmul_neon): it is
 * exact either way. On 32-bit ARM, where compilers leave float loops scalar, the hot float
 * loops have NEON copies too (TSM_NEON32), step for step.
 */
#include "tsm_kernels.h"
#include "tsm_math.h"

#include <math.h>
#include <string.h>

/* --- convolution ---------------------------------------------------------------------- */


#if defined(__ARM_NEON) && !defined(__aarch64__)
/*
 * 32-bit ARM: compilers leave float loops scalar there, because NEON flushes subnormal
 * numbers to zero. This block of gemm_rows does by hand what the loop below does, one
 * multiply then one add per step in the same order, so the bits are the plain loop's unless
 * a value falls below 1.2e-38.
 */
#include <arm_neon.h>
#define TSM_NEON32 1
static void gemm4_neon32(const float *pack, int rows, const float *w0, const float *w1, const float *w2,
                         const float *w3, const float *bias, float *a0, float *a1, float *a2, float *a3) {
    for (int h = 0; h < TSM_GEMM_COLS; h += 8) {
        float32x4_t s00 = vdupq_n_f32(bias[0]), s01 = s00, s10 = vdupq_n_f32(bias[1]), s11 = s10;
        float32x4_t s20 = vdupq_n_f32(bias[2]), s21 = s20, s30 = vdupq_n_f32(bias[3]), s31 = s30;
        for (int r = 0; r < rows; r++) {
            const float *c = pack + (size_t)r * TSM_GEMM_COLS + h;
            const float32x4_t c0 = vld1q_f32(c), c1 = vld1q_f32(c + 4);
            s00 = vaddq_f32(vmulq_n_f32(c0, w0[r]), s00); s01 = vaddq_f32(vmulq_n_f32(c1, w0[r]), s01);
            s10 = vaddq_f32(vmulq_n_f32(c0, w1[r]), s10); s11 = vaddq_f32(vmulq_n_f32(c1, w1[r]), s11);
            s20 = vaddq_f32(vmulq_n_f32(c0, w2[r]), s20); s21 = vaddq_f32(vmulq_n_f32(c1, w2[r]), s21);
            s30 = vaddq_f32(vmulq_n_f32(c0, w3[r]), s30); s31 = vaddq_f32(vmulq_n_f32(c1, w3[r]), s31);
        }
        vst1q_f32(a0 + h, s00); vst1q_f32(a0 + h + 4, s01);
        vst1q_f32(a1 + h, s10); vst1q_f32(a1 + h + 4, s11);
        vst1q_f32(a2 + h, s20); vst1q_f32(a2 + h + 4, s21);
        vst1q_f32(a3 + h, s30); vst1q_f32(a3 + h + 4, s31);
    }
}
#endif

/* out[j] += a * x[j] */
static inline void axpy(float *restrict out, const float *restrict x, float a, int n) {
    int j = 0;
#if TSM_NEON32
    for (; j + 4 <= n; j += 4) vst1q_f32(out + j, vaddq_f32(vmulq_n_f32(vld1q_f32(x + j), a), vld1q_f32(out + j)));
#endif
    for (; j < n; j++) out[j] = tsm_madd(a, x[j], out[j]);
}

/*
 * out[m][:] = bias[m] + sum_r weight[m][r] * cols[r][:], r ascending for every element.
 *
 * Blocked so the sums stay in registers: TSM_GEMM_COLS columns of `cols` are packed side by
 * side (pack: rows x TSM_GEMM_COLS floats), then four outputs at a time run down the rows.
 * Each element is still its own chain bias + w0*c0 + w1*c1 + ..., so the blocking, and the
 * compiler vectorizing across the block, change no bits.
 */
static void gemm_rows(const float *cols, int rows, int n, const float *weight, const float *bias, int m_count,
                      float *out, float *restrict pack) {
    enum { JB = TSM_GEMM_COLS };
    for (int j0 = 0; j0 < n; j0 += JB) {
        const int jb = n - j0 < JB ? n - j0 : JB;
        for (int r = 0; r < rows; r++) {
            const float *src = cols + (size_t)r * n + j0;
            float *dst = pack + (size_t)r * JB;
            for (int t = 0; t < jb; t++) dst[t] = src[t];
            for (int t = jb; t < JB; t++) dst[t] = 0.0f;
        }
        int m = 0;
        for (; m + 4 <= m_count; m += 4) {
            const float *w0 = weight + (size_t)m * rows, *w1 = w0 + rows, *w2 = w1 + rows, *w3 = w2 + rows;
            float a0[JB], a1[JB], a2[JB], a3[JB];
#if TSM_NEON32
            gemm4_neon32(pack, rows, w0, w1, w2, w3, bias + m, a0, a1, a2, a3);
#else
            for (int t = 0; t < JB; t++) { a0[t] = bias[m]; a1[t] = bias[m + 1]; a2[t] = bias[m + 2]; a3[t] = bias[m + 3]; }
            for (int r = 0; r < rows; r++) {
                const float *c = pack + (size_t)r * JB;
                const float v0 = w0[r], v1 = w1[r], v2 = w2[r], v3 = w3[r];
                for (int t = 0; t < JB; t++) {
                    const float x = c[t];
                    a0[t] = tsm_madd(v0, x, a0[t]);
                    a1[t] = tsm_madd(v1, x, a1[t]);
                    a2[t] = tsm_madd(v2, x, a2[t]);
                    a3[t] = tsm_madd(v3, x, a3[t]);
                }
            }
#endif
            float *o = out + (size_t)m * n + j0;
            for (int t = 0; t < jb; t++) { o[t] = a0[t]; o[n + t] = a1[t]; o[2 * (size_t)n + t] = a2[t]; o[3 * (size_t)n + t] = a3[t]; }
        }
        for (; m < m_count; m++) {
            const float *w = weight + (size_t)m * rows;
            float a[JB];
            for (int t = 0; t < JB; t++) a[t] = bias[m];
            for (int r = 0; r < rows; r++) axpy(a, pack + (size_t)r * JB, w[r], JB);
            float *o = out + (size_t)m * n + j0;
            for (int t = 0; t < jb; t++) o[t] = a[t];
        }
    }
}

void tsm_k_conv(const float *x, int channels, int h, int w, const float *weight, const float *bias,
                int out_channels, int group, int kh, int kw, int sh, int sw, int pad_top, int pad_left,
                int oh, int ow, float *out, float *scratch) {
    const int n = oh * ow;
    if (group == 1) {
        if (kh == 1 && kw == 1 && sh == 1 && sw == 1 && pad_top == 0 && pad_left == 0) {
            gemm_rows(x, channels, n, weight, bias, out_channels, out, scratch);
            return;
        }
        /* im2col: row (c, ky, kx) holds that tap of every output position. It sits after the
         * room gemm_rows packs into. */
        float *const cols = scratch + (size_t)channels * kh * kw * TSM_GEMM_COLS;
        float *col = cols;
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
        gemm_rows(cols, channels * kh * kw, n, weight, bias, out_channels, out, scratch);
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
                        for (int ox = lo; ox < hi; ox++) dst[ox] = tsm_madd(a, row[ox * sw + kx - pad_left], dst[ox]);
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

#if defined(__ARM_NEON)      /* arm64, and 32-bit ARM built with NEON (Android armeabi-v7a) */
#include <arm_neon.h>
#define TSM_HAVE_NEON 1

static inline int32_t hsum_neon(int32x4_t a) {
    int32x2_t s = vadd_s32(vget_low_s32(a), vget_high_s32(a));
    return vget_lane_s32(vpadd_s32(s, s), 0);
}

/* Signed bytes on both sides: q - 128 fits int8, and sum (q-128)*w = sum q*w - 128*wsum. */
static inline int32x4_t qacc_neon(int32x4_t acc, int8x16_t a, int8x16_t b) {
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(a), vget_low_s8(b)));
    return vpadalq_s16(acc, vmull_s8(vget_high_s8(a), vget_high_s8(b)));
}

/*
 * The product for a CPU without the dot-product instructions (Cortex-A53, A72, A73, and every
 * 32-bit ARM build): four outputs at a time, input rows inside, so the weights stay in the
 * nearest cache. Exact, so the bits are those of the plain loop.
 */
static void qmatmul_neon(const uint8_t *q, int rows, int k, const int8_t *wt, const int32_t *wsum,
                         const float *bias, int m, int32_t zero, float scale, float *out) {
    const uint8x16_t flip = vdupq_n_u8(0x80);
    const int k16 = k & ~15;
    for (int j0 = 0; j0 < m; j0 += 4) {
        const int jn = m - j0 < 4 ? m - j0 : 4;
        /* Fewer than four left: the last one is computed again in the spare lanes. */
        const int8_t *w[4];
        for (int t = 0; t < 4; t++) w[t] = wt + (size_t)(j0 + (t < jn ? t : jn - 1)) * k;
        for (int r = 0; r < rows; r++) {
            const uint8_t *x = q + (size_t)r * k;
            int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
            for (int i = 0; i < k16; i += 16) {
                const int8x16_t v = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(x + i), flip));
                a0 = qacc_neon(a0, v, vld1q_s8(w[0] + i));
                a1 = qacc_neon(a1, v, vld1q_s8(w[1] + i));
                a2 = qacc_neon(a2, v, vld1q_s8(w[2] + i));
                a3 = qacc_neon(a3, v, vld1q_s8(w[3] + i));
            }
            int32_t acc[4] = { hsum_neon(a0), hsum_neon(a1), hsum_neon(a2), hsum_neon(a3) };
            for (int t = 0; t < jn; t++) {
                for (int i = k16; i < k; i++) acc[t] += ((int32_t)x[i] - 128) * (int32_t)w[t][i];
                const float v = (float)(acc[t] + (128 - zero) * wsum[j0 + t]) * scale;
                out[(size_t)r * m + j0 + t] = bias ? bias[j0 + t] + v : v;
            }
        }
    }
}

/* arm64 and clang only: GCC spells the attribute differently and was not tried (it gets plain NEON). */
#if defined(__aarch64__) && defined(__clang__)
#define TSM_HAVE_DOTPROD 1
/* Armv8.2 dot product: four int8 products summed into each int32 lane. */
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
#endif /* NEON */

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

#if defined(TSM_HAVE_DOTPROD)
/*
 * The whole product with the dot-product instructions, eight outputs at a time: one pass
 * over a row of the input feeds eight accumulators, and the eight sums are corrected, scaled
 * and biased as vectors. Integer sums are exact and the float steps are one multiply and one
 * add per element, so this gives the bits of the plain loop.
 */
__attribute__((target("dotprod")))
static void qmatmul_dotprod(const uint8_t *q, int rows, int k, const int8_t *wt, const int32_t *wsum,
                            const float *bias, int m, int32_t zero, float scale, float *out) {
    const uint8x16_t flip = vdupq_n_u8(0x80);
    const int32x4_t fix = vdupq_n_s32(128 - zero);
    const float32x4_t vscale = vdupq_n_f32(scale);
    const int k16 = k & ~15;
    int j = 0;
    /* Outputs outside, input rows inside: eight rows of weights stay in the nearest cache
     * while every input row passes over them. */
    for (; j + 8 <= m; j += 8) {
        const int8_t *w = wt + (size_t)j * k;
        const int32x4_t fix_lo = vmulq_s32(fix, vld1q_s32(wsum + j)), fix_hi = vmulq_s32(fix, vld1q_s32(wsum + j + 4));
        for (int r = 0; r < rows; r++) {
            const uint8_t *x = q + (size_t)r * k;
            int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            for (int i = 0; i < k16; i += 16) {
                const int8x16_t v = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(x + i), flip));
                a0 = vdotq_s32(a0, v, vld1q_s8(w + i));
                a1 = vdotq_s32(a1, v, vld1q_s8(w + (size_t)k + i));
                a2 = vdotq_s32(a2, v, vld1q_s8(w + 2 * (size_t)k + i));
                a3 = vdotq_s32(a3, v, vld1q_s8(w + 3 * (size_t)k + i));
                a4 = vdotq_s32(a4, v, vld1q_s8(w + 4 * (size_t)k + i));
                a5 = vdotq_s32(a5, v, vld1q_s8(w + 5 * (size_t)k + i));
                a6 = vdotq_s32(a6, v, vld1q_s8(w + 6 * (size_t)k + i));
                a7 = vdotq_s32(a7, v, vld1q_s8(w + 7 * (size_t)k + i));
            }
            /* Each lane of lo/hi is one output's sum. */
            int32x4_t lo = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
            int32x4_t hi = vpaddq_s32(vpaddq_s32(a4, a5), vpaddq_s32(a6, a7));
            if (k16 < k) {
                int32_t tail[8];
                vst1q_s32(tail, lo);
                vst1q_s32(tail + 4, hi);
                for (int t = 0; t < 8; t++)
                    for (int i = k16; i < k; i++) tail[t] += ((int32_t)x[i] - 128) * (int32_t)w[(size_t)t * k + i];
                lo = vld1q_s32(tail);
                hi = vld1q_s32(tail + 4);
            }
            float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vaddq_s32(lo, fix_lo)), vscale);
            float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vaddq_s32(hi, fix_hi)), vscale);
            if (bias) {
                f0 = vaddq_f32(vld1q_f32(bias + j), f0);
                f1 = vaddq_f32(vld1q_f32(bias + j + 4), f1);
            }
            float *o = out + (size_t)r * m + j;
            vst1q_f32(o, f0);
            vst1q_f32(o + 4, f1);
        }
    }
    for (; j < m; j++) {
        const int8_t *w = wt + (size_t)j * k;
        for (int r = 0; r < rows; r++) {
            const uint8_t *x = q + (size_t)r * k;
            int32x4_t a0 = vdupq_n_s32(0);
            for (int i = 0; i < k16; i += 16)
                a0 = vdotq_s32(a0, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(x + i), flip)), vld1q_s8(w + i));
            int32_t acc = vaddvq_s32(a0);
            for (int i = k16; i < k; i++) acc += ((int32_t)x[i] - 128) * (int32_t)w[i];
            const float v = (float)(acc + (128 - zero) * wsum[j]) * scale;
            out[(size_t)r * m + j] = bias ? bias[j] + v : v;
        }
    }
}
#endif

void tsm_k_qmatmul(const uint8_t *q, int rows, int k, const int8_t *wt, const int32_t *wsum,
                   const float *bias, int m, int32_t zero, float scale, float *out, int simd) {
    (void)simd;
#if defined(TSM_HAVE_DOTPROD)
    if (simd > 1 && cpu_has_dotprod()) {
        qmatmul_dotprod(q, rows, k, wt, wsum, bias, m, zero, scale, out);
        return;
    }
#endif
#if defined(TSM_HAVE_NEON)
    if (simd) {
        qmatmul_neon(q, rows, k, wt, wsum, bias, m, zero, scale, out);
        return;
    }
#endif
    for (int j = 0; j < m; j++) {
        const int8_t *w = wt + (size_t)j * k;
        for (int r = 0; r < rows; r++) {
            const float v = (float)(qdot_c(q + (size_t)r * k, w, k) - zero * wsum[j]) * scale;
            out[(size_t)r * m + j] = bias ? bias[j] + v : v;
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

#if TSM_NEON32
/* tsm_expf and tsm_logf (tsm_math.h) four at a time, step for step. NEON flushes subnormal
 * results to zero; in the swoosh functions an exponential that small is only ever added to 1,
 * where it vanishes either way. */
static inline float32x4_t madd4(float32x4_t a, float32x4_t b, float c) { return vaddq_f32(vmulq_f32(a, b), vdupq_n_f32(c)); }

static inline float32x4_t expf_neon32(float32x4_t x) {
    x = vminq_f32(x, vdupq_n_f32(89.0f));
    x = vmaxq_f32(x, vdupq_n_f32(-104.0f));
    float32x4_t t = vmulq_n_f32(x, 1.44269504088896341f);
    t = vbslq_f32(vceqq_f32(t, t), t, vdupq_n_f32(0.0f));
    const float32x4_t half = vbslq_f32(vcltq_f32(t, vdupq_n_f32(0.0f)), vdupq_n_f32(-0.5f), vdupq_n_f32(0.5f));
    const int32x4_t n = vcvtq_s32_f32(vaddq_f32(t, half));
    const float32x4_t fn = vcvtq_f32_s32(n);
    float32x4_t r = vsubq_f32(x, vmulq_n_f32(fn, 0.693359375f));
    r = vsubq_f32(r, vmulq_n_f32(fn, -2.12194440e-4f));
    const float32x4_t z = vmulq_f32(r, r);
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = madd4(p, r, 1.3981999507e-3f);
    p = madd4(p, r, 8.3334519073e-3f);
    p = madd4(p, r, 4.1665795894e-2f);
    p = madd4(p, r, 1.6666665459e-1f);
    p = madd4(p, r, 5.0000001201e-1f);
    p = vaddq_f32(vaddq_f32(vmulq_f32(p, z), r), vdupq_n_f32(1.0f));
    const int32x4_t a = vshrq_n_s32(vsubq_s32(n, vshrq_n_s32(n, 31)), 1);     /* n / 2, toward zero */
    const int32x4_t bias = vdupq_n_s32(127);
    const float32x4_t pa = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(a, bias), 23));
    const float32x4_t pb = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vsubq_s32(n, a), bias), 23));
    return vmulq_f32(vmulq_f32(p, pa), pb);
}

static inline float32x4_t logf_neon32(float32x4_t x) {
    const float32x4_t v = vmaxq_f32(x, vdupq_n_f32(1.17549435e-38f));
    const uint32x4_t u = vreinterpretq_u32_f32(v);
    int32x4_t e = vsubq_s32(vreinterpretq_s32_u32(vshrq_n_u32(u, 23)), vdupq_n_s32(126));
    float32x4_t m = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(u, vdupq_n_u32(0x007fffffu)), vdupq_n_u32(0x3f000000u)));
    const uint32x4_t low = vcltq_f32(m, vdupq_n_f32(0.707106781186547524f));
    e = vaddq_s32(e, vreinterpretq_s32_u32(low));                            /* e -= low */
    m = vsubq_f32(vbslq_f32(low, vaddq_f32(m, m), m), vdupq_n_f32(1.0f));
    const float32x4_t z = vmulq_f32(m, m);
    float32x4_t y = vdupq_n_f32(7.0376836292e-2f);
    y = madd4(y, m, -1.1514610310e-1f);
    y = madd4(y, m, 1.1676998740e-1f);
    y = madd4(y, m, -1.2420140846e-1f);
    y = madd4(y, m, 1.4249322787e-1f);
    y = madd4(y, m, -1.6668057665e-1f);
    y = madd4(y, m, 2.0000714765e-1f);
    y = madd4(y, m, -2.4999993993e-1f);
    y = madd4(y, m, 3.3333331174e-1f);
    y = vmulq_f32(vmulq_f32(y, m), z);
    const float32x4_t fe = vcvtq_f32_s32(e);
    y = vaddq_f32(y, vmulq_n_f32(fe, -2.12194440e-4f));
    y = vaddq_f32(y, vmulq_n_f32(z, -0.5f));
    float32x4_t r = vaddq_f32(m, y);
    r = vaddq_f32(r, vmulq_n_f32(fe, 0.693359375f));
    r = vbslq_f32(vcgtq_f32(x, vdupq_n_f32(3.40282347e38f)), x, r);
    r = vbslq_f32(vceqq_f32(x, vdupq_n_f32(0.0f)), vdupq_n_f32(-TSM_INF), r);
    const uint32x4_t bad = vorrq_u32(vcltq_f32(x, vdupq_n_f32(0.0f)), vmvnq_u32(vceqq_f32(x, x)));
    return vbslq_f32(bad, vdupq_n_f32(TSM_NAN), r);
}
#endif

void tsm_k_swoosh_a(const float *x, size_t n, float b, float slope, float c, float *out) {
    size_t i = 0;
#if TSM_NEON32
    for (; i + 4 <= n; i += 4) {
        const float32x4_t xv = vld1q_f32(x + i), zero = vdupq_n_f32(0.0f);
        const float32x4_t s = vsubq_f32(xv, vdupq_n_f32(b));
        const float32x4_t pos = vbslq_f32(vcgtq_f32(s, zero), s, zero);
        const float32x4_t t = vsubq_f32(zero, s);
        const float32x4_t at = vbslq_f32(vcltq_f32(t, zero), vnegq_f32(t), t);
        const float32x4_t l = logf_neon32(vaddq_f32(vdupq_n_f32(1.0f), expf_neon32(vnegq_f32(at))));
        vst1q_f32(out + i, vsubq_f32(vsubq_f32(vaddq_f32(pos, l), vmulq_n_f32(xv, slope)), vdupq_n_f32(c)));
    }
#endif
    for (; i < n; i++) {
        const float s = x[i] - b;
        const float pos = s > 0.0f ? s : 0.0f;
        const float t = 0.0f - s;
        const float l = tsm_logf(1.0f + tsm_expf(-(t < 0.0f ? -t : t)));
        out[i] = ((pos + l) - x[i] * slope) - c;
    }
}

void tsm_k_swoosh_b(const float *x, size_t n, float b, float slope, float c, float *out) {
    size_t i = 0;
#if TSM_NEON32
    for (; i + 4 <= n; i += 4) {
        const float32x4_t xv = vld1q_f32(x + i);
        const float32x4_t s = vsubq_f32(xv, vdupq_n_f32(b));
        const float32x4_t l = logf_neon32(vaddq_f32(expf_neon32(s), vdupq_n_f32(1.0f)));
        const float32x4_t w = vbslq_f32(vcgtq_f32(l, vdupq_n_f32(3.40282347e38f)), s, l);
        vst1q_f32(out + i, vsubq_f32(vsubq_f32(w, vmulq_n_f32(xv, slope)), vdupq_n_f32(c)));
    }
#endif
    for (; i < n; i++) {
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
