/*
 * exp, log and tanh in single precision, written out so that every platform computes the
 * same bits: libm differs between Android, iOS, macOS and Linux in the last place, and this
 * model turns a last-place difference into a visibly different output (see c/NOTES.md,
 * "Arithmetic"). Polynomials after Cephes (S. Moshier), error about 1 ulp. All three are
 * branch-free so the loops that call them vectorize.
 *
 * Two arithmetics, chosen by the CPU family and by nothing else (tsm_madd below):
 *   - arm64: a * b + c is one fused operation where the code says tsm_madd. Every arm64
 *     build gives the same bits as every other.
 *   - anything else: a multiply, then an add. Again the same bits on every such build.
 * The compiler is never left to choose: contraction is off in every file that includes this,
 * so a product and a sum fuse only where tsm_madd says so.
 */
#ifndef TSM_MATH_H
#define TSM_MATH_H

#include <stdint.h>
#include <string.h>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

static inline float tsm_from_bits(uint32_t u) { float f; memcpy(&f, &u, sizeof f); return f; }
static inline uint32_t tsm_bits(float f) { uint32_t u; memcpy(&u, &f, sizeof u); return u; }

/* a * b + c: fused where the CPU family has it (see the top of this file). */
#if defined(__aarch64__)
#define TSM_FUSED 1
static inline float tsm_madd(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
#elif defined(_M_ARM64)
/* Visual C++ for arm64, which does not say __aarch64__: the same family, so the same fusing.
 * (The NEON kernels are not built there: it runs the plain loops.) */
#include <math.h>
#define TSM_FUSED 1
static inline float tsm_madd(float a, float b, float c) { return fmaf(a, b, c); }
#else
#define TSM_FUSED 0
static inline float tsm_madd(float a, float b, float c) { return a * b + c; }
#endif

#define TSM_INF tsm_from_bits(0x7f800000u)
#define TSM_NAN tsm_from_bits(0x7fc00000u)

/* 2^n for n in [-126, 127]. */
static inline float tsm_pow2(int n) { return tsm_from_bits((uint32_t)(n + 127) << 23); }

/* e^x. Overflows to +inf above 88.72 and underflows to 0 below about -104, as exp does. */
static inline float tsm_expf(float x) {
    x = x > 89.0f ? 89.0f : x;
    x = x < -104.0f ? -104.0f : x;         /* a NaN stays a NaN through both */
    float t = x * 1.44269504088896341f;
    t = t == t ? t : 0.0f;                 /* no int from a NaN; x still carries it */
    int n = (int)(t + (t < 0.0f ? -0.5f : 0.5f));
    float fn = (float)n;
    float r = x - fn * 0.693359375f;
    r = r - fn * -2.12194440e-4f;
    float z = r * r;
    float p = 1.9875691500e-4f;
    p = tsm_madd(p, r, 1.3981999507e-3f);
    p = tsm_madd(p, r, 8.3334519073e-3f);
    p = tsm_madd(p, r, 4.1665795894e-2f);
    p = tsm_madd(p, r, 1.6666665459e-1f);
    p = tsm_madd(p, r, 5.0000001201e-1f);
    p = p * z + r + 1.0f;
    /* 2^n in two steps: n reaches 128 and -150, outside one float exponent. */
    int a = n / 2;
    return p * tsm_pow2(a) * tsm_pow2(n - a);
}

/* ln x for normal x; +inf for +inf, -inf for 0, NaN below 0. A subnormal reads as the
 * smallest normal (nothing in the engine takes the log of one). */
static inline float tsm_logf(float x) {
    float v = x < 1.17549435e-38f ? 1.17549435e-38f : x;
    uint32_t u = tsm_bits(v);
    int e = (int)(u >> 23) - 126;
    float m = tsm_from_bits((u & 0x007fffffu) | 0x3f000000u);       /* [0.5, 1) */
    int low = m < 0.707106781186547524f;
    e -= low;
    m = (low ? m + m : m) - 1.0f;
    float z = m * m;
    float y = 7.0376836292e-2f;
    y = tsm_madd(y, m, -1.1514610310e-1f);
    y = tsm_madd(y, m, 1.1676998740e-1f);
    y = tsm_madd(y, m, -1.2420140846e-1f);
    y = tsm_madd(y, m, 1.4249322787e-1f);
    y = tsm_madd(y, m, -1.6668057665e-1f);
    y = tsm_madd(y, m, 2.0000714765e-1f);
    y = tsm_madd(y, m, -2.4999993993e-1f);
    y = tsm_madd(y, m, 3.3333331174e-1f);
    y = y * m * z;
    float fe = (float)e;
    y = y + -2.12194440e-4f * fe;
    y = y + -0.5f * z;
    float r = m + y;
    r = r + 0.693359375f * fe;
    r = x > 3.40282347e38f ? x : r;                                 /* +inf */
    r = x == 0.0f ? -TSM_INF : r;
    r = x < 0.0f || x != x ? TSM_NAN : r;
    return r;
}

/* tanh x: a polynomial near zero, where the exponential form cancels, else by tsm_expf. */
static inline float tsm_tanhf(float x) {
    float ax = x < 0.0f ? -x : x;
    float z = x * x;
    float p = -5.70498872745e-3f;
    p = tsm_madd(p, z, 2.06390887954e-2f);
    p = tsm_madd(p, z, -5.37397155531e-2f);
    p = tsm_madd(p, z, 1.33314422036e-1f);
    p = tsm_madd(p, z, -3.33332819422e-1f);
    float small = p * z * x + x;
    float e = tsm_expf(ax + ax);
    float big = 1.0f - 2.0f / (e + 1.0f);
    big = x < 0.0f ? -big : big;
    return ax < 0.625f ? small : big;
}

static inline float tsm_sigmoidf(float x) { return 1.0f / (1.0f + tsm_expf(-x)); }

#endif
