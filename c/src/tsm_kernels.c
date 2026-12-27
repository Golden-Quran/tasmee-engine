/*
 * Compute kernels. Portable C11. The float kernels fix the order of every sum and say where
 * a product and a sum fuse (tsm_madd in tsm_math.h), so a given input gives the same bits on
 * every CPU of a family. Loops are written so the compiler can vectorize them without
 * reordering: each output element is its own chain of sums, and the vector runs across
 * elements. The integer product has hand-written SIMD (qmatmul_dotprod, qmatmul_neon, and
 * tsm_kernels_vq.h on x86-64 and WebAssembly): it is exact either way. On 32-bit ARM, where
 * compilers leave float loops scalar, the hot float loops have NEON copies too (TSM_NEON32),
 * step for step; on x86-64 and WebAssembly they come from tsm_kernels_vf.h, step for step
 * again, because GCC and MSVC leave the Swoosh loops scalar and no compiler uses AVX2 unasked.
 *
 * Which kernels run is a level (tsm_kernels.h): 0 is the plain C below, and every level gives
 * the bits of level 0.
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

/* --- x86-64 and WebAssembly: the hot loops by hand -------------------------------------- */

#if defined(__x86_64__) || defined(_M_X64)
#define TSM_X86 1
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define TSM_TARGET(features)                /* MSVC compiles any intrinsic anywhere */
#else
#include <cpuid.h>
#define TSM_TARGET(features) __attribute__((target(features)))
#endif
/* The VNNI intrinsics are younger than the rest: GCC 11, clang 12, Visual Studio 2022. */
#if (defined(__clang__) && !defined(__apple_build_version__) && __clang_major__ >= 12) || \
    (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 11) || (!defined(__clang__) && defined(_MSC_VER) && _MSC_VER >= 1930)
#define TSM_X86_VNNI 1
#endif

/* What tsm_k_qmatmul is handed above level 2: which of the two spellings of VNNI the CPU has. */
enum { X86_VNNI512 = 3, X86_AVXVNNI = 4 };

static void x86_cpuid(uint32_t leaf, uint32_t sub, uint32_t r[4]) {
#if defined(_MSC_VER) && !defined(__clang__)
    int out[4];
    __cpuidex(out, (int)leaf, (int)sub);
    for (int i = 0; i < 4; i++) r[i] = (uint32_t)out[i];
#else
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}

/* XCR0: which registers the operating system saves. */
static uint64_t x86_xcr0(void) {
#if defined(_MSC_VER) && !defined(__clang__)
    return _xgetbv(0);
#else
    uint32_t lo, hi;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0));       /* xgetbv */
    return ((uint64_t)hi << 32) | lo;
#endif
}

/* 1 = SSE2 (every x86-64), 2 = AVX2, X86_VNNI512 or X86_AVXVNNI = AVX2 with VNNI. */
static int x86_pick(void) {
    uint32_t r[4];
    x86_cpuid(0, 0, r);
    const uint32_t leaves = r[0];
    x86_cpuid(1, 0, r);
    if (leaves < 7 || (r[2] & (3u << 27)) != (3u << 27)) return 1;                   /* OSXSAVE, AVX */
    const uint64_t xcr0 = x86_xcr0();
    if ((xcr0 & 6) != 6) return 1;                                                   /* xmm and ymm saved */
    x86_cpuid(7, 0, r);
    if (!(r[1] & (1u << 5))) return 1;                                               /* AVX2 */
#if TSM_X86_VNNI
    const uint32_t avx512_vl = r[1] & (1u << 16) ? r[1] & (1u << 31) : 0, avx512_vnni = r[2] & (1u << 11);
    const uint32_t subleaves = r[0];
    if (subleaves >= 1) {
        x86_cpuid(7, 1, r);
        if (r[0] & (1u << 4)) return X86_AVXVNNI;
    }
    if (avx512_vl && avx512_vnni && (xcr0 & 0xe6) == 0xe6) return X86_VNNI512;       /* opmask and zmm saved */
#endif
    return 2;
}

static inline int32_t hsum_sse2(__m128i a) {
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4e));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0xb1));
    return _mm_cvtsi128_si32(a);
}

TSM_TARGET("avx2") static inline int32_t hsum_avx2(__m256i a) {
    return hsum_sse2(_mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)));
}

/* Lane t is the sum of a_t's lanes. */
static inline __m128i hsum4_sse2(__m128i a0, __m128i a1, __m128i a2, __m128i a3) {
    const __m128i u0 = _mm_add_epi32(_mm_unpacklo_epi32(a0, a1), _mm_unpackhi_epi32(a0, a1));
    const __m128i u1 = _mm_add_epi32(_mm_unpacklo_epi32(a2, a3), _mm_unpackhi_epi32(a2, a3));
    return _mm_add_epi32(_mm_unpacklo_epi64(u0, u1), _mm_unpackhi_epi64(u0, u1));
}

TSM_TARGET("avx2") static inline __m128i hsum4_avx2(__m256i a0, __m256i a1, __m256i a2, __m256i a3) {
    const __m256i s = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
    return _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
}

/* tsm_k_qmatmul's last steps for four outputs: one subtract, one conversion, one multiply and
 * one add an element, as the plain loop has them. */
static inline void qfinish4_x86(__m128i sum, const int32_t *fix, float scale, const float *bias, float *out) {
    __m128 v = _mm_mul_ps(_mm_cvtepi32_ps(_mm_sub_epi32(sum, _mm_loadu_si128((const __m128i *)fix))), _mm_set1_ps(scale));
    if (bias) v = _mm_add_ps(_mm_loadu_ps(bias), v);
    _mm_storeu_ps(out, v);
}

static inline void qfinish_2x2_x86(__m128i sum, const int32_t *fix, float scale, const float *bias, float *o0, float *o1) {
    const __m128i vfix = _mm_set_epi32(fix[1], fix[0], fix[1], fix[0]);
    __m128 v = _mm_mul_ps(_mm_cvtepi32_ps(_mm_sub_epi32(sum, vfix)), _mm_set1_ps(scale));
    if (bias) v = _mm_add_ps(_mm_set_ps(bias[1], bias[0], bias[1], bias[0]), v);
    const __m128i vi = _mm_castps_si128(v);
    _mm_storel_epi64((__m128i *)o0, vi);
    _mm_storel_epi64((__m128i *)o1, _mm_srli_si128(vi, 8));
}

#define VEC_SUFFIX _sse2
#define VEC_TARGET
#define VW 4
#define VF __m128
#define VI __m128i
#define VF_SET1(x) _mm_set1_ps(x)
#define VF_LOAD(p) _mm_loadu_ps(p)
#define VF_STORE(p, v) _mm_storeu_ps(p, v)
#define VF_ADD(a, b) _mm_add_ps(a, b)
#define VF_SUB(a, b) _mm_sub_ps(a, b)
#define VF_MUL(a, b) _mm_mul_ps(a, b)
#define VF_DIV(a, b) _mm_div_ps(a, b)
#define VF_MINC(c, x) _mm_min_ps(c, x)      /* minps and maxps give their second operand for a NaN */
#define VF_MAXC(c, x) _mm_max_ps(c, x)
#define VF_LT(a, b) _mm_cmplt_ps(a, b)
#define VF_GT(a, b) _mm_cmpgt_ps(a, b)
#define VF_EQ(a, b) _mm_cmpeq_ps(a, b)
#define VF_AND(a, b) _mm_and_ps(a, b)
#define VF_OR(a, b) _mm_or_ps(a, b)
#define VF_SEL(m, a, b) _mm_or_ps(_mm_and_ps(m, a), _mm_andnot_ps(m, b))
#define VF_NEG(a) _mm_xor_ps(a, _mm_set1_ps(-0.0f))
#define VI_TRUNC(a) _mm_cvttps_epi32(a)
#define VF_FROM_I(a) _mm_cvtepi32_ps(a)
#define VI_SET1(x) _mm_set1_epi32(x)
#define VI_LOAD(p) _mm_loadu_si128((const __m128i *)(p))
#define VI_ADD(a, b) _mm_add_epi32(a, b)
#define VI_SUB(a, b) _mm_sub_epi32(a, b)
#define VI_AND(a, b) _mm_and_si128(a, b)
#define VI_ANDNOT(a, b) _mm_andnot_si128(a, b)
#define VI_OR(a, b) _mm_or_si128(a, b)
#define VI_GT(a, b) _mm_cmpgt_epi32(a, b)
#define VI_SRA(a, n) _mm_srai_epi32(a, n)
#define VI_SRL(a, n) _mm_srli_epi32(a, n)
#define VI_SLL(a, n) _mm_slli_epi32(a, n)
#define VI_STORE_U8(p, v) \
    do { \
        const __m128i p16_ = _mm_packs_epi32((v), (v)); \
        const uint32_t out4_ = (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(p16_, p16_)); \
        memcpy((p), &out4_, 4); \
    } while (0)
#define VF_BITS(a) _mm_castsi128_ps(a)
#define VI_BITS(a) _mm_castps_si128(a)
#include "tsm_kernels_vf.h"

/* No byte product that cannot saturate before SSSE3 and VNNI: both sides widened to 16 bits. */
#define VEC_SUFFIX _sse2
#define VEC_TARGET
#define Q_STEP 16
#define Q_TILE_4X2 1
#define Q_ROWS 2
#define Q_ACC __m128i
#define Q_ZERO _mm_setzero_si128()
#define Q_X_DECL(t) __m128i xlo_##t, xhi_##t
#define Q_LOAD_X(t, p) \
    do { \
        const __m128i v_ = _mm_loadu_si128((const __m128i *)(p)); \
        xlo_##t = _mm_unpacklo_epi8(v_, _mm_setzero_si128()); \
        xhi_##t = _mm_unpackhi_epi8(v_, _mm_setzero_si128()); \
    } while (0)
#define Q_W_DECL(t) __m128i wlo_##t, whi_##t
#define Q_LOAD_W(t, wp) \
    do { \
        const __m128i w_ = _mm_loadu_si128((const __m128i *)(wp)); \
        const __m128i s_ = _mm_cmpgt_epi8(_mm_setzero_si128(), w_);        /* the sign, a byte of it */ \
        wlo_##t = _mm_unpacklo_epi8(w_, s_); \
        whi_##t = _mm_unpackhi_epi8(w_, s_); \
    } while (0)
#define Q_ACCUM(acc, xt, wt) \
    acc = _mm_add_epi32(acc, _mm_add_epi32(_mm_madd_epi16(xlo_##xt, wlo_##wt), _mm_madd_epi16(xhi_##xt, whi_##wt)))
#define Q_SUM(acc) hsum_sse2(acc)
#define Q_FINISH4(a0, a1, a2, a3, fix, scale, bias, out) qfinish4_x86(hsum4_sse2(a0, a1, a2, a3), fix, scale, bias, out)
#define Q_FINISH_2X2(a00, a01, a10, a11, fix, scale, bias, o0, o1) \
    qfinish_2x2_x86(hsum4_sse2(a00, a01, a10, a11), fix, scale, bias, o0, o1)
#include "tsm_kernels_vq.h"

#define VEC_SUFFIX _avx2
#define VEC_TARGET TSM_TARGET("avx2")
#define VW 8
#define VF __m256
#define VI __m256i
#define VF_SET1(x) _mm256_set1_ps(x)
#define VF_LOAD(p) _mm256_loadu_ps(p)
#define VF_STORE(p, v) _mm256_storeu_ps(p, v)
#define VF_ADD(a, b) _mm256_add_ps(a, b)
#define VF_SUB(a, b) _mm256_sub_ps(a, b)
#define VF_MUL(a, b) _mm256_mul_ps(a, b)
#define VF_DIV(a, b) _mm256_div_ps(a, b)
#define VF_MINC(c, x) _mm256_min_ps(c, x)
#define VF_MAXC(c, x) _mm256_max_ps(c, x)
#define VF_LT(a, b) _mm256_cmp_ps(a, b, _CMP_LT_OQ)
#define VF_GT(a, b) _mm256_cmp_ps(a, b, _CMP_GT_OQ)
#define VF_EQ(a, b) _mm256_cmp_ps(a, b, _CMP_EQ_OQ)
#define VF_AND(a, b) _mm256_and_ps(a, b)
#define VF_OR(a, b) _mm256_or_ps(a, b)
#define VF_SEL(m, a, b) _mm256_blendv_ps(b, a, m)
#define VF_NEG(a) _mm256_xor_ps(a, _mm256_set1_ps(-0.0f))
#define VI_TRUNC(a) _mm256_cvttps_epi32(a)
#define VF_FROM_I(a) _mm256_cvtepi32_ps(a)
#define VI_SET1(x) _mm256_set1_epi32(x)
#define VI_LOAD(p) _mm256_loadu_si256((const __m256i *)(p))
#define VI_ADD(a, b) _mm256_add_epi32(a, b)
#define VI_SUB(a, b) _mm256_sub_epi32(a, b)
#define VI_AND(a, b) _mm256_and_si256(a, b)
#define VI_ANDNOT(a, b) _mm256_andnot_si256(a, b)
#define VI_OR(a, b) _mm256_or_si256(a, b)
#define VI_GT(a, b) _mm256_cmpgt_epi32(a, b)
#define VI_SRA(a, n) _mm256_srai_epi32(a, n)
#define VI_SRL(a, n) _mm256_srli_epi32(a, n)
#define VI_SLL(a, n) _mm256_slli_epi32(a, n)
#define VI_STORE_U8(p, v) \
    do { \
        const __m128i p16_ = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256((v), 1)); \
        _mm_storel_epi64((__m128i *)(p), _mm_packus_epi16(p16_, p16_)); \
    } while (0)
#define VF_BITS(a) _mm256_castsi256_ps(a)
#define VI_BITS(a) _mm256_castps_si256(a)
#include "tsm_kernels_vf.h"

#define VEC_SUFFIX _avx2
#define VEC_TARGET TSM_TARGET("avx2")
#define Q_STEP 16
#define Q_TILE_4X2 1
#define Q_ROWS 2
#define Q_ACC __m256i
#define Q_ZERO _mm256_setzero_si256()
#define Q_X_DECL(t) __m256i xv_##t
#define Q_LOAD_X(t, p) xv_##t = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p)))
#define Q_W_DECL(t) __m256i wv_##t
#define Q_LOAD_W(t, wp) wv_##t = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(wp)))
#define Q_ACCUM(acc, xt, wt) acc = _mm256_add_epi32(acc, _mm256_madd_epi16(xv_##xt, wv_##wt))
#define Q_SUM(acc) hsum_avx2(acc)
#define Q_FINISH4(a0, a1, a2, a3, fix, scale, bias, out) qfinish4_x86(hsum4_avx2(a0, a1, a2, a3), fix, scale, bias, out)
#define Q_FINISH_2X2(a00, a01, a10, a11, fix, scale, bias, o0, o1) \
    qfinish_2x2_x86(hsum4_avx2(a00, a01, a10, a11), fix, scale, bias, o0, o1)
#include "tsm_kernels_vq.h"

#if TSM_X86_VNNI
/* VNNI: unsigned bytes by signed bytes straight into int32 lanes, 32 of them a step. Intel
 * gave it two encodings; a CPU may have either or both, and the product is the same. */
#define VEC_SUFFIX _vnni512
#define VEC_TARGET TSM_TARGET("avx2,avx512vl,avx512vnni")
#define Q_STEP 32
#define Q_TILE_4X2 0
#define Q_ROWS 3
#define Q_ACC __m256i
#define Q_ZERO _mm256_setzero_si256()
#define Q_X_DECL(t) __m256i xv_##t
#define Q_LOAD_X(t, p) xv_##t = _mm256_loadu_si256((const __m256i *)(p))
#define Q_W_DECL(t) __m256i wv_##t
#define Q_LOAD_W(t, wp) wv_##t = _mm256_loadu_si256((const __m256i *)(wp))
#define Q_ACCUM(acc, xt, wt) acc = _mm256_dpbusd_epi32(acc, xv_##xt, wv_##wt)
#define Q_SUM(acc) hsum_avx2(acc)
#define Q_FINISH4(a0, a1, a2, a3, fix, scale, bias, out) qfinish4_x86(hsum4_avx2(a0, a1, a2, a3), fix, scale, bias, out)
#include "tsm_kernels_vq.h"

#define VEC_SUFFIX _avxvnni
#define VEC_TARGET TSM_TARGET("avx2,avxvnni")
#define Q_STEP 32
#define Q_TILE_4X2 0
#define Q_ROWS 3
#define Q_ACC __m256i
#define Q_ZERO _mm256_setzero_si256()
#define Q_X_DECL(t) __m256i xv_##t
#define Q_LOAD_X(t, p) xv_##t = _mm256_loadu_si256((const __m256i *)(p))
#define Q_W_DECL(t) __m256i wv_##t
#define Q_LOAD_W(t, wp) wv_##t = _mm256_loadu_si256((const __m256i *)(wp))
#define Q_ACCUM(acc, xt, wt) acc = _mm256_dpbusd_avx_epi32(acc, xv_##xt, wv_##wt)
#define Q_SUM(acc) hsum_avx2(acc)
#define Q_FINISH4(a0, a1, a2, a3, fix, scale, bias, out) qfinish4_x86(hsum4_avx2(a0, a1, a2, a3), fix, scale, bias, out)
#include "tsm_kernels_vq.h"
#endif

#elif defined(__wasm_simd128__)
#define TSM_WASM_SIMD 1
#include <wasm_simd128.h>

#define VEC_SUFFIX _wasm
#define VEC_TARGET
#define VW 4
#define VF v128_t
#define VI v128_t
#define VF_SET1(x) wasm_f32x4_splat(x)
#define VF_LOAD(p) wasm_v128_load(p)
#define VF_STORE(p, v) wasm_v128_store(p, v)
#define VF_ADD(a, b) wasm_f32x4_add(a, b)
#define VF_SUB(a, b) wasm_f32x4_sub(a, b)
#define VF_MUL(a, b) wasm_f32x4_mul(a, b)
#define VF_DIV(a, b) wasm_f32x4_div(a, b)
#define VF_MINC(c, x) wasm_f32x4_pmin(x, c)     /* pmin(a, b) is b < a ? b : a, pmax(a, b) is a < b ? b : a */
#define VF_MAXC(c, x) wasm_f32x4_pmax(x, c)
#define VF_LT(a, b) wasm_f32x4_lt(a, b)
#define VF_GT(a, b) wasm_f32x4_gt(a, b)
#define VF_EQ(a, b) wasm_f32x4_eq(a, b)
#define VF_AND(a, b) wasm_v128_and(a, b)
#define VF_OR(a, b) wasm_v128_or(a, b)
#define VF_SEL(m, a, b) wasm_v128_bitselect(a, b, m)
#define VF_NEG(a) wasm_f32x4_neg(a)
#define VI_TRUNC(a) wasm_i32x4_trunc_sat_f32x4(a)
#define VF_FROM_I(a) wasm_f32x4_convert_i32x4(a)
#define VI_SET1(x) wasm_i32x4_splat(x)
#define VI_LOAD(p) wasm_v128_load(p)
#define VI_ADD(a, b) wasm_i32x4_add(a, b)
#define VI_SUB(a, b) wasm_i32x4_sub(a, b)
#define VI_AND(a, b) wasm_v128_and(a, b)
#define VI_ANDNOT(a, b) wasm_v128_andnot(b, a)  /* (~a) & b */
#define VI_OR(a, b) wasm_v128_or(a, b)
#define VI_GT(a, b) wasm_i32x4_gt(a, b)
#define VI_SRA(a, n) wasm_i32x4_shr(a, n)
#define VI_SRL(a, n) wasm_u32x4_shr(a, n)
#define VI_SLL(a, n) wasm_i32x4_shl(a, n)
#define VI_STORE_U8(p, v) \
    do { \
        const v128_t p16_ = wasm_i16x8_narrow_i32x4((v), (v)); \
        const uint32_t out4_ = (uint32_t)wasm_i32x4_extract_lane(wasm_u8x16_narrow_i16x8(p16_, p16_), 0); \
        memcpy((p), &out4_, 4); \
    } while (0)
#define VF_BITS(a) (a)
#define VI_BITS(a) (a)
#include "tsm_kernels_vf.h"

static inline int32_t hsum_wasm(v128_t a) {
    return wasm_i32x4_extract_lane(a, 0) + wasm_i32x4_extract_lane(a, 1) + wasm_i32x4_extract_lane(a, 2) + wasm_i32x4_extract_lane(a, 3);
}

static inline v128_t hsum4_wasm(v128_t a0, v128_t a1, v128_t a2, v128_t a3) {
    const v128_t u0 = wasm_i32x4_add(wasm_i32x4_shuffle(a0, a1, 0, 4, 1, 5), wasm_i32x4_shuffle(a0, a1, 2, 6, 3, 7));
    const v128_t u1 = wasm_i32x4_add(wasm_i32x4_shuffle(a2, a3, 0, 4, 1, 5), wasm_i32x4_shuffle(a2, a3, 2, 6, 3, 7));
    return wasm_i32x4_add(wasm_i32x4_shuffle(u0, u1, 0, 1, 4, 5), wasm_i32x4_shuffle(u0, u1, 2, 3, 6, 7));
}

/* Lane t is the sum of a_t's lanes; then tsm_k_qmatmul's last steps for the four outputs, as
 * the plain loop has them. */
static inline void qfinish4_wasm(v128_t a0, v128_t a1, v128_t a2, v128_t a3, const int32_t *fix, float scale,
                                 const float *bias, float *out) {
    const v128_t sum = hsum4_wasm(a0, a1, a2, a3);
    v128_t v = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_sub(sum, wasm_v128_load(fix))), wasm_f32x4_splat(scale));
    if (bias) v = wasm_f32x4_add(wasm_v128_load(bias), v);
    wasm_v128_store(out, v);
}

static inline void qfinish_2x2_wasm(v128_t a00, v128_t a01, v128_t a10, v128_t a11, const int32_t *fix, float scale,
                                    const float *bias, float *o0, float *o1) {
    const v128_t sum = hsum4_wasm(a00, a01, a10, a11);
    const v128_t vfix = wasm_i32x4_make(fix[0], fix[1], fix[0], fix[1]);
    v128_t v = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_sub(sum, vfix)), wasm_f32x4_splat(scale));
    if (bias) v = wasm_f32x4_add(wasm_f32x4_make(bias[0], bias[1], bias[0], bias[1]), v);
    const uint64_t lo = (uint64_t)wasm_i64x2_extract_lane(v, 0), hi = (uint64_t)wasm_i64x2_extract_lane(v, 1);
    memcpy(o0, &lo, 8);
    memcpy(o1, &hi, 8);
}

#define VEC_SUFFIX _wasm
#define VEC_TARGET
#define Q_STEP 16
#define Q_TILE_4X2 1
#define Q_ROWS 2
#define Q_ACC v128_t
#define Q_ZERO wasm_i32x4_splat(0)
#define Q_X_DECL(t) v128_t xlo_##t, xhi_##t
#define Q_LOAD_X(t, p) \
    do { \
        const v128_t v_ = wasm_v128_load(p); \
        xlo_##t = wasm_u16x8_extend_low_u8x16(v_); \
        xhi_##t = wasm_u16x8_extend_high_u8x16(v_); \
    } while (0)
#define Q_W_DECL(t) v128_t wlo_##t, whi_##t
#define Q_LOAD_W(t, wp) \
    do { \
        const v128_t w_ = wasm_v128_load(wp); \
        wlo_##t = wasm_i16x8_extend_low_i8x16(w_); \
        whi_##t = wasm_i16x8_extend_high_i8x16(w_); \
    } while (0)
#define Q_ACCUM(acc, xt, wt) \
    acc = wasm_i32x4_add(acc, wasm_i32x4_add(wasm_i32x4_dot_i16x8(xlo_##xt, wlo_##wt), wasm_i32x4_dot_i16x8(xhi_##xt, whi_##wt)))
#define Q_SUM(acc) hsum_wasm(acc)
#define Q_FINISH4(a0, a1, a2, a3, fix, scale, bias, out) qfinish4_wasm(a0, a1, a2, a3, fix, scale, bias, out)
#define Q_FINISH_2X2(a00, a01, a10, a11, fix, scale, bias, o0, o1) \
    qfinish_2x2_wasm(a00, a01, a10, a11, fix, scale, bias, o0, o1)
#include "tsm_kernels_vq.h"
#endif

/* out[j] += a * x[j] */
static inline void axpy(float *restrict out, const float *restrict x, float a, int n) {
    int j = 0;
#if TSM_NEON32
    for (; j + 4 <= n; j += 4) vst1q_f32(out + j, vaddq_f32(vmulq_n_f32(vld1q_f32(x + j), a), vld1q_f32(out + j)));
#endif
    for (; j < n; j++) out[j] = tsm_madd(a, x[j], out[j]);
}

/* axpy at a kernel level. */
static inline void axpy_at(float *restrict out, const float *restrict x, float a, int n, int simd) {
#if TSM_X86
    if (simd >= 2) { axpy_avx2(out, x, a, n); return; }
    if (simd == 1) { axpy_sse2(out, x, a, n); return; }
#elif TSM_WASM_SIMD
    if (simd) { axpy_wasm(out, x, a, n); return; }
#endif
    (void)simd;
    axpy(out, x, a, n);
}

/*
 * Computes one tile of jb <= TSM_GEMM_COLS output columns [j0, j0 + jb) from `pack` (rows x
 * TSM_GEMM_COLS floats): out[m][j0..j0+jb-1] = bias[m] + sum_r weight[m][r] * pack[r][t],
 * r ascending for every element.
 */
static void gemm_tile(const float *restrict pack, int rows, int n, int j0, int jb, const float *weight,
                      const float *bias, int m_count, float *out, int simd) {
    (void)simd;
    enum { JB = TSM_GEMM_COLS };
    int m = 0;
    for (; m + 4 <= m_count; m += 4) {
        const float *w0 = weight + (size_t)m * rows, *w1 = w0 + rows, *w2 = w1 + rows, *w3 = w2 + rows;
        float *o = out + (size_t)m * n + j0;
        float a0[JB], a1[JB], a2[JB], a3[JB];
        float *d0 = jb == JB ? o : a0, *d1 = jb == JB ? o + n : a1;
        float *d2 = jb == JB ? o + 2 * (size_t)n : a2, *d3 = jb == JB ? o + 3 * (size_t)n : a3;
#if TSM_NEON32
        gemm4_neon32(pack, rows, w0, w1, w2, w3, bias + m, d0, d1, d2, d3);
#else
#if TSM_X86
        if (simd >= 2) gemm4_avx2(pack, rows, w0, w1, w2, w3, bias + m, d0, d1, d2, d3);
        else if (simd == 1) gemm4_sse2(pack, rows, w0, w1, w2, w3, bias + m, d0, d1, d2, d3);
        else
#elif TSM_WASM_SIMD
        if (simd) gemm4_wasm(pack, rows, w0, w1, w2, w3, bias + m, d0, d1, d2, d3);
        else
#endif
        {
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
            if (jb == JB) {
                memcpy(o, a0, JB * sizeof(float));
                memcpy(o + n, a1, JB * sizeof(float));
                memcpy(o + 2 * (size_t)n, a2, JB * sizeof(float));
                memcpy(o + 3 * (size_t)n, a3, JB * sizeof(float));
            }
        }
#endif
        if (jb < JB) {
            for (int t = 0; t < jb; t++) {
                o[t] = a0[t]; o[n + t] = a1[t]; o[2 * (size_t)n + t] = a2[t]; o[3 * (size_t)n + t] = a3[t];
            }
        }
    }
    for (; m < m_count; m++) {
        const float *w = weight + (size_t)m * rows;
        float a[JB];
        for (int t = 0; t < JB; t++) a[t] = bias[m];
        for (int r = 0; r < rows; r++) axpy_at(a, pack + (size_t)r * JB, w[r], JB, simd);
        float *o = out + (size_t)m * n + j0;
        for (int t = 0; t < jb; t++) o[t] = a[t];
    }
}

void tsm_k_conv(const float *x, int channels, int h, int w, const float *weight, const float *bias,
                int out_channels, int group, int kh, int kw, int sh, int sw, int pad_top, int pad_left,
                int oh, int ow, float *out, float *scratch, int simd) {
    const int n = oh * ow;
    if (group == 1) {
        enum { JB = TSM_GEMM_COLS };
        if (kh == 1 && kw == 1 && sh == 1 && sw == 1 && pad_top == 0 && pad_left == 0) {
            for (int j0 = 0; j0 < n; j0 += JB) {
                const int jb = n - j0 < JB ? n - j0 : JB;
                if (jb == JB) {
                    for (int r = 0; r < channels; r++)
                        memcpy(scratch + (size_t)r * JB, x + (size_t)r * n + j0, JB * sizeof(float));
                } else {
                    for (int r = 0; r < channels; r++) {
                        const float *src = x + (size_t)r * n + j0;
                        float *dst = scratch + (size_t)r * JB;
                        for (int t = 0; t < jb; t++) dst[t] = src[t];
                        for (int t = jb; t < JB; t++) dst[t] = 0.0f;
                    }
                }
                gemm_tile(scratch, channels, n, j0, jb, weight, bias, out_channels, out, simd);
            }
            return;
        }
        /* Fused im2col + pack per JB-column tile so the packed strip stays in L1 cache and
         * no full im2col buffer is written and re-read. */
        const int rows = channels * kh * kw;
        for (int j0 = 0; j0 < n; j0 += JB) {
            const int jb = n - j0 < JB ? n - j0 : JB;
            int oy_t[JB], ox_t[JB];
            for (int t = 0; t < jb; t++) {
                oy_t[t] = (j0 + t) / ow;
                ox_t[t] = (j0 + t) % ow;
            }
            const int same_row = oy_t[0] == oy_t[jb - 1];
            float *dst = scratch;
            for (int c = 0; c < channels; c++) {
                const float *plane = x + (size_t)c * h * w;
                for (int ky = 0; ky < kh; ky++) {
                    if (same_row) {
                        const int iy = oy_t[0] * sh + ky - pad_top;
                        if (iy < 0 || iy >= h) {
                            memset(dst, 0, (size_t)kw * JB * sizeof(float));
                            dst += (size_t)kw * JB;
                            continue;
                        }
                        const float *src_row = plane + (size_t)iy * w;
                        for (int kx = 0; kx < kw; kx++, dst += JB) {
                            const int ix0 = ox_t[0] * sw + kx - pad_left;
                            const int ix_last = ox_t[jb - 1] * sw + kx - pad_left;
                            if (sw == 1 && jb == JB && ix0 >= 0 && ix_last < w) {
                                memcpy(dst, src_row + ix0, JB * sizeof(float));
                                continue;
                            } else if (ix0 >= 0 && ix_last < w) {
                                for (int t = 0; t < jb; t++) dst[t] = src_row[ix0 + t * sw];
                            } else {
                                for (int t = 0; t < jb; t++) {
                                    const int ix = ox_t[t] * sw + kx - pad_left;
                                    dst[t] = ix >= 0 && ix < w ? src_row[ix] : 0.0f;
                                }
                            }
                            for (int t = jb; t < JB; t++) dst[t] = 0.0f;
                        }
                    } else {
                        for (int kx = 0; kx < kw; kx++, dst += JB) {
                            for (int t = 0; t < jb; t++) {
                                const int iy = oy_t[t] * sh + ky - pad_top;
                                const int ix = ox_t[t] * sw + kx - pad_left;
                                dst[t] = (iy >= 0 && iy < h && ix >= 0 && ix < w) ? plane[(size_t)iy * w + ix] : 0.0f;
                            }
                            for (int t = jb; t < JB; t++) dst[t] = 0.0f;
                        }
                    }
                }
            }
            gemm_tile(scratch, rows, n, j0, jb, weight, bias, out_channels, out, simd);
        }
        return;
    }
    /* Depthwise: one kernel per channel. Taps in ascending (ky, kx); a tap that falls in the
     * padding adds nothing. */
    if (sw == 1) {
#if TSM_X86
        if (simd >= 2 && dwconv_sw1_avx2(x, channels, h, w, weight, bias, kh, kw, sh, pad_top, pad_left, oh, ow, out)) return;
        if (simd == 1 && dwconv_sw1_sse2(x, channels, h, w, weight, bias, kh, kw, sh, pad_top, pad_left, oh, ow, out)) return;
#elif TSM_WASM_SIMD
        if (simd && dwconv_sw1_wasm(x, channels, h, w, weight, bias, kh, kw, sh, pad_top, pad_left, oh, ow, out)) return;
#endif
    }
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
                        axpy_at(dst + lo, row + (lo + kx - pad_left), a, hi - lo, simd);
                    } else {
                        for (int ox = lo; ox < hi; ox++) dst[ox] = tsm_madd(a, row[ox * sw + kx - pad_left], dst[ox]);
                    }
                }
            }
        }
    }
}

/* --- quantization ---------------------------------------------------------------------- */

void tsm_k_dql(const float *x, size_t n, uint8_t *q, float *scale_out, int32_t *zero_out, int simd) {
    (void)simd;
#if TSM_X86
    if (simd >= 2) { dql_avx2(x, n, q, scale_out, zero_out); return; }
    if (simd == 1) { dql_sse2(x, n, q, scale_out, zero_out); return; }
#elif TSM_WASM_SIMD
    if (simd) { dql_wasm(x, n, q, scale_out, zero_out); return; }
#endif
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
    zf = zf == zf ? zf : 0.0f;              /* an infinity among the values: no number to convert */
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

/* arm64, clang and GCC: each spells the attribute its own way. */
#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
#define TSM_HAVE_DOTPROD 1
#if defined(__clang__)
#define TSM_DOTPROD_TARGET __attribute__((target("dotprod")))
#else
#define TSM_DOTPROD_TARGET __attribute__((target("+dotprod")))
#endif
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

int tsm_k_simd_best(void) {
#if defined(TSM_HAVE_DOTPROD)
    if (cpu_has_dotprod()) return 2;
#endif
#if defined(TSM_HAVE_NEON) || defined(TSM_WASM_SIMD)
    return 1;
#elif defined(TSM_X86)
    const int pick = x86_pick();
    return pick > 3 ? 3 : pick;
#else
    return 0;
#endif
}

int tsm_k_simd_pick(int level) {
    const int best = tsm_k_simd_best();
    if (level < 0) level = 0;
    if (level > best) level = best;
#if defined(TSM_X86)
    if (level == 3) level = x86_pick();          /* which VNNI */
#endif
    return level;
}

const char *tsm_k_simd_name(int level) {
    if (level < 0) level = 0;
#if defined(TSM_HAVE_NEON)
    static const char *const names[] = { "portable", "neon", "neon-dotprod" };
#elif defined(TSM_X86)
    static const char *const names[] = { "portable", "sse2", "avx2", "avx2-vnni" };
#elif defined(TSM_WASM_SIMD)
    static const char *const names[] = { "portable", "simd128" };
#else
    static const char *const names[] = { "portable" };
#endif
    const int count = (int)(sizeof names / sizeof names[0]);
    return names[level < count ? level : count - 1];
}

#if defined(TSM_HAVE_DOTPROD)
/*
 * The whole product with the dot-product instructions, eight outputs at a time: one pass
 * over a row of the input feeds eight accumulators, and the eight sums are corrected, scaled
 * and biased as vectors. Integer sums are exact and the float steps are one multiply and one
 * add per element, so this gives the bits of the plain loop.
 */
TSM_DOTPROD_TARGET
static void qmatmul_dotprod(const uint8_t *q, int rows, int k, const int8_t *wt, const int32_t *wsum,
                            const float *bias, int m, int32_t zero, float scale, float *out) {
    const uint8x16_t flip = vdupq_n_u8(0x80);
    const int32x4_t fix = vdupq_n_s32(128 - zero);
    const float32x4_t vscale = vdupq_n_f32(scale);
    const int k16 = k & ~15;
    int j = 0;
    /* Reuse each weight vector across four inputs. Four outputs keep the 16
     * accumulators in registers. Leave odd rows and partial vectors to the loop below. */
    const int tiled_rows = k == k16 ? rows - rows % 4 : 0;
    for (; j + 8 <= m; j += 8) {
        const int8_t *w = wt + (size_t)j * k;
        const int32x4_t fix_lo = vmulq_s32(fix, vld1q_s32(wsum + j)), fix_hi = vmulq_s32(fix, vld1q_s32(wsum + j + 4));
        for (int r = 0; r < tiled_rows; r += 4) {
            const uint8_t *x = q + (size_t)r * k;
            for (int b = 0; b < 8; b += 4) {
                int32x4_t acc[4][4] = {0};
                for (int i = 0; i < k16; i += 16) {
                    int8x16_t v[4];
                    for (int t = 0; t < 4; t++)
                        v[t] = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(x + (size_t)t * k + i), flip));
                    for (int c = 0; c < 4; c++) {
                        const int8x16_t weight = vld1q_s8(w + (size_t)(b + c) * k + i);
                        for (int t = 0; t < 4; t++)
                            acc[t][c] = vdotq_s32(acc[t][c], v[t], weight);
                    }
                }
                for (int t = 0; t < 4; t++) {
                    const int32x4_t sum = vpaddq_s32(vpaddq_s32(acc[t][0], acc[t][1]),
                                                     vpaddq_s32(acc[t][2], acc[t][3]));
                    const int32x4_t corrected = vaddq_s32(sum, b ? fix_hi : fix_lo);
                    float32x4_t value = vmulq_f32(vcvtq_f32_s32(corrected), vscale);
                    if (bias) value = vaddq_f32(vld1q_f32(bias + j + b), value);
                    vst1q_f32(out + (size_t)(r + t) * m + j + b, value);
                }
            }
        }
        for (int r = tiled_rows; r < rows; r++) {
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
    if (simd > 1) {                              /* tsm_k_simd_pick found the instructions */
        qmatmul_dotprod(q, rows, k, wt, wsum, bias, m, zero, scale, out);
        return;
    }
#endif
#if defined(TSM_X86)
#if TSM_X86_VNNI
    if (simd == X86_AVXVNNI) { qmatmul_avxvnni(q, rows, k, wt, wsum, bias, m, zero, scale, out); return; }
    if (simd == X86_VNNI512) { qmatmul_vnni512(q, rows, k, wt, wsum, bias, m, zero, scale, out); return; }
#endif
    if (simd >= 2) { qmatmul_avx2(q, rows, k, wt, wsum, bias, m, zero, scale, out); return; }
    if (simd == 1) { qmatmul_sse2(q, rows, k, wt, wsum, bias, m, zero, scale, out); return; }
#elif defined(TSM_WASM_SIMD)
    if (simd) { qmatmul_wasm(q, rows, k, wt, wsum, bias, m, zero, scale, out); return; }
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

void tsm_k_matmul(const float *a, const float *b, int n, int k, int m, float *out, int simd) {
#if TSM_X86
    if (simd >= 2) { matmul_avx2(a, b, n, k, m, out); return; }
    if (simd == 1) { matmul_sse2(a, b, n, k, m, out); return; }
#elif TSM_WASM_SIMD
    if (simd) { matmul_wasm(a, b, n, k, m, out); return; }
#endif
    for (int i = 0; i < n; i++) {
        float *o = out + (size_t)i * m;
        for (int j = 0; j < m; j++) o[j] = 0.0f;
        for (int t = 0; t < k; t++) axpy_at(o, b + (size_t)t * m, a[(size_t)i * k + t], m, simd);
    }
}

#define BINARY_ROW(EXPR)                                                                   \
    do {                                                                                   \
        if (an == 1) { const float u = pa[0]; for (int j = 0; j < n; j++) { const float v = pb[j]; po[j] = EXPR; } } \
        else if (bn == 1) { const float v = pb[0]; for (int j = 0; j < n; j++) { const float u = pa[j]; po[j] = EXPR; } } \
        else { for (int j = 0; j < n; j++) { const float u = pa[j], v = pb[j]; po[j] = EXPR; } } \
    } while (0)

void tsm_k_binary(int op, const float *a, const int ad[4], const float *b, const int bd[4], float *out, const int od[4], int simd) {
    (void)simd;
#if TSM_X86
    if (simd >= 2) { binary_avx2(op, a, ad, b, bd, out, od); return; }
    if (simd == 1) { binary_sse2(op, a, ad, b, bd, out, od); return; }
#elif TSM_WASM_SIMD
    if (simd) { binary_wasm(op, a, ad, b, bd, out, od); return; }
#endif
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

void tsm_k_swoosh_a(const float *x, size_t n, float b, float slope, float c, float *out, int simd) {
    size_t i = 0;
    (void)simd;
#if TSM_X86
    if (simd >= 2) i = swoosh_a_avx2(x, n, b, slope, c, out);
    else if (simd == 1) i = swoosh_a_sse2(x, n, b, slope, c, out);
#elif TSM_WASM_SIMD
    if (simd) i = swoosh_a_wasm(x, n, b, slope, c, out);
#endif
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

void tsm_k_swoosh_b(const float *x, size_t n, float b, float slope, float c, float *out, int simd) {
    size_t i = 0;
    (void)simd;
#if TSM_X86
    if (simd >= 2) i = swoosh_b_avx2(x, n, b, slope, c, out);
    else if (simd == 1) i = swoosh_b_sse2(x, n, b, slope, c, out);
#elif TSM_WASM_SIMD
    if (simd) i = swoosh_b_wasm(x, n, b, slope, c, out);
#endif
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

void tsm_k_sigmoid(const float *x, size_t n, float *out, int simd) {
    size_t i = 0;
    (void)simd;
#if TSM_X86
    if (simd >= 2) i = sigmoid_avx2(x, n, out);
    else if (simd == 1) i = sigmoid_sse2(x, n, out);
#elif TSM_WASM_SIMD
    if (simd) i = sigmoid_wasm(x, n, out);
#endif
    for (; i < n; i++) out[i] = tsm_sigmoidf(x[i]);
}

void tsm_k_tanh(const float *x, size_t n, float *out, int simd) {
    size_t i = 0;
    (void)simd;
#if TSM_X86
    if (simd >= 2) i = tanh_v_avx2(x, n, out);
    else if (simd == 1) i = tanh_v_sse2(x, n, out);
#elif TSM_WASM_SIMD
    if (simd) i = tanh_v_wasm(x, n, out);
#endif
    for (; i < n; i++) out[i] = tsm_tanhf(x[i]);
}

static float row_max(const float *x, int n) {
    float m = x[0];
    for (int j = 1; j < n; j++) m = x[j] > m ? x[j] : m;
    return m;
}

void tsm_k_softmax(const float *x, size_t rows, int n, float *out, int simd) {
    (void)simd;
#if TSM_X86
    if (simd >= 2) { softmax_avx2(x, rows, n, out); return; }
    if (simd == 1) { softmax_sse2(x, rows, n, out); return; }
#elif TSM_WASM_SIMD
    if (simd) { softmax_wasm(x, rows, n, out); return; }
#endif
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
    if (s3 == 1) {
        const size_t row_bytes = (size_t)od[3] * sizeof(float);
        for (int i0 = 0; i0 < od[0]; i0++)
            for (int i1 = 0; i1 < od[1]; i1++)
                for (int i2 = 0; i2 < od[2]; i2++, out += od[3])
                    memcpy(out, x + i0 * s0 + i1 * s1 + i2 * s2, row_bytes);
        return;
    }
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
