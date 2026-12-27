/*
 * The integer product of tsm_k_qmatmul by hand. A template: tsm_kernels.c includes it once per
 * vector flavour, having defined
 *
 *     VEC_SUFFIX            what the function name ends in
 *     VEC_TARGET            the function attribute that turns the instructions on, or nothing
 *     Q_STEP                input bytes one step takes
 *     Q_TILE_4X2            1 for 4 rows x 2 outputs (SSE2, AVX2, WASM: 8 accumulators, zero
 *                           spills, 4x weight reuse), 0 for Q_ROWS rows x 4 outputs (VNNI)
 *     Q_ROWS                input rows tiled together when Q_TILE_4X2 == 0 (2 or 3)
 *     Q_ACC, Q_ZERO         an accumulator of int32 lanes, and its zero
 *     Q_X_DECL(t)           declares what Q_LOAD_X(t, p) fills: one step of input row t
 *     Q_LOAD_X(t, p)        ... from Q_STEP bytes at p
 *     Q_W_DECL(t)           declares what Q_LOAD_W(t, wp) fills: one step of weight row t
 *     Q_LOAD_W(t, wp)       ... from Q_STEP bytes at wp
 *     Q_ACCUM(acc, xt, wt)  acc += the step's products of input row xt with weight row wt
 *     Q_SUM(acc)            the lanes of acc added up, an int32_t
 *     Q_FINISH4(a0, a1, a2, a3, fix, scale, bias, out)
 *                           out[t] = bias[t] + (float)(sum(a_t) - fix[t]) * scale, bias may be NULL
 *     Q_FINISH_2X2(a00, a01, a10, a11, fix, scale, bias, o0, o1)
 *                           (when Q_TILE_4X2 == 1) same for 2 rows x 2 outputs
 *
 * The sums are exact and the float steps are the plain loop's, so the bits are too.
 */
#define VEC_CAT2(a, b) a##b
#define VEC_CAT(a, b) VEC_CAT2(a, b)

VEC_TARGET static void VEC_CAT(qmatmul, VEC_SUFFIX)(const uint8_t *q, int rows, int k, const int8_t *wt, const int32_t *wsum,
                                                    const float *bias, int m, int32_t zero, float scale, float *out) {
    const int kv = k - k % Q_STEP;
    int j0 = 0;
#if Q_TILE_4X2
    const int m2 = kv == k ? m & ~1 : 0;
    for (; j0 < m2; j0 += 2) {
        const int8_t *const w0 = wt + (size_t)j0 * k, *const w1 = w0 + k;
        const int32_t fix[2] = { zero * wsum[j0], zero * wsum[j0 + 1] };
        const float *const b = bias ? bias + j0 : NULL;
        int r = 0;
        for (; r + 4 <= rows; r += 4) {
            const uint8_t *const x0 = q + (size_t)r * k, *const x1 = x0 + k, *const x2 = x1 + k, *const x3 = x2 + k;
            Q_ACC a00 = Q_ZERO, a01 = Q_ZERO, a10 = Q_ZERO, a11 = Q_ZERO;
            Q_ACC a20 = Q_ZERO, a21 = Q_ZERO, a30 = Q_ZERO, a31 = Q_ZERO;
            for (int i = 0; i < kv; i += Q_STEP) {
                Q_W_DECL(0); Q_W_DECL(1);
                Q_LOAD_W(0, w0 + i);
                Q_LOAD_W(1, w1 + i);
                Q_X_DECL(0);
                Q_LOAD_X(0, x0 + i); Q_ACCUM(a00, 0, 0); Q_ACCUM(a01, 0, 1);
                Q_LOAD_X(0, x1 + i); Q_ACCUM(a10, 0, 0); Q_ACCUM(a11, 0, 1);
                Q_LOAD_X(0, x2 + i); Q_ACCUM(a20, 0, 0); Q_ACCUM(a21, 0, 1);
                Q_LOAD_X(0, x3 + i); Q_ACCUM(a30, 0, 0); Q_ACCUM(a31, 0, 1);
            }
            float *const o = out + (size_t)r * m + j0;
            Q_FINISH_2X2(a00, a01, a10, a11, fix, scale, b, o, o + m);
            Q_FINISH_2X2(a20, a21, a30, a31, fix, scale, b, o + 2 * (size_t)m, o + 3 * (size_t)m);
        }
        for (; r + 2 <= rows; r += 2) {
            const uint8_t *const x0 = q + (size_t)r * k, *const x1 = x0 + k;
            Q_ACC a00 = Q_ZERO, a01 = Q_ZERO, a10 = Q_ZERO, a11 = Q_ZERO;
            for (int i = 0; i < kv; i += Q_STEP) {
                Q_W_DECL(0); Q_W_DECL(1);
                Q_LOAD_W(0, w0 + i);
                Q_LOAD_W(1, w1 + i);
                Q_X_DECL(0);
                Q_LOAD_X(0, x0 + i); Q_ACCUM(a00, 0, 0); Q_ACCUM(a01, 0, 1);
                Q_LOAD_X(0, x1 + i); Q_ACCUM(a10, 0, 0); Q_ACCUM(a11, 0, 1);
            }
            float *const o = out + (size_t)r * m + j0;
            Q_FINISH_2X2(a00, a01, a10, a11, fix, scale, b, o, o + m);
        }
        for (; r < rows; r++) {
            const uint8_t *const x = q + (size_t)r * k;
            Q_ACC a0 = Q_ZERO, a1 = Q_ZERO;
            for (int i = 0; i < kv; i += Q_STEP) {
                Q_X_DECL(0);
                Q_LOAD_X(0, x + i);
                Q_W_DECL(0);
                Q_LOAD_W(0, w0 + i); Q_ACCUM(a0, 0, 0);
                Q_LOAD_W(0, w1 + i); Q_ACCUM(a1, 0, 0);
            }
            const float v0 = (float)(Q_SUM(a0) - fix[0]) * scale;
            const float v1 = (float)(Q_SUM(a1) - fix[1]) * scale;
            float *const o = out + (size_t)r * m + j0;
            o[0] = b ? b[0] + v0 : v0;
            o[1] = b ? b[1] + v1 : v1;
        }
    }
#else
    const int m4 = kv == k ? m & ~3 : 0;
    for (; j0 < m4; j0 += 4) {
        const int8_t *const w0 = wt + (size_t)j0 * k;
        const int8_t *const w1 = w0 + k, *const w2 = w1 + k, *const w3 = w2 + k;
        const int32_t fix[4] = { zero * wsum[j0], zero * wsum[j0 + 1], zero * wsum[j0 + 2], zero * wsum[j0 + 3] };
        const float *const b = bias ? bias + j0 : NULL;
        int r = 0;
#if Q_ROWS >= 3
        for (; r + 3 <= rows; r += 3) {
            const uint8_t *const x0 = q + (size_t)r * k, *const x1 = x0 + k, *const x2 = x1 + k;
            Q_ACC a00 = Q_ZERO, a01 = Q_ZERO, a02 = Q_ZERO, a03 = Q_ZERO;
            Q_ACC a10 = Q_ZERO, a11 = Q_ZERO, a12 = Q_ZERO, a13 = Q_ZERO;
            Q_ACC a20 = Q_ZERO, a21 = Q_ZERO, a22 = Q_ZERO, a23 = Q_ZERO;
            for (int i = 0; i < kv; i += Q_STEP) {
                Q_X_DECL(0); Q_X_DECL(1); Q_X_DECL(2);
                Q_LOAD_X(0, x0 + i);
                Q_LOAD_X(1, x1 + i);
                Q_LOAD_X(2, x2 + i);
                Q_W_DECL(0);
                Q_LOAD_W(0, w0 + i); Q_ACCUM(a00, 0, 0); Q_ACCUM(a10, 1, 0); Q_ACCUM(a20, 2, 0);
                Q_LOAD_W(0, w1 + i); Q_ACCUM(a01, 0, 0); Q_ACCUM(a11, 1, 0); Q_ACCUM(a21, 2, 0);
                Q_LOAD_W(0, w2 + i); Q_ACCUM(a02, 0, 0); Q_ACCUM(a12, 1, 0); Q_ACCUM(a22, 2, 0);
                Q_LOAD_W(0, w3 + i); Q_ACCUM(a03, 0, 0); Q_ACCUM(a13, 1, 0); Q_ACCUM(a23, 2, 0);
            }
            float *const o = out + (size_t)r * m + j0;
            Q_FINISH4(a00, a01, a02, a03, fix, scale, b, o);
            Q_FINISH4(a10, a11, a12, a13, fix, scale, b, o + m);
            Q_FINISH4(a20, a21, a22, a23, fix, scale, b, o + 2 * (size_t)m);
        }
#endif
        for (; r + 2 <= rows; r += 2) {
            const uint8_t *const x0 = q + (size_t)r * k, *const x1 = x0 + k;
            Q_ACC a00 = Q_ZERO, a01 = Q_ZERO, a02 = Q_ZERO, a03 = Q_ZERO;
            Q_ACC a10 = Q_ZERO, a11 = Q_ZERO, a12 = Q_ZERO, a13 = Q_ZERO;
            for (int i = 0; i < kv; i += Q_STEP) {
                Q_X_DECL(0); Q_X_DECL(1);
                Q_LOAD_X(0, x0 + i);
                Q_LOAD_X(1, x1 + i);
                Q_W_DECL(0);
                Q_LOAD_W(0, w0 + i); Q_ACCUM(a00, 0, 0); Q_ACCUM(a10, 1, 0);
                Q_LOAD_W(0, w1 + i); Q_ACCUM(a01, 0, 0); Q_ACCUM(a11, 1, 0);
                Q_LOAD_W(0, w2 + i); Q_ACCUM(a02, 0, 0); Q_ACCUM(a12, 1, 0);
                Q_LOAD_W(0, w3 + i); Q_ACCUM(a03, 0, 0); Q_ACCUM(a13, 1, 0);
            }
            float *const o = out + (size_t)r * m + j0;
            Q_FINISH4(a00, a01, a02, a03, fix, scale, b, o);
            Q_FINISH4(a10, a11, a12, a13, fix, scale, b, o + m);
        }
        for (; r < rows; r++) {
            const uint8_t *const x = q + (size_t)r * k;
            Q_ACC a0 = Q_ZERO, a1 = Q_ZERO, a2 = Q_ZERO, a3 = Q_ZERO;
            for (int i = 0; i < kv; i += Q_STEP) {
                Q_X_DECL(0);
                Q_LOAD_X(0, x + i);
                Q_W_DECL(0);
                Q_LOAD_W(0, w0 + i); Q_ACCUM(a0, 0, 0);
                Q_LOAD_W(0, w1 + i); Q_ACCUM(a1, 0, 0);
                Q_LOAD_W(0, w2 + i); Q_ACCUM(a2, 0, 0);
                Q_LOAD_W(0, w3 + i); Q_ACCUM(a3, 0, 0);
            }
            Q_FINISH4(a0, a1, a2, a3, fix, scale, b, out + (size_t)r * m + j0);
        }
    }
#endif
    for (; j0 < m; j0 += 4) {
        const int jn = m - j0 < 4 ? m - j0 : 4;
        /* Fewer than four left or partial tail: the last weight fills spare accumulators. */
        const int8_t *w[4];
        int32_t fix[4];
        for (int t = 0; t < 4; t++) {
            const int j = j0 + (t < jn ? t : jn - 1);
            w[t] = wt + (size_t)j * k;
            fix[t] = zero * wsum[j];
        }
        for (int r = 0; r < rows; r++) {
            const uint8_t *x = q + (size_t)r * k;
            Q_ACC a0 = Q_ZERO, a1 = Q_ZERO, a2 = Q_ZERO, a3 = Q_ZERO;
            for (int i = 0; i < kv; i += Q_STEP) {
                Q_X_DECL(0);
                Q_LOAD_X(0, x + i);
                Q_W_DECL(0);
                Q_LOAD_W(0, w[0] + i); Q_ACCUM(a0, 0, 0);
                Q_LOAD_W(0, w[1] + i); Q_ACCUM(a1, 0, 0);
                Q_LOAD_W(0, w[2] + i); Q_ACCUM(a2, 0, 0);
                Q_LOAD_W(0, w[3] + i); Q_ACCUM(a3, 0, 0);
            }
            int32_t acc[4] = { Q_SUM(a0), Q_SUM(a1), Q_SUM(a2), Q_SUM(a3) };
            for (int t = 0; t < jn; t++) {
                for (int i = kv; i < k; i++) acc[t] += (int32_t)x[i] * (int32_t)w[t][i];
                const float v = (float)(acc[t] - fix[t]) * scale;
                out[(size_t)r * m + j0 + t] = bias ? bias[j0 + t] + v : v;
            }
        }
    }
}

#undef VEC_CAT
#undef VEC_CAT2

/* The parameters are used up: the next flavour defines its own. */
#undef VEC_SUFFIX
#undef VEC_TARGET
#undef Q_STEP
#undef Q_TILE_4X2
#undef Q_ROWS
#undef Q_ACC
#undef Q_ZERO
#undef Q_X_DECL
#undef Q_LOAD_X
#undef Q_W_DECL
#undef Q_LOAD_W
#undef Q_ACCUM
#undef Q_SUM
#undef Q_FINISH4
#ifdef Q_FINISH_2X2
#undef Q_FINISH_2X2
#endif
