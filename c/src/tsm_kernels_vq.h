/*
 * The integer product of tsm_k_qmatmul by hand. A template: tsm_kernels.c includes it once per
 * vector flavour, having defined
 *
 *     VEC_SUFFIX            what the function name ends in
 *     VEC_TARGET            the function attribute that turns the instructions on, or nothing
 *     Q_STEP                input bytes one step takes
 *     Q_ACC, Q_ZERO         an accumulator of int32 lanes, and its zero
 *     Q_X_DECL              declares what Q_LOAD fills: one step of the input row, widened once
 *     Q_LOAD(p)             ... from Q_STEP bytes at p
 *     Q_ACCUM(acc, wp)      acc += the step's products with the Q_STEP weights at wp
 *     Q_SUM(acc)            the lanes of acc added up, an int32_t
 *     Q_FINISH4(a0, a1, a2, a3, fix, scale, bias, out)
 *                           the four sums as vectors: out[t] = bias[t] + (float)(sum(a_t) - fix[t]) * scale,
 *                           bias may be NULL
 *
 * Four outputs at a time with the input rows inside, so four rows of weights stay in the
 * nearest cache while every input row passes over them (as qmatmul_neon does). The sums are
 * exact and the float steps are the plain loop's, so the bits are too.
 */
#define VEC_CAT2(a, b) a##b
#define VEC_CAT(a, b) VEC_CAT2(a, b)

VEC_TARGET static void VEC_CAT(qmatmul, VEC_SUFFIX)(const uint8_t *q, int rows, int k, const int8_t *wt, const int32_t *wsum,
                                                    const float *bias, int m, int32_t zero, float scale, float *out) {
    const int kv = k - k % Q_STEP;
    for (int j0 = 0; j0 < m; j0 += 4) {
        const int jn = m - j0 < 4 ? m - j0 : 4;
        /* Fewer than four left: the last one is computed again in the spare accumulators. */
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
                Q_X_DECL;
                Q_LOAD(x + i);
                Q_ACCUM(a0, w[0] + i);
                Q_ACCUM(a1, w[1] + i);
                Q_ACCUM(a2, w[2] + i);
                Q_ACCUM(a3, w[3] + i);
            }
            if (jn == 4 && kv == k) {
                /* The usual case. A layer has few inputs for its width (192 to 960), so what
                 * follows the sums costs as much as they do unless it is vectors too. */
                Q_FINISH4(a0, a1, a2, a3, fix, scale, bias ? bias + j0 : NULL, out + (size_t)r * m + j0);
                continue;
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
#undef Q_ACC
#undef Q_ZERO
#undef Q_X_DECL
#undef Q_LOAD
#undef Q_ACCUM
#undef Q_SUM
#undef Q_FINISH4
