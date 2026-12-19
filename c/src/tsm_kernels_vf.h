/*
 * The hot float loops by hand, VW elements at a time: tsm_expf and tsm_logf (tsm_math.h), the
 * two Swoosh functions, the convolution block and axpy. A template: tsm_kernels.c includes it
 * once per vector flavour (SSE2, AVX2, WebAssembly SIMD), having defined
 *
 *     VEC_SUFFIX        what the function names end in (_sse2, ...)
 *     VEC_TARGET        the function attribute that turns the instructions on, or nothing
 *     VW, VF, VI        lanes, the float vector, the int32 vector
 *     VF_..., VI_...    the operations below
 *
 * Every step is the scalar code's step in the scalar code's order, on VW independent elements:
 * one multiply, then one add, never fused (these flavours all belong to the plain arithmetic
 * of tsm_math.h). So the bits are the plain loop's, and c/tests/test_engine.c holds every
 * flavour to that.
 *
 * Where the scalar code says  a < b ? a : b  the vector must give b when either is a NaN, as
 * the scalar does: VF_MINC(c, x) is  c < x ? c : x  and VF_MAXC(c, x) is  c > x ? c : x.
 */
#define VEC_CAT2(a, b) a##b
#define VEC_CAT(a, b) VEC_CAT2(a, b)
#define VEC_FN(name) VEC_CAT(name, VEC_SUFFIX)
#define VF_MADD(a, b, c) VF_ADD(VF_MUL(a, b), VF_SET1(c))

VEC_TARGET static inline VF VEC_FN(vexpf)(VF x) {
    x = VF_MINC(VF_SET1(89.0f), x);
    x = VF_MAXC(VF_SET1(-104.0f), x);
    VF t = VF_MUL(x, VF_SET1(1.44269504088896341f));
    t = VF_AND(t, VF_EQ(t, t));                                /* no int from a NaN */
    const VF half = VF_SEL(VF_LT(t, VF_SET1(0.0f)), VF_SET1(-0.5f), VF_SET1(0.5f));
    const VI n = VI_TRUNC(VF_ADD(t, half));
    const VF fn = VF_FROM_I(n);
    VF r = VF_SUB(x, VF_MUL(fn, VF_SET1(0.693359375f)));
    r = VF_SUB(r, VF_MUL(fn, VF_SET1(-2.12194440e-4f)));
    const VF z = VF_MUL(r, r);
    VF p = VF_SET1(1.9875691500e-4f);
    p = VF_MADD(p, r, 1.3981999507e-3f);
    p = VF_MADD(p, r, 8.3334519073e-3f);
    p = VF_MADD(p, r, 4.1665795894e-2f);
    p = VF_MADD(p, r, 1.6666665459e-1f);
    p = VF_MADD(p, r, 5.0000001201e-1f);
    p = VF_ADD(VF_ADD(VF_MUL(p, z), r), VF_SET1(1.0f));
    const VI a = VI_SRA(VI_SUB(n, VI_SRA(n, 31)), 1);          /* n / 2, toward zero */
    const VF pa = VF_BITS(VI_SLL(VI_ADD(a, VI_SET1(127)), 23));
    const VF pb = VF_BITS(VI_SLL(VI_ADD(VI_SUB(n, a), VI_SET1(127)), 23));
    return VF_MUL(VF_MUL(p, pa), pb);
}

VEC_TARGET static inline VF VEC_FN(vlogf)(VF x) {
    const VF v = VF_MAXC(VF_SET1(1.17549435e-38f), x);
    const VI u = VI_BITS(v);
    VI e = VI_SUB(VI_SRL(u, 23), VI_SET1(126));
    VF m = VF_BITS(VI_OR(VI_AND(u, VI_SET1(0x007fffff)), VI_SET1(0x3f000000)));
    const VF low = VF_LT(m, VF_SET1(0.707106781186547524f));
    e = VI_ADD(e, VI_BITS(low));                               /* e -= low: a true lane is -1 */
    m = VF_SUB(VF_SEL(low, VF_ADD(m, m), m), VF_SET1(1.0f));
    const VF z = VF_MUL(m, m);
    VF y = VF_SET1(7.0376836292e-2f);
    y = VF_MADD(y, m, -1.1514610310e-1f);
    y = VF_MADD(y, m, 1.1676998740e-1f);
    y = VF_MADD(y, m, -1.2420140846e-1f);
    y = VF_MADD(y, m, 1.4249322787e-1f);
    y = VF_MADD(y, m, -1.6668057665e-1f);
    y = VF_MADD(y, m, 2.0000714765e-1f);
    y = VF_MADD(y, m, -2.4999993993e-1f);
    y = VF_MADD(y, m, 3.3333331174e-1f);
    y = VF_MUL(VF_MUL(y, m), z);
    const VF fe = VF_FROM_I(e);
    y = VF_ADD(y, VF_MUL(VF_SET1(-2.12194440e-4f), fe));
    y = VF_ADD(y, VF_MUL(VF_SET1(-0.5f), z));
    VF r = VF_ADD(m, y);
    r = VF_ADD(r, VF_MUL(VF_SET1(0.693359375f), fe));
    r = VF_SEL(VF_GT(x, VF_SET1(3.40282347e38f)), x, r);                      /* +inf */
    r = VF_SEL(VF_EQ(x, VF_SET1(0.0f)), VF_SET1(-TSM_INF), r);
    r = VF_SEL(VF_LT(x, VF_SET1(0.0f)), VF_SET1(TSM_NAN), r);
    return VF_SEL(VF_EQ(x, x), r, VF_SET1(TSM_NAN));
}

/* The two Swoosh functions on the first n - n % VW elements; returns how many that was. */
VEC_TARGET static size_t VEC_FN(swoosh_a)(const float *x, size_t n, float b, float slope, float c, float *out) {
    const VF zero = VF_SET1(0.0f), one = VF_SET1(1.0f), vb = VF_SET1(b), vslope = VF_SET1(slope), vc = VF_SET1(c);
    size_t i = 0;
    for (; i + VW <= n; i += VW) {
        const VF xv = VF_LOAD(x + i);
        const VF s = VF_SUB(xv, vb);
        const VF pos = VF_SEL(VF_GT(s, zero), s, zero);
        const VF t = VF_SUB(zero, s);
        const VF at = VF_SEL(VF_LT(t, zero), VF_NEG(t), t);
        const VF l = VEC_FN(vlogf)(VF_ADD(one, VEC_FN(vexpf)(VF_NEG(at))));
        VF_STORE(out + i, VF_SUB(VF_SUB(VF_ADD(pos, l), VF_MUL(xv, vslope)), vc));
    }
    return i;
}

VEC_TARGET static size_t VEC_FN(swoosh_b)(const float *x, size_t n, float b, float slope, float c, float *out) {
    const VF one = VF_SET1(1.0f), vb = VF_SET1(b), vslope = VF_SET1(slope), vc = VF_SET1(c);
    size_t i = 0;
    for (; i + VW <= n; i += VW) {
        const VF xv = VF_LOAD(x + i);
        const VF s = VF_SUB(xv, vb);
        const VF l = VEC_FN(vlogf)(VF_ADD(VEC_FN(vexpf)(s), one));
        const VF w = VF_SEL(VF_GT(l, VF_SET1(3.40282347e38f)), s, l);
        VF_STORE(out + i, VF_SUB(VF_SUB(w, VF_MUL(xv, vslope)), vc));
    }
    return i;
}

/* gemm_rows' block of four outputs over TSM_GEMM_COLS packed columns: a[t] = bias + sum_r w[r] * pack[r][t]. */
VEC_TARGET static void VEC_FN(gemm4)(const float *pack, int rows, const float *w0, const float *w1, const float *w2,
                                     const float *w3, const float *bias, float *a0, float *a1, float *a2, float *a3) {
    for (int h = 0; h < TSM_GEMM_COLS; h += 2 * VW) {
        VF s00 = VF_SET1(bias[0]), s01 = s00, s10 = VF_SET1(bias[1]), s11 = s10;
        VF s20 = VF_SET1(bias[2]), s21 = s20, s30 = VF_SET1(bias[3]), s31 = s30;
        for (int r = 0; r < rows; r++) {
            const float *c = pack + (size_t)r * TSM_GEMM_COLS + h;
            const VF c0 = VF_LOAD(c), c1 = VF_LOAD(c + VW);
            const VF v0 = VF_SET1(w0[r]), v1 = VF_SET1(w1[r]), v2 = VF_SET1(w2[r]), v3 = VF_SET1(w3[r]);
            s00 = VF_ADD(VF_MUL(v0, c0), s00); s01 = VF_ADD(VF_MUL(v0, c1), s01);
            s10 = VF_ADD(VF_MUL(v1, c0), s10); s11 = VF_ADD(VF_MUL(v1, c1), s11);
            s20 = VF_ADD(VF_MUL(v2, c0), s20); s21 = VF_ADD(VF_MUL(v2, c1), s21);
            s30 = VF_ADD(VF_MUL(v3, c0), s30); s31 = VF_ADD(VF_MUL(v3, c1), s31);
        }
        VF_STORE(a0 + h, s00); VF_STORE(a0 + h + VW, s01);
        VF_STORE(a1 + h, s10); VF_STORE(a1 + h + VW, s11);
        VF_STORE(a2 + h, s20); VF_STORE(a2 + h + VW, s21);
        VF_STORE(a3 + h, s30); VF_STORE(a3 + h + VW, s31);
    }
}

/* out[j] += a * x[j] */
VEC_TARGET static void VEC_FN(axpy)(float *out, const float *x, float a, int n) {
    const VF va = VF_SET1(a);
    int j = 0;
    for (; j + VW <= n; j += VW) VF_STORE(out + j, VF_ADD(VF_MUL(va, VF_LOAD(x + j)), VF_LOAD(out + j)));
    for (; j < n; j++) out[j] = a * x[j] + out[j];
}

#undef VF_MADD
#undef VEC_FN
#undef VEC_CAT
#undef VEC_CAT2

/* The parameters are used up: the next flavour defines its own. */
#undef VEC_SUFFIX
#undef VEC_TARGET
#undef VW
#undef VF
#undef VI
#undef VF_SET1
#undef VF_LOAD
#undef VF_STORE
#undef VF_ADD
#undef VF_SUB
#undef VF_MUL
#undef VF_MINC
#undef VF_MAXC
#undef VF_LT
#undef VF_GT
#undef VF_EQ
#undef VF_AND
#undef VF_SEL
#undef VF_NEG
#undef VI_TRUNC
#undef VF_FROM_I
#undef VI_SET1
#undef VI_ADD
#undef VI_SUB
#undef VI_AND
#undef VI_OR
#undef VI_SRA
#undef VI_SRL
#undef VI_SLL
#undef VF_BITS
#undef VI_BITS
