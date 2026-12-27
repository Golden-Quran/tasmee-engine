/*
 * The hot float loops by hand, VW elements at a time: tsm_expf, tsm_logf and tsm_tanhf
 * (tsm_math.h), Swoosh, sigmoid, tanh, softmax, DynamicQuantizeLinear, convolution (gemm and
 * depthwise), matmul and axpy. A template: tsm_kernels.c includes it once per vector flavour
 * (SSE2, AVX2, WebAssembly SIMD), having defined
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

/*
 * Two independent vectors run through exp and log side by side so the CPU pipelines the
 * Horner chains instead of stalling on one 14-step serial dependency. Every operation on each
 * lane is identical to the single-vector version.
 */
#define VEXPF_PAIR(in0, in1, out0, out1) \
    do { \
        VF x0_ = VF_MINC(VF_SET1(89.0f), (in0)), x1_ = VF_MINC(VF_SET1(89.0f), (in1)); \
        x0_ = VF_MAXC(VF_SET1(-104.0f), x0_); x1_ = VF_MAXC(VF_SET1(-104.0f), x1_); \
        const VF invln2_ = VF_SET1(1.44269504088896341f); \
        VF t0_ = VF_MUL(x0_, invln2_), t1_ = VF_MUL(x1_, invln2_); \
        t0_ = VF_AND(t0_, VF_EQ(t0_, t0_)); t1_ = VF_AND(t1_, VF_EQ(t1_, t1_)); \
        const VF z0_ = VF_SET1(0.0f), nh_ = VF_SET1(-0.5f), ph_ = VF_SET1(0.5f); \
        const VF h0_ = VF_SEL(VF_LT(t0_, z0_), nh_, ph_), h1_ = VF_SEL(VF_LT(t1_, z0_), nh_, ph_); \
        const VI n0_ = VI_TRUNC(VF_ADD(t0_, h0_)), n1_ = VI_TRUNC(VF_ADD(t1_, h1_)); \
        const VF fn0_ = VF_FROM_I(n0_), fn1_ = VF_FROM_I(n1_); \
        const VF c1_ = VF_SET1(0.693359375f), c2_ = VF_SET1(-2.12194440e-4f); \
        VF r0_ = VF_SUB(x0_, VF_MUL(fn0_, c1_)), r1_ = VF_SUB(x1_, VF_MUL(fn1_, c1_)); \
        r0_ = VF_SUB(r0_, VF_MUL(fn0_, c2_)); r1_ = VF_SUB(r1_, VF_MUL(fn1_, c2_)); \
        const VF zz0_ = VF_MUL(r0_, r0_), zz1_ = VF_MUL(r1_, r1_); \
        VF p0_ = VF_SET1(1.9875691500e-4f), p1_ = p0_; \
        p0_ = VF_MADD(p0_, r0_, 1.3981999507e-3f); p1_ = VF_MADD(p1_, r1_, 1.3981999507e-3f); \
        p0_ = VF_MADD(p0_, r0_, 8.3334519073e-3f); p1_ = VF_MADD(p1_, r1_, 8.3334519073e-3f); \
        p0_ = VF_MADD(p0_, r0_, 4.1665795894e-2f); p1_ = VF_MADD(p1_, r1_, 4.1665795894e-2f); \
        p0_ = VF_MADD(p0_, r0_, 1.6666665459e-1f); p1_ = VF_MADD(p1_, r1_, 1.6666665459e-1f); \
        p0_ = VF_MADD(p0_, r0_, 5.0000001201e-1f); p1_ = VF_MADD(p1_, r1_, 5.0000001201e-1f); \
        const VF one_ = VF_SET1(1.0f); \
        p0_ = VF_ADD(VF_ADD(VF_MUL(p0_, zz0_), r0_), one_); \
        p1_ = VF_ADD(VF_ADD(VF_MUL(p1_, zz1_), r1_), one_); \
        /* a = n >> 1 is exact: p * 2^a stays normal for every n in [-150, 128]. */ \
        const VI a0_ = VI_SRA(n0_, 1), a1_ = VI_SRA(n1_, 1), b127_ = VI_SET1(127); \
        const VF pa0_ = VF_BITS(VI_SLL(VI_ADD(a0_, b127_), 23)), pa1_ = VF_BITS(VI_SLL(VI_ADD(a1_, b127_), 23)); \
        const VF pb0_ = VF_BITS(VI_SLL(VI_ADD(VI_SUB(n0_, a0_), b127_), 23)), pb1_ = VF_BITS(VI_SLL(VI_ADD(VI_SUB(n1_, a1_), b127_), 23)); \
        (out0) = VF_MUL(VF_MUL(p0_, pa0_), pb0_); \
        (out1) = VF_MUL(VF_MUL(p1_, pa1_), pb1_); \
    } while (0)

/* For x <= 0 (or NaN), as swoosh_a passes -|s|: never > 89, and (int)(t - 0.5f) matches for t <= 0. */
#define VEXPF_NEG_PAIR(in0, in1, out0, out1) \
    do { \
        const VF x0_ = VF_MAXC(VF_SET1(-104.0f), (in0)), x1_ = VF_MAXC(VF_SET1(-104.0f), (in1)); \
        const VF invln2_ = VF_SET1(1.44269504088896341f); \
        VF t0_ = VF_MUL(x0_, invln2_), t1_ = VF_MUL(x1_, invln2_); \
        t0_ = VF_AND(t0_, VF_EQ(t0_, t0_)); t1_ = VF_AND(t1_, VF_EQ(t1_, t1_)); \
        const VF nh_ = VF_SET1(-0.5f); \
        const VI n0_ = VI_TRUNC(VF_ADD(t0_, nh_)), n1_ = VI_TRUNC(VF_ADD(t1_, nh_)); \
        const VF fn0_ = VF_FROM_I(n0_), fn1_ = VF_FROM_I(n1_); \
        const VF c1_ = VF_SET1(0.693359375f), c2_ = VF_SET1(-2.12194440e-4f); \
        VF r0_ = VF_SUB(x0_, VF_MUL(fn0_, c1_)), r1_ = VF_SUB(x1_, VF_MUL(fn1_, c1_)); \
        r0_ = VF_SUB(r0_, VF_MUL(fn0_, c2_)); r1_ = VF_SUB(r1_, VF_MUL(fn1_, c2_)); \
        const VF zz0_ = VF_MUL(r0_, r0_), zz1_ = VF_MUL(r1_, r1_); \
        VF p0_ = VF_SET1(1.9875691500e-4f), p1_ = p0_; \
        p0_ = VF_MADD(p0_, r0_, 1.3981999507e-3f); p1_ = VF_MADD(p1_, r1_, 1.3981999507e-3f); \
        p0_ = VF_MADD(p0_, r0_, 8.3334519073e-3f); p1_ = VF_MADD(p1_, r1_, 8.3334519073e-3f); \
        p0_ = VF_MADD(p0_, r0_, 4.1665795894e-2f); p1_ = VF_MADD(p1_, r1_, 4.1665795894e-2f); \
        p0_ = VF_MADD(p0_, r0_, 1.6666665459e-1f); p1_ = VF_MADD(p1_, r1_, 1.6666665459e-1f); \
        p0_ = VF_MADD(p0_, r0_, 5.0000001201e-1f); p1_ = VF_MADD(p1_, r1_, 5.0000001201e-1f); \
        const VF one_ = VF_SET1(1.0f); \
        p0_ = VF_ADD(VF_ADD(VF_MUL(p0_, zz0_), r0_), one_); \
        p1_ = VF_ADD(VF_ADD(VF_MUL(p1_, zz1_), r1_), one_); \
        const VI a0_ = VI_SRA(n0_, 1), a1_ = VI_SRA(n1_, 1), b127_ = VI_SET1(127); \
        const VF pa0_ = VF_BITS(VI_SLL(VI_ADD(a0_, b127_), 23)), pa1_ = VF_BITS(VI_SLL(VI_ADD(a1_, b127_), 23)); \
        const VF pb0_ = VF_BITS(VI_SLL(VI_ADD(VI_SUB(n0_, a0_), b127_), 23)), pb1_ = VF_BITS(VI_SLL(VI_ADD(VI_SUB(n1_, a1_), b127_), 23)); \
        (out0) = VF_MUL(VF_MUL(p0_, pa0_), pb0_); \
        (out1) = VF_MUL(VF_MUL(p1_, pa1_), pb1_); \
    } while (0)

/* For x >= 1 (or +inf if CHECK_INF, or NaN), as swoosh_a and swoosh_b pass 1 + exp(...). */
#define VLOGF_GE1_PAIR(in0, in1, out0, out1, CHECK_INF) \
    do { \
        const VI u0_ = VI_BITS(in0), u1_ = VI_BITS(in1); \
        const VI b126_ = VI_SET1(126), maskm_ = VI_SET1(0x007fffff), exp05_ = VI_SET1(0x3f000000); \
        VI e0_ = VI_SUB(VI_SRL(u0_, 23), b126_), e1_ = VI_SUB(VI_SRL(u1_, 23), b126_); \
        VF m0_ = VF_BITS(VI_OR(VI_AND(u0_, maskm_), exp05_)), m1_ = VF_BITS(VI_OR(VI_AND(u1_, maskm_), exp05_)); \
        const VF sq_ = VF_SET1(0.707106781186547524f), one_ = VF_SET1(1.0f); \
        const VF lo0_ = VF_LT(m0_, sq_), lo1_ = VF_LT(m1_, sq_); \
        e0_ = VI_ADD(e0_, VI_BITS(lo0_)); e1_ = VI_ADD(e1_, VI_BITS(lo1_)); \
        m0_ = VF_SUB(VF_SEL(lo0_, VF_ADD(m0_, m0_), m0_), one_); \
        m1_ = VF_SUB(VF_SEL(lo1_, VF_ADD(m1_, m1_), m1_), one_); \
        const VF z0_ = VF_MUL(m0_, m0_), z1_ = VF_MUL(m1_, m1_); \
        VF y0_ = VF_SET1(7.0376836292e-2f), y1_ = y0_; \
        y0_ = VF_MADD(y0_, m0_, -1.1514610310e-1f); y1_ = VF_MADD(y1_, m1_, -1.1514610310e-1f); \
        y0_ = VF_MADD(y0_, m0_,  1.1676998740e-1f); y1_ = VF_MADD(y1_, m1_,  1.1676998740e-1f); \
        y0_ = VF_MADD(y0_, m0_, -1.2420140846e-1f); y1_ = VF_MADD(y1_, m1_, -1.2420140846e-1f); \
        y0_ = VF_MADD(y0_, m0_,  1.4249322787e-1f); y1_ = VF_MADD(y1_, m1_,  1.4249322787e-1f); \
        y0_ = VF_MADD(y0_, m0_, -1.6668057665e-1f); y1_ = VF_MADD(y1_, m1_, -1.6668057665e-1f); \
        y0_ = VF_MADD(y0_, m0_,  2.0000714765e-1f); y1_ = VF_MADD(y1_, m1_,  2.0000714765e-1f); \
        y0_ = VF_MADD(y0_, m0_, -2.4999993993e-1f); y1_ = VF_MADD(y1_, m1_, -2.4999993993e-1f); \
        y0_ = VF_MADD(y0_, m0_,  3.3333331174e-1f); y1_ = VF_MADD(y1_, m1_,  3.3333331174e-1f); \
        y0_ = VF_MUL(VF_MUL(y0_, m0_), z0_); y1_ = VF_MUL(VF_MUL(y1_, m1_), z1_); \
        const VF fe0_ = VF_FROM_I(e0_), fe1_ = VF_FROM_I(e1_); \
        const VF c2_ = VF_SET1(-2.12194440e-4f), nh_ = VF_SET1(-0.5f), c1_ = VF_SET1(0.693359375f); \
        y0_ = VF_ADD(y0_, VF_MUL(c2_, fe0_)); y1_ = VF_ADD(y1_, VF_MUL(c2_, fe1_)); \
        y0_ = VF_ADD(y0_, VF_MUL(nh_, z0_));  y1_ = VF_ADD(y1_, VF_MUL(nh_, z1_)); \
        VF r0_ = VF_ADD(m0_, y0_), r1_ = VF_ADD(m1_, y1_); \
        r0_ = VF_ADD(r0_, VF_MUL(c1_, fe0_)); r1_ = VF_ADD(r1_, VF_MUL(c1_, fe1_)); \
        if (CHECK_INF) { \
            const VF fmax_ = VF_SET1(3.40282347e38f); \
            r0_ = VF_SEL(VF_GT((in0), fmax_), (in0), r0_); \
            r1_ = VF_SEL(VF_GT((in1), fmax_), (in1), r1_); \
        } \
        const VF vnan_ = VF_SET1(TSM_NAN); \
        (out0) = VF_SEL(VF_EQ((in0), (in0)), r0_, vnan_); \
        (out1) = VF_SEL(VF_EQ((in1), (in1)), r1_, vnan_); \
    } while (0)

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
    const VI a = VI_SRA(n, 1);
    const VF pa = VF_BITS(VI_SLL(VI_ADD(a, VI_SET1(127)), 23));
    const VF pb = VF_BITS(VI_SLL(VI_ADD(VI_SUB(n, a), VI_SET1(127)), 23));
    return VF_MUL(VF_MUL(p, pa), pb);
}

VEC_TARGET static inline VF VEC_FN(vexpf_neg)(VF x) {
    x = VF_MAXC(VF_SET1(-104.0f), x);
    VF t = VF_MUL(x, VF_SET1(1.44269504088896341f));
    t = VF_AND(t, VF_EQ(t, t));
    const VI n = VI_TRUNC(VF_ADD(t, VF_SET1(-0.5f)));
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
    const VI a = VI_SRA(n, 1);
    const VF pa = VF_BITS(VI_SLL(VI_ADD(a, VI_SET1(127)), 23));
    const VF pb = VF_BITS(VI_SLL(VI_ADD(VI_SUB(n, a), VI_SET1(127)), 23));
    return VF_MUL(VF_MUL(p, pa), pb);
}

VEC_TARGET static inline VF VEC_FN(vlogf_ge1)(VF x, int check_inf) {
    const VI u = VI_BITS(x);
    VI e = VI_SUB(VI_SRL(u, 23), VI_SET1(126));
    VF m = VF_BITS(VI_OR(VI_AND(u, VI_SET1(0x007fffff)), VI_SET1(0x3f000000)));
    const VF low = VF_LT(m, VF_SET1(0.707106781186547524f));
    e = VI_ADD(e, VI_BITS(low));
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
    if (check_inf) r = VF_SEL(VF_GT(x, VF_SET1(3.40282347e38f)), x, r);
    return VF_SEL(VF_EQ(x, x), r, VF_SET1(TSM_NAN));
}

/* The two Swoosh functions on the first n - n % VW elements; returns how many that was. */
VEC_TARGET static size_t VEC_FN(swoosh_a)(const float *x, size_t n, float b, float slope, float c, float *out) {
    const VF zero = VF_SET1(0.0f), one = VF_SET1(1.0f), signbit = VF_SET1(-0.0f);
    const VF vb = VF_SET1(b), vslope = VF_SET1(slope), vc = VF_SET1(c);
    size_t i = 0;
    for (; i + 2 * VW <= n; i += 2 * VW) {
        const VF xv0 = VF_LOAD(x + i), xv1 = VF_LOAD(x + i + VW);
        const VF s0 = VF_SUB(xv0, vb), s1 = VF_SUB(xv1, vb);
        const VF pos0 = VF_MAXC(s0, zero), pos1 = VF_MAXC(s1, zero);
        VF e0, e1, l0, l1;
        VEXPF_NEG_PAIR(VF_OR(s0, signbit), VF_OR(s1, signbit), e0, e1);
        const VF u0 = VF_ADD(one, e0), u1 = VF_ADD(one, e1);
        VLOGF_GE1_PAIR(u0, u1, l0, l1, 0);
        VF_STORE(out + i, VF_SUB(VF_SUB(VF_ADD(pos0, l0), VF_MUL(xv0, vslope)), vc));
        VF_STORE(out + i + VW, VF_SUB(VF_SUB(VF_ADD(pos1, l1), VF_MUL(xv1, vslope)), vc));
    }
    for (; i + VW <= n; i += VW) {
        const VF xv = VF_LOAD(x + i);
        const VF s = VF_SUB(xv, vb);
        const VF pos = VF_MAXC(s, zero);
        const VF l = VEC_FN(vlogf_ge1)(VF_ADD(one, VEC_FN(vexpf_neg)(VF_OR(s, signbit))), 0);
        VF_STORE(out + i, VF_SUB(VF_SUB(VF_ADD(pos, l), VF_MUL(xv, vslope)), vc));
    }
    return i;
}

VEC_TARGET static size_t VEC_FN(swoosh_b)(const float *x, size_t n, float b, float slope, float c, float *out) {
    const VF one = VF_SET1(1.0f), fmax = VF_SET1(3.40282347e38f);
    const VF vb = VF_SET1(b), vslope = VF_SET1(slope), vc = VF_SET1(c);
    size_t i = 0;
    for (; i + 2 * VW <= n; i += 2 * VW) {
        const VF xv0 = VF_LOAD(x + i), xv1 = VF_LOAD(x + i + VW);
        const VF s0 = VF_SUB(xv0, vb), s1 = VF_SUB(xv1, vb);
        VF e0, e1, l0, l1;
        VEXPF_PAIR(s0, s1, e0, e1);
        const VF u0 = VF_ADD(e0, one), u1 = VF_ADD(e1, one);
        VLOGF_GE1_PAIR(u0, u1, l0, l1, 1);
        const VF w0 = VF_SEL(VF_GT(l0, fmax), s0, l0), w1 = VF_SEL(VF_GT(l1, fmax), s1, l1);
        VF_STORE(out + i, VF_SUB(VF_SUB(w0, VF_MUL(xv0, vslope)), vc));
        VF_STORE(out + i + VW, VF_SUB(VF_SUB(w1, VF_MUL(xv1, vslope)), vc));
    }
    for (; i + VW <= n; i += VW) {
        const VF xv = VF_LOAD(x + i);
        const VF s = VF_SUB(xv, vb);
        const VF l = VEC_FN(vlogf_ge1)(VF_ADD(VEC_FN(vexpf)(s), one), 1);
        const VF w = VF_SEL(VF_GT(l, fmax), s, l);
        VF_STORE(out + i, VF_SUB(VF_SUB(w, VF_MUL(xv, vslope)), vc));
    }
    return i;
}

VEC_TARGET static size_t VEC_FN(sigmoid)(const float *x, size_t n, float *out) {
    const VF one = VF_SET1(1.0f);
    size_t i = 0;
    for (; i + 2 * VW <= n; i += 2 * VW) {
        VF e0, e1;
        VEXPF_PAIR(VF_NEG(VF_LOAD(x + i)), VF_NEG(VF_LOAD(x + i + VW)), e0, e1);
        VF_STORE(out + i, VF_DIV(one, VF_ADD(one, e0)));
        VF_STORE(out + i + VW, VF_DIV(one, VF_ADD(one, e1)));
    }
    for (; i + VW <= n; i += VW) {
        VF_STORE(out + i, VF_DIV(one, VF_ADD(one, VEC_FN(vexpf)(VF_NEG(VF_LOAD(x + i))))));
    }
    return i;
}

VEC_TARGET static size_t VEC_FN(tanh_v)(const float *x, size_t n, float *out) {
    const VF zero = VF_SET1(0.0f), one = VF_SET1(1.0f), two = VF_SET1(2.0f), cut = VF_SET1(0.625f);
    size_t i = 0;
    for (; i + 2 * VW <= n; i += 2 * VW) {
        const VF x0 = VF_LOAD(x + i), x1 = VF_LOAD(x + i + VW);
        const VF neg0 = VF_LT(x0, zero), neg1 = VF_LT(x1, zero);
        const VF ax0 = VF_SEL(neg0, VF_NEG(x0), x0), ax1 = VF_SEL(neg1, VF_NEG(x1), x1);
        const VF z0 = VF_MUL(x0, x0), z1 = VF_MUL(x1, x1);
        VF p0 = VF_SET1(-5.70498872745e-3f), p1 = p0;
        p0 = VF_MADD(p0, z0,  2.06390887954e-2f); p1 = VF_MADD(p1, z1,  2.06390887954e-2f);
        p0 = VF_MADD(p0, z0, -5.37397155531e-2f); p1 = VF_MADD(p1, z1, -5.37397155531e-2f);
        p0 = VF_MADD(p0, z0,  1.33314422036e-1f); p1 = VF_MADD(p1, z1,  1.33314422036e-1f);
        p0 = VF_MADD(p0, z0, -3.33332819422e-1f); p1 = VF_MADD(p1, z1, -3.33332819422e-1f);
        const VF sm0 = VF_ADD(VF_MUL(VF_MUL(p0, z0), x0), x0);
        const VF sm1 = VF_ADD(VF_MUL(VF_MUL(p1, z1), x1), x1);
        VF e0, e1;
        VEXPF_PAIR(VF_ADD(ax0, ax0), VF_ADD(ax1, ax1), e0, e1);
        VF bg0 = VF_SUB(one, VF_DIV(two, VF_ADD(e0, one)));
        VF bg1 = VF_SUB(one, VF_DIV(two, VF_ADD(e1, one)));
        bg0 = VF_SEL(neg0, VF_NEG(bg0), bg0);
        bg1 = VF_SEL(neg1, VF_NEG(bg1), bg1);
        VF_STORE(out + i, VF_SEL(VF_LT(ax0, cut), sm0, bg0));
        VF_STORE(out + i + VW, VF_SEL(VF_LT(ax1, cut), sm1, bg1));
    }
    for (; i + VW <= n; i += VW) {
        const VF xv = VF_LOAD(x + i);
        const VF neg = VF_LT(xv, zero);
        const VF ax = VF_SEL(neg, VF_NEG(xv), xv);
        const VF z = VF_MUL(xv, xv);
        VF p = VF_SET1(-5.70498872745e-3f);
        p = VF_MADD(p, z,  2.06390887954e-2f);
        p = VF_MADD(p, z, -5.37397155531e-2f);
        p = VF_MADD(p, z,  1.33314422036e-1f);
        p = VF_MADD(p, z, -3.33332819422e-1f);
        const VF sm = VF_ADD(VF_MUL(VF_MUL(p, z), xv), xv);
        const VF e = VEC_FN(vexpf)(VF_ADD(ax, ax));
        VF bg = VF_SUB(one, VF_DIV(two, VF_ADD(e, one)));
        bg = VF_SEL(neg, VF_NEG(bg), bg);
        VF_STORE(out + i, VF_SEL(VF_LT(ax, cut), sm, bg));
    }
    return i;
}

VEC_TARGET static void VEC_FN(softmax)(const float *x, size_t rows, int n, float *out) {
    for (size_t r = 0; r < rows; r++, x += n, out += n) {
        float m = x[0];
        int j = 1;
        if (n >= 1 + VW) {
            VF vm = VF_SET1(m);
            for (; j + VW <= n; j += VW) {
                const VF v = VF_LOAD(x + j);
                vm = VF_SEL(VF_GT(v, vm), v, vm);
            }
            float lanes[VW];
            VF_STORE(lanes, vm);
            for (int l = 0; l < VW; l++) m = lanes[l] > m ? lanes[l] : m;
        }
        for (; j < n; j++) m = x[j] > m ? x[j] : m;

        const VF vm = VF_SET1(m);
        j = 0;
        for (; j + 2 * VW <= n; j += 2 * VW) {
            VF e0, e1;
            VEXPF_PAIR(VF_SUB(VF_LOAD(x + j), vm), VF_SUB(VF_LOAD(x + j + VW), vm), e0, e1);
            VF_STORE(out + j, e0);
            VF_STORE(out + j + VW, e1);
        }
        for (; j + VW <= n; j += VW) VF_STORE(out + j, VEC_FN(vexpf)(VF_SUB(VF_LOAD(x + j), vm)));
        for (; j < n; j++) out[j] = tsm_expf(x[j] - m);

        float sum = 0.0f;
        for (j = 0; j < n; j++) sum += out[j];

        const VF vsum = VF_SET1(sum);
        j = 0;
        for (; j + 2 * VW <= n; j += 2 * VW) {
            VF_STORE(out + j, VF_DIV(VF_LOAD(out + j), vsum));
            VF_STORE(out + j + VW, VF_DIV(VF_LOAD(out + j + VW), vsum));
        }
        for (; j + VW <= n; j += VW) VF_STORE(out + j, VF_DIV(VF_LOAD(out + j), vsum));
        for (; j < n; j++) out[j] = out[j] / sum;
    }
}

VEC_TARGET static void VEC_FN(dql)(const float *x, size_t n, uint8_t *q, float *scale_out, int32_t *zero_out) {
    VF lo0 = VF_SET1(0.0f), lo1 = lo0, hi0 = lo0, hi1 = lo0;
    size_t i = 0;
    for (; i + 2 * VW <= n; i += 2 * VW) {
        const VF v0 = VF_LOAD(x + i), v1 = VF_LOAD(x + i + VW);
        lo0 = VF_MINC(v0, lo0); hi0 = VF_MAXC(v0, hi0);
        lo1 = VF_MINC(v1, lo1); hi1 = VF_MAXC(v1, hi1);
    }
    lo0 = VF_MINC(lo1, lo0); hi0 = VF_MAXC(hi1, hi0);
    for (; i + VW <= n; i += VW) {
        const VF v = VF_LOAD(x + i);
        lo0 = VF_MINC(v, lo0); hi0 = VF_MAXC(v, hi0);
    }
    float lb[VW], hb[VW];
    VF_STORE(lb, lo0); VF_STORE(hb, hi0);
    float lo = 0.0f, hi = 0.0f;
    for (int l = 0; l < VW; l++) {
        lo = lb[l] < lo ? lb[l] : lo;
        hi = hb[l] > hi ? hb[l] : hi;
    }
    for (; i < n; i++) {
        lo = x[i] < lo ? x[i] : lo;
        hi = x[i] > hi ? x[i] : hi;
    }
    const float scale = hi == lo ? 1.0f : (hi - lo) / 255.0f;
    float zf = 0.0f - lo / scale;
    zf = zf < 0.0f ? 0.0f : zf;
    zf = zf > 255.0f ? 255.0f : zf;
    zf = zf == zf ? zf : 0.0f;
    const int32_t zero = (int32_t)nearbyintf(zf);
    const float low = (float)-zero, high = (float)(255 - zero), magic = 12582912.0f;
    const VF vscale = VF_SET1(scale), vlow = VF_SET1(low), vhigh = VF_SET1(high), vmagic = VF_SET1(magic);
    const VI vzero = VI_SET1(zero);
    i = 0;
    for (; i + 2 * VW <= n; i += 2 * VW) {
        VF t0 = VF_DIV(VF_LOAD(x + i), vscale), t1 = VF_DIV(VF_LOAD(x + i + VW), vscale);
        t0 = VF_MINC(vhigh, VF_MAXC(t0, vlow));
        t1 = VF_MINC(vhigh, VF_MAXC(t1, vlow));
        const VF r0 = VF_SUB(VF_ADD(t0, vmagic), vmagic);
        const VF r1 = VF_SUB(VF_ADD(t1, vmagic), vmagic);
        VI_STORE_U8(q + i, VI_ADD(VI_TRUNC(r0), vzero));
        VI_STORE_U8(q + i + VW, VI_ADD(VI_TRUNC(r1), vzero));
    }
    for (; i + VW <= n; i += VW) {
        VF t = VF_DIV(VF_LOAD(x + i), vscale);
        t = VF_MINC(vhigh, VF_MAXC(t, vlow));
        const VF r = VF_SUB(VF_ADD(t, vmagic), vmagic);
        VI_STORE_U8(q + i, VI_ADD(VI_TRUNC(r), vzero));
    }
    for (; i < n; i++) {
        float t = x[i] / scale;
        t = !(t >= low) ? low : t;
        t = t > high ? high : t;
        const float r = (t + magic) - magic;
        q[i] = (uint8_t)((int32_t)r + zero);
    }
    *scale_out = scale;
    *zero_out = zero;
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

/*
 * Depthwise convolution with sw == 1: keeps each output block in vector registers across all
 * (ky, kx) taps in exact ascending order. Out-of-bounds taps are skipped (or masked out after
 * reading from a zero-padded stack row copy so -0.0f and NaN match the scalar loop bit for bit).
 * Returns 1 when handled, 0 if the row exceeds the stack pad buffer (caller falls back to axpy).
 */
VEC_TARGET static int VEC_FN(dwconv_sw1)(const float *x, int channels, int h, int w, const float *weight,
                                         const float *bias, int kh, int kw, int sh, int pad_top, int pad_left,
                                         int oh, int ow, float *out) {
    static const int32_t lane_idx[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    const int n = oh * ow;
    const int unpadded = pad_left == 0 && ow + kw - 1 <= w;
    const int pw = pad_left + (w > ow ? w : ow) + kw + VW;
    if (!unpadded && pw > 256) return 0;

    if (unpadded) {
        for (int c = 0; c < channels; c++) {
            const float *const plane = x + (size_t)c * h * w;
            const float *const k = weight + (size_t)c * kh * kw;
            float *const o = out + (size_t)c * n;
            const VF vb = VF_SET1(bias[c]);
            for (int oy = 0; oy < oh; oy++) {
                float *const dst = o + (size_t)oy * ow;
                const int ky_lo = pad_top - oy * sh > 0 ? pad_top - oy * sh : 0;
                int ky_hi = h + pad_top - oy * sh;
                if (ky_hi > kh) ky_hi = kh;
                if (ky_lo >= ky_hi) {
                    for (int ox = 0; ox < ow; ox++) dst[ox] = bias[c];
                    continue;
                }
                int ox = 0;
                for (; ox + 2 * VW <= ow; ox += 2 * VW) {
                    VF s0 = vb, s1 = vb;
                    for (int ky = ky_lo; ky < ky_hi; ky++) {
                        const float *const row = plane + (size_t)(oy * sh + ky - pad_top) * w + ox;
                        const float *const kr = k + (size_t)ky * kw;
                        for (int kx = 0; kx < kw; kx++) {
                            const VF va = VF_SET1(kr[kx]);
                            s0 = VF_ADD(VF_MUL(va, VF_LOAD(row + kx)), s0);
                            s1 = VF_ADD(VF_MUL(va, VF_LOAD(row + kx + VW)), s1);
                        }
                    }
                    VF_STORE(dst + ox, s0);
                    VF_STORE(dst + ox + VW, s1);
                }
                for (; ox + VW <= ow; ox += VW) {
                    VF s0 = vb;
                    for (int ky = ky_lo; ky < ky_hi; ky++) {
                        const float *const row = plane + (size_t)(oy * sh + ky - pad_top) * w + ox;
                        const float *const kr = k + (size_t)ky * kw;
                        for (int kx = 0; kx < kw; kx++) {
                            const VF va = VF_SET1(kr[kx]);
                            s0 = VF_ADD(VF_MUL(va, VF_LOAD(row + kx)), s0);
                        }
                    }
                    VF_STORE(dst + ox, s0);
                }
                for (; ox < ow; ox++) {
                    float s = bias[c];
                    for (int ky = ky_lo; ky < ky_hi; ky++) {
                        const float *const row = plane + (size_t)(oy * sh + ky - pad_top) * w + ox;
                        const float *const kr = k + (size_t)ky * kw;
                        for (int kx = 0; kx < kw; kx++) s = kr[kx] * row[kx] + s;
                    }
                    dst[ox] = s;
                }
            }
        }
        return 1;
    }

    const VI v_lanes = VI_LOAD(lane_idx), v_w = VI_SET1(w);
    const int nblk = (ow + VW - 1) / VW;
    if (kw <= 32 && nblk <= 5 && (uint64_t)h * (uint64_t)pw <= 2048) {
        VF masks[5][32];
        uint8_t full[5];
        for (int b = 0; b < nblk; b++) {
            const int ox = b * VW;
            full[b] = (pad_left <= ox && ox + kw - 1 - pad_left + VW <= w);
            for (int kx = 0; kx < kw; kx++) {
                const VI vix = VI_ADD(v_lanes, VI_SET1(ox + kx - pad_left));
                masks[b][kx] = VF_BITS(VI_ANDNOT(VI_SRA(vix, 31), VI_GT(v_w, vix)));
            }
        }
        float plane_pad[2048];
        memset(plane_pad, 0, (size_t)h * (size_t)pw * sizeof(float));
        for (int c = 0; c < channels; c++) {
            const float *const plane = x + (size_t)c * h * w;
            const float *const k = weight + (size_t)c * kh * kw;
            float *const o = out + (size_t)c * n;
            const VF vb = VF_SET1(bias[c]);
            for (int iy = 0; iy < h; iy++)
                memcpy(plane_pad + (size_t)iy * pw + pad_left, plane + (size_t)iy * w, (size_t)w * sizeof(float));
            for (int oy = 0; oy < oh; oy++) {
                float *const dst = o + (size_t)oy * ow;
                const int ky_lo = pad_top - oy * sh > 0 ? pad_top - oy * sh : 0;
                int ky_hi = h + pad_top - oy * sh;
                if (ky_hi > kh) ky_hi = kh;
                if (ky_lo >= ky_hi) {
                    for (int ox = 0; ox < ow; ox++) dst[ox] = bias[c];
                    continue;
                }
                VF s[5];
                for (int b = 0; b < nblk; b++) s[b] = vb;
                if (nblk == 1) {
                    VF s0 = vb;
                    for (int ky = ky_lo; ky < ky_hi; ky++) {
                        const float *const prow = plane_pad + (size_t)(oy * sh + ky - pad_top) * pw;
                        const float *const kr = k + (size_t)ky * kw;
                        for (int kx = 0; kx < kw; kx++)
                            s0 = VF_SEL(masks[0][kx], VF_ADD(VF_MUL(VF_SET1(kr[kx]), VF_LOAD(prow + kx)), s0), s0);
                    }
                    s[0] = s0;
                } else if (nblk == 2) {
                    VF s0 = vb, s1 = vb;
                    for (int ky = ky_lo; ky < ky_hi; ky++) {
                        const float *const prow = plane_pad + (size_t)(oy * sh + ky - pad_top) * pw;
                        const float *const kr = k + (size_t)ky * kw;
                        for (int kx = 0; kx < kw; kx++) {
                            const VF va = VF_SET1(kr[kx]);
                            s0 = VF_SEL(masks[0][kx], VF_ADD(VF_MUL(va, VF_LOAD(prow + kx)), s0), s0);
                            s1 = VF_SEL(masks[1][kx], VF_ADD(VF_MUL(va, VF_LOAD(prow + VW + kx)), s1), s1);
                        }
                    }
                    s[0] = s0; s[1] = s1;
                } else if (nblk == 3) {
                    VF s0 = vb, s1 = vb, s2 = vb;
                    const int f1 = full[1];
                    for (int ky = ky_lo; ky < ky_hi; ky++) {
                        const float *const prow = plane_pad + (size_t)(oy * sh + ky - pad_top) * pw;
                        const float *const kr = k + (size_t)ky * kw;
                        for (int kx = 0; kx < kw; kx++) {
                            const VF va = VF_SET1(kr[kx]);
                            s0 = VF_SEL(masks[0][kx], VF_ADD(VF_MUL(va, VF_LOAD(prow + kx)), s0), s0);
                            const VF u1 = VF_ADD(VF_MUL(va, VF_LOAD(prow + VW + kx)), s1);
                            s1 = f1 ? u1 : VF_SEL(masks[1][kx], u1, s1);
                            s2 = VF_SEL(masks[2][kx], VF_ADD(VF_MUL(va, VF_LOAD(prow + 2 * VW + kx)), s2), s2);
                        }
                    }
                    s[0] = s0; s[1] = s1; s[2] = s2;
                } else if (nblk == 4) {
                    VF s0 = vb, s1 = vb, s2 = vb, s3 = vb;
                    for (int ky = ky_lo; ky < ky_hi; ky++) {
                        const float *const prow = plane_pad + (size_t)(oy * sh + ky - pad_top) * pw;
                        const float *const kr = k + (size_t)ky * kw;
                        for (int kx = 0; kx < kw; kx++) {
                            const VF va = VF_SET1(kr[kx]);
                            s0 = VF_SEL(masks[0][kx], VF_ADD(VF_MUL(va, VF_LOAD(prow + kx)), s0), s0);
                            s1 = VF_SEL(masks[1][kx], VF_ADD(VF_MUL(va, VF_LOAD(prow + VW + kx)), s1), s1);
                            s2 = VF_SEL(masks[2][kx], VF_ADD(VF_MUL(va, VF_LOAD(prow + 2 * VW + kx)), s2), s2);
                            s3 = VF_SEL(masks[3][kx], VF_ADD(VF_MUL(va, VF_LOAD(prow + 3 * VW + kx)), s3), s3);
                        }
                    }
                    s[0] = s0; s[1] = s1; s[2] = s2; s[3] = s3;
                } else {
                    VF s0 = vb, s1 = vb, s2 = vb, s3 = vb, s4 = vb;
                    for (int ky = ky_lo; ky < ky_hi; ky++) {
                        const float *const prow = plane_pad + (size_t)(oy * sh + ky - pad_top) * pw;
                        const float *const kr = k + (size_t)ky * kw;
                        for (int kx = 0; kx < kw; kx++) {
                            const VF va = VF_SET1(kr[kx]);
                            s0 = VF_SEL(masks[0][kx], VF_ADD(VF_MUL(va, VF_LOAD(prow + kx)), s0), s0);
                            s1 = VF_SEL(masks[1][kx], VF_ADD(VF_MUL(va, VF_LOAD(prow + VW + kx)), s1), s1);
                            s2 = VF_SEL(masks[2][kx], VF_ADD(VF_MUL(va, VF_LOAD(prow + 2 * VW + kx)), s2), s2);
                            s3 = VF_SEL(masks[3][kx], VF_ADD(VF_MUL(va, VF_LOAD(prow + 3 * VW + kx)), s3), s3);
                            s4 = VF_SEL(masks[4][kx], VF_ADD(VF_MUL(va, VF_LOAD(prow + 4 * VW + kx)), s4), s4);
                        }
                    }
                    s[0] = s0; s[1] = s1; s[2] = s2; s[3] = s3; s[4] = s4;
                }
                for (int b = 0; b < nblk; b++) {
                    const int ox = b * VW;
                    if (ox + VW <= ow) {
                        VF_STORE(dst + ox, s[b]);
                    } else {
                        float tmp[VW];
                        VF_STORE(tmp, s[b]);
                        for (int t = 0; ox + t < ow; t++) dst[ox + t] = tmp[t];
                    }
                }
            }
        }
        return 1;
    }

    float padbuf[256];
    memset(padbuf, 0, (size_t)pw * sizeof(float));
    for (int c = 0; c < channels; c++) {
        const float *const plane = x + (size_t)c * h * w;
        const float *const k = weight + (size_t)c * kh * kw;
        float *const o = out + (size_t)c * n;
        const VF vb = VF_SET1(bias[c]);
        for (int oy = 0; oy < oh; oy++) {
            float *const dst = o + (size_t)oy * ow;
            const int ky_lo = pad_top - oy * sh > 0 ? pad_top - oy * sh : 0;
            int ky_hi = h + pad_top - oy * sh;
            if (ky_hi > kh) ky_hi = kh;
            if (ky_lo >= ky_hi) {
                for (int ox = 0; ox < ow; ox++) dst[ox] = bias[c];
                continue;
            }
            for (int ox = 0; ox < ow; ox += VW) {
                VF s0 = vb;
                for (int ky = ky_lo; ky < ky_hi; ky++) {
                    const float *const row = plane + (size_t)(oy * sh + ky - pad_top) * w;
                    const float *const kr = k + (size_t)ky * kw;
                    memcpy(padbuf + pad_left, row, (size_t)w * sizeof(float));
                    for (int kx = 0; kx < kw; kx++) {
                        const int ix0 = ox + kx - pad_left;
                        if (ix0 >= 0 && ix0 + VW <= w) {
                            s0 = VF_ADD(VF_MUL(VF_SET1(kr[kx]), VF_LOAD(row + ix0)), s0);
                        } else if (ix0 + VW > 0 && ix0 < w) {
                            const VI vix = VI_ADD(v_lanes, VI_SET1(ix0));
                            const VI m = VI_ANDNOT(VI_SRA(vix, 31), VI_GT(v_w, vix));
                            s0 = VF_SEL(VF_BITS(m), VF_ADD(VF_MUL(VF_SET1(kr[kx]), VF_LOAD(padbuf + ox + kx)), s0), s0);
                        }
                    }
                }
                if (ox + VW <= ow) {
                    VF_STORE(dst + ox, s0);
                } else {
                    float tmp[VW];
                    VF_STORE(tmp, s0);
                    for (int t = 0; ox + t < ow; t++) dst[ox + t] = tmp[t];
                }
            }
        }
    }
    return 1;
}

/* out[n][m] = a[n][k] x b[k][m], sums in ascending k, tiled 4 rows x 2*VW cols in registers. */
VEC_TARGET static void VEC_FN(matmul)(const float *a, const float *b, int n, int k, int m, float *out) {
    const VF zero = VF_SET1(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const float *const a0 = a + (size_t)i * k, *const a1 = a0 + k, *const a2 = a1 + k, *const a3 = a2 + k;
        float *const o0 = out + (size_t)i * m, *const o1 = o0 + m, *const o2 = o1 + m, *const o3 = o2 + m;
        int j = 0;
        for (; j + 2 * VW <= m; j += 2 * VW) {
            VF s00 = zero, s01 = zero, s10 = zero, s11 = zero, s20 = zero, s21 = zero, s30 = zero, s31 = zero;
            for (int t = 0; t < k; t++) {
                const float *const bt = b + (size_t)t * m + j;
                const VF b0 = VF_LOAD(bt), b1 = VF_LOAD(bt + VW);
                VF v;
                v = VF_SET1(a0[t]); s00 = VF_ADD(VF_MUL(v, b0), s00); s01 = VF_ADD(VF_MUL(v, b1), s01);
                v = VF_SET1(a1[t]); s10 = VF_ADD(VF_MUL(v, b0), s10); s11 = VF_ADD(VF_MUL(v, b1), s11);
                v = VF_SET1(a2[t]); s20 = VF_ADD(VF_MUL(v, b0), s20); s21 = VF_ADD(VF_MUL(v, b1), s21);
                v = VF_SET1(a3[t]); s30 = VF_ADD(VF_MUL(v, b0), s30); s31 = VF_ADD(VF_MUL(v, b1), s31);
            }
            VF_STORE(o0 + j, s00); VF_STORE(o0 + j + VW, s01);
            VF_STORE(o1 + j, s10); VF_STORE(o1 + j + VW, s11);
            VF_STORE(o2 + j, s20); VF_STORE(o2 + j + VW, s21);
            VF_STORE(o3 + j, s30); VF_STORE(o3 + j + VW, s31);
        }
        for (; j + VW <= m; j += VW) {
            VF s0 = zero, s1 = zero, s2 = zero, s3 = zero;
            for (int t = 0; t < k; t++) {
                const VF b0 = VF_LOAD(b + (size_t)t * m + j);
                s0 = VF_ADD(VF_MUL(VF_SET1(a0[t]), b0), s0);
                s1 = VF_ADD(VF_MUL(VF_SET1(a1[t]), b0), s1);
                s2 = VF_ADD(VF_MUL(VF_SET1(a2[t]), b0), s2);
                s3 = VF_ADD(VF_MUL(VF_SET1(a3[t]), b0), s3);
            }
            VF_STORE(o0 + j, s0); VF_STORE(o1 + j, s1); VF_STORE(o2 + j, s2); VF_STORE(o3 + j, s3);
        }
        for (; j < m; j++) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int t = 0; t < k; t++) {
                const float bt = b[(size_t)t * m + j];
                s0 = a0[t] * bt + s0; s1 = a1[t] * bt + s1; s2 = a2[t] * bt + s2; s3 = a3[t] * bt + s3;
            }
            o0[j] = s0; o1[j] = s1; o2[j] = s2; o3[j] = s3;
        }
    }
    for (; i < n; i++) {
        const float *const ai = a + (size_t)i * k;
        float *const oi = out + (size_t)i * m;
        int j = 0;
        for (; j + 2 * VW <= m; j += 2 * VW) {
            VF s0 = zero, s1 = zero;
            for (int t = 0; t < k; t++) {
                const float *const bt = b + (size_t)t * m + j;
                const VF v = VF_SET1(ai[t]);
                s0 = VF_ADD(VF_MUL(v, VF_LOAD(bt)), s0);
                s1 = VF_ADD(VF_MUL(v, VF_LOAD(bt + VW)), s1);
            }
            VF_STORE(oi + j, s0); VF_STORE(oi + j + VW, s1);
        }
        for (; j + VW <= m; j += VW) {
            VF s0 = zero;
            for (int t = 0; t < k; t++) s0 = VF_ADD(VF_MUL(VF_SET1(ai[t]), VF_LOAD(b + (size_t)t * m + j)), s0);
            VF_STORE(oi + j, s0);
        }
        for (; j < m; j++) {
            float s0 = 0.0f;
            for (int t = 0; t < k; t++) s0 = ai[t] * b[(size_t)t * m + j] + s0;
            oi[j] = s0;
        }
    }
}

/* Elementwise add (0), sub (1), mul (2) with numpy broadcasting; exact float ops. */
#define VBIN_LOOP(OP_V, OP_S, N) \
    do { \
        size_t j_ = 0; \
        if (an == 1) { \
            const float u_ = pa[0]; const VF vu_ = VF_SET1(u_); \
            for (; j_ + VW <= (N); j_ += VW) VF_STORE(po + j_, OP_V(vu_, VF_LOAD(pb + j_))); \
            for (; j_ < (N); j_++) po[j_] = u_ OP_S pb[j_]; \
        } else if (bn == 1) { \
            const float v_ = pb[0]; const VF vv_ = VF_SET1(v_); \
            for (; j_ + VW <= (N); j_ += VW) VF_STORE(po + j_, OP_V(VF_LOAD(pa + j_), vv_)); \
            for (; j_ < (N); j_++) po[j_] = pa[j_] OP_S v_; \
        } else { \
            for (; j_ + VW <= (N); j_ += VW) VF_STORE(po + j_, OP_V(VF_LOAD(pa + j_), VF_LOAD(pb + j_))); \
            for (; j_ < (N); j_++) po[j_] = pa[j_] OP_S pb[j_]; \
        } \
    } while (0)

VEC_TARGET static void VEC_FN(binary)(int op, const float *a, const int ad[4], const float *b, const int bd[4],
                                      float *out, const int od[4]) {
    const int same_a = ad[0] == od[0] && ad[1] == od[1] && ad[2] == od[2] && ad[3] == od[3];
    const int same_b = bd[0] == od[0] && bd[1] == od[1] && bd[2] == od[2] && bd[3] == od[3];
    const int scalar_a = ad[0] == 1 && ad[1] == 1 && ad[2] == 1 && ad[3] == 1;
    const int scalar_b = bd[0] == 1 && bd[1] == 1 && bd[2] == 1 && bd[3] == 1;
    if ((same_a || scalar_a) && (same_b || scalar_b) && !(scalar_a && scalar_b)) {
        const size_t total = (size_t)od[0] * od[1] * od[2] * od[3];
        const int an = scalar_a ? 1 : 0, bn = scalar_b ? 1 : 0;
        const float *pa = a, *pb = b;
        float *po = out;
        if (op == 0) VBIN_LOOP(VF_ADD, +, total);
        else if (op == 1) VBIN_LOOP(VF_SUB, -, total);
        else VBIN_LOOP(VF_MUL, *, total);
        return;
    }
    const size_t n = (size_t)od[3];
    const int an = ad[3], bn = bd[3];
    const size_t as2 = (size_t)ad[3], as1 = as2 * ad[2], as0 = as1 * ad[1];
    const size_t bs2 = (size_t)bd[3], bs1 = bs2 * bd[2], bs0 = bs1 * bd[1];
    float *po = out;
    for (int i0 = 0; i0 < od[0]; i0++) {
        for (int i1 = 0; i1 < od[1]; i1++) {
            for (int i2 = 0; i2 < od[2]; i2++, po += n) {
                const float *pa = a + (ad[0] == 1 ? 0 : i0) * as0 + (ad[1] == 1 ? 0 : i1) * as1 + (ad[2] == 1 ? 0 : i2) * as2;
                const float *pb = b + (bd[0] == 1 ? 0 : i0) * bs0 + (bd[1] == 1 ? 0 : i1) * bs1 + (bd[2] == 1 ? 0 : i2) * bs2;
                if (an == 1 && bn == 1 && n != 1) {
                    const float u = pa[0], v = pb[0];
                    const float r = op == 0 ? u + v : op == 1 ? u - v : u * v;
                    for (size_t j = 0; j < n; j++) po[j] = r;
                } else if (op == 0) VBIN_LOOP(VF_ADD, +, n);
                else if (op == 1) VBIN_LOOP(VF_SUB, -, n);
                else VBIN_LOOP(VF_MUL, *, n);
            }
        }
    }
}
#undef VBIN_LOOP

/* out[j] += a * x[j] */
VEC_TARGET static void VEC_FN(axpy)(float *out, const float *x, float a, int n) {
    const VF va = VF_SET1(a);
    int j = 0;
    for (; j + VW <= n; j += VW) VF_STORE(out + j, VF_ADD(VF_MUL(va, VF_LOAD(x + j)), VF_LOAD(out + j)));
    for (; j < n; j++) out[j] = a * x[j] + out[j];
}

#undef VEXPF_PAIR
#undef VEXPF_NEG_PAIR
#undef VLOGF_GE1_PAIR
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
#undef VF_DIV
#undef VF_MINC
#undef VF_MAXC
#undef VF_LT
#undef VF_GT
#undef VF_EQ
#undef VF_AND
#undef VF_OR
#undef VF_SEL
#undef VF_NEG
#undef VI_TRUNC
#undef VF_FROM_I
#undef VI_SET1
#undef VI_LOAD
#undef VI_ADD
#undef VI_SUB
#undef VI_AND
#undef VI_ANDNOT
#undef VI_OR
#undef VI_GT
#undef VI_SRA
#undef VI_SRL
#undef VI_SLL
#undef VI_STORE_U8
#undef VF_BITS
#undef VI_BITS
