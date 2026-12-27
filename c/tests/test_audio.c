/* Tests for c/src/tsm_audio.c: streaming resampler, PCM16 encoders, and WAV header/parser. */
#include "tasmee.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double PI = 3.14159265358979323846;
static int failures = 0, checks = 0;

#define CHECK(cond) \
    do { \
        checks++; \
        if (!(cond)) { \
            failures++; \
            if (failures <= 20) fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        } \
    } while (0)

static float *make_tone(int rate, double hz, size_t n, float amp) {
    float *buf = (float *)malloc(sizeof(float) * (n ? n : 1));
    for (size_t i = 0; i < n; i++)
        buf[i] = (float)((double)amp * sin(2.0 * PI * hz * (double)i / (double)rate));
    return buf;
}

static double rms_of(const float *a, size_t from, size_t to) {
    double s = 0.0;
    for (size_t i = from; i < to; i++) s += (double)a[i] * (double)a[i];
    return sqrt(s / (double)(to - from));
}

static double db_ratio(double a, double b) {
    return 20.0 * log10(a / b + 1e-12);
}

static float *run_resample(int from_rate, int to_rate, const float *in, size_t n, size_t piece, size_t *out_n) {
    tsm_resampler *r = tsm_resampler_new(from_rate, to_rate);
    CHECK(r != NULL);
    size_t cap = (size_t)(((uint64_t)n * (uint64_t)to_rate + (uint64_t)from_rate - 1) / (uint64_t)from_rate) + 64;
    float *out = (float *)malloc(sizeof(float) * (cap ? cap : 1));
    size_t got = 0;
    for (size_t at = 0; at < n; at += piece) {
        const size_t chunk = n - at < piece ? n - at : piece;
        const size_t max_out = tsm_resampler_out_max(r, chunk);
        if (got + max_out > cap) {
            cap = got + max_out + 64;
            out = (float *)realloc(out, sizeof(float) * cap);
        }
        const size_t wrote = tsm_resampler_process(r, in + at, chunk, out + got, max_out);
        CHECK(wrote == max_out);
        got += wrote;
    }
    const size_t fmax = tsm_resampler_flush_max(r);
    if (got + fmax > cap) {
        cap = got + fmax + 64;
        out = (float *)realloc(out, sizeof(float) * cap);
    }
    const size_t fwrote = tsm_resampler_flush(r, out + got, fmax);
    CHECK(fwrote == fmax);
    got += fwrote;
    tsm_resampler_free(r);
    *out_n = got;
    return out;
}

static void test_resampler_quality(void) {
    const int rates[] = { 48000, 44100, 32000, 22050, 96000 };
    const double pass_hz[] = { 200.0, 1000.0, 3000.0, 6500.0 };
    const double stop_hz[] = { 9000.0, 10500.0 };

    for (size_t ri = 0; ri < sizeof(rates) / sizeof(rates[0]); ri++) {
        const int rate = rates[ri];
        for (size_t hi = 0; hi < sizeof(pass_hz) / sizeof(pass_hz[0]); hi++) {
            float *x = make_tone(rate, pass_hz[hi], (size_t)rate, 0.5f);
            size_t yn = 0;
            float *y = run_resample(rate, 16000, x, (size_t)rate, (size_t)rate, &yn);
            CHECK(yn == 16000);
            CHECK(fabs(db_ratio(rms_of(y, 2000, yn - 200), rms_of(x, 0, (size_t)rate))) < 0.2);
            free(x);
            free(y);
        }
        for (size_t hi = 0; hi < sizeof(stop_hz) / sizeof(stop_hz[0]); hi++) {
            if (stop_hz[hi] >= (double)rate * 0.5) continue;
            float *x = make_tone(rate, stop_hz[hi], (size_t)rate, 0.5f);
            size_t yn = 0;
            float *y = run_resample(rate, 16000, x, (size_t)rate, (size_t)rate, &yn);
            CHECK(db_ratio(rms_of(y, 2000, yn - 200), 0.5 / sqrt(2.0)) < -55.0);
            free(x);
            free(y);
        }
    }
}

static void test_resampler_timing_and_streaming(void) {
    const int rates[] = { 48000, 44100 };
    for (size_t ri = 0; ri < 2; ri++) {
        const int rate = rates[ri];
        float *x = make_tone(rate, 1000.0, (size_t)rate, 0.5f);
        size_t yn = 0, pn = 0;
        float *whole = run_resample(rate, 16000, x, (size_t)rate, (size_t)rate, &yn);
        float *pieces = run_resample(rate, 16000, x, (size_t)rate, 113, &pn);
        CHECK(yn == 16000 && pn == 16000);
        CHECK(memcmp(whole, pieces, yn * sizeof(float)) == 0);
        double worst = 0.0;
        for (size_t i = 400; i < yn - 400; i++) {
            const double err = fabs((double)whole[i] - 0.5 * sin(2.0 * PI * 1000.0 * (double)i / 16000.0));
            if (err > worst) worst = err;
        }
        CHECK(worst < 1e-5);
        free(x);
        free(whole);
        free(pieces);
    }

    /* Passthrough (16 kHz -> 16 kHz) is bit-exact across arbitrary chunks. */
    {
        const size_t n = 16137;
        float *x = make_tone(16000, 997.0, n, 0.8f);
        size_t yn = 0;
        float *y = run_resample(16000, 16000, x, n, 37, &yn);
        CHECK(yn == n && memcmp(x, y, n * sizeof(float)) == 0);
        free(x);
        free(y);
    }

    /* Upsampling 8 kHz -> 16 kHz yields exact doubled sample count. */
    {
        float *x = make_tone(8000, 440.0, 8000, 0.5f);
        size_t yn = 0;
        float *y = run_resample(8000, 16000, x, 8000, 100, &yn);
        CHECK(yn == 16000);
        free(x);
        free(y);
    }
}

static void test_resampler_edges_reset_and_drain(void) {
    CHECK(tsm_resampler_new(0, 16000) == NULL);
    CHECK(tsm_resampler_new(-48000, 16000) == NULL);
    CHECK(tsm_resampler_new(48000, 0) == NULL);
    CHECK(tsm_resampler_new(100000000, 1) == NULL);

    /* Exact ceil(size * 16000 / rate) counts and trailing sample level for boundary input sizes. */
    const int rates[] = { 44100, 48000 };
    for (size_t ri = 0; ri < 2; ri++) {
        const int rate = rates[ri];
        const size_t block = (size_t)(rate / 10);
        const size_t sizes[] = { 0, 1, 3, 63, block - 1, block, block + 63, block + 64, 2 * block + 19 };
        for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
            const size_t sz = sizes[si];
            float *in = (float *)malloc(sizeof(float) * (sz ? sz : 1));
            for (size_t i = 0; i < sz; i++) in[i] = 0.5f;
            size_t yn = 0;
            float *out = run_resample(rate, 16000, in, sz, 73, &yn);
            const size_t expected = (size_t)(((uint64_t)sz * 16000ull + (uint64_t)rate - 1) / (uint64_t)rate);
            CHECK(yn == expected);
            if (sz >= block) CHECK(out[yn - 1] > 0.25f);
            free(in);
            free(out);
        }
        /* Match TasmeeMicPcmTest per-sample 5101 Hz and 10000 Hz checks. */
        {
            const size_t n = (size_t)(2 * rate + 173);
            float *in = make_tone(rate, 5101.0, n, 0.8f);
            size_t yn = 0;
            float *out = run_resample(rate, 16000, in, n, 113, &yn);
            float *exp = make_tone(16000, 5101.0, yn, 0.8f);
            for (size_t i = 32; i + 32 < yn; i++) CHECK(fabsf(exp[i] - out[i]) < 0.002f);
            free(in); free(out); free(exp);
        }
        {
            float *in = make_tone(rate, 10000.0, (size_t)rate, 0.8f);
            size_t yn = 0;
            float *out = run_resample(rate, 16000, in, (size_t)rate, (size_t)rate, &yn);
            for (size_t i = 32; i + 32 < yn; i++) CHECK(fabsf(out[i]) < 0.001f);
            free(in); free(out);
        }
    }

    /* Reset produces identical output on a second run, and small out_cap drains cleanly. */
    {
        float *x = make_tone(48000, 440.0, 4800, 0.5f);
        tsm_resampler *r = tsm_resampler_new(48000, 16000);
        float a[2000], b[2000];
        size_t an = tsm_resampler_process(r, x, 4800, a, 2000);
        an += tsm_resampler_flush(r, a + an, 2000 - an);
        tsm_resampler_reset(r);
        size_t bn = 0;
        bn += tsm_resampler_process(r, x, 4800, b + bn, 17);
        for (;;) {
            const size_t k = tsm_resampler_process(r, NULL, 0, b + bn, 19);
            bn += k;
            if (k == 0) break;
        }
        bn += tsm_resampler_flush(r, b + bn, 7);
        for (;;) {
            const size_t k = tsm_resampler_process(r, NULL, 0, b + bn, 7);
            bn += k;
            if (k == 0) break;
        }
        CHECK(an == 1600 && bn == 1600);
        CHECK(memcmp(a, b, an * sizeof(float)) == 0);
        tsm_resampler_free(r);
        free(x);
    }
}

static void test_pcm16_and_wav(void) {
    const uint32_t nan_bits = 0x7fc00000u, pinf_bits = 0x7f800000u, ninf_bits = 0xff800000u;
    float in[7] = { 0.0f, 0.5f, -1.0f, 2.0f, -2.0f, 0.0f, 0.0f };
    memcpy(&in[5], &nan_bits, sizeof(float));
    memcpy(&in[6], &pinf_bits, sizeof(float));
    int16_t s16[7];
    uint8_t le[14];
    tsm_float_to_pcm16(in, 7, s16);
    tsm_float_to_pcm16_le(in, 7, le);
    CHECK(s16[0] == 0 && s16[1] == 16383 && s16[2] == -32767 && s16[3] == 32767 && s16[4] == -32767);
    CHECK(s16[5] == 0 && s16[6] == 32767);
    for (int i = 0; i < 7; i++) {
        const int16_t decoded = (int16_t)((uint16_t)le[2 * i] | ((uint16_t)le[2 * i + 1] << 8));
        CHECK(decoded == s16[i]);
    }
    float ninf_f;
    memcpy(&ninf_f, &ninf_bits, sizeof(float));
    int16_t ninf_s = 0;
    tsm_float_to_pcm16(&ninf_f, 1, &ninf_s);
    CHECK(ninf_s == -32767);

    /* WAV header + parse round trip. */
    uint8_t wav[44 + 14];
    tsm_wav_header(wav, 16000, 14);
    memcpy(wav + 44, le, 14);
    int sr = 0, ch = 0, bits = 0;
    size_t off = 0, dbytes = 0;
    CHECK(tsm_wav_parse(wav, sizeof(wav), &sr, &ch, &bits, &off, &dbytes));
    CHECK(sr == 16000 && ch == 1 && bits == 16 && off == 44 && dbytes == 14);

    /* WAV with an odd-sized JUNK chunk between fmt and data. */
    uint8_t junk_wav[12 + 24 + (8 + 3 + 1) + 8 + 4];
    static const uint8_t junk_chunk[12] = { 'J', 'U', 'N', 'K', 3, 0, 0, 0, 'a', 'b', 'c', 0 };
    static const uint8_t data_chunk[12] = { 'd', 'a', 't', 'a', 4, 0, 0, 0, 1, 2, 3, 4 };
    memcpy(junk_wav, wav, 36);
    memcpy(junk_wav + 36, junk_chunk, 12);
    memcpy(junk_wav + 48, data_chunk, 12);
    CHECK(tsm_wav_parse(junk_wav, sizeof(junk_wav), &sr, &ch, &bits, &off, &dbytes));
    CHECK(sr == 16000 && ch == 1 && bits == 16 && off == 56 && dbytes == 4);

    /* Corrupt / truncated buffers rejected safely. */
    CHECK(!tsm_wav_parse(NULL, 0, NULL, NULL, NULL, NULL, NULL));
    CHECK(!tsm_wav_parse(wav, 10, NULL, NULL, NULL, NULL, NULL));
    uint8_t bad[44];
    memcpy(bad, wav, 44);
    bad[0] = 'X';
    CHECK(!tsm_wav_parse(bad, 44, NULL, NULL, NULL, NULL, NULL));
    memcpy(bad, wav, 44);
    bad[20] = 3; /* IEEE float, not PCM */
    CHECK(!tsm_wav_parse(bad, 44, NULL, NULL, NULL, NULL, NULL));
}

int main(void) {
    test_resampler_quality();
    test_resampler_timing_and_streaming();
    test_resampler_edges_reset_and_drain();
    test_pcm16_and_wav();
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
