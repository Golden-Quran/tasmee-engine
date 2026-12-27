/*
 * Audio utilities: streaming windowed-sinc resampler, PCM16 encoding, and RIFF/WAVE helpers.
 * Pure C11 with libc and libm only; no global state.
 */
#include "tasmee.h"
#include "tsm_math.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const double TSM_PI = 3.14159265358979323846;

/* ---- streaming resampler --------------------------------------------------------------- */

enum {
    /* Zero crossings of the sinc on each side: >80 dB stopband with a Blackman window. */
    RESAMPLE_ZEROS = 16,
    /* Polyphase table cap when two rates share no small ratio; phase error stays below 16 bits. */
    RESAMPLE_MAX_PHASES = 1024,
    /* Guard against absurd ratios that would allocate huge kernels. */
    RESAMPLE_MAX_HALF = 16384,
};

struct tsm_resampler {
    int from_rate, to_rate;
    int num, den;
    int half, taps, phases;
    float *table;           /* phases * taps, NULL when from_rate == to_rate */
    float *buf;             /* queued input samples */
    size_t len, cap, at;
    uint64_t rem;           /* fractional input phase in [0, den) */
};

static int gcd_int(int a, int b) {
    while (b != 0) {
        const int t = a % b;
        a = b;
        b = t;
    }
    return a;
}

tsm_resampler *tsm_resampler_new(int from_rate, int to_rate) {
    if (from_rate <= 0 || to_rate <= 0) return NULL;
    tsm_resampler *r = (tsm_resampler *)calloc(1, sizeof *r);
    if (!r) return NULL;
    r->from_rate = from_rate;
    r->to_rate = to_rate;
    const int g = gcd_int(from_rate, to_rate);
    r->num = from_rate / g;
    r->den = to_rate / g;
    if (from_rate == to_rate) return r;

    /* Cut a little under the lower Nyquist, in cycles per input sample. */
    const double min_rate = from_rate < to_rate ? (double)from_rate : (double)to_rate;
    const double cutoff = 0.46 * min_rate / (double)from_rate;
    const double h = ceil((double)RESAMPLE_ZEROS / (2.0 * cutoff));
    if (!(h >= 1.0) || h > (double)RESAMPLE_MAX_HALF) {
        free(r);
        return NULL;
    }
    r->half = (int)h;
    r->taps = 2 * r->half;
    r->phases = r->den < RESAMPLE_MAX_PHASES ? r->den : RESAMPLE_MAX_PHASES;

    const size_t table_n = (size_t)r->phases * (size_t)r->taps;
    r->table = (float *)malloc(table_n * sizeof(float));
    const size_t init_cap = (size_t)r->taps * 2;
    r->buf = (float *)calloc(init_cap, sizeof(float));
    if (!r->table || !r->buf) {
        tsm_resampler_free(r);
        return NULL;
    }
    r->cap = init_cap;

    for (int p = 0; p < r->phases; p++) {
        const double frac = (double)p / (double)r->phases;
        double sum = 0.0;
        float *row = r->table + (size_t)p * (size_t)r->taps;
        for (int j = 0; j < r->taps; j++) {
            const double x = (double)(j - r->half + 1) - frac;
            const double t = 2.0 * TSM_PI * cutoff * x;
            const double sinc = fabs(t) < 1e-12 ? 1.0 : sin(t) / t;
            const double w = x / (double)r->half;
            const double win = fabs(w) >= 1.0
                ? 0.0
                : 0.42 + 0.5 * cos(TSM_PI * w) + 0.08 * cos(2.0 * TSM_PI * w);
            const double v = 2.0 * cutoff * sinc * win;
            row[j] = (float)v;
            sum += v;
        }
        if (sum != 0.0) {
            const double inv = 1.0 / sum;
            for (int j = 0; j < r->taps; j++) row[j] = (float)((double)row[j] * inv);
        }
    }

    /* Leading silence aligns output sample 0 with input sample 0 (zero group delay). */
    r->len = (size_t)(r->half - 1);
    return r;
}

void tsm_resampler_free(tsm_resampler *r) {
    if (!r) return;
    free(r->table);
    free(r->buf);
    free(r);
}

void tsm_resampler_reset(tsm_resampler *r) {
    if (!r) return;
    r->at = 0;
    r->rem = 0;
    if (r->from_rate == r->to_rate) {
        r->len = 0;
        return;
    }
    r->len = (size_t)(r->half - 1);
    if (r->len > 0) memset(r->buf, 0, r->len * sizeof(float));
}

size_t tsm_resampler_out_max(const tsm_resampler *r, size_t in_n) {
    if (!r) return 0;
    const size_t queued = r->len - r->at;
    if (in_n > SIZE_MAX - queued) return 0;
    const size_t total = queued + in_n;
    if (r->from_rate == r->to_rate) return total;
    if (total < (size_t)r->taps) return 0;
    const uint64_t avail = (uint64_t)(total - (size_t)r->taps);
    const uint64_t den = (uint64_t)r->den;
    const uint64_t num = (uint64_t)r->num;
    if (avail + 1 > UINT64_MAX / den) return SIZE_MAX;
    const uint64_t count = ((avail + 1) * den - 1 - r->rem) / num + 1;
    return count > (uint64_t)SIZE_MAX ? SIZE_MAX : (size_t)count;
}

size_t tsm_resampler_flush_max(const tsm_resampler *r) {
    if (!r) return 0;
    if (r->from_rate == r->to_rate) return r->len - r->at;
    return tsm_resampler_out_max(r, (size_t)r->half);
}

static bool reserve_buf(tsm_resampler *r, size_t extra) {
    if (r->at > 0) {
        const size_t left = r->len - r->at;
        if (left > 0) memmove(r->buf, r->buf + r->at, left * sizeof(float));
        r->len = left;
        r->at = 0;
    }
    if (extra <= r->cap - r->len) return true;
    if (extra > SIZE_MAX / sizeof(float) - r->len) return false;
    const size_t need = r->len + extra;
    size_t cap = r->cap ? r->cap : 256;
    while (cap < need) {
        if (cap > (SIZE_MAX / sizeof(float)) / 2) {
            cap = need;
            break;
        }
        cap *= 2;
    }
    float *next = (float *)realloc(r->buf, cap * sizeof(float));
    if (!next) return false;
    r->buf = next;
    r->cap = cap;
    return true;
}

size_t tsm_resampler_process(tsm_resampler *r, const float *in, size_t in_n, float *out, size_t out_cap) {
    if (!r) return 0;
    if (r->from_rate == r->to_rate) {
        if (r->len == r->at && in_n <= out_cap) {
            if (in_n > 0 && in && out) memcpy(out, in, in_n * sizeof(float));
            return in_n;
        }
        if (in_n > 0 && in) {
            if (!reserve_buf(r, in_n)) return 0;
            memcpy(r->buf + r->len, in, in_n * sizeof(float));
            r->len += in_n;
        }
        const size_t avail = r->len - r->at;
        const size_t take = avail < out_cap ? avail : out_cap;
        if (take > 0 && out) memcpy(out, r->buf + r->at, take * sizeof(float));
        r->at += take;
        if (r->at == r->len) r->at = r->len = 0;
        return take;
    }

    if (in_n > 0 && in) {
        if (!reserve_buf(r, in_n)) return 0;
        memcpy(r->buf + r->len, in, in_n * sizeof(float));
        r->len += in_n;
    }

    size_t written = 0;
    const size_t taps = (size_t)r->taps;
    const uint64_t num = (uint64_t)r->num;
    const uint64_t den = (uint64_t)r->den;
    const uint64_t phases = (uint64_t)r->phases;
    while (written < out_cap && out && r->at + taps <= r->len) {
        const size_t p = den == phases ? (size_t)r->rem : (size_t)((r->rem * phases) / den);
        const float *src = r->buf + r->at;
        const float *w = r->table + p * taps;
        float v = 0.0f;
        for (size_t j = 0; j < taps; j++) v += src[j] * w[j];
        out[written++] = v;
        const uint64_t next = r->rem + num;
        r->at += (size_t)(next / den);
        r->rem = next % den;
    }
    if (r->at > 0) {
        const size_t left = r->len - r->at;
        if (left > 0) memmove(r->buf, r->buf + r->at, left * sizeof(float));
        r->len = left;
        r->at = 0;
    }
    return written;
}

size_t tsm_resampler_flush(tsm_resampler *r, float *out, size_t out_cap) {
    if (!r) return 0;
    if (r->from_rate == r->to_rate) return tsm_resampler_process(r, NULL, 0, out, out_cap);
    if (!reserve_buf(r, (size_t)r->half)) return 0;
    memset(r->buf + r->len, 0, (size_t)r->half * sizeof(float));
    r->len += (size_t)r->half;
    return tsm_resampler_process(r, NULL, 0, out, out_cap);
}

/* ---- PCM16 & WAV helpers --------------------------------------------------------------- */

static int16_t float_to_s16(float x) {
    if (!(x == x)) return 0;
    if (x > 1.0f) x = 1.0f;
    else if (x < -1.0f) x = -1.0f;
    return (int16_t)(int)(x * 32767.0f);
}

void tsm_float_to_pcm16(const float *in, size_t n, int16_t *out) {
    if (!in || !out) return;
    for (size_t i = 0; i < n; i++) out[i] = float_to_s16(in[i]);
}

void tsm_float_to_pcm16_le(const float *in, size_t n, uint8_t *out) {
    if (!in || !out) return;
    for (size_t i = 0; i < n; i++) {
        const uint16_t u = (uint16_t)float_to_s16(in[i]);
        out[2 * i] = (uint8_t)(u & 0xFFu);
        out[2 * i + 1] = (uint8_t)(u >> 8);
    }
}

static uint16_t get_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t get_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void put_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)(v >> 8);
}

static void put_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)(v >> 24);
}

void tsm_wav_header(uint8_t header[44], int sample_rate, uint32_t data_bytes) {
    if (!header) return;
    const uint32_t rate = sample_rate > 0 ? (uint32_t)sample_rate : 16000u;
    const uint32_t riff_size = data_bytes <= UINT32_MAX - 36u ? 36u + data_bytes : UINT32_MAX;
    memcpy(header + 0, "RIFF", 4);
    put_u32(header + 4, riff_size);
    memcpy(header + 8, "WAVE", 4);
    memcpy(header + 12, "fmt ", 4);
    put_u32(header + 16, 16u);
    put_u16(header + 20, 1u);               /* PCM */
    put_u16(header + 22, 1u);               /* mono */
    put_u32(header + 24, rate);
    put_u32(header + 28, rate * 2u);        /* byte rate */
    put_u16(header + 32, 2u);               /* block align */
    put_u16(header + 34, 16u);              /* bits per sample */
    memcpy(header + 36, "data", 4);
    put_u32(header + 40, data_bytes);
}

bool tsm_wav_parse(const uint8_t *data, size_t bytes, int *sample_rate, int *channels, int *bits,
                   size_t *data_offset, size_t *data_bytes) {
    if (!data || bytes < 12 || memcmp(data, "RIFF", 4) != 0 || memcmp(data + 8, "WAVE", 4) != 0)
        return false;
    bool have_fmt = false, have_data = false;
    int sr = 0, ch = 0, bps = 0;
    size_t off = 0, dbytes = 0;
    size_t at = 12;
    while (at + 8 <= bytes) {
        const uint32_t len = get_u32(data + at + 4);
        const size_t body_off = at + 8;
        const size_t avail = bytes - body_off;
        if (memcmp(data + at, "fmt ", 4) == 0 && len >= 16 && avail >= 16) {
            const uint8_t *body = data + body_off;
            const uint16_t format = get_u16(body);
            const uint16_t c = get_u16(body + 2);
            const uint32_t r = get_u32(body + 4);
            const uint16_t b = get_u16(body + 14);
            if (format == 1 && c > 0 && r > 0 && r <= (uint32_t)INT_MAX && b > 0) {
                sr = (int)r;
                ch = (int)c;
                bps = (int)b;
                have_fmt = true;
            }
        } else if (memcmp(data + at, "data", 4) == 0) {
            off = body_off;
            dbytes = (size_t)len <= avail ? (size_t)len : avail;
            have_data = true;
            if (have_fmt) break;
        }
        const size_t pad = (size_t)(len & 1u);
        if ((size_t)len > avail || pad > avail - (size_t)len) break;
        at = body_off + (size_t)len + pad;
    }
    if (!have_fmt || !have_data) return false;
    if (sample_rate) *sample_rate = sr;
    if (channels) *channels = ch;
    if (bits) *bits = bps;
    if (data_offset) *data_offset = off;
    if (data_bytes) *data_bytes = dbytes;
    return true;
}
