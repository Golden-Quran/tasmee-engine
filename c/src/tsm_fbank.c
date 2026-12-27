/* Streaming log-mel filterbank. See tsm_fbank.h; the structure follows kaldi-native-fbank's
 * online feature (a remainder of unconsumed samples and its offset in the stream). */
#include "tsm_fbank.h"
#include "tsm_math.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct tsm_fbank {
    /* tables, in the model file */
    uint32_t length, shift, fft, n_mel;
    float preemph, floor;
    const float *window, *weights;
    const uint32_t *mel_start, *mel_count;
    const double *cos_table, *sin_table;
    /* stream */
    float *wave;                /* samples not yet behind every future frame */
    size_t wave_len, wave_cap;
    int64_t wave_offset;        /* stream position of wave[0] */
    int finished;
    float *frames;              /* frames [first_frame, n_frames) */
    size_t frames_cap;
    int first_frame, n_frames;
    double *re, *im;            /* FFT work, fft each */
    double *trig;               /* the cos and sin tables: a copy, 8-aligned wherever the file is */
    uint16_t *reversed;         /* bit-reversal permutation */
};

tsm_fbank *tsm_fbank_new(const void *tables, size_t bytes) {
    if (!tables || bytes < 32 || ((uintptr_t)tables & 3)) return NULL;
    const uint32_t *h = (const uint32_t *)tables;
    const uint32_t rate = h[0], length = h[1], shift = h[2], fft = h[3], n_mel = h[4], n_weights = h[5];
    if (rate != 16000 || !length || !shift || shift > length || length > fft || fft > 4096 || (fft & (fft - 1)) || !n_mel || n_mel > 512 || n_weights > (1u << 20)) return NULL;
    size_t at = 32 + (size_t)length * 4 + (size_t)n_mel * 8 + (size_t)n_weights * 4;
    at = (at + 7) & ~(size_t)7;
    if (at + (size_t)fft * 8 > bytes) return NULL;
    tsm_fbank *f = (tsm_fbank *)calloc(1, sizeof *f);
    if (!f) return NULL;
    const uint8_t *p = (const uint8_t *)tables;
    f->length = length; f->shift = shift; f->fft = fft; f->n_mel = n_mel;
    memcpy(&f->preemph, p + 24, 4);
    memcpy(&f->floor, p + 28, 4);
    f->window = (const float *)(p + 32);
    f->mel_start = (const uint32_t *)(p + 32 + (size_t)length * 4);
    f->mel_count = f->mel_start + n_mel;
    f->weights = (const float *)(f->mel_count + n_mel);
    /* The file's doubles sit at a multiple of 8 in the file, which a model used in place may
     * hold at any multiple of 4: read them from a copy (fft * 8 bytes). */
    f->trig = (double *)malloc(sizeof(double) * fft);
    if (!f->trig) { free(f); return NULL; }
    memcpy(f->trig, p + at, sizeof(double) * fft);
    f->cos_table = f->trig;
    f->sin_table = f->trig + fft / 2;
    uint64_t total = 0;
    for (uint32_t b = 0; b < n_mel; b++) {
        if ((uint64_t)f->mel_start[b] + f->mel_count[b] > fft / 2) { tsm_fbank_free(f); return NULL; }
        total += f->mel_count[b];
    }
    if (total != n_weights) { tsm_fbank_free(f); return NULL; }
    f->re = (double *)malloc(sizeof(double) * fft);
    f->im = (double *)malloc(sizeof(double) * fft);
    f->reversed = (uint16_t *)malloc(sizeof(uint16_t) * fft);
    if (!f->re || !f->im || !f->reversed) { tsm_fbank_free(f); return NULL; }
    int bits = 0;
    while ((1u << bits) < fft) bits++;
    for (uint32_t i = 0; i < fft; i++) {
        uint32_t r = 0;
        for (int b = 0; b < bits; b++) r |= ((i >> b) & 1u) << (bits - 1 - b);
        f->reversed[i] = (uint16_t)r;
    }
    return f;
}

void tsm_fbank_free(tsm_fbank *f) {
    if (!f) return;
    free(f->wave);
    free(f->frames);
    free(f->re);
    free(f->im);
    free(f->reversed);
    free(f->trig);
    free(f);
}

void tsm_fbank_reset(tsm_fbank *f) {
    f->wave_len = 0;
    f->wave_offset = 0;
    f->finished = 0;
    f->first_frame = f->n_frames = 0;
}

int tsm_fbank_dim(const tsm_fbank *f) { return (int)f->n_mel; }
int tsm_fbank_frames(const tsm_fbank *f) { return f->n_frames; }

const float *tsm_fbank_frame(const tsm_fbank *f, int index) {
    return f->frames + (size_t)(index - f->first_frame) * f->n_mel;
}

void tsm_fbank_discard(tsm_fbank *f, int index) {
    if (index > f->n_frames) index = f->n_frames;
    if (index <= f->first_frame) return;
    memmove(f->frames, f->frames + (size_t)(index - f->first_frame) * f->n_mel, (size_t)(f->n_frames - index) * f->n_mel * sizeof(float));
    f->first_frame = index;
}

/* Frames are centred: frame i covers samples [i*shift + shift/2 - length/2, ... + length). */
static int64_t first_sample(const tsm_fbank *f, int64_t frame) {
    return frame * f->shift + f->shift / 2 - f->length / 2;
}

/* How many frames n samples give: all of them once the input is finished, else only those
 * that end inside the audio so far. */
static int frame_count(const tsm_fbank *f, int64_t samples) {
    int64_t n = (samples + f->shift / 2) / f->shift;
    if (f->finished) return (int)n;
    while (n > 0 && first_sample(f, n - 1) + f->length > samples) n--;
    return (int)n;
}

/* In-place radix-2 FFT of re/im (im starts at zero). */
static void fft(tsm_fbank *f) {
    const uint32_t n = f->fft;
    double *re = f->re, *im = f->im;
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t j = f->reversed[i];
        if (j > i) { const double t = re[i]; re[i] = re[j]; re[j] = t; }
    }
    uint32_t half = 1;
    if (n >= 2 && f->cos_table[0] == 1.0 && f->sin_table[0] == 0.0) {
        /* Stage 1: im is all zeros and twiddle is (1, 0), so tr = re[b], ti = 0. */
        for (uint32_t a = 0; a < n; a += 2) {
            const double ra = re[a], rb = re[a + 1];
            re[a] = ra + rb;
            re[a + 1] = ra - rb;
        }
        half = 2;
    }
    for (; half < n; half <<= 1) {
        const uint32_t step = n / (half * 2);
        for (uint32_t start = 0; start < n; start += half * 2) {
            for (uint32_t k = 0; k < half; k++) {
                const double c = f->cos_table[k * step], s = -f->sin_table[k * step];
                const uint32_t a = start + k, b = a + half;
                const double tr = re[b] * c - im[b] * s, ti = re[b] * s + im[b] * c;
                re[b] = re[a] - tr; im[b] = im[a] - ti;
                re[a] = re[a] + tr; im[a] = im[a] + ti;
            }
        }
    }
}

static void compute_frame(tsm_fbank *f, int frame, float *out) {
    const int n = (int)f->length;
    double *d = f->re;
    const int64_t start = first_sample(f, frame) - f->wave_offset;
    const int64_t have = (int64_t)f->wave_len;
    if (start >= 0 && start + n <= have) {
        const float *src = f->wave + start;
        for (int s = 0; s < n; s++) d[s] = src[s];
    } else {
        for (int s = 0; s < n; s++) {
            int64_t at = start + s;
            while (at < 0 || at >= have) at = at < 0 ? -at - 1 : 2 * have - 1 - at;     /* mirror at the ends */
            d[s] = f->wave[at];
        }
    }
    double sum = 0.0;
    for (int s = 0; s < n; s++) sum += d[s];
    const double mean = sum / n;
    for (int s = 0; s < n; s++) d[s] -= mean;
    const double pre = (double)f->preemph;
    for (int s = n - 1; s > 0; s--) d[s] -= pre * d[s - 1];
    d[0] -= pre * d[0];
    for (int s = 0; s < n; s++) d[s] *= (double)f->window[s];
    for (uint32_t s = (uint32_t)n; s < f->fft; s++) d[s] = 0.0;
    memset(f->im, 0, sizeof(double) * f->fft);
    fft(f);
    for (uint32_t k = 0; k < f->fft / 2; k++) d[k] = f->re[k] * f->re[k] + f->im[k] * f->im[k];
    const float *w = f->weights;
    for (uint32_t b = 0; b < f->n_mel; b++) {
        const double *p = d + f->mel_start[b];
        double e = 0.0;
        for (uint32_t k = 0; k < f->mel_count[b]; k++) e += p[k] * (double)w[k];
        w += f->mel_count[b];
        float v = (float)e;
        v = v < f->floor ? f->floor : v;
        out[b] = tsm_logf(v);
    }
}

static int compute(tsm_fbank *f) {
    const int64_t total = f->wave_offset + (int64_t)f->wave_len;
    const int want = f->wave_len ? frame_count(f, total) : f->n_frames;
    if (want > f->n_frames) {
        const size_t need = (size_t)(want - f->first_frame) * f->n_mel;
        if (need > f->frames_cap) {
            const size_t cap = need * 2;
            float *grown = (float *)realloc(f->frames, cap * sizeof(float));
            if (!grown) return 0;
            f->frames = grown;
            f->frames_cap = cap;
        }
        for (int i = f->n_frames; i < want; i++) compute_frame(f, i, f->frames + (size_t)(i - f->first_frame) * f->n_mel);
        f->n_frames = want;
    }
    /* Samples before the next frame's first one are done with. */
    const int64_t drop = first_sample(f, f->n_frames) - f->wave_offset;
    if (drop > 0) {
        if ((size_t)drop >= f->wave_len) {
            f->wave_offset += (int64_t)f->wave_len;
            f->wave_len = 0;
        } else {
            memmove(f->wave, f->wave + drop, (f->wave_len - (size_t)drop) * sizeof(float));
            f->wave_len -= (size_t)drop;
            f->wave_offset += drop;
        }
    }
    return 1;
}

int tsm_fbank_accept(tsm_fbank *f, const float *samples, size_t n) {
    if (f->finished || !n) return 1;
    if (f->wave_len + n > f->wave_cap) {
        /* More than a size_t of bytes (a 32-bit build given 2^29 samples at once). */
        if (n > (SIZE_MAX / sizeof(float) - f->wave_len) / 2) return 0;
        const size_t cap = (f->wave_len + n) * 2;
        float *grown = (float *)realloc(f->wave, cap * sizeof(float));
        if (!grown) return 0;
        f->wave = grown;
        f->wave_cap = cap;
    }
    memcpy(f->wave + f->wave_len, samples, n * sizeof(float));
    f->wave_len += n;
    return compute(f);
}

int tsm_fbank_finish(tsm_fbank *f) {
    if (f->finished) return 1;
    f->finished = 1;
    return compute(f);
}
