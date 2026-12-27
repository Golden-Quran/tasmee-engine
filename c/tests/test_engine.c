/*
 * The recognition half. Run from the repository root (it reads the shipped model):
 *
 *   1. TasmeeStreamingPolicyTest, ported, and the silent-mic watchdog through the engine.
 *   2. Determinism: a fixed synthetic signal must give the same feature and log-probability
 *      bits on every platform, at every kernel level the CPU runs. The expected hashes were
 *      taken on macOS arm64 and on Linux x86-64; CI repeats them on Linux, macOS, Windows and
 *      in WebAssembly.
 *   3. The take rules on that signal: partials grow, a final follows quiet, nothing is lost.
 *   4. A damaged model file must fail to load or run without touching memory it does not
 *      own (run this under TASMEE_SANITIZE to make that a real check).
 *
 * Accuracy on recitation is not measured here: there is no audio in the repository. See
 * tools/compare_engines.py and c/tools/tsm_listen.c.
 */
#include "tsm_fbank.h"
#include "tsm_grader.h"
#include "tsm_kernels.h"
#include "tsm_math.h"
#include "tsm_recognizer.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* One set of bits per arithmetic (tsm_math.h): the same on every CPU of a family or the
 * engine is not deterministic. Fused: from macOS arm64. Plain: from x86-64. The take rules
 * give the same events either way (with wasl-e30 they did not: the audio is a buzz the model
 * is nearly undecided on, and a last-bit difference can tip it to another take). */
#if TSM_FUSED
#define EXPECTED_FEATURES 0xd35c4f42d92fe508ull
#define EXPECTED_LOG_PROBS 0xd813700093ed9e37ull
#else
#define EXPECTED_FEATURES 0xc9aaa52918212345ull
#define EXPECTED_LOG_PROBS 0x9ab946314536b4daull
#endif
#define EXPECTED_PARTIALS 1
#define EXPECTED_FINALS 2
#define EXPECTED_TRACE 0x3616569b23b024e6ull
#define EXPECTED_DAMAGED_LOADS 237
/* Chunks of the opening said twice in test_quiet_opening and test_held_voice. */
#define OPENING_REPEAT 5

#define MODEL_PATH "Sources/TasmeeEngine/Model/tasmee/model.tsm"

static int failures = 0, checks = 0;

#define CHECK(cond) \
    do { \
        checks++; \
        if (!(cond)) { \
            failures++; \
            if (failures <= 20) fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        } \
    } while (0)

static uint64_t fnv(uint64_t h, const void *data, size_t bytes) {
    const unsigned char *p = data;
    for (size_t i = 0; i < bytes; i++) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

/* Seconds of a made-up voice: bursts of a few harmonics under an envelope, with pauses.
 * Integer arithmetic only, so the samples are the same everywhere. */
static float *voice(size_t n) {
    float *pcm = malloc(sizeof(float) * n);
    uint32_t lcg = 12345;
    for (size_t i = 0; i < n; i++) {
        const size_t t = i % 48000;                       /* 3 s: 2 s of sound, 1 s of near-silence */
        int v = 0;
        if (t < 32000) {
            const int pitch = 90 + (int)((i / 4000) % 7) * 11;       /* samples per period */
            for (int h = 1; h <= 5; h++) {
                const int phase = (int)((i * (size_t)h) % (size_t)pitch);
                const int tri = phase * 2 < pitch ? phase * 4 - pitch : 3 * pitch - phase * 4;   /* -pitch..pitch */
                v += tri * 6000 / (pitch * h);
            }
            const int env = (int)(t % 4000) < 400 ? (int)(t % 4000) : 400;   /* a click-free onset every 250 ms */
            v = v * env / 400;
        }
        lcg = lcg * 1664525u + 1013904223u;
        v += (int)(lcg >> 24) - 128;                      /* room noise, about -48 dBFS */
        pcm[i] = (float)v / 32768.0f;
    }
    return pcm;
}

static void test_policy(void) {
    const int rate = 16000;
    CHECK(!tsm_policy_report_due(79999, 0, rate));
    CHECK(tsm_policy_report_due(80000, 0, rate));
    CHECK(!tsm_policy_report_due(150000, 80000, rate));
    CHECK(tsm_policy_mic_looks_silent(0.004f));
    CHECK(!tsm_policy_mic_looks_silent(0.005f));
    CHECK(!tsm_policy_silent_long_enough(159999, rate));
    CHECK(tsm_policy_silent_long_enough(160000, rate));
    CHECK(tsm_policy_chunk_samples(16000) == 1600);
    CHECK(tsm_policy_chunk_samples(48000) == 4800);
    float out[4] = {9, 9, 9, 9};
    const int16_t in[4] = {16384, -32768, 0, 1}, ones[4] = {1, 1, 1, 1};
    tsm_policy_pcm16_to_float(in, 2, out);
    CHECK(out[0] == 0.5f && out[1] == -1.0f && out[2] == 9.0f && out[3] == 9.0f);
    tsm_policy_pcm16_to_float(ones, -3, out);              /* a failed read leaves the buffer alone */
    CHECK(out[0] == 0.5f && out[1] == -1.0f && out[2] == 9.0f && out[3] == 9.0f);
}

/* Chunks fed until the engine says mic-silent, or -1. `loud` puts one sample of that size in
 * the first chunk. `earlier` chunks of an earlier microphone session come first: loud ones
 * when `loud` is, closed with tsm_engine_end, and not counted. */
static int silent_after_source(const tsm_model *m, float loud, int earlier) {
    tsm_engine *e = tsm_engine_new(m);
    float chunk[1600] = {0};
    int at = -1;
    tsm_event ev;
    for (int i = 0; i < earlier; i++) {
        chunk[0] = loud;
        tsm_engine_feed(e, chunk, 1600);
        while (tsm_engine_poll(e, &ev)) CHECK(ev.kind != TSM_EVENT_ERROR);
    }
    if (earlier) tsm_engine_end(e);
    loud = earlier ? 0.0f : loud;
    for (int i = 1; i <= 160 && at < 0; i++) {
        chunk[0] = i == 1 ? loud : 0.0f;
        tsm_engine_feed(e, chunk, 1600);
        while (tsm_engine_poll(e, &ev)) if (ev.kind == TSM_EVENT_ERROR && !strcmp(ev.reason, "mic-silent")) at = i;
    }
    tsm_engine_free(e);
    return at;
}

static int silent_after(const tsm_model *m, float loud) { return silent_after_source(m, loud, 0); }

static void test_watchdog(const tsm_model *m) {
    CHECK(silent_after(m, 0.0f) == 100);                   /* the report at 10 s, not the one at 5 s */
    CHECK(silent_after(m, 0.004f) == 100);
    CHECK(silent_after(m, 0.005f) == -1);                  /* one sound ever heard disarms it */
    /* The count is one microphone session's: six quiet seconds of an earlier one are not this
     * one's, and a voice heard in an earlier one does not vouch for this one. */
    CHECK(silent_after_source(m, 0.0f, 60) == 100);
    CHECK(silent_after_source(m, 0.5f, 60) == 100);
}

static void hashes(const tsm_model *m, const float *pcm, size_t n, int simd, uint64_t *features, uint64_t *log_probs, int *chunks) {
    size_t bytes = 0;
    const void *tables = tsm_model_frontend(m, &bytes);
    tsm_fbank *fb = tsm_fbank_new(tables, bytes);
    tsm_state *st = tsm_state_new(m);
    tsm_state_set_simd(st, simd);
    const int frames = tsm_model_chunk_frames(m), shift = tsm_model_chunk_shift(m), dim = tsm_model_feature_dim(m);
    float *chunk = malloc(sizeof(float) * (size_t)frames * (size_t)dim);
    /* Uneven pieces: how the audio arrives must not matter. */
    for (size_t at = 0, step = 37; at < n; at += step, step = step * 7 % 4001 + 1) tsm_fbank_accept(fb, pcm + at, at + step > n ? n - at : step);
    tsm_fbank_finish(fb);
    *features = *log_probs = 14695981039346656037ull;
    *chunks = 0;
    for (int i = 0; i < tsm_fbank_frames(fb); i++) *features = fnv(*features, tsm_fbank_frame(fb, i), sizeof(float) * (size_t)dim);
    for (int at = 0; at + frames < tsm_fbank_frames(fb); at += shift, (*chunks)++) {
        for (int i = 0; i < frames; i++) memcpy(chunk + (size_t)i * dim, tsm_fbank_frame(fb, at + i), sizeof(float) * (size_t)dim);
        const float *out = tsm_model_run(m, st, chunk);
        *log_probs = fnv(*log_probs, out, sizeof(float) * (size_t)tsm_model_out_frames(m) * (size_t)tsm_model_vocab(m));
    }
    free(chunk);
    tsm_state_free(st);
    tsm_fbank_free(fb);
}

static void test_determinism(const tsm_model *m, const float *pcm, size_t n) {
    uint64_t f1, l1, f0, l0;
    int c1, c0;
    const int best = tsm_k_simd_best();
    hashes(m, pcm, n, best, &f1, &l1, &c1);
    printf("features %016llx, log-probs %016llx over %d chunks (%s kernels)\n", (unsigned long long)f1,
           (unsigned long long)l1, c1, tsm_k_simd_name(best));
    /* The best kernels = every level below them (NEON alone as an older arm64 CPU runs it,
     * SSE2 as an older x86-64 one) = plain C. */
    for (int level = best - 1; level >= 0; level--) {
        hashes(m, pcm, n, level, &f0, &l0, &c0);
        CHECK(f1 == f0 && l1 == l0 && c1 == c0);
    }
    CHECK(c1 == 13);
    CHECK(f1 == EXPECTED_FEATURES);
    CHECK(l1 == EXPECTED_LOG_PROBS);
}

static void test_takes(const tsm_model *m, const float *pcm, size_t n) {
    tsm_engine *e = tsm_engine_new(m);
    tsm_buf last = {0};
    int partials = 0, finals = 0, levels = 0, errors = 0, speech = 0, open = 0;
    uint64_t trace = 14695981039346656037ull;
    tsm_event ev;
    for (size_t at = 0, ended = 0; !ended; at += 1600) {
        if (at < n) tsm_engine_feed(e, pcm + at, n - at < 1600 ? n - at : 1600);
        else { tsm_engine_end(e); ended = 1; }
        while (tsm_engine_poll(e, &ev)) {
            if (ev.kind == TSM_EVENT_PARTIAL) {
                partials++;
                open = 1;
                CHECK(!tsm_cp_eq(ev.text, ev.n, last.p, last.n));        /* only changes are posted */
                tsm_buf_set(&last, ev.text, ev.n);
            } else if (ev.kind == TSM_EVENT_FINAL) {
                finals++;
                CHECK(ev.n > 0);
                /* A final ends a take that said something; at the end of the stream that may be
                 * only what the model gave on the flush (the quiet end_take feeds it). */
                CHECK(open || ended);
                open = 0;
                last.n = 0;
            } else if (ev.kind == TSM_EVENT_LEVEL) {
                levels++;
                speech += ev.speech;
                CHECK(ev.level >= 0.0f && ev.level <= 1.0f);
            } else errors++;
            if (ev.kind != TSM_EVENT_LEVEL) {
                trace = fnv(trace, &ev.kind, sizeof ev.kind);
                /* What the model wrote: the sign that a final began in quiet is the engine's. */
                const int sign = ev.kind == TSM_EVENT_FINAL && ev.n > 0 && ev.text[0] == TSM_HEAD_HEARD;
                trace = fnv(trace, ev.text + sign, sizeof(tsm_cp) * (size_t)(ev.n - sign));
            }
        }
    }
    printf("takes: %d partials, %d finals, %d level posts (%d with speech), trace %016llx\n", partials, finals, levels, speech, (unsigned long long)trace);
    CHECK(errors == 0);
    CHECK(speech > 0 && speech < levels);                                /* the gate heard both sound and quiet */
    CHECK(partials == EXPECTED_PARTIALS && finals == EXPECTED_FINALS);
    CHECK(trace == EXPECTED_TRACE);
    tsm_buf_free(&last);
    tsm_engine_free(e);
}

/* Start with sound so the gate initially takes the voice for the noise floor.
 * At 2.8 s the decoder has just emitted text with only four blank frames after it.
 * The next model step sees the pause. Only then should the take close. */
static void test_quiet_opening(const tsm_model *m, const float *pcm) {
    tsm_engine *e = tsm_engine_new(m);
    int partials = 0, finals = 0;
    for (int i = 0; i < 34; i++) {
        /* Repeat the first 500 ms to move the pause across a model step (where it falls
         * depends on the model: 300 ms put it there for users-e29). */
        tsm_engine_feed(e, pcm + (i < OPENING_REPEAT ? i : i - OPENING_REPEAT) * 1600, 1600);
        tsm_event ev;
        while (tsm_engine_poll(e, &ev)) {
            if (ev.kind == TSM_EVENT_PARTIAL) partials++;
            if (ev.kind == TSM_EVENT_FINAL) finals++;
            CHECK(ev.kind != TSM_EVENT_ERROR);
        }
        if (i == 27) CHECK(partials > 0 && finals == 0);
    }
    CHECK(finals == 1);
    tsm_engine_free(e);
}

/* Ten seconds of voice with no pause in them. The gate's floor then holds nothing but
 * voice and takes its quietest for the room: 0.4.0 ended the take 4.7 s in, inside the
 * sound, and what was said across the cut was heard as two broken halves. The take closes
 * when the voice does. */
static void test_held_voice(const tsm_model *m, const float *pcm) {
    tsm_engine *e = tsm_engine_new(m);
    int partials = 0, finals = 0;
    for (int i = 0; i < 152; i++) {
        /* As test_quiet_opening up to its first text, half a second of pause, the sound
         * again without a break, and at last the quiet. */
        const int chunk = i < OPENING_REPEAT ? i : i < 28 ? i - OPENING_REPEAT : i < 140 ? (i - 28) % 20 : 20 + (i - 140) % 10;
        tsm_engine_feed(e, pcm + chunk * 1600, 1600);
        tsm_event ev;
        while (tsm_engine_poll(e, &ev)) {
            if (ev.kind == TSM_EVENT_PARTIAL) partials++;
            if (ev.kind == TSM_EVENT_FINAL) finals++;
            CHECK(ev.kind != TSM_EVENT_ERROR);
        }
        if (i == 139) CHECK(partials > 0 && finals == 0);
    }
    CHECK(finals == 1);
    tsm_engine_free(e);
}

static void test_damage(const char *path, const float *pcm) {
    FILE *f = fopen(path, "rb");
    fseek(f, 0, SEEK_END);
    const size_t size = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *file = malloc(size);
    CHECK(fread(file, 1, size, f) == size);
    fclose(f);

    const char *error = NULL;
    CHECK(tsm_model_from_memory(file, 0, 0, &error) == NULL && error);
    CHECK(tsm_model_from_memory(file, 255, 0, &error) == NULL);
    CHECK(tsm_model_from_memory(file, size - 1, 0, &error) == NULL);
    CHECK(tsm_model_from_memory(file, size / 2, 0, &error) == NULL);

    /* The records every kernel trusts sit before the constants: header, tensors, ops, states. */
    uint32_t header[64];
    memcpy(header, file, sizeof header);
    {   /* Two fields that agree with each other and with the output tensor, and with nothing
         * else: more rows a chunk than frames it was given. Up to 0.6.0 this loaded, and the
         * rows kept for tsm_engine_expect were written past their buffer. */
        const uint32_t rows = header[12] * header[13] / 2, two = 2;
        memcpy(file + 12 * 4, &rows, 4);
        memcpy(file + 13 * 4, &two, 4);
        CHECK(tsm_model_from_memory(file, size, 0, &error) == NULL);
        memcpy(file, header, sizeof header);
    }
    const size_t records = header[20];                     /* where the constants begin */
    uint32_t lcg = 2026;
    int loaded = 0;
    for (int i = 0; i < 400; i++) {
        lcg = lcg * 1664525u + 1013904223u;
        const size_t at = (i < 100 ? lcg % 256 : lcg % records);
        lcg = lcg * 1664525u + 1013904223u;
        const unsigned char was = file[at];
        file[at] = (unsigned char)(i % 3 ? was ^ (1u << (lcg >> 29)) : lcg >> 24);
        tsm_model *m = tsm_model_from_memory(file, size, 0, NULL);
        if (m) {
            /* It passed the checks, so running it must be safe, whatever it computes. */
            loaded++;
            tsm_recognizer *r = tsm_recognizer_new(m);
            if (r) {
                tsm_recognizer_accept(r, pcm, 16000);
                tsm_recognizer_finish(r);
                tsm_recognizer_free(r);
            }
            tsm_model_free(m);
        }
        file[at] = was;
    }
    printf("damage: %d of 400 one-byte changes still load\n", loaded);
    /* The same count wherever size_t has 32 bits: a check that multiplied two sizes there
     * let a damaged header through (one of these 400) until 0.4.7. */
    CHECK(loaded == EXPECTED_DAMAGED_LOADS);
    /* A frame count that only passes the input check if the product wraps at 32 bits. */
    memcpy(header, file, sizeof header);
    header[9] += 1u << 28;
    memcpy(file, header, sizeof header);
    CHECK(tsm_model_from_memory(file, size, 0, &error) == NULL);
    header[9] -= 1u << 28;
    memcpy(file, header, sizeof header);
    tsm_model *m = tsm_model_from_memory(file, size, 1, &error);
    CHECK(m != NULL);
    tsm_model_free(m);
    free(file);
}

/* A model used in place needs its memory at a multiple of 4, not of 8 (a slice of a mapped
 * file or of a byte buffer): the same bits from one that starts 4 past a multiple of 8. */
static void test_in_place(const char *path, const float *pcm, size_t n) {
    FILE *f = fopen(path, "rb");
    fseek(f, 0, SEEK_END);
    const size_t size = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *block = malloc(size + 16);
    unsigned char *file = block + (12 - ((uintptr_t)block & 7));           /* 4 past a multiple of 8 */
    CHECK(((uintptr_t)file & 7) == 4);
    CHECK(fread(file, 1, size, f) == size);
    fclose(f);
    const char *error = NULL;
    tsm_model *m = tsm_model_from_memory(file, size, 0, &error);
    CHECK(m != NULL);
    if (m) {
        tsm_engine *e = tsm_engine_new(m);
        CHECK(e != NULL);
        tsm_engine_free(e);
        uint64_t features, log_probs;
        int chunks;
        hashes(m, pcm, n, tsm_k_simd_best(), &features, &log_probs, &chunks);
        CHECK(features == EXPECTED_FEATURES && log_probs == EXPECTED_LOG_PROBS);
    }
    CHECK(tsm_model_from_memory(file + 1, size, 0, &error) == NULL);       /* and not at any address */
    tsm_model_free(m);
    free(block);
}

/* The test voice with steady noise under it and a microphone's offset, after `lead` samples
 * of that room alone. */
static float *noisy(const float *pcm, size_t n, float gain, float noise, float offset, size_t lead) {
    float *out = malloc(sizeof(float) * (lead + n));
    uint32_t lcg = 777;
    for (size_t i = 0; i < lead + n; i++) {
        int32_t sum = 0;                                   /* four dice: near enough a bell, in whole numbers */
        for (int k = 0; k < 4; k++) {
            lcg = lcg * 1664525u + 1013904223u;
            sum += (int32_t)(lcg >> 16) - 32768;
        }
        out[i] = (i < lead ? 0.0f : pcm[i - lead] * gain) + (float)sum * (1.0f / 37837.0f) * noise + offset;
    }
    return out;
}

/* The test voice with a second and a half between its bursts: the model is up to 1.4 s
 * behind, and a take ends only once it has decoded the quiet. `cycles` of 3.5 s. */
enum { SPACED = 56000 };
static float *spaced(const float *pcm, int cycles) {
    float *out = malloc(sizeof(float) * SPACED * (size_t)cycles);
    for (int c = 0; c < cycles; c++) {
        memcpy(out + (size_t)c * SPACED, pcm, sizeof(float) * 48000);
        memcpy(out + (size_t)c * SPACED + 48000, pcm + 32000, sizeof(float) * 8000);
    }
    return out;
}

typedef struct { int partials, finals, errors, speech, levels, heads, first_head; } heard_t;

static heard_t hear(const tsm_model *m, const float *pcm, size_t n) {
    tsm_engine *e = tsm_engine_new(m);
    heard_t h = {0};
    tsm_event ev;
    for (size_t at = 0; at < n; at += 1600) {
        tsm_engine_feed(e, pcm + at, n - at < 1600 ? n - at : 1600);
        while (tsm_engine_poll(e, &ev)) {
            if (ev.kind == TSM_EVENT_PARTIAL) h.partials++;
            else if (ev.kind == TSM_EVENT_FINAL) {
                const int head = ev.n > 0 && ev.text[0] == TSM_HEAD_HEARD;
                for (int i = 1; i < ev.n; i++) CHECK(ev.text[i] != TSM_HEAD_HEARD);     /* at the head only */
                CHECK(ev.n > head);                                                      /* never the sign alone */
                if (!h.finals) h.first_head = head;
                h.heads += head;
                h.finals++;
            } else if (ev.kind == TSM_EVENT_ERROR) h.errors++;
            else {
                h.levels++;
                h.speech += ev.speech;
                CHECK(ev.level >= 0.0f && ev.level <= 1.0f);
            }
        }
    }
    tsm_engine_free(e);
    return h;
}

/*
 * A loud room. Up to 0.6.0 the take rules asked two things of the loudness alone: a voice is
 * three times the quietest chunk of 30 s, and the voice has gone at a quarter of the loudest.
 * A room louder than a quarter of the voice then never let a take end, and one louder than a
 * third of it was no voice at all: the empty take was dropped every three seconds, inside the
 * word, and nothing was heard. A microphone's offset did the same to a quiet reader.
 */
static void test_loud_room(const tsm_model *m, const float *pcm) {
    enum { CYCLES = 6 };
    const size_t n = (size_t)SPACED * CYCLES;
    float *voice = spaced(pcm, CYCLES);

    /* The voice is at 0.13: a room at 0.04 (10 dB under it), heard alone for three seconds
     * first (two for the model to have decoded them, one to believe: tsm_gate.h). */
    float *in = noisy(voice, n, 1.0f, 0.04f, 0.0f, 48000);
    heard_t h = hear(m, in, 48000 + n);
    printf("loud room: %d partials, %d finals, %d of %d level posts with speech\n", h.partials, h.finals, h.speech, h.levels);
    CHECK(h.errors == 0 && h.finals >= 3);                 /* the takes end in the pauses (0.6.0: none did) */
    free(in);

    /* A room as loud as half the voice (5 dB under it), four seconds of it first. */
    in = noisy(voice, n, 1.0f, 0.07f, 0.0f, 64000);
    h = hear(m, in, 64000 + n);
    printf("louder room: %d partials, %d finals\n", h.partials, h.finals);
    CHECK(h.errors == 0 && h.partials > 0 && h.finals >= 3);   /* 0.6.0: not one partial */
    free(in);

    /* A quiet reader (a fifth of the voice) into a microphone with an offset twice as large. */
    in = noisy(voice, n, 0.2f, 0.0f, 0.05f, 0);
    h = hear(m, in, n);
    printf("offset: %d partials, %d finals, %d of %d level posts with speech\n", h.partials, h.finals, h.speech, h.levels);
    CHECK(h.errors == 0 && h.partials > 0 && h.speech > 0 && h.speech < h.levels);     /* 0.6.0: nothing, no speech */
    free(in);
    free(voice);
}

/* A sample that is no number is a zero: without that, one NaN stays in the model's state and
 * in the level for the rest of the take. */
/*
 * TSM_HEAD_HEARD: a final says whether its take began in quiet. The model writes nothing for
 * the first sound of a stream that begins on the voice, and the grader holds a first word
 * that lacks its وَ or فَ against the reciter only where the engine says it would have been heard.
 */
static void test_head(const tsm_model *m, const float *pcm) {
    enum { CYCLES = 3 };
    const size_t n = (size_t)SPACED * CYCLES;
    float *voice = spaced(pcm, CYCLES);

    /* The stream begins on the voice: the first final has no sign. The takes after it begin
     * in the pauses, and have. */
    heard_t h = hear(m, voice, n);
    printf("head, on the voice: %d finals, %d began in quiet, the first %d\n", h.finals, h.heads, h.first_head);
    CHECK(h.errors == 0 && h.finals >= 2 && !h.first_head && h.heads == h.finals - 1);

    /* A second of the room first: every final has it. */
    float *in = noisy(voice, n, 1.0f, 0.001f, 0.0f, 16000);
    h = hear(m, in, 16000 + n);
    printf("head, after quiet: %d finals, %d began in quiet\n", h.finals, h.heads);
    CHECK(h.errors == 0 && h.finals >= 2 && h.heads == h.finals);
    free(in);

    /* A tenth of a second is not quiet enough to start from. */
    in = noisy(voice, n, 1.0f, 0.001f, 0.0f, 1600);
    h = hear(m, in, 1600 + n);
    CHECK(h.errors == 0 && h.finals >= 2 && !h.first_head);
    free(in);
    free(voice);
}

static void test_not_a_number(const tsm_model *m, const float *pcm, size_t n) {
    float *in = malloc(sizeof(float) * n);
    memcpy(in, pcm, sizeof(float) * n);
    const heard_t clean = hear(m, in, n);
    const uint32_t nan_bits = 0x7fc00000u, inf_bits = 0xff800000u;
    memcpy(&in[16000 + 37], &nan_bits, sizeof(float));     /* inside the first second of quiet... */
    memcpy(&in[16000 + 38], &inf_bits, sizeof(float));
    for (size_t i = 0; i < 4; i++) in[16000 + 33 + i] = 0.0f;
    const heard_t h = hear(m, in, n);
    CHECK(h.errors == 0 && h.partials == clean.partials && h.finals == clean.finals);
    free(in);
}

/* A read that returned nothing is not a chunk of silence: the gate and the reports do not move. */
static void test_empty_feed(const tsm_model *m) {
    tsm_engine *e = tsm_engine_new(m);
    tsm_event ev;
    for (int i = 0; i < 300; i++) {
        tsm_engine_feed(e, NULL, 0);
        tsm_engine_feed_pcm16(e, NULL, 0);
        CHECK(!tsm_engine_poll(e, &ev));
    }
    tsm_engine_free(e);
}

/* Exercise complete tiles, row and column remainders, and a partial input vector. */
static void test_qmatmul_tiles(void) {
    enum { M = 19, K = 33, R = 9 };
    uint8_t q[R * K];
    int8_t w[M * K];
    int32_t sums[M];
    float bias[M], expected[R * M], actual[R * M];
    for (int i = 0; i < R * K; i++) q[i] = (uint8_t)(73 * i + 9);
    for (int i = 0; i < M * K; i++) w[i] = (int8_t)((31 * i % 255) - 127);
    for (int k = K - 1; k <= K; k++) {
        for (int j = 0; j < M; j++) {
            sums[j] = 0;
            for (int i = 0; i < k; i++) sums[j] += w[j * k + i];
            bias[j] = (float)j * 0.03f;
        }
        for (int rows = 3; rows <= R; rows++) {
            for (int b = 0; b <= 1; b++) {
                const float *add = b ? bias : NULL;
                tsm_k_qmatmul(q, rows, k, w, sums, add, M, 103, 0.007f, expected, 0);
                memset(actual, 0, sizeof(actual));
                tsm_k_qmatmul(q, rows, k, w, sums, add, M, 103, 0.007f, actual, tsm_k_simd_best());
                CHECK(!memcmp(expected, actual, rows * M * sizeof(float)));
            }
        }
    }
}

/* Adopting a malloc'd model buffer uses it in place with no extra copy and frees it on error too. */
static void test_adopt(const char *path, const float *pcm, size_t n) {
    const char *err = NULL;
    CHECK(tsm_model_adopt(NULL, 0, &err) == NULL && err != NULL);
    void *bad = malloc(16);
    memset(bad, 0, 16);
    CHECK(tsm_model_adopt(bad, 16, &err) == NULL && err != NULL); /* bad freed inside */

    FILE *f = fopen(path, "rb");
    CHECK(f != NULL);
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc((size_t)sz);
    CHECK(buf && fread(buf, 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);
    tsm_model *m = tsm_model_adopt(buf, (size_t)sz, &err);
    CHECK(m != NULL && err == NULL);
    if (m) {
        test_determinism(m, pcm, n);
        tsm_model_free(m);
    }
}

int main(void) {
    test_qmatmul_tiles();
    const char *error = NULL;
    tsm_model *m = tsm_model_load(MODEL_PATH, &error);
    if (!m) { fprintf(stderr, "%s: %s (run from the repository root)\n", MODEL_PATH, error); return 1; }
    const size_t n = 9 * 16000;
    float *pcm = voice(n);
    CHECK(!strcmp(tsm_version(), TSM_VERSION));
    CHECK(!strcmp(tsm_kernels(), tsm_k_simd_name(tsm_k_simd_best())));
    {   /* The model in the repository is the one tsm_nasal.h was fitted on (tools/fit_nasal.py). */
        tsm_recognizer *r = tsm_recognizer_new(m);
        CHECK(r && tsm_recognizer_judges_nasals(r));
        CHECK(r && tsm_recognizer_judges_stops(r));        /* and tsm_qalqalah.h (tools/fit_qalqalah.py) */
        tsm_recognizer_free(r);
    }
    test_policy();
    test_watchdog(m);
    test_determinism(m, pcm, n);
    test_takes(m, pcm, n);
    test_quiet_opening(m, pcm);
    test_held_voice(m, pcm);
    test_damage(MODEL_PATH, pcm);
    test_in_place(MODEL_PATH, pcm, n);
    test_adopt(MODEL_PATH, pcm, n);
    test_empty_feed(m);
    test_loud_room(m, pcm);
    test_head(m, pcm);
    test_not_a_number(m, pcm, n);
    free(pcm);
    tsm_model_free(m);
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
