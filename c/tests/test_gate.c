/*
 * tsm_gate by itself: the voice gate's verdicts on levels made by hand. What the take rules
 * do with them is in test_engine.c (test_takes, test_held_voice, test_loud_room).
 */
#include "tsm_gate.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int failures = 0, checks = 0;
#define CHECK(cond) \
    do { \
        checks++; \
        if (!(cond)) { failures++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
    } while (0)

enum { CHUNK = 1600 };
static uint32_t lcg = 2026;

/* A chunk: noise of about `noise` rms (whole numbers of a 16-bit sample), a 250 Hz square
 * wave of `voice`, and an offset. */
static tsm_gate_verdict chunk(tsm_gate *g, float noise, float voice, float offset) {
    float pcm[CHUNK];
    for (int i = 0; i < CHUNK; i++) {
        int32_t sum = 0;
        for (int k = 0; k < 4; k++) {
            lcg = lcg * 1664525u + 1013904223u;
            sum += (int32_t)(lcg >> 16) - 32768;
        }
        pcm[i] = (float)sum * (1.0f / 37837.0f) * noise + (i / 32 % 2 ? voice : -voice) + offset;
    }
    return tsm_gate_push(g, pcm, CHUNK);
}

/* Chunks of the room alone, each told to be silent as the engine tells it. */
static tsm_gate_verdict room(tsm_gate *g, int chunks, float noise) {
    tsm_gate_verdict v = {0};
    for (int i = 0; i < chunks; i++) {
        v = chunk(g, noise, 0.0f, 0.0f);
        tsm_gate_heard(g, v.rms, true);
    }
    return v;
}

static void test_quiet_room(void) {
    tsm_gate g;
    tsm_gate_init(&g);
    tsm_gate_verdict v = room(&g, 20, 0.001f);
    CHECK(!v.speech && !v.stir);
    CHECK(v.rms > 0.0009f && v.rms < 0.0011f);             /* the high-pass leaves a level what it was */
    v = chunk(&g, 0.001f, 0.1f, 0.0f);
    CHECK(!v.speech && v.stir);                            /* one loud chunk is not yet a voice */
    v = chunk(&g, 0.001f, 0.1f, 0.0f);
    CHECK(v.speech && v.held);
    for (int i = 0; i < 3; i++) v = chunk(&g, 0.001f, 0.0f, 0.0f);
    CHECK(v.speech && !v.held);                            /* three quiet chunks: still within a word */
    v = chunk(&g, 0.001f, 0.0f, 0.0f);
    CHECK(!v.speech);                                      /* the fourth: the voice has stopped */
}

/* An offset is not sound: the level, the floor and the peak are those of the sound alone. */
static void test_offset(void) {
    tsm_gate g, plain;
    tsm_gate_init(&g);
    tsm_gate_init(&plain);
    tsm_gate_verdict v = {0}, p = {0};
    for (int i = 0; i < 20; i++) {
        lcg = 99;
        v = chunk(&g, 0.001f, 0.0f, 0.05f);
        lcg = 99;
        p = chunk(&plain, 0.001f, 0.0f, 0.0f);
        if (i) CHECK(v.rms > p.rms * 0.99f && v.rms < p.rms * 1.01f && v.peak < 0.01f);
        CHECK(!v.speech);
    }
    for (int i = 0; i < 2; i++) v = chunk(&g, 0.001f, 0.01f, 0.05f);
    CHECK(v.speech);                                       /* a voice a fifth of the offset */
    /* A constant is silence, whatever its size: the watchdog's peak sees none of it. */
    tsm_gate_init(&g);
    float pcm[CHUNK];
    for (int i = 0; i < CHUNK; i++) pcm[i] = 0.3f;
    tsm_gate_push(&g, pcm, CHUNK);                         /* the step to it is a sound, once */
    v = tsm_gate_push(&g, pcm, CHUNK);
    CHECK(v.peak < 1e-6f && v.rms < 1e-6f);
}

/* Digital silence is no room: the floor is the quietest chunk that holds any sound. */
static void test_zeros_first(void) {
    tsm_gate g;
    tsm_gate_init(&g);
    float zeros[CHUNK] = {0};
    for (int i = 0; i < 5; i++) CHECK(!tsm_gate_push(&g, zeros, CHUNK).speech);
    tsm_gate_verdict v = {0};
    for (int i = 0; i < 20; i++) v = chunk(&g, 0.01f, 0.0f, 0.0f);
    CHECK(!v.speech && !v.stir);                           /* 0.6.0: a room of 0.01 was a voice for 30 s */
    for (int i = 0; i < 2; i++) v = chunk(&g, 0.01f, 0.1f, 0.0f);
    CHECK(v.speech);
}

/* The room, once the model has said it heard nothing there. */
static void test_room(void) {
    tsm_gate g;
    tsm_gate_init(&g);
    room(&g, TSM_GATE_SETTLE + 9, 0.02f);
    CHECK(g.room_high == 0.0f);                            /* nine chunks are not yet believed */
    CHECK(!tsm_gate_faded(&g, 0.02f, 0.04f));              /* half the loudest: not a quarter */
    room(&g, 1, 0.02f);
    CHECK(g.room_low > 0.019f && g.room_high < 0.021f && g.room_low <= g.room_high);
    /* A voice as loud as the room makes chunks of 0.028; back at 0.02 it has gone. */
    CHECK(tsm_gate_faded(&g, 0.0201f, 0.028f));
    CHECK(!tsm_gate_faded(&g, 0.027f, 0.028f));
    CHECK(!tsm_gate_faded(&g, 0.02f, 0.02f));              /* nothing was ever over the room: not known */
    /* A voice held over it stays held, the room's own chunks do not. */
    tsm_gate_verdict v = {0};
    for (int i = 0; i < 12; i++) {
        v = chunk(&g, 0.02f, 0.02f, 0.0f);
        tsm_gate_heard(&g, v.rms, false);
    }
    CHECK(v.held && !v.speech);                            /* too little over the room to be called a voice */
    for (int i = 0; i < 2; i++) v = chunk(&g, 0.02f, 0.0f, 0.0f);
    CHECK(!v.held);
    /* Tokens came: the chunks that waited are not the room's. */
    const float low = g.room_low, high = g.room_high;
    for (int i = 0; i < TSM_GATE_SETTLE + 20; i++) {
        v = chunk(&g, 0.02f, 0.2f, 0.0f);
        tsm_gate_heard(&g, v.rms, i < 10);
        if (i == 10) CHECK(g.settle_n == 0);
    }
    CHECK(g.room_low == low && g.room_high == high);
    /* A few chunks of a cough among the room's leave both where they were. */
    tsm_gate_init(&g);
    room(&g, TSM_GATE_SETTLE + 20, 0.02f);
    for (int i = 0; i < 3; i++) tsm_gate_heard(&g, chunk(&g, 0.02f, 0.3f, 0.0f).rms, true);
    room(&g, TSM_GATE_SETTLE + 10, 0.02f);
    CHECK(g.room_n >= 33 && g.room_high < 0.021f);
}

/* A room that has become quieter is forgotten, not kept: three chunks well under it. */
static void test_room_gone(void) {
    tsm_gate g;
    tsm_gate_init(&g);
    room(&g, TSM_GATE_SETTLE + 20, 0.02f);
    CHECK(g.room_low > 0.0f);
    chunk(&g, 0.005f, 0.0f, 0.0f);
    chunk(&g, 0.005f, 0.0f, 0.0f);
    CHECK(g.room_low > 0.0f);
    chunk(&g, 0.005f, 0.0f, 0.0f);
    CHECK(g.room_low == 0.0f && g.room_high == 0.0f && g.room_n == 0);
    /* Zeros are a source gone silent, not a quieter room. */
    tsm_gate_init(&g);
    room(&g, TSM_GATE_SETTLE + 20, 0.02f);
    float zeros[CHUNK] = {0};
    for (int i = 0; i < 10; i++) {
        tsm_gate_verdict v = tsm_gate_push(&g, zeros, CHUNK);
        tsm_gate_heard(&g, v.rms, true);
    }
    CHECK(g.room_low > 0.019f);
    room(&g, TSM_GATE_SETTLE, 0.02f);
    CHECK(g.room_low > 0.019f);                            /* nor did they enter it */
}

/* Samples that are no numbers, a chunk of one sample, and a new source. */
static void test_edges(void) {
    tsm_gate g;
    tsm_gate_init(&g);
    float pcm[CHUNK];
    const uint32_t bits[3] = {0x7fc00000u, 0x7f800000u, 0xff800000u};
    for (int i = 0; i < CHUNK; i++) memcpy(&pcm[i], &bits[i % 3], sizeof(float));
    tsm_gate_verdict v = tsm_gate_push(&g, pcm, CHUNK);
    CHECK(v.rms == 0.0f && v.peak == 0.0f && !v.speech);
    const float one = 0.5f;
    v = tsm_gate_push(&g, &one, 1);
    CHECK(v.rms > 0.49f && v.rms < 0.5f && v.peak == 0.5f);
    v = tsm_gate_push(&g, &one, 0);
    CHECK(v.rms == 0.0f && !v.speech && g.n == 2);         /* nothing fed, nothing counted */
    tsm_gate_source(&g);
    v = tsm_gate_push(&g, &one, 1);
    CHECK(v.peak == 0.5f);                                 /* the sample before is not this source's */
}

int main(void) {
    test_quiet_room();
    test_offset();
    test_zeros_first();
    test_room();
    test_room_gone();
    test_edges();
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
