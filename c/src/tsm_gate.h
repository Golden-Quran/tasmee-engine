/*
 * The voice gate: whether a chunk of audio holds a voice, from its loudness alone.
 *
 * Three things are measured, each against what the model cannot be asked yet (it decodes up
 * to 1.4 s behind the microphone):
 *   - the level, with what is not sound taken out first (a microphone's offset, rumble under
 *     the voice: a first-order high-pass near 76 Hz);
 *   - the floor, the quietest chunk of the last 30 s (minimum statistics);
 *   - the room, the levels of chunks the model has since heard nothing in (tsm_gate_heard).
 *     The floor alone is the room's only while its window holds a pause, and is nothing at
 *     all after a microphone that opens on a few chunks of zeros; the loudest chunk alone
 *     says nothing of how much of it was the room. With the room known, "the voice has gone"
 *     is asked of the voice's own power, the room's taken off.
 *
 * Until the room is known (a second of it, heard by the model) every verdict is the one the
 * floor and the loudest chunk give by themselves.
 *
 * Plain float sums in a fixed order, no libm call that decides anything (sqrt is exact).
 */
#ifndef TSM_GATE_H
#define TSM_GATE_H

#include <stdbool.h>
#include <stddef.h>

#define TSM_GATE_WINDOW 300         /* chunks the floor looks back over: 30 s */
#define TSM_GATE_SETTLE 20          /* chunks the model may still be behind: 2 s */
#define TSM_GATE_ROOM 50            /* chunks of room kept: 5 s */

typedef struct {
    float window[TSM_GATE_WINDOW];
    int at, n;
    int speech_run, silence_run, loud_run, below_run;
    bool active;
    float last_in, last_out;                    /* the high-pass */
    float settle[TSM_GATE_SETTLE];              /* chunks waiting for the model's word */
    int settle_at, settle_n;
    float room[TSM_GATE_ROOM];
    int room_at, room_n;
    float room_low, room_high;                  /* its quiet tenth and its loud fifth; 0 while unknown */
} tsm_gate;

typedef struct {
    float rms, peak;            /* of the chunk, offset and rumble removed */
    bool speech;                /* the gate hears a voice (with its hysteresis) */
    bool held;                  /* the last chunks were at the level of the voice, not the room's */
    bool stir;                  /* over the floor, by too little to be called a voice */
} tsm_gate_verdict;

void tsm_gate_init(tsm_gate *g);
/* A new audio source: what was heard of the room stays, what hangs on the samples before does not. */
void tsm_gate_source(tsm_gate *g);
/* One chunk (about 100 ms; any length but 0). A sample that is not a number counts as 0. */
tsm_gate_verdict tsm_gate_push(tsm_gate *g, const float *samples, size_t n);
/* What the model made of the stream so far, once per chunk after it was decoded: silent when
 * the open take holds no token. A chunk still silent TSM_GATE_SETTLE chunks on was the room. */
void tsm_gate_heard(tsm_gate *g, float rms, bool silent);
/* Whether a level is the voice gone, against the loudest it has been. */
bool tsm_gate_faded(const tsm_gate *g, float rms, float loudest);

#endif
