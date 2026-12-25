#include "tsm_gate.h"
#include "tsm_math.h"           /* no fused multiply-add: the same verdicts on every CPU */

#include <math.h>
#include <string.h>

#define SPEECH_RMS_MIN 0.006f       /* about -44 dBFS: below this is never speech */
#define SPEECH_FLOOR_RATIO 3.0f
#define SPEECH_ON_CHUNKS 2
#define SPEECH_OFF_CHUNKS 4
/* A chunk this far under the loudest of the window is the voice gone, not the voice held. */
#define FADE_RATIO 0.25f
#define FLOOR_MIN 1e-4f             /* -80 dBFS: under this a chunk is no room, only a silent source */
#define HIGH_PASS 0.97f             /* y = x - x' + 0.97 y': -3 dB near 76 Hz at 16 kHz */
#define HIGH_PASS_GAIN 0.985f       /* (1 + 0.97) / 2: a level above the cut stays the level it was */
/* Over the floor by this, and by half of SPEECH_RMS_MIN: something, too little to call a voice. */
#define STIR_RATIO 1.5f
#define STIR_RMS_MIN 0.003f
#define ROOM_KNOWN 10               /* chunks of room before it is believed: 1 s */
/* The room has become quieter than it was believed to be: three chunks in a row under this
 * share of its quiet tenth. What was known of it is forgotten, not stretched. */
#define ROOM_GONE_RATIO 0.7f
#define ROOM_GONE_CHUNKS 3

void tsm_gate_init(tsm_gate *g) { memset(g, 0, sizeof *g); }

void tsm_gate_source(tsm_gate *g) {
    g->last_in = g->last_out = 0.0f;
    g->settle_n = g->settle_at = 0;
}

/* The room's quiet tenth and where its loud fifth begins: a few chunks of a cough, of a voice
 * the model gave nothing for, or of a microphone still waking up are in neither. */
static void measure_room(tsm_gate *g) {
    g->room_low = g->room_high = 0.0f;
    if (g->room_n < ROOM_KNOWN) return;
    float sorted[TSM_GATE_ROOM];
    for (int i = 0; i < g->room_n; i++) {
        int j = i;
        for (; j > 0 && sorted[j - 1] > g->room[i]; j--) sorted[j] = sorted[j - 1];
        sorted[j] = g->room[i];
    }
    g->room_low = sorted[g->room_n / 10];
    g->room_high = sorted[g->room_n * 4 / 5];
}

static void forget_room(tsm_gate *g) {
    g->room_n = g->room_at = 0;
    g->room_low = g->room_high = 0.0f;
    g->below_run = 0;
}

void tsm_gate_heard(tsm_gate *g, float rms, bool silent) {
    if (!silent) {
        g->settle_n = 0;
        return;
    }
    if (g->settle_n < TSM_GATE_SETTLE) {
        g->settle[(g->settle_at + g->settle_n++) % TSM_GATE_SETTLE] = rms;
        return;
    }
    const float room = g->settle[g->settle_at];
    g->settle[g->settle_at] = rms;
    g->settle_at = (g->settle_at + 1) % TSM_GATE_SETTLE;
    if (!(room >= FLOOR_MIN)) return;
    g->room[g->room_at] = room;
    g->room_at = (g->room_at + 1) % TSM_GATE_ROOM;
    if (g->room_n < TSM_GATE_ROOM) g->room_n++;
    measure_room(g);
}

bool tsm_gate_faded(const tsm_gate *g, float rms, float loudest) {
    const float room = g->room_high;
    if (!(room > 0.0f)) return rms < loudest * FADE_RATIO;
    /* The same question of the voice's own power: what the chunk holds over the room. */
    const float voice = rms > room ? rms * rms - room * room : 0.0f;
    const float most = loudest > room ? loudest * loudest - room * room : 0.0f;
    return voice < most * (FADE_RATIO * FADE_RATIO);
}

tsm_gate_verdict tsm_gate_push(tsm_gate *g, const float *samples, size_t n) {
    tsm_gate_verdict out = {0.0f, 0.0f, g->active, false, false};
    if (!n) return out;
    float peak = 0.0f, last_in = g->last_in, last_out = g->last_out;
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; i++) {
        const float in = isfinite(samples[i]) ? samples[i] : 0.0f;
        float out_now = (in - last_in) + HIGH_PASS * last_out;
        if (out_now > -1e-20f && out_now < 1e-20f) out_now = 0.0f;     /* no subnormal tail after the sound stops */
        last_in = in;
        last_out = out_now;
        /* The peak is the filter's own: a single sample (a click, the watchdog's test) keeps its size. */
        const float a = out_now < 0.0f ? -out_now : out_now;
        if (a > peak) peak = a;
        const float v = out_now * HIGH_PASS_GAIN;
        sum_sq += (double)(v * v);
    }
    g->last_in = last_in;
    g->last_out = last_out;
    const float rms = (float)sqrt(sum_sq / (double)n);

    /* Minimum statistics: the dips between words keep the floor low through a long verse,
     * and steady room noise lifts it within the window. */
    g->window[g->at] = rms;
    g->at = (g->at + 1) % TSM_GATE_WINDOW;
    if (g->n < TSM_GATE_WINDOW) g->n++;
    /* A chunk of digital silence (a microphone waking up, the lead fed before a recording) is
     * no room: counted, it leaves a floor of nothing for the 30 s it stays in the window, and
     * a room louder than SPEECH_RMS_MIN is a voice for all of them. */
    float floor = 0.0f, loudest = rms;
    for (int i = 0; i < g->n; i++) {
        const float level = g->window[i];
        if (level >= FLOOR_MIN && (floor == 0.0f || level < floor)) floor = level;
        if (level > loudest) loudest = level;
    }
    if (floor == 0.0f) floor = FLOOR_MIN;

    if (g->room_low > 0.0f) {
        g->below_run = rms >= FLOOR_MIN && rms < g->room_low * ROOM_GONE_RATIO ? g->below_run + 1 : 0;
        if (g->below_run >= ROOM_GONE_CHUNKS) forget_room(g);
    }
    /* Nor are the few chunks a microphone takes to come up to its level, which are not zeros. */
    if (floor < g->room_low) floor = g->room_low;

    /*
     * The floor is only the room's while the window holds a pause. A reciter who goes that long
     * without one leaves it holding nothing but voice, the quietest of which then
     * passes for the room, and a madd held at an even level for quiet: the take was ended
     * inside the word. Whether the voice has dropped is asked of the voice itself.
     */
    g->loud_run = tsm_gate_faded(g, rms, loudest) ? 0 : g->loud_run + 1;

    float threshold = floor * SPEECH_FLOOR_RATIO;
    if (threshold < SPEECH_RMS_MIN) threshold = SPEECH_RMS_MIN;
    if (rms > threshold) {
        g->speech_run++;
        g->silence_run = 0;
    } else {
        g->silence_run++;
        g->speech_run = 0;
    }
    if (!g->active && g->speech_run >= SPEECH_ON_CHUNKS) g->active = true;
    else if (g->active && g->silence_run >= SPEECH_OFF_CHUNKS) g->active = false;

    out.rms = rms;
    out.peak = peak;
    out.speech = g->active;
    out.held = g->loud_run >= SPEECH_ON_CHUNKS;
    out.stir = rms > floor * STIR_RATIO && rms > STIR_RMS_MIN;
    return out;
}
