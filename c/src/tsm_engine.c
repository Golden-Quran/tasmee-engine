/*
 * TasmeeEngine without the microphone and the threads: the speech gate, the level reports,
 * the silent-mic watchdog and the take rules, as v0.1's Kotlin had them (TasmeeEngine,
 * TasmeeSpeechGate, TasmeeLevelTracker, TasmeeStreamingPolicy). Whoever feeds it owns the
 * thread; what it would have posted to the main thread waits in a queue instead.
 */
#include "tsm_grader.h"
#include "tsm_expect.h"
#include "tsm_gate.h"
#include "tsm_recognizer.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define RATE 16000
#define TAIL_SAMPLES RATE           /* a second of silence before the end of a take */
#define ENDPOINT_CHUNKS 6           /* quiet chunks after text that end a take; the gate needs 4 to call it */
#define ENDPOINT_BLANKS 7           /* 280 ms of decoded audio without a nonblank CTC frame */
#define IDLE_CHUNKS 30              /* quiet chunks with no text after which an empty take is dropped */
#define IDLE_KEEP (RATE * 3 / 2)    /* audio a dropped take hands to the next: what the model may not have decoded yet */
#define IDLE_CALM 15
                /* chunks with nothing over the room before a drop keeps none */
#define CUT_GAP_SEC 0.2f            /* gap between two consonants that may be a pause between words */
#define RESTART_STEPS 5             /* twentieths of a second of quiet before a pause is a breath, not a letter */
#define DEAF_TOKENS 5               /* tokens' worth of voice after a pause with none given for it: the model did not hear it */
#define PACE_TOKENS 8               /* tokens a take must hold before its pace is its own */
#define PACE_SEC 0.1f               /* seconds a token otherwise */
#define HEARD_KEEP (RATE * 10)      /* audio of the open take kept for the restart at an ayah reset */
#define BLOCK (RATE / 10)

/* ---- TasmeeStreamingPolicy ---------------------------------------------------------------- */

#define REPORT_EVERY_SECONDS 5
#define SILENT_MIC_PEAK 0.005f
#define SILENT_MIC_FALLBACK_SECONDS 10

int tsm_policy_chunk_samples(int rate) { return rate / 10; }

bool tsm_policy_report_due(int64_t fed, int64_t last_report, int rate) {
    return fed - last_report >= (int64_t)rate * REPORT_EVERY_SECONDS;
}

bool tsm_policy_mic_looks_silent(float session_peak) { return session_peak < SILENT_MIC_PEAK; }

bool tsm_policy_silent_long_enough(int64_t fed, int rate) {
    return fed >= (int64_t)rate * SILENT_MIC_FALLBACK_SECONDS;
}

void tsm_policy_pcm16_to_float(const int16_t *in, int count, float *out) {
    /* 1/32768 is a power of two: the multiply is the division, bit for bit. */
    for (int i = 0; i < count; i++) out[i] = (float)in[i] * (1.0f / 32768.0f);
}

/* ---- qalqalah at a stop --------------------------------------------------------------------- */

/*
 * A stop on ق ط ب ج د is said with a release: the voice falls into the closure and comes back
 * as a short burst and its echo. Left out, the vowel just fades. Measured as a valley in the
 * loudness (25 ms frames, 10 ms apart) near the letter's token time: how far it lies under the
 * loudest of the 150 ms before it, and how far the loudest of the 250 ms from it rises again.
 * The release is missing when, at every valley, the smaller of the two stays under QAL_RATIO.
 * Only ratios of power are compared, so no libm call decides it.
 *
 * On obadx/qdat_bench, the ب of الغيوب at the end of 5:109 read by 159 ordinary people, each
 * clip followed by a second of quiet as an open mic gives (tsm_tajweed): 21 of the 58 a hafiz
 * marked as said with no qalqalah come out so, 3 of the 101 marked as said with it. Five
 * EveryAyah reciters the model never heard (tsm_score): one more of 1,075 correct recitations
 * marked. The cut was chosen on those 159 clips; with steady room noise in place of the quiet
 * the false ones stay 2 or 3 of the 101. A release said weakly but said passes: the rule finds
 * one left out, not one said badly. Measured on one letter of one ayah.
 */
#define QAL_HOP 160
#define QAL_WIN 400
#define QAL_BEFORE 45               /* frames searched for the valley before the token time */
#define QAL_AFTER 35                /* and after it: the model writes a stop's letter late */
#define QAL_DIP 15
#define QAL_REBOUND 25
#define QAL_ROOM 25                 /* frames of audio there must be after the token time */
#define QAL_RATIO 2.2387211385683394    /* 3.5 dB */

bool tsm_qalqalah_missing(const float *pcm, size_t n, double at) {
    if (n < QAL_WIN || at < 0) return false;
    const int frames = (int)((n - QAL_WIN) / QAL_HOP) + 1, c = (int)(at * 100.0);
    /* Audio that stops at the letter was cut there, the release with it. A take ended by quiet
     * always runs on: the endpoint waits for 280 ms of decoded blanks after the last token. */
    if (c + QAL_ROOM >= frames) return false;
    const int from = c - QAL_BEFORE > QAL_DIP ? c - QAL_BEFORE : QAL_DIP;
    const int to = c + QAL_AFTER < frames - 1 ? c + QAL_AFTER : frames - 1;
    if (from >= to) return false;
    const int lo = from - QAL_DIP, hi = to + QAL_REBOUND < frames ? to + QAL_REBOUND : frames;
    double *power = tsm_xalloc(sizeof(double) * (size_t)(hi - lo));
    for (int f = lo; f < hi; f++) {
        const float *p = pcm + (size_t)f * QAL_HOP;
        double sum = 0;
        for (int i = 0; i < QAL_WIN; i++) sum += (double)p[i] * (double)p[i];
        power[f - lo] = sum / QAL_WIN + 1e-10;
    }
    double best = 1.0;
    for (int t = from; t < to; t++) {
        double before = 0, after = 0;
        for (int k = t - QAL_DIP; k < t; k++) if (power[k - lo] > before) before = power[k - lo];
        for (int k = t; k < t + QAL_REBOUND && k < hi; k++) if (power[k - lo] > after) after = power[k - lo];
        const double rise = (before < after ? before : after) / power[t - lo];
        if (rise > best) best = rise;
    }
    free(power);
    return best < QAL_RATIO;
}

static bool is_qalqalah(tsm_cp c) { return c == 0x0642 || c == 0x0637 || c == 0x0628 || c == 0x062C || c == 0x062F; }

/* ---- the engine --------------------------------------------------------------------------- */

typedef struct {
    tsm_event_kind kind;
    tsm_cp *text;
    int n;
    float level;
    bool speech;
    const char *reason;
} event_t;

struct tsm_engine {
    const tsm_model *model;
    tsm_recognizer *rec;
    bool open;                  /* a take is open */

    tsm_gate gate;              /* TasmeeSpeechGate, and what the model has since said of the room */
    bool last_speech_reported;
    float last_level;

    /* level tracker: these run across takes. fed counts the engine's whole life; the silent
     * microphone is judged on one audio source, from source_from to the next tsm_engine_end. */
    int64_t fed, last_report, source_from;
    float session_peak;
    bool last_posted_speech;

    /* take */
    int quiet, cut_at, token_count, reset_floor;
    int calm;
    /* How loud the first two tenths of a second of this stream were, once it holds them. */
    float lead[2];
    bool lead_known;                   /* chunks since the gate last heard anything over the room */
    bool reset_pending;
    tsm_buf posted;

    /* each token's characters: token_cp[token_at[id] .. token_at[id + 1]) */
    tsm_buf token_cp;
    int *token_at;

    event_t *events;
    int n_events, cap_events, head;

    tsm_buf scratch, text;
    float *pcm;
    size_t pcm_cap;
    float *clean;               /* a chunk that held a sample that is no number, with 0 in its place */
    size_t clean_cap;

    /* The last HEARD_KEEP samples the open take was fed, and where in its stream they start. */
    float *heard;
    size_t heard_n, heard_cap, heard_at;

    tsm_expect *expect;         /* the text the reciter is expected to say; NULL until tsm_engine_expect */
};

static void push(tsm_engine *e, tsm_event_kind kind, const tsm_cp *text, int n, float level, bool speech, const char *reason) {
    if (e->n_events == e->cap_events) {
        e->cap_events = e->cap_events ? e->cap_events * 2 : 16;
        e->events = tsm_xrealloc(e->events, sizeof(event_t) * (size_t)e->cap_events);
    }
    event_t *ev = &e->events[e->n_events++];
    ev->kind = kind;
    ev->text = text ? tsm_cp_dup(text, n) : NULL;
    ev->n = n;
    ev->level = level;
    ev->speech = speech;
    ev->reason = reason;
}

/* Events all read: their texts can go. */
static void sweep(tsm_engine *e) {
    if (e->head < e->n_events) return;
    for (int i = 0; i < e->n_events; i++) free(e->events[i].text);
    e->n_events = e->head = 0;
}

bool tsm_engine_poll(tsm_engine *e, tsm_event *out) {
    if (e->head >= e->n_events) return false;
    const event_t *ev = &e->events[e->head++];
    out->kind = ev->kind;
    out->text = ev->text;
    out->n = ev->n;
    out->level = ev->level;
    out->speech = ev->speech;
    out->reason = ev->reason;
    return true;
}

tsm_engine *tsm_engine_new(const tsm_model *model) {
    tsm_engine *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    e->model = model;
    e->rec = tsm_recognizer_new(model);
    if (!e->rec) { free(e); return NULL; }
    e->last_level = -1.0f;
    tsm_gate_init(&e->gate);
    const int vocab = tsm_model_vocab(model);
    e->token_at = tsm_xalloc(sizeof(int) * (size_t)(vocab + 1));
    for (int id = 0; id < vocab; id++) {
        const char *token = tsm_model_token(model, id);
        e->token_at[id] = e->token_cp.n;
        tsm_utf8_decode(token, strlen(token), &e->token_cp);
    }
    e->token_at[vocab] = e->token_cp.n;
    return e;
}

void tsm_engine_free(tsm_engine *e) {
    if (!e) return;
    tsm_recognizer_free(e->rec);
    tsm_expect_free(e->expect);
    for (int i = 0; i < e->n_events; i++) free(e->events[i].text);
    free(e->events);
    tsm_buf_free(&e->posted);
    tsm_buf_free(&e->token_cp);
    tsm_buf_free(&e->scratch);
    tsm_buf_free(&e->text);
    free(e->token_at);
    free(e->pcm);
    free(e->clean);
    free(e->heard);
    free(e);
}

/* The gate's verdict on one chunk, and the level post when the UI should hear of it. */
static tsm_gate_verdict track(tsm_engine *e, const float *samples, size_t n) {
    const tsm_gate_verdict heard = tsm_gate_push(&e->gate, samples, n);
    const float rms = heard.rms, peak = heard.peak;

    /* -50 dBFS -> 0, -5 dBFS -> 1: what a phone mic spans between a quiet room and loud
     * recitation. A hint for the UI: libm's log10 may differ in the last bit by platform. */
    float level = (20.0f * (float)log10((double)(rms > 1e-5f ? rms : 1e-5f)) + 50.0f) / 45.0f;
    level = level < 0.0f ? 0.0f : level > 1.0f ? 1.0f : level;
    /* Every chunk while speaking, only on change while quiet. */
    const float moved = level - e->last_level;
    const bool report = heard.speech || (moved < 0.0f ? -moved : moved) >= 0.02f || heard.speech != e->last_speech_reported;
    if (report) {
        e->last_level = level;
        e->last_speech_reported = heard.speech;
    }

    e->fed += (int64_t)n;
    if (peak > e->session_peak) e->session_peak = peak;
    if (report || heard.speech != e->last_posted_speech) {
        e->last_posted_speech = heard.speech;
        push(e, TSM_EVENT_LEVEL, NULL, 0, level, heard.speech, NULL);
    }
    return heard;
}

/* Tokens [from, to) in the span table's script, into e->text. */
/* A final carries what the times and the encoder say (tsm_script_convert_heard). A partial does not: the pace
 * it is measured against is the take's so far, and a mark made on four syllables was gone by
 * the final for one in six of a set of ordinary readers' marks. */
static void text_of(tsm_engine *e, int from, int to, bool final) {
    const int32_t *tokens = tsm_recognizer_tokens(e->rec) + from;
    const float *times = tsm_recognizer_times(e->rec) + from, *nasal = tsm_recognizer_nasal(e->rec) + from;
    int n = to - from;
    /* With an expected text, the take as read against it (tsm_expect.h), partials too: a word
     * marked on a partial is shown at once. */
    if (e->expect && tsm_expect_count(e->expect) > 0 && n > 0) {
        int first = 0, frames = 0;
        const float *lp = tsm_recognizer_log_probs(e->rec, &first, &frames);
        n = tsm_expect_read(e->expect, lp, first, frames, tokens - from, times - from, nasal - from, from, to, tsm_recognizer_count(e->rec), final);
        tokens = tsm_expect_tokens(e->expect);
        times = tsm_expect_times(e->expect);
        nasal = tsm_expect_nasal(e->expect);
    }
    e->scratch.n = e->text.n = 0;
    for (int i = 0; i < n; i++)
        tsm_buf_append(&e->scratch, e->token_cp.p + e->token_at[tokens[i]], e->token_at[tokens[i] + 1] - e->token_at[tokens[i]]);
    /* Every token is one code point, so the times line up. */
    if (final && e->scratch.n == n) tsm_script_convert_heard(e->scratch.p, times, nasal, e->scratch.n, &e->text);
    else tsm_script_convert(e->scratch.p, e->scratch.n, &e->text);
}

void tsm_engine_expect(tsm_engine *e, const tsm_span *rows, int n) {
    if (!e->expect) e->expect = tsm_expect_new(e->model);
    tsm_recognizer_keep_log_probs(e->rec);
    e->scratch.n = 0;
    for (int i = 0; i < n; i++) tsm_script_tokens(&rows[i], &e->scratch);
    tsm_expect_set(e->expect, e->scratch.p, e->scratch.n);
}

/* e->text is a final that ends where the reciter stopped, after token last: the sign of no
 * qalqalah when that token is a qalqalah letter the audio shows no release after. */
static void mark_stop(tsm_engine *e, int last) {
    const int32_t token = tsm_recognizer_tokens(e->rec)[last];
    if (e->token_at[token + 1] - e->token_at[token] != 1 || !is_qalqalah(e->token_cp.p[e->token_at[token]])) return;
    if (!e->text.n || e->text.p[e->text.n - 1] != e->token_cp.p[e->token_at[token]]) return;
    /* What the encoder held around the letter (tsm_recognizer_nasal, tsm_qalqalah.h). The loudness
     * alone (tsm_qalqalah_missing) marked 29% of the correct stops of Al-Ikhlas and one studio ق in
     * five; with a model the weights were not fitted on nothing is marked. */
    if (tsm_recognizer_judges_stops(e->rec) && tsm_recognizer_nasal(e->rec)[last] < 0) tsm_buf_push(&e->text, TSM_NO_QALQALAH);
}

static bool consonant(const tsm_engine *e, int token) {
    return tsm_script_is_consonant(e->token_cp.p + e->token_at[token], e->token_at[token + 1] - e->token_at[token]);
}

/* The take's audio, for restart: the newest HEARD_KEEP samples. */
static void keep(tsm_engine *e, const float *samples, size_t n) {
    if (e->heard_n + n > e->heard_cap) {
        if (e->heard_n + n > 2 * (size_t)HEARD_KEEP) {
            const size_t drop = e->heard_n > (size_t)HEARD_KEEP ? e->heard_n - HEARD_KEEP : 0;
            if (drop) memmove(e->heard, e->heard + drop, sizeof(float) * (e->heard_n - drop));
            e->heard_n -= drop;
            e->heard_at += drop;
        }
        if (e->heard_n + n > e->heard_cap) {
            e->heard_cap = (e->heard_n + n) * 2;
            e->heard = tsm_xrealloc(e->heard, sizeof(float) * e->heard_cap);
        }
    }
    memcpy(e->heard + e->heard_n, samples, sizeof(float) * n);
    e->heard_n += n;
}

/* The loudness of the tenth of a second of the take that starts at sample b of its stream,
 * about its own mean: a microphone's offset is not sound. */
static float block_rms(const tsm_engine *e, size_t b) {
    double sum = 0.0, mean = 0.0;
    const float *p = e->heard + (b - e->heard_at);
    for (int i = 0; i < BLOCK; i++) {
        sum += (double)(p[i] * p[i]);
        mean += (double)p[i];
    }
    mean /= BLOCK;
    const double power = sum / BLOCK - mean * mean;
    return power > 0.0 ? (float)sqrt(power) : 0.0f;
}

static void measure_head(tsm_engine *e) {
    if (e->lead_known || e->heard_at != 0 || e->heard_n < 2 * (size_t)BLOCK) return;
    e->lead[0] = block_rms(e, 0);
    e->lead[1] = block_rms(e, BLOCK);
    e->lead_known = true;
}

/* e->text is a final of tokens from `from` on: TSM_HEAD_HEARD before it when the model had
 * quiet to start it from, two tenths of a second as far under the take's loudest as a pause
 * is. Not when the stream began on the voice, or the final follows a cut with no restart, in
 * a stream that ran on. Not told by the first token's time: the model writes the second
 * syllable of such a take where it was said, and the first not at all. */
static void mark_head(tsm_engine *e, int from) {
    if (!e->text.n || from > 0 || !e->lead_known) return;
    float loudest = 0.0f;
    for (size_t b = e->heard_at; b + BLOCK <= e->heard_at + e->heard_n; b += BLOCK / 2) {
        const float rms = block_rms(e, b);
        if (rms > loudest) loudest = rms;
    }
    if (!tsm_gate_faded(&e->gate, e->lead[0], loudest) || !tsm_gate_faded(&e->gate, e->lead[1], loudest)) return;
    tsm_buf_push(&e->text, 0);
    memmove(e->text.p + 1, e->text.p, sizeof(tsm_cp) * (size_t)(e->text.n - 1));
    e->text.p[0] = TSM_HEAD_HEARD;
}

/*
 * Whether the reciter stopped between from_sec and to_sec of the take: a tenth of a second
 * there far under the loudest the take has kept. *at is where the quietest one starts, *steps
 * how many such tenths follow one another, a twentieth of a second apart, *until where the
 * quiet that holds *at gives way to the voice again (to_sec when it does not). A madd held
 * between two letters has no such place; nor has a stretch the take no longer holds.
 */
static bool paused(const tsm_engine *e, float from_sec, float to_sec, size_t *at, int *steps, size_t *until) {
    size_t from = (size_t)(from_sec * RATE), to = (size_t)(to_sec * RATE);
    const size_t end = e->heard_at + e->heard_n;
    if (from < e->heard_at) from = e->heard_at;
    if (to > end) to = end;
    float loudest = 0.0f, quietest = -1.0f;
    for (size_t b = e->heard_at; b + BLOCK <= end; b += BLOCK / 2) {
        const float rms = block_rms(e, b);
        if (rms > loudest) loudest = rms;
        if (b >= from && b + BLOCK <= to && (quietest < 0.0f || rms < quietest)) {
            quietest = rms;
            *at = b;
        }
    }
    if (quietest < 0.0f || !tsm_gate_faded(&e->gate, quietest, loudest)) return false;
    int run = 0;
    *steps = 0;
    for (size_t b = from > e->heard_at ? from : e->heard_at; b + BLOCK <= to; b += BLOCK / 2) {
        run = tsm_gate_faded(&e->gate, block_rms(e, b), loudest) ? run + 1 : 0;
        if (run > *steps) *steps = run;
    }
    *until = *at;
    while (*until + BLOCK <= to && tsm_gate_faded(&e->gate, block_rms(e, *until), loudest)) *until += BLOCK / 2;
    if (*until + BLOCK > to) *until = to;
    return true;
}

/*
 * The model was taught on one ayah a clip: past the end of an ayah it expects quiet, and in a
 * stream that runs on it gives nothing for the first second of the next ayah. So the
 * recognizer starts again in the pause and hears what was fed since a second time, as the
 * take it should have been.
 */
static void restart(tsm_engine *e, size_t at) {
    const size_t skip = at - e->heard_at;
    memmove(e->heard, e->heard + skip, sizeof(float) * (e->heard_n - skip));
    e->heard_n -= skip;
    e->heard_at = 0;
    e->cut_at = e->reset_floor = 0;
    e->lead_known = false;
    measure_head(e);
    tsm_recognizer_reset(e->rec);
    if (!tsm_recognizer_accept(e->rec, e->heard, e->heard_n)) {
        e->open = false;
        push(e, TSM_EVENT_ERROR, NULL, 0, 0, false, "engine-crashed");
    }
    e->token_count = tsm_recognizer_count(e->rec);
}

/*
 * The ayah reset: a final up to the pause that followed the ayah, and a fresh start from
 * there. A pause is one the audio shows, between any two tokens: the model may have given a
 * stray vowel for the head of the next ayah. The first one since the reset was asked, as a
 * stray vowel and the consonant after it arrive in one step, and the gap between those two
 * is inside a word (the closure of a stop or a soft fricative reads as quiet). Where the
 * audio shows none, the latest gap between two consonants still parts the text, as a place
 * between two words; the stream goes on.
 *
 * So does it at a pause too short to tell from such a letter: the recognizer started again
 * inside a word hears the rest of it as nothing, and the word was marked or never judged. It
 * starts again only where the quiet lasts as a breath does. (The model has since been taught
 * on joined ayat, and hears a stream that runs on.)
 */
static void cut(tsm_engine *e) {
    const int32_t *tokens = tsm_recognizer_tokens(e->rec);
    const float *times = tsm_recognizer_times(e->rec);
    const int count = tsm_recognizer_count(e->rec);
    const int lowest = e->cut_at + 1 > e->reset_floor ? e->cut_at + 1 : e->reset_floor;
    int at = 0;                         /* lowest is 1 or more */
    size_t pause = 0, voice = 0;
    int steps = 0;
    bool stopped = false;
    for (int i = lowest; i < count && !stopped; i++) {
        if (times[i] - times[i - 1] >= CUT_GAP_SEC && paused(e, times[i - 1], times[i], &pause, &steps, &voice)) {
            at = i;
            stopped = true;
        }
    }
    for (int i = count - 1; i >= lowest && !at; i--)
        if (times[i] - times[i - 1] >= CUT_GAP_SEC && consonant(e, tokens[i - 1]) && consonant(e, tokens[i])) at = i;
    if (!at) return;
    text_of(e, e->cut_at, at, true);
    if (stopped) mark_stop(e, at - 1);
    mark_head(e, e->cut_at);
    e->reset_pending = false;
    if (e->text.n) push(e, TSM_EVENT_FINAL, e->text.p, e->text.n, 0, false, NULL);
    /* Or where the voice came back after the pause and the model gave nothing for it: that
     * is the stream that runs on (see restart), at a pause shorter than a breath. A reciter
     * at twice the pace leaves no longer one, and the head of such an ayah went unheard, four
     * words of it. Measured in tokens at the pace of the take that ends here: the first one
     * of an ayah that is heard comes within four of the voice at any pace, and one that is
     * not within seven or more. */
    const int said = at - 1 - e->cut_at;
    const float pace = said >= PACE_TOKENS ? (times[at - 1] - times[e->cut_at]) / (float)said : PACE_SEC;
    const bool deaf = stopped && times[at] - (float)voice / RATE >= DEAF_TOKENS * pace;
    if (stopped && (steps >= RESTART_STEPS || deaf)) restart(e, pause);
    else e->cut_at = at;
}

/*
 * An empty take that only held the room is dropped, and the next one starts fresh: a stream
 * the model gave nothing for stays deaf to what follows. But the gate cannot call every
 * voice one (little over a loud room, or over a floor that is not the room's yet), and the
 * model is up to 1.4 s behind the microphone: dropped then, the take lost the head of the
 * first word, every three seconds. Where something stirred of late, the next take starts on
 * the audio the model may not have decoded.
 */
static void drop(tsm_engine *e) {
    e->quiet = 0;
    if (e->calm >= IDLE_CALM) {
        e->open = false;                /* it only held the room */
        return;
    }
    restart(e, e->heard_at + (e->heard_n > (size_t)IDLE_KEEP ? e->heard_n - IDLE_KEEP : 0));
}

/* Pad, finish and post the take's final. */
static void end_take(tsm_engine *e) {
    if (!e->open) return;
    e->open = false;
    e->quiet = 0;
    if (e->pcm_cap < TAIL_SAMPLES) {
        e->pcm = tsm_xrealloc(e->pcm, sizeof(float) * TAIL_SAMPLES);
        e->pcm_cap = TAIL_SAMPLES;
    }
    memset(e->pcm, 0, sizeof(float) * TAIL_SAMPLES);
    if (!tsm_recognizer_accept(e->rec, e->pcm, TAIL_SAMPLES) || !tsm_recognizer_finish(e->rec)) {
        push(e, TSM_EVENT_ERROR, NULL, 0, 0, false, "engine-crashed");
        return;
    }
    const int count = tsm_recognizer_count(e->rec);
    text_of(e, e->cut_at, count, true);
    if (count > e->cut_at) mark_stop(e, count - 1);
    mark_head(e, e->cut_at);
    if (e->text.n) push(e, TSM_EVENT_FINAL, e->text.p, e->text.n, 0, false, NULL);
}

/* The chunk itself, or a copy with 0 where a sample is not a number: one NaN in the features
 * is a NaN in every frame the model's state then carries. */
static const float *finite_samples(tsm_engine *e, const float *samples, size_t n) {
    size_t bad = 0;
    while (bad < n && isfinite(samples[bad])) bad++;
    if (bad == n) return samples;
    if (e->clean_cap < n) {
        e->clean = tsm_xrealloc(e->clean, sizeof(float) * n);
        e->clean_cap = n;
    }
    for (size_t i = 0; i < n; i++) e->clean[i] = isfinite(samples[i]) ? samples[i] : 0.0f;
    return e->clean;
}

void tsm_engine_feed(tsm_engine *e, const float *samples, size_t n) {
    sweep(e);
    if (!n) return;                 /* an empty read is not a chunk: nothing for the gate to count */
    samples = finite_samples(e, samples, n);
    const tsm_gate_verdict heard = track(e, samples, n);
    if (tsm_policy_report_due(e->fed, e->last_report, RATE)) {
        e->last_report = e->fed;
        /* A mic that opens and returns silence looks just like a model that recognizes
         * nothing, unless we say so. The peak is the source's maximum, so one loud word
         * spoken into it disarms this until it closes. */
        if (tsm_policy_mic_looks_silent(e->session_peak) &&
            tsm_policy_silent_long_enough(e->fed - e->source_from, RATE)) {
            push(e, TSM_EVENT_ERROR, NULL, 0, 0, false, "mic-silent");
            return;
        }
    }
    if (!e->open) {
        tsm_recognizer_reset(e->rec);
        e->open = true;
        e->cut_at = e->token_count = e->reset_floor = 0;
        e->reset_pending = false;
        e->posted.n = 0;
        e->heard_n = e->heard_at = 0;
        e->lead_known = false;
    }
    if (!tsm_recognizer_accept(e->rec, samples, n)) {
        e->open = false;
        push(e, TSM_EVENT_ERROR, NULL, 0, 0, false, "engine-crashed");
        return;
    }
    keep(e, samples, n);
    measure_head(e);
    e->token_count = tsm_recognizer_count(e->rec);
    tsm_gate_heard(&e->gate, heard.rms, e->token_count == 0);
    if (e->reset_pending) cut(e);
    text_of(e, e->cut_at, e->token_count, false);
    if (!tsm_cp_eq(e->text.p, e->text.n, e->posted.p, e->posted.n)) {
        tsm_buf_set(&e->posted, e->text.p, e->text.n);
        push(e, TSM_EVENT_PARTIAL, e->text.p, e->text.n, 0, false, NULL);
    }
    /* With text in the take, quiet is the voice gone: the gate alone may be hearing a held
     * note as the room (see tsm_gate.c). An empty take has no voice to measure against. */
    e->quiet = heard.speech || (e->token_count > 0 && heard.held) ? 0 : e->quiet + 1;
    e->calm = heard.speech || heard.stir ? 0 : e->calm < IDLE_CALM ? e->calm + 1 : IDLE_CALM;
    /* The energy gate can hear a quiet reciter or a sustained opening as room noise.
     * Keep the model's context while it is still emitting phonemes. */
    if (e->text.n && e->quiet >= ENDPOINT_CHUNKS &&
        tsm_recognizer_trailing_blanks(e->rec) >= ENDPOINT_BLANKS) end_take(e);
    else if (e->token_count == 0 && e->quiet >= IDLE_CHUNKS) drop(e);
}

void tsm_engine_feed_pcm16(tsm_engine *e, const int16_t *samples, size_t n) {
    const size_t want = n > TAIL_SAMPLES ? n : TAIL_SAMPLES;
    if (want > SIZE_MAX / sizeof(float)) {              /* more than a 32-bit build can hold as floats */
        sweep(e);
        push(e, TSM_EVENT_ERROR, NULL, 0, 0, false, "engine-crashed");
        return;
    }
    if (e->pcm_cap < want) {
        e->pcm = tsm_xrealloc(e->pcm, sizeof(float) * want);
        e->pcm_cap = want;
    }
    for (size_t i = 0; i < n; i++) e->pcm[i] = (float)samples[i] * (1.0f / 32768.0f);
    tsm_engine_feed(e, e->pcm, n);
}

void tsm_engine_end(tsm_engine *e) {
    sweep(e);
    end_take(e);
    /* The next source is another microphone session: its silence is counted from its start. */
    e->source_from = e->last_report = e->fed;
    e->session_peak = 0.0f;
    tsm_gate_source(&e->gate);
}

void tsm_engine_reset_ayah(tsm_engine *e) {
    /* A take with no text yet started after the final that finished the ayah (an endpoint):
     * it already begins on the next ayah, and a cut would split its first word. */
    if (e->posted.n == 0) return;
    /* The text that finished the ayah is already decoded: the cut goes after it. */
    if (!e->reset_pending) e->reset_floor = e->token_count;
    e->reset_pending = true;
}
