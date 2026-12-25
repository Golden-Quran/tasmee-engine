/*
 * TasmeeChecker without the microphone and the timer: an engine listening, a lane grading and
 * what joins them, for one passage. The Kotlin and Swift checkers do this on their own threads
 * with a 350 ms settle timer; this one is passive, counts the settle in chunks of audio, and is
 * what the Python package's Checker does, step for step. The web and Flutter packages are
 * built on it.
 *
 * Every hypothesis is graded on a copy of the committed session: a partial may still be
 * rewritten, so only a final moves the committed session on. A partial that stops changing for
 * SETTLE_CHUNKS has its tail judged early, so the page keeps up with the voice.
 */
#include "tsm_grader.h"

#include <stdlib.h>
#include <string.h>

#define RATE 16000
#define CHUNK (RATE / 10)       /* the engine counts its rules in 100 ms chunks */
#define SETTLE_CHUNKS 4         /* a partial unchanged this long has its tail judged (the apps: 350 ms) */

struct tsm_checker {
    const tsm_model *model;
    const tsm_table *table;
    int sura;
    tsm_engine *engine;         /* made at the first audio */
    tsm_lane *lane;
    tsm_session *committed;     /* what finals have settled */
    tsm_session *shown;         /* what to show: the last hypothesis that graded */
    tsm_session *finish;        /* a session a partial completed, while the take's final is to come */
    bool done, ending, changed;
    bool ended;                 /* tsm_checker_end closed the audio: more of it is a new source */
    int last_reset, settle;
    int expecting;              /* the ayah the engine was last told to expect; 0: none yet */
    tsm_buf pending;            /* the open take's text */
    const char *error;
    float level;
    bool speech;
    float left[CHUNK];          /* audio short of a chunk */
    int n_left;
    /* each word as the span table writes it, readable: expected.p[word_at[i] .. word_at[i + 1]),
     * the words of ayah a starting at i = ayah_at[a] */
    tsm_buf expected;
    int *word_at, *ayah_at;
};

static int last_ayah_of(const tsm_table *table, int sura, int first) {
    tsm_span span;
    int last = first;
    while (tsm_table_get(table, sura, last + 1, &span)) last++;
    return last;
}

tsm_checker *tsm_checker_new(const tsm_model *model, const tsm_table *table, int sura, int first, int last) {
    if (!table || first > TSM_LONGEST_SURA) return NULL;
    if (first < 1) first = 1;
    if (last <= 0) last = last_ayah_of(table, sura, first);
    tsm_session *session = tsm_session_of(tsm_table_spans, (void *)(uintptr_t)table, sura, first, last);
    if (!session || session->n == 0) {
        tsm_session_free(session);
        return NULL;
    }
    tsm_checker *c = tsm_xalloc(sizeof *c);
    memset(c, 0, sizeof *c);
    c->model = model;
    c->table = table;
    c->sura = sura;
    c->committed = session;
    c->shown = tsm_session_copy(session);
    c->lane = tsm_lane_new(tsm_table_spans, (void *)(uintptr_t)table);
    c->settle = -1;
    int words = 0;
    for (int a = 0; a < session->n; a++) words += session->ayahs[a].n_words;
    c->ayah_at = tsm_xalloc(sizeof(int) * (size_t)(session->n + 1));
    c->word_at = tsm_xalloc(sizeof(int) * (size_t)(words + 1));
    int w = 0;
    for (int a = 0; a < session->n; a++) {
        tsm_span span;
        c->ayah_at[a] = w;
        const bool have = tsm_table_get(table, sura, session->ayahs[a].number, &span);
        for (int i = 0; i < session->ayahs[a].n_words; i++, w++) {
            c->word_at[w] = c->expected.n;
            if (!have || i >= span.n_cuts) continue;
            /* The table checks its cuts (tsm_table_parse); held to the row here as well. */
            int from = i ? span.cuts[i - 1] : 0, to = span.cuts[i];
            from = from < 0 ? 0 : from > span.n ? span.n : from;
            to = to < from ? from : to > span.n ? span.n : to;
            tsm_text_readable(span.phonemes + from, to - from, &c->expected);
        }
    }
    c->ayah_at[session->n] = w;
    c->word_at[w] = c->expected.n;
    return c;
}

void tsm_checker_free(tsm_checker *c) {
    if (!c) return;
    tsm_engine_free(c->engine);
    tsm_lane_free(c->lane);
    tsm_session_free(c->committed);
    tsm_session_free(c->shown);
    tsm_session_free(c->finish);
    tsm_buf_free(&c->pending);
    tsm_buf_free(&c->expected);
    free(c->word_at);
    free(c->ayah_at);
    free(c);
}

void tsm_checker_set_last_word(tsm_checker *c, int ayah_idx, const tsm_cp *mushaf_text, int n) {
    if (ayah_idx < 0 || ayah_idx >= c->committed->n) return;
    const bool ta_end = tsm_text_ends_in_ta_marbuta(mushaf_text, n);
    tsm_session *both[2] = { c->committed, c->shown };
    for (int i = 0; i < 2; i++) {
        tsm_ayah *ayah = &both[i]->ayahs[ayah_idx];
        if (ayah->n_words > 0) ayah->words[ayah->n_words - 1].ta_end = ta_end;
    }
}

/* Grades one hypothesis. Returns whether the reciter reached a new ayah (the engine's take is
 * then cut). */
static bool judge(tsm_checker *c, const tsm_cp *text, int n, bool final, bool tail) {
    if (c->done) return false;
    tsm_session *s = tsm_session_copy(c->committed);
    if (tsm_lane_judge(c->lane, s, c->sura, text, n, final, tail) != TSM_OUTCOME_GRADED) {
        tsm_session_free(s);
        return false;
    }
    tsm_session_free(c->shown);
    c->shown = tsm_session_copy(s);
    c->changed = true;
    const int current = tsm_session_current_ayah_index(s);
    const bool complete = tsm_session_all_complete(s);
    if (complete && !final && c->engine && !c->ending) {
        tsm_session_free(c->finish);
        c->finish = s;
    } else if (final || complete) {
        tsm_session_free(c->committed);
        c->committed = s;
        c->done = complete;
    } else {
        tsm_session_free(s);
    }
    /* For an ayah the reciter is about to begin: one they are already inside (the lane wrote
     * off the ayah before it) has no pause coming, and the cut would fall inside a word. */
    if (current > c->last_reset && current < c->shown->n && c->shown->ayahs[current].n_words > 0) {
        const tsm_word_status first = c->shown->ayahs[current].words[0].status;
        if (first == TSM_WORD_PENDING || first == TSM_WORD_CURRENT) {
            c->last_reset = current;
            return true;
        }
    }
    return false;
}

/* Tells the engine what the reciter is on: the ayah before it, the ayah, the two after. */
static void expect(tsm_checker *c) {
    const int number = c->shown->ayahs[tsm_checker_current_ayah(c)].number;
    if (number == c->expecting) return;
    c->expecting = number;
    tsm_span rows[4];
    int n = 0;
    for (int a = number - 1; a <= number + 2; a++)
        if (a >= 1 && tsm_table_get(c->table, c->sura, a, &rows[n])) n++;
    tsm_engine_expect(c->engine, rows, n);
}

static bool blank(const tsm_cp *text, int n) {
    for (int i = 0; i < n; i++) if (!tsm_is_whitespace(text[i])) return false;
    return true;
}

/* Everything the engine has queued, judged as it is read. Returns whether any of it reached a
 * new ayah. */
static bool drain(tsm_checker *c) {
    bool reset = false;
    tsm_event ev;
    while (tsm_engine_poll(c->engine, &ev)) {
        switch (ev.kind) {
        case TSM_EVENT_PARTIAL:
            tsm_buf_set(&c->pending, ev.text, ev.n);
            reset |= judge(c, ev.text, ev.n, false, false);
            c->settle = blank(ev.text, ev.n) ? -1 : SETTLE_CHUNKS;
            break;
        case TSM_EVENT_FINAL:
            c->settle = -1;
            c->pending.n = 0;
            reset |= judge(c, ev.text, ev.n, true, true);
            break;
        case TSM_EVENT_LEVEL:
            c->level = ev.level;
            c->speech = ev.speech;
            break;
        case TSM_EVENT_ERROR:
            c->error = ev.reason;
            break;
        }
    }
    return reset;
}

static bool end_engine(tsm_checker *c);

/* What follows a batch of events: the settle count, a session a partial completed, the cut. */
static void settle(tsm_checker *c, bool reset) {
    if (c->settle == 0 && c->pending.n) reset |= judge(c, c->pending.p, c->pending.n, false, true);
    if (c->settle >= 0) c->settle--;
    if (c->finish) {
        /* A partial completed the session. A madd or ghunnah is measured in finals only, so
         * the open take is finished and its final judged, from the last committed session,
         * before the session is done; the partial's verdicts stand if the final grades nothing. */
        tsm_session *complete = c->finish, *shown = tsm_session_copy(c->shown);
        c->finish = NULL;
        c->ending = true;
        end_engine(c);
        if (c->done) {
            tsm_session_free(complete);
            tsm_session_free(shown);
        } else {
            tsm_session_free(c->committed);
            tsm_session_free(c->shown);
            c->committed = complete;
            c->shown = shown;
            c->done = true;
        }
    } else if (reset && !c->done) {
        tsm_engine_reset_ayah(c->engine);
    }
}

/* The audio is over: what is left of it is fed, the open take finished, and all of it judged
 * as one batch. */
static bool end_engine(tsm_checker *c) {
    bool reset = false;
    if (c->n_left) {
        tsm_engine_feed(c->engine, c->left, (size_t)c->n_left);
        c->n_left = 0;
        reset |= drain(c);
    }
    tsm_engine_end(c->engine);
    reset |= drain(c);
    settle(c, reset);
    return true;
}

static bool crashed(const tsm_checker *c) { return c->error && !strcmp(c->error, "engine-crashed"); }

bool tsm_checker_feed(tsm_checker *c, const float *samples, size_t n) {
    c->changed = false;
    if (!c->model || crashed(c)) return false;
    if (!c->engine) {
        c->engine = tsm_engine_new(c->model);
        if (!c->engine) {
            c->error = "engine-crashed";
            return false;
        }
        tsm_lane_reset(c->lane);
        c->expecting = 0;
        expect(c);
    }
    if (c->ended && n > 0) {
        /* The microphone was closed and is open again: the apps' stop() and start(). What was
         * graded stays; the lane starts a take afresh and a silent microphone is this one's. */
        c->ended = c->ending = false;
        c->error = NULL;
        tsm_lane_reset(c->lane);
    }
    while (n > 0 && !c->done && !crashed(c)) {
        const size_t take = n < (size_t)(CHUNK - c->n_left) ? n : (size_t)(CHUNK - c->n_left);
        memcpy(c->left + c->n_left, samples, take * sizeof(float));
        c->n_left += (int)take;
        samples += take;
        n -= take;
        if (c->n_left < CHUNK) break;
        tsm_engine_feed(c->engine, c->left, CHUNK);
        c->n_left = 0;
        settle(c, drain(c));
        expect(c);
    }
    return c->changed;
}

bool tsm_checker_feed_pcm16(tsm_checker *c, const int16_t *samples, size_t n) {
    bool changed = false;
    float block[CHUNK];
    while (n > 0) {
        const size_t take = n < CHUNK ? n : CHUNK;
        tsm_policy_pcm16_to_float(samples, (int)take, block);
        changed |= tsm_checker_feed(c, block, take);
        samples += take;
        n -= take;
    }
    c->changed = changed;
    return changed;
}

bool tsm_checker_end(tsm_checker *c) {
    c->changed = false;
    if (!c->engine || c->done || crashed(c)) return false;
    c->ending = true;
    end_engine(c);
    c->ended = true;
    return c->changed;
}

bool tsm_checker_hear(tsm_checker *c, const tsm_cp *phonemes, int n, bool final) {
    c->changed = false;
    judge(c, phonemes, n, final, final);
    return c->changed;
}

const tsm_session *tsm_checker_session(const tsm_checker *c) { return c->shown; }
bool tsm_checker_done(const tsm_checker *c) { return c->done; }
const char *tsm_checker_error(const tsm_checker *c) { return c->error; }
int tsm_checker_sura(const tsm_checker *c) { return c->sura; }

int tsm_checker_current_ayah(const tsm_checker *c) {
    const int current = tsm_session_current_ayah_index(c->shown);
    return current < 0 ? 0 : current >= c->shown->n ? c->shown->n - 1 : current;
}

float tsm_checker_level(const tsm_checker *c, bool *speech) {
    if (speech) *speech = c->speech;
    return c->level;
}

const tsm_cp *tsm_checker_expected(const tsm_checker *c, int ayah_idx, int word_idx, int *n) {
    *n = 0;
    if (ayah_idx < 0 || ayah_idx >= c->shown->n || word_idx < 0 || word_idx >= c->shown->ayahs[ayah_idx].n_words) return NULL;
    const int w = c->ayah_at[ayah_idx] + word_idx;
    *n = c->word_at[w + 1] - c->word_at[w];
    return c->expected.p + c->word_at[w];
}
