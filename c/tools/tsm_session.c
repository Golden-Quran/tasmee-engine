/*
 * A whole Tasmee session off the mic: engine + lane + the committed baseline + the tail
 * settle + the ayah reset, as TasmeeChecker (and the app's TasmeeJudge) join them.
 *
 *   tsm_session model.tsm word_spans.json SURA FROM TO [--gap S] [--lag CHUNKS] [--trim] [--expect] [-v] a.wav b.wav ...
 *
 * --expect tells the engine the ayat the reciter is on, as tsm_checker does (tsm_engine_expect).
 *
 * The files are joined with --gap seconds of silence (after --trim cuts each file's own
 * quiet ends). Prints a line for every word that was shown said and later turned WRONG, and,
 * given one file an ayah, a LATE line for every ayah that stood whole on the page more than
 * 1.5 s after its last sound.
 */
#include "tsm_grader.h"
#include "wav.h"

static char *read_file(const char *path, size_t *bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *p = malloc((size_t)n + 1);
    if (fread(p, 1, (size_t)n, f) != (size_t)n) n = 0;
    fclose(f);
    *bytes = (size_t)n;
    return p;
}

static int verbose;
static int expecting = -1;      /* --expect: the ayah the engine was last told to expect; -1: off */
static tsm_table *table;
static tsm_lane *lane;
static tsm_session *committed, *shown;
static int sura, last_reset, reset_due = -1, lag, regressions, dropped_finals, n_resets;
static double now;
static double ayah_end[512], ayah_shown[512];   /* when each ayah's audio ended, and when all of it was first shown */

static void print(const char *tag, const tsm_cp *s, int n) {
    char *u = tsm_utf8_encode(s, n, NULL);
    printf("%6.1f %s %s\n", now, tag, u);
    free(u);
}

static void show(const tsm_session *s) {
    printf("        ");
    for (int a = 0; a < s->n; a++) {
        printf("%d:", s->ayahs[a].number);
        for (int w = 0; w < s->ayahs[a].n_words; w++) putchar("._CHW"[s->ayahs[a].words[w].status]);
        putchar(' ');
    }
    putchar('\n');
}

static void logline(void *ctx, int level, const char *line) { (void)ctx; (void)level; if (verbose) printf("        | %s\n", line); }

static void judge(const tsm_cp *text, int n, bool final, bool tail) {
    tsm_session *s = tsm_session_copy(committed);
    tsm_outcome out = tsm_lane_judge(lane, s, sura, text, n, final, tail);
    if (out != TSM_OUTCOME_GRADED) {
        if (final) { dropped_finals++; print("DROPPED FINAL", text, n); }
        tsm_session_free(s);
        return;
    }
    for (int a = 0; a < s->n; a++)
        for (int w = 0; w < s->ayahs[a].n_words; w++) {
            tsm_word_status was = shown->ayahs[a].words[w].status, is = s->ayahs[a].words[w].status;
            if ((was == TSM_WORD_CORRECT || was == TSM_WORD_HARAKAT) && is == TSM_WORD_WRONG) {
                regressions++;
                printf("%6.1f REGRESSION %d:%d word %d (%s)\n", now, sura, s->ayahs[a].number, w + 1, final ? "final" : "partial");
            }
        }
    if (verbose) show(s);
    for (int a = 0; a < s->n && a < 512; a++) {
        int done = 1;
        for (int w = 0; w < s->ayahs[a].n_words; w++) done &= s->ayahs[a].words[w].status > TSM_WORD_CURRENT;
        if (done && !ayah_shown[a]) ayah_shown[a] = now;
    }
    tsm_session_free(shown);
    shown = tsm_session_copy(s);
    if (final) { tsm_session_free(committed); committed = tsm_session_copy(s); }
    int cur = tsm_session_current_ayah_index(s);
    /* A fresh stream for an ayah the reciter is about to begin, not for one they are inside. */
    if (cur > last_reset && tsm_ayah_first_unjudged_index(&s->ayahs[cur]) <= 0) { last_reset = cur; reset_due = lag; }
    tsm_session_free(s);
}

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage\n"); return 2; }
    const char *error = NULL;
    tsm_model *m = tsm_model_load(argv[1], &error);
    if (!m) { fprintf(stderr, "%s\n", error); return 2; }
    size_t bytes;
    char *json = read_file(argv[2], &bytes);
    table = tsm_table_parse(json, bytes);
    sura = atoi(argv[3]);
    int from = atoi(argv[4]), to = atoi(argv[5]);
    double gap = 0.5;
    int trim = 0, first = 6;
    for (; first < argc && argv[first][0] == '-'; first++) {
        if (!strcmp(argv[first], "--gap")) gap = atof(argv[++first]);
        else if (!strcmp(argv[first], "--lag")) lag = atoi(argv[++first]);
        else if (!strcmp(argv[first], "--trim")) trim = 1;
        else if (!strcmp(argv[first], "--expect")) expecting = 0;
        else if (!strcmp(argv[first], "-v")) verbose = 1;
    }
    /* join */
    float *pcm = calloc(16000, sizeof(float));
    size_t n = 16000;    /* a second of lead */
    for (int i = first; i < argc; i++) {
        size_t k = 0;
        float *p = read_wav(argv[i], &k);
        if (!p) { fprintf(stderr, "%s: bad wav\n", argv[i]); return 2; }
        size_t a = 0, b = k;
        if (trim) {
            while (a + 160 < b) { double e = 0; for (int j = 0; j < 160; j++) e += p[a + j] * p[a + j]; if (e / 160 > 1e-5) break; a += 160; }
            while (b > a + 160) { double e = 0; for (int j = 1; j <= 160; j++) e += p[b - j] * p[b - j]; if (e / 160 > 1e-5) break; b -= 160; }
        }
        size_t g = i + 1 < argc ? (size_t)(gap * 16000) : 32000;
        pcm = realloc(pcm, sizeof(float) * (n + (b - a) + g));
        memcpy(pcm + n, p + a, sizeof(float) * (b - a));
        memset(pcm + n + (b - a), 0, sizeof(float) * g);
        if (i - first < 512) ayah_end[i - first] = (double)(n + (b - a)) / 16000;
        n += (b - a) + g;
        free(p);
    }
    lane = tsm_lane_new(tsm_table_spans, table);
    tsm_lane_set_log(lane, logline, NULL, true);
    committed = tsm_session_of(tsm_table_spans, table, sura, from, to);
    shown = tsm_session_copy(committed);
    tsm_engine *e = tsm_engine_new(m);
    tsm_buf pending = {0};
    int settle = -1;
    tsm_event ev;
    for (size_t at = 0, ended = 0; !ended; at += 1600) {
        now = (double)at / 16000;
        if (at < n) tsm_engine_feed(e, pcm + at, n - at < 1600 ? n - at : 1600);
        else { tsm_engine_end(e); ended = 1; }
        if (reset_due == 0) { tsm_engine_reset_ayah(e); n_resets++; if (verbose) printf("%6.1f RESET\n", now); }
        if (expecting >= 0) {
            /* as tsm_checker: the ayah before the one the reciter is on, the ayah, the two after */
            int cur = tsm_session_current_ayah_index(shown);
            cur = cur < 0 ? 0 : cur >= shown->n ? shown->n - 1 : cur;
            const int number = shown->ayahs[cur].number;
            if (number != expecting) {
                tsm_span rows[4];
                int k = 0;
                for (int a = number - 1; a <= number + 2; a++)
                    if (a >= 1 && tsm_table_get(table, sura, a, &rows[k])) k++;
                tsm_engine_expect(e, rows, k);
                expecting = number;
            }
        }
        if (reset_due >= 0) reset_due--;
        while (tsm_engine_poll(e, &ev)) {
            if (ev.kind == TSM_EVENT_PARTIAL) {
                if (verbose) print("P", ev.text, ev.n);
                tsm_buf_set(&pending, ev.text, ev.n);
                judge(ev.text, ev.n, false, false);
                settle = 4;
            } else if (ev.kind == TSM_EVENT_FINAL) {
                if (verbose) print("F", ev.text, ev.n);
                settle = -1;
                pending.n = 0;
                judge(ev.text, ev.n, true, true);
            }
        }
        if (settle == 0 && pending.n) { if (verbose) printf("%6.1f settle\n", now); judge(pending.p, pending.n, false, true); }
        if (settle >= 0) settle--;
        if (reset_due == 0 && lag == 0) { tsm_engine_reset_ayah(e); n_resets++; reset_due = -1; if (verbose) printf("%6.1f RESET\n", now); }
    }
    int wrong = 0, pend = 0, total = 0;
    for (int a = 0; a < committed->n; a++)
        for (int w = 0; w < committed->ayahs[a].n_words; w++) {
            total++;
            wrong += committed->ayahs[a].words[w].status == TSM_WORD_WRONG;
            pend += committed->ayahs[a].words[w].status <= TSM_WORD_CURRENT;
        }
    /* One file an ayah: how long after its last sound each ayah stood whole on the page. */
    double worst = 0;
    if (argc - first == committed->n)
        for (int a = 0; a < committed->n; a++) {
            const double late = ayah_shown[a] ? ayah_shown[a] - ayah_end[a] : -1;
            if (late > worst) worst = late;
            if (verbose || late > 1.5) printf("LATE %d:%d ended %.1f shown %.1f late %.1f\n", sura, committed->ayahs[a].number, ayah_end[a], ayah_shown[a], late);
        }
    printf("RESULT gap=%.2f lag=%d regressions=%d dropped_finals=%d wrong=%d pending=%d words=%d worst_late=%.1f ", gap, lag, regressions, dropped_finals, wrong, pend, total, worst);
    show(committed);
    return 0;
}
