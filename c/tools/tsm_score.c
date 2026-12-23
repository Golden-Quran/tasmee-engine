/*
 * The engine's benchmark: does it leave a correct recitation alone, and does it point to the
 * word when there is a mistake?
 *
 *     tsm_score model.tsm word_spans.json [--quiet] [--expect] reciter/SSSAAA.wav ...
 *     tsm_score model.tsm word_spans.json --list
 *
 * --expect tells the engine the text it is graded against, as a checker does (tsm_engine_expect):
 * the recitation then goes through the engine once for its own ayah and once for each twin.
 *
 * Every file is one ayah read correctly (EveryAyah's naming: sura and ayah, three digits each).
 * It goes through the engine once, as a microphone would deliver it, and is then graded twice:
 *
 *   - against its own ayah. Any word marked WRONG or HARAKAT is a false alarm.
 *   - against each of its twins: another ayah with the same number of words of which exactly
 *     one differs (1:2 and 37:182, 26:105 and 26:160, ...). To the grader the reciter then
 *     slipped into the similar ayah, the commonest mistake in memorisation, and that one word
 *     is a known mistake said in a real voice. "Pointed to" means that word was marked and no
 *     other was.
 *
 * --list prints the ayat that have a twin (tools/fetch_bench.sh fetches them). Each failing
 * case is a line on stdout unless --quiet; the scores follow. The agreement score is the
 * correlation between the words marked and the words that hold the mistake, over every word
 * of every case, times 100: marking nothing, everything, or at random gives 0. Sound error is
 * the edit distance between what was heard and the ayah's expected phonemes, in the symbols of
 * the phoneme script (a long madd is several).
 *
 * TSM_SCORE_DEBUG=1 writes the grader's own notes for every grading to stderr.
 *
 * What it does not show: a mistake that is no Quranic word (a learner's slip of the tongue),
 * a madd of the wrong length, ghunnah, qalqalah. The audio is always a correct recitation.
 */
#include "tsm_grader.h"
#include "wav.h"

#include <math.h>
#include <time.h>

typedef struct { int sura, ayah, word; } twin_t;

static char *read_file(const char *path, size_t *bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *p = tsm_xalloc((size_t)n + 1);
    if (fread(p, 1, (size_t)n, f) != (size_t)n) n = 0;
    fclose(f);
    *bytes = (size_t)n;
    return p;
}

/* Word j of a row: cuts hold the offset at which each word ends. */
static const tsm_cp *word(const tsm_span *s, int j, int *n) {
    const int from = j ? s->cuts[j - 1] : 0;
    *n = s->cuts[j] - from;
    return s->phonemes + from;
}

/* The ayat that differ from a in exactly one word; returns how many (at most max). */
static int twins(const tsm_table *t, int sura, int ayah, const tsm_span *a, twin_t *out, int max) {
    int found = 0;
    if (a->n_cuts < 3) return 0;
    for (int i = 0; i < tsm_table_size(t) && found < max; i++) {
        tsm_span b;
        int bs, ba, at = -1, differing = 0;
        tsm_table_row(t, i, &bs, &ba, &b);
        if (b.n_cuts != a->n_cuts || (bs == sura && ba == ayah)) continue;
        for (int j = 0; j < a->n_cuts && differing < 2; j++) {
            int an, bn;
            const tsm_cp *aw = word(a, j, &an), *bw = word(&b, j, &bn);
            if (!tsm_cp_eq(aw, an, bw, bn)) { differing++; at = j; }
        }
        if (differing != 1) continue;
        out[found++] = (twin_t){bs, ba, at};
    }
    return found;
}

static void on_log(void *ctx, int level, const char *text) {
    (void)ctx;
    fprintf(stderr, "    %d|%s\n", level, text);
}

/* What a checker expects on sura:ayah: the ayah before it, the ayah, the two after. */
static void expect(tsm_engine *e, tsm_table *table, int sura, int ayah) {
    tsm_span rows[4];
    int n = 0;
    for (int a = ayah - 1; a <= ayah + 2; a++)
        if (a >= 1 && tsm_table_get(table, sura, a, &rows[n])) n++;
    tsm_engine_expect(e, rows, n);
}

/* One recitation through the engine as a microphone would deliver it; its finals. */
static int hear(const tsm_model *m, const float *pcm, size_t n, tsm_table *table, int sura, int ayah, tsm_buf *finals, int max) {
    tsm_engine *e = tsm_engine_new(m);
    if (table) expect(e, table, sura, ayah);
    int n_finals = 0;
    tsm_event ev;
    for (size_t at = 0, ended = 0; !ended; at += 1600) {
        if (at < n) tsm_engine_feed(e, pcm + at, n - at < 1600 ? n - at : 1600);
        else { tsm_engine_end(e); ended = 1; }
        while (tsm_engine_poll(e, &ev))
            if (ev.kind == TSM_EVENT_FINAL && n_finals < max) tsm_buf_append(&finals[n_finals++], ev.text, ev.n);
    }
    tsm_engine_free(e);
    return n_finals;
}

/* Grades the finals of one recitation as sura:ayah. marked[j] says word j was marked WRONG or
 * HARAKAT; line receives the statuses, comma separated. Returns the number of words. */
static int grade(tsm_table *table, const tsm_buf *finals, int n_finals, int sura, int ayah, bool *marked, char *line, size_t line_size) {
    tsm_session *s = tsm_session_of(tsm_table_spans, table, sura, ayah, ayah);
    tsm_lane *lane = tsm_lane_new(tsm_table_spans, table);
    if (getenv("TSM_SCORE_DEBUG")) {
        fprintf(stderr, "  as %d:%d\n", sura, ayah);
        tsm_lane_set_log(lane, on_log, NULL, true);
    }
    for (int i = 0; i < n_finals; i++) tsm_lane_judge(lane, s, sura, finals[i].p, finals[i].n, true, true);
    const int n = s->n ? s->ayahs[0].n_words : 0;
    static const char *names[] = {"PENDING", "PENDING", "CORRECT", "HARAKAT", "WRONG"};   /* CURRENT is still unjudged */
    line[0] = '\0';
    for (int j = 0; j < n; j++) {
        const tsm_word_status st = s->ayahs[0].words[j].status;
        marked[j] = st == TSM_WORD_HARAKAT || st == TSM_WORD_WRONG;
        snprintf(line + strlen(line), line_size - strlen(line), "%s%s", j ? "," : "", names[st]);
    }
    tsm_lane_free(lane);
    tsm_session_free(s);
    return n;
}

/* Levenshtein distance between two code-point strings. */
static int edits(const tsm_cp *a, int an, const tsm_cp *b, int bn) {
    int *row = tsm_xalloc(sizeof(int) * (size_t)(bn + 1));
    for (int j = 0; j <= bn; j++) row[j] = j;
    for (int i = 1; i <= an; i++) {
        int diag = row[0];
        row[0] = i;
        for (int j = 1; j <= bn; j++) {
            const int up = row[j], sub = diag + (a[i - 1] != b[j - 1]);
            row[j] = sub < up + 1 ? (sub < row[j - 1] + 1 ? sub : row[j - 1] + 1) : (up < row[j - 1] ? up + 1 : row[j - 1] + 1);
            diag = up;
        }
    }
    const int d = row[bn];
    free(row);
    return d;
}

static double pct(long a, long b) { return b ? 100.0 * (double)a / (double)b : 0; }

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: tsm_score model.tsm word_spans.json [--quiet] reciter/SSSAAA.wav ...\n       tsm_score model.tsm word_spans.json --list\n"); return 2; }
    size_t bytes = 0;
    char *json = read_file(argv[2], &bytes);
    tsm_table *table = json ? tsm_table_parse(json, bytes) : NULL;
    if (!table) { fprintf(stderr, "%s: not a span table\n", argv[2]); return 2; }
    enum { MAX_TWINS = 16, MAX_WORDS = 256, MAX_FINALS = 64 };
    twin_t tw[MAX_TWINS];

    if (!strcmp(argv[3], "--list")) {
        for (int i = 0; i < tsm_table_size(table); i++) {
            tsm_span a;
            int sura, ayah;
            tsm_table_row(table, i, &sura, &ayah, &a);
            if (twins(table, sura, ayah, &a, tw, 1)) printf("%03d%03d\n", sura, ayah);
        }
        return 0;
    }

    const char *error = NULL;
    tsm_model *m = tsm_model_load(argv[1], &error);
    if (!m) { fprintf(stderr, "%s: %s\n", argv[1], error); return 2; }
    int first = 3, quiet = 0, expecting = 0;
    for (; first < argc && argv[first][0] == '-'; first++) {
        if (!strcmp(argv[first], "--quiet")) quiet = 1;
        else if (!strcmp(argv[first], "--expect")) expecting = 1;
    }

    long files = 0, alarmed = 0, words = 0, words_marked = 0, words_wrong = 0, words_unheard = 0, sounds = 0, sound_errors = 0;
    long cases[3] = {0}, pointed[3] = {0}, caught[3] = {0};     /* the mistake is the ayah's first word, a middle one, its last */
    static const char *places[] = {"first", "middle", "last"};
    long tp = 0, fp = 0, fn = 0, tn = 0;
    double audio = 0;
    bool marked[MAX_WORDS];
    char line[MAX_WORDS * 9];
    const clock_t t0 = clock();
    for (int i = first; i < argc; i++) {
        const char *base = strrchr(argv[i], '/');
        base = base ? base + 1 : argv[i];
        int code = 0;
        tsm_span a;
        if (sscanf(base, "%6d", &code) != 1 || !tsm_table_get(table, code / 1000, code % 1000, &a) || a.n_cuts > MAX_WORDS) {
            fprintf(stderr, "%s: the name does not start with an ayah (SSSAAA)\n", argv[i]);
            continue;
        }
        const int sura = code / 1000, ayah = code % 1000;
        size_t n = 0;
        float *pcm = read_wav(argv[i], &n);
        if (!pcm) { fprintf(stderr, "%s: not a 16 kHz mono PCM16 wav\n", argv[i]); continue; }

        tsm_buf finals[MAX_FINALS] = {{0}};
        const int n_finals = hear(m, pcm, n, expecting ? table : NULL, sura, ayah, finals, MAX_FINALS);
        audio += (double)n / 16000;
        files++;
        tsm_buf joined = {0}, heard = {0};
        for (int k = 0; k < n_finals; k++) tsm_buf_append(&joined, finals[k].p, finals[k].n);
        tsm_strip_whitespace(joined.p, joined.n, &heard);
        sound_errors += edits(heard.p, heard.n, a.phonemes, a.n);
        sounds += a.n;
        tsm_buf_free(&joined);
        tsm_buf_free(&heard);

        /* Read correctly: nothing should be marked. */
        const int n_words = grade(table, finals, n_finals, sura, ayah, marked, line, sizeof line);
        int any = 0;
        for (int j = 0; j < n_words; j++) {
            any |= marked[j];
            words_marked += marked[j];
            if (marked[j]) fp++; else tn++;
        }
        for (const char *p = line; (p = strstr(p, "PENDING")) != NULL; p++) words_unheard++;
        for (const char *p = line; (p = strstr(p, "WRONG")) != NULL; p++) words_wrong++;
        words += n_words;
        alarmed += any;
        if (any && !quiet) printf("false alarm\t%s\t%d:%d\t%s\n", argv[i], sura, ayah, line);

        /* Read as each twin: exactly the differing word should be marked. */
        const int n_twins = twins(table, sura, ayah, &a, tw, MAX_TWINS);
        for (int k = 0; k < n_twins; k++) {
            /* Told to expect the twin, the engine hears the recitation again. */
            tsm_buf again[MAX_FINALS] = {{0}};
            const int n_again = expecting ? hear(m, pcm, n, table, tw[k].sura, tw[k].ayah, again, MAX_FINALS) : 0;
            grade(table, expecting ? again : finals, expecting ? n_again : n_finals, tw[k].sura, tw[k].ayah, marked, line, sizeof line);
            for (int q = 0; q < n_again; q++) tsm_buf_free(&again[q]);
            int others = 0;
            for (int j = 0; j < n_words; j++) {
                if (j == tw[k].word) { if (marked[j]) tp++; else fn++; }
                else { others |= marked[j]; if (marked[j]) fp++; else tn++; }
            }
            const int hit = marked[tw[k].word], place = tw[k].word == 0 ? 0 : tw[k].word == n_words - 1 ? 2 : 1;
            cases[place]++;
            caught[place] += hit;
            pointed[place] += hit && !others;
            if (!(hit && !others) && !quiet)
                printf("%s\t%s\tas %d:%d word %d (%s)\t%s\n", hit ? "also marked" : "missed", argv[i], tw[k].sura, tw[k].ayah,
                       tw[k].word + 1, places[place], line);
        }
        for (int k = 0; k < n_finals; k++) tsm_buf_free(&finals[k]);
        free(pcm);
    }
    const double seconds = (double)(clock() - t0) / CLOCKS_PER_SEC;
    if (!files) { fprintf(stderr, "no recitation was read\n"); return 2; }

    const long all_cases = cases[0] + cases[1] + cases[2], all_pointed = pointed[0] + pointed[1] + pointed[2],
               all_caught = caught[0] + caught[1] + caught[2];
    const double denom = sqrt((double)(tp + fp) * (double)(tp + fn) * (double)(tn + fp) * (double)(tn + fn));
    printf("\nCorrect recitations: %ld (%.1f min)\n", files, audio / 60);
    printf("  sound error                        %5.2f%%  (%ld of %ld symbols of the phoneme script)\n", pct(sound_errors, sounds), sound_errors, sounds);
    printf("  with a word marked (false alarm)   %5.1f%%  (%ld)\n", pct(alarmed, files), alarmed);
    printf("  words marked                       %5.1f%%  (%ld of %ld)\n", pct(words_marked, words), words_marked, words);
    printf("  words marked WRONG                 %5.2f%%  (%ld)\n", pct(words_wrong, words), words_wrong);
    printf("  words not heard                    %5.1f%%  (%ld)\n", pct(words_unheard, words), words_unheard);
    printf("One known mistake (read as a twin ayah): %ld\n", all_cases);
    printf("  pointed to (that word, no other)   %5.1f%%  (%ld)\n", pct(all_pointed, all_cases), all_pointed);
    printf("  caught (that word marked)          %5.1f%%  (%ld)\n", pct(all_caught, all_cases), all_caught);
    for (int k = 0; k < 3; k++)
        printf("    in the ayah's %-6s word         %5.1f%% pointed to, %5.1f%% caught  (%ld)\n", places[k], pct(pointed[k], cases[k]), pct(caught[k], cases[k]), cases[k]);
    printf("Agreement score                      %5.1f  (0 to 100)\n", denom > 0 ? 100.0 * ((double)tp * (double)tn - (double)fp * (double)fn) / denom : 0);
    printf("Speed: %.1f s of audio in %.1f s, %.1f times real time\n", audio, seconds, seconds > 0 ? audio / seconds : 0);
    tsm_model_free(m);
    tsm_table_free(table);
    free(json);
    return 0;
}
