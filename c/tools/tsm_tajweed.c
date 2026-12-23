/*
 * The tajweed score: when an ordinary reader breaks a rule of tajweed, does the engine hear it?
 *
 *     tsm_tajweed model.tsm word_spans.json tools/data/tajweed [--bench] [--clips] [--expect]
 *
 * The folder holds what tools/fetch_tajweed.sh fetched: 1,505 people, children among them,
 * reading the end of 5:109 (قالوا لا علم لنا إنك أنت علام الغيوب), and labels.tsv with what a
 * hafiz heard at nine spots of it: the length of each madd, and whether the ghunnah of إنّك,
 * the ikhfa of أنت and the qalqalah of الغيوب were said. --bench keeps the 159 clips that carry
 * every mark (obadx/qdat_bench); the others mark ghunnah and ikhfa only. The others are also
 * what the ghunnah and ikhfa weights were fitted on (tools/fit_nasal.py), so for those two rules
 * only --bench is a test. --clips adds a line
 * per clip: its marks, what the model wrote at the nine spots, the grader's verdicts, and whether the
 * stop on the ب was heard as said with no qalqalah.
 *
 * Each clip goes through the engine once, with a second of quiet after it as an open mic gives:
 * the clips were cut where the voice ends, often at the ب itself, and the release is judged by
 * what follows the closure. Two things are read at every spot:
 *
 *   heard   the engine wrote the mistake itself there: a short vowel for a madd, a natural
 *           madd for a long one (it measures how long one was held, tsm_script_hold), a
 *           plain shadda for the ghunnah, a plain noon for the ikhfa (the model's own token, or
 *           what the encoder says of it, tsm_recognizer_nasal), and no release after the
 *           ب of الغيوب (what the encoder says of it, tsm_recognizer_nasal). Anything else it
 *           wrote instead ("other": a lost word, another letter) counts as not heard.
 *   marked  the grader marked the word WRONG or HARAKAT, graded as 5:109 from its eighth
 *           word, as the app would. A word is also marked for a wrong letter, which nobody
 *           labelled, so this is no clean false-alarm rate.
 *
 * The score of a rule is the agreement between "heard" and the label, as in tsm_score: the
 * correlation over all its spots, times 100; hearing nothing, everything, or at random gives
 * 0. F1 is the mean of the two classes' F1, the figure the papers on this benchmark give.
 * The madd lengths are in counts (harakat): 1 for a short vowel, 2 natural, 4, 6. The madd
 * of لنآ إنك read in two counts is no mistake (a munfasil may be), but it is the one long madd
 * with enough marks to tell whether a long madd read short is heard: 2 or fewer against 4 or
 * more, the few marked 3 left out.
 *
 * What it does not show: the labels are one person's ear, and on the 159 clips two labellers
 * disagree on the ghunnah of 9% and the ikhfa of 17%. One ayah, so nothing here says how a
 * rule fares on other letters. Heavy and light letters are not marked at all.
 */
#include "tsm_grader.h"
#include "tsm_recognizer.h"
#include "wav.h"

#include <math.h>

/* The eight words in the model's tokens, as the mushaf has them (Tests/fixtures/phonemes.txt). */
static const char TEXT[] = "قAلUلAعiلمaلaن4ءiن~aكaءaNتaعaل:Aمuلغuي6ب";
enum { FIRST_WORD = 7, SPOTS = 9, RULES = 5 };

/* The labelled spots, in the order of labels.tsv: where in TEXT, and in which word of the ayah. */
static const struct { tsm_cp token; int at, word; } spot[SPOTS] = {
    {'A', 1, 7}, {'U', 3, 7}, {'A', 5, 8}, {'4', 14, 10}, {'~', 18, 11}, {'N', 24, 12}, {'A', 31, 13}, {'6', 38, 14}, {0x0628, 39, 14},
};
static const char *rule_name[RULES] = {"natural madd cut short", "long madd read short", "ghunnah left out", "ikhfa left out", "qalqalah left out"};
static int rule_of(int s) { return s == 3 ? 1 : s == 4 ? 2 : s == 5 ? 3 : s == 8 ? 4 : s == 7 ? -1 : 0; }

/* The counts a token holds its vowel for; 0 when it is no vowel. */
static int counts(tsm_cp c) {
    if (c == 'a' || c == 'i' || c == 'u') return 1;
    if (c == 'A' || c == 'I' || c == 'U') return 2;
    return c >= '1' && c <= '6' ? 4 : c >= '7' && c <= '9' ? 6 : 0;
}

/* The engine's own rules (tsm_script_convert_heard): a long madd held no longer than a natural
 * one is one, whatever class the model wrote; a ghunnah held too briefly, or that the encoder
 * did not hear, is a shadda; and a hidden noon the encoder heard as plain is a noon. */
static void shorten(tsm_cp *tokens, const float *times, const float *nasal, int n) {
    float *hold = tsm_xalloc(sizeof(float) * (size_t)(n > 0 ? n : 1));
    tsm_script_hold(tokens, times, n, hold);
    for (int i = 0; i < n; i++)
        if (tokens[i] >= '1' && tokens[i] <= '9' && hold[i] > 0 && hold[i] < TSM_HOLD_SHORT && tsm_script_is_consonant(&tokens[i - 1], 1)) tokens[i] = (tsm_cp)"AIU"[(tokens[i] - '1') % 3];
        else if (tokens[i] == '~' && hold[i] > 0 && hold[i] < TSM_HOLD_GHUNNAH && i >= 2 && (tokens[i - 1] == 0x0646 || tokens[i - 1] == 0x0645) &&
                 (tokens[i - 2] == 'a' || tokens[i - 2] == 'i' || tokens[i - 2] == 'u')) tokens[i] = ':';
        else if (tokens[i] == '~' && i >= 1 && (tokens[i - 1] == 0x0646 || tokens[i - 1] == 0x0645) && nasal[i - 1] < 0) tokens[i] = ':';
        else if (tokens[i] == 'N' && nasal[i] < 0) tokens[i] = 0x0646;
    free(hold);
}

/* The mistake as the model would write it at a spot, for the three rules it has a sign for
 * (the qalqalah is measured on the audio instead). */
static bool is_mistake(int s, tsm_cp got) {
    return s == 4 ? got == ':' : s == 5 ? got == 0x0646 : s == 3 ? counts(got) == 1 || counts(got) == 2 : s != 8 && counts(got) == 1;
}

/* got[i] = the heard token matched to text[i] by the cheapest alignment, 0 when it was skipped. */
static void align(const tsm_cp *text, int n, const tsm_cp *heard, int m, tsm_cp *got) {
    int *d = tsm_xalloc(sizeof(int) * (size_t)((n + 1) * (m + 1)));
#define D(i, j) d[(i) * (m + 1) + (j)]
    for (int i = 0; i <= n; i++) D(i, 0) = i;
    for (int j = 0; j <= m; j++) D(0, j) = j;
    for (int i = 1; i <= n; i++)
        for (int j = 1; j <= m; j++) {
            const int sub = D(i - 1, j - 1) + (text[i - 1] != heard[j - 1]), del = D(i - 1, j) + 1, ins = D(i, j - 1) + 1;
            D(i, j) = sub <= del && sub <= ins ? sub : del < ins ? del : ins;
        }
    memset(got, 0, sizeof(tsm_cp) * (size_t)n);
    for (int i = n, j = m; i > 0 && j > 0;) {
        if (D(i, j) == D(i - 1, j - 1) + (text[i - 1] != heard[j - 1])) { got[i - 1] = heard[j - 1]; i--; j--; }
        else if (D(i, j) == D(i - 1, j) + 1) i--;
        else j--;
    }
#undef D
    free(d);
}

static double pct(long a, long b) { return b ? 100.0 * (double)a / (double)b : 0; }
static double f1(long tp, long fp, long fn) { return 2 * tp + fp + fn ? 2.0 * (double)tp / (double)(2 * tp + fp + fn) : 0; }

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: tsm_tajweed model.tsm word_spans.json tools/data/tajweed [--bench] [--clips] [--expect]\n"); return 2; }
    int bench = 0, clips = 0, expecting = 0;
    for (int i = 4; i < argc; i++) { bench |= !strcmp(argv[i], "--bench"); clips |= !strcmp(argv[i], "--clips"); expecting |= !strcmp(argv[i], "--expect"); }
    const char *error = NULL;
    tsm_model *m = tsm_model_load(argv[1], &error);
    if (!m) { fprintf(stderr, "%s: %s\n", argv[1], error); return 2; }
    char path[1024], *json = NULL;
    FILE *f = fopen(argv[2], "rb");
    long size = 0;
    if (f) { fseek(f, 0, SEEK_END); size = ftell(f); rewind(f); json = tsm_xalloc((size_t)size + 1); size = (long)fread(json, 1, (size_t)size, f); fclose(f); }
    tsm_table *table = json ? tsm_table_parse(json, (size_t)size) : NULL;
    if (!table) { fprintf(stderr, "%s: not a span table\n", argv[2]); return 2; }
    snprintf(path, sizeof path, "%s/labels.tsv", argv[3]);
    FILE *labels = fopen(path, "r");
    if (!labels) { fprintf(stderr, "%s: run tools/fetch_tajweed.sh first\n", path); return 2; }

    tsm_buf text = {0};
    tsm_utf8_decode(TEXT, sizeof TEXT - 1, &text);
    tsm_cp *got = tsm_xalloc(sizeof(tsm_cp) * (size_t)text.n);
    for (int k = 0; k < SPOTS; k++)
        if (spot[k].at >= text.n || text.p[spot[k].at] != spot[k].token) { fprintf(stderr, "spot %d is not on its token\n", k); return 2; }
    tsm_recognizer *r = tsm_recognizer_new(m);
    static float silence[16000];
    /* [rule][said wrong][heard], and the same for marked; other = wrote neither form. */
    long heard[RULES][2][2] = {{{0}}}, marked[RULES][2][2] = {{{0}}}, other[RULES][2] = {{0}};
    long files = 0, unheard = 0, words_marked = 0, len_n[3] = {0};
    double len_err[3] = {0}, audio = 0;
    char line[512], id[64], source[16];
    int age, label[SPOTS];
    while (fgets(line, sizeof line, labels)) {
        if (sscanf(line, "%63s %15s %d %d %d %d %d %d %d %d %d %d", id, source, &age, &label[0], &label[1], &label[2], &label[3],
                   &label[4], &label[5], &label[6], &label[7], &label[8]) != 12) continue;   /* the header */
        if (bench && strcmp(source, "bench")) continue;
        snprintf(path, sizeof path, "%s/%s.wav", argv[3], id);
        size_t n = 0;
        float *pcm = read_wav(path, &n);
        if (!pcm) { fprintf(stderr, "%s: not a 16 kHz mono PCM16 wav\n", path); continue; }
        pcm = tsm_xrealloc(pcm, sizeof(float) * (n + 16000));
        memset(pcm + n, 0, sizeof(float) * 16000);

        /* What the model wrote, the whole clip at once. */
        tsm_buf tokens = {0};
        tsm_recognizer_reset(r);
        tsm_recognizer_accept(r, pcm, n);
        tsm_recognizer_accept(r, silence, 16000);
        tsm_recognizer_finish(r);
        for (int t = 0; t < tsm_recognizer_count(r); t++) {
            const char *token = tsm_model_token(m, tsm_recognizer_tokens(r)[t]);
            tsm_utf8_decode(token, strlen(token), &tokens);
        }
        double qal_at = -1;
        for (int t = 0; t < tokens.n && tokens.n == tsm_recognizer_count(r); t++)
            if (tokens.p[t] == 0x0628) qal_at = tsm_recognizer_times(r)[t];
        bool qal_missing = qal_at >= 0 && tsm_qalqalah_missing(pcm, n + 16000, qal_at);
        if (tsm_recognizer_judges_stops(r) && tokens.n == tsm_recognizer_count(r))      /* as the engine: the encoder's verdict */
            for (int t = 0; t < tokens.n; t++) if (tokens.p[t] == 0x0628) qal_missing = tsm_recognizer_nasal(r)[t] < 0;
        if (tokens.n == tsm_recognizer_count(r)) shorten(tokens.p, tsm_recognizer_times(r), tsm_recognizer_nasal(r), tokens.n);
        align(text.p, text.n, tokens.p, tokens.n, got);

        /* What the app would show: the engine's finals, graded from the eighth word on. */
        tsm_session *s = tsm_session_of(tsm_table_spans, table, 5, 109, 109);
        tsm_lane *lane = tsm_lane_new(tsm_table_spans, table);
        for (int j = 0; j < FIRST_WORD; j++) tsm_session_exclude(s, (tsm_word_ref){0, j});
        tsm_session_advance_cursor_after(s, (tsm_word_ref){0, FIRST_WORD - 1});
        tsm_engine *e = tsm_engine_new(m);
        if (expecting) {            /* as a checker on 5:109 (tsm_engine_expect) */
            tsm_span rows[4];
            int k = 0;
            for (int a = 108; a <= 111; a++) if (tsm_table_get(table, 5, a, &rows[k])) k++;
            tsm_engine_expect(e, rows, k);
        }
        tsm_event ev;
        for (size_t at = 0, ended = 0; !ended; at += 1600) {
            if (at < n + 16000) tsm_engine_feed(e, pcm + at, n + 16000 - at < 1600 ? n + 16000 - at : 1600);
            else { tsm_engine_end(e); ended = 1; }
            while (tsm_engine_poll(e, &ev))
                if (ev.kind == TSM_EVENT_FINAL) tsm_lane_judge(lane, s, 5, ev.text, ev.n, true, true);
        }
        const tsm_word *w = s->ayahs[0].words;
        files++;
        audio += (double)n / 16000;
        for (int j = FIRST_WORD; j < s->ayahs[0].n_words; j++) {
            unheard += w[j].status < TSM_WORD_CORRECT;
            words_marked += w[j].status > TSM_WORD_CORRECT;
        }

        for (int k = 0; k < SPOTS; k++) {
            const tsm_cp g = got[spot[k].at];
            const int rule = rule_of(k), kind = k == 3 ? 1 : k == 7 ? 2 : 0;
            if (label[k] < 0) continue;
            if (k != 4 && k != 5 && k != 8) { len_err[kind] += fabs((double)counts(g) - label[k]); len_n[kind]++; }
            if (rule < 0 || (k == 5 && label[k] == 1) || (k == 3 && label[k] == 3)) continue;   /* a half ikhfa is neither */
            const int wrong = rule == 0 ? label[k] < 2 : rule == 1 ? label[k] <= 2 : label[k] == 0;
            const int hit = k == 8 ? g == 0x0628 && qal_missing : is_mistake(k, g);
            heard[rule][wrong][hit]++;
            marked[rule][wrong][w[spot[k].word].status > TSM_WORD_CORRECT]++;
            other[rule][wrong] += !hit && g != spot[k].token;
        }
        if (clips) {
            printf("%s\t%s\t%d", id, source, age);
            for (int k = 0; k < SPOTS; k++) printf("\t%d", label[k]);
            printf("\t");
            for (int k = 0; k < SPOTS; k++) {
                char *utf8 = tsm_utf8_encode(&got[spot[k].at], got[spot[k].at] ? 1 : 0, NULL);
                printf("%s%s", k ? " " : "", *utf8 ? utf8 : "-");
                free(utf8);
            }
            printf("\t");
            for (int j = FIRST_WORD; j < s->ayahs[0].n_words; j++) putchar("..cHW"[w[j].status]);
            printf("\t%s\n", got[spot[8].at] == 0x0628 && qal_missing ? "no-qalqalah" : "-");
        }
        tsm_engine_free(e);
        tsm_lane_free(lane);
        tsm_session_free(s);
        tsm_buf_free(&tokens);
        free(pcm);
    }
    fclose(labels);
    if (!files) { fprintf(stderr, "no clip was read\n"); return 2; }

    printf("\nClips: %ld (%.1f min), %ld words; %.1f%% of words marked, %.1f%% not heard\n\n", files, audio / 60, files * 8,
           pct(words_marked, files * 8), pct(unheard, files * 8));
    printf("%-24s %25s   %25s\n", "", "said wrong", "said right");
    printf("%-24s %6s %6s %6s %5s   %6s %6s %6s %5s   %5s %5s\n", "", "spots", "heard", "marked", "other", "spots", "heard", "marked", "other", "score", "F1");
    double total = 0;
    for (int k = 0; k < RULES; k++) {
        const long tp = heard[k][1][1], fn = heard[k][1][0], fp = heard[k][0][1], tn = heard[k][0][0];
        const double denom = sqrt((double)(tp + fp) * (double)(tp + fn) * (double)(tn + fp) * (double)(tn + fn));
        const double score = denom > 0 ? 100.0 * ((double)tp * (double)tn - (double)fp * (double)fn) / denom : 0;
        total += score;
        printf("%-24s %6ld %5.1f%% %5.1f%% %5ld   %6ld %5.1f%% %5.1f%% %5ld   %5.1f %5.2f\n", rule_name[k], tp + fn, pct(tp, tp + fn),
               pct(marked[k][1][1], tp + fn), other[k][1], fp + tn, pct(fp, fp + tn), pct(marked[k][0][1], fp + tn), other[k][0],
               score, (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2);
    }
    static const char *kinds[] = {"natural", "munfasil (لنآ إنك)", "at the stop (الغيوب)"};
    printf("\nMadd length, mean error in counts:");
    for (int k = 0; k < 3; k++) printf("  %s %.2f (%ld)", kinds[k], len_n[k] ? len_err[k] / (double)len_n[k] : 0, len_n[k]);
    printf("\nTajweed score                 %5.1f  (0 to 100, the mean of the five rows)\n", total / RULES);
    tsm_recognizer_free(r);
    tsm_model_free(m);
    tsm_table_free(table);
    return 0;
}
