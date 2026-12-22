/*
 * TasmeeScript: the model's tokens written in the phoneme script of the span table, so the
 * lane, locator and matcher grade them as they are. The table itself is the phonemizer's text
 * through the same rules (tools/build_tables.py, `convert`); test_grader checks every ayah.
 *
 * Madd classes become runs of the long letter: natural 2, free 4 (munfasil, or before a
 * stop), muttasil 5, lazim 6. Shadda doubles the consonant; ghunnah is not written.
 *
 * The model writes a madd's class from the words, not from how long it was held: a muttasil
 * read in two counts still comes out as muttasil. The length is in the times of the tokens
 * instead (tsm_script_hold), and tsm_script_convert_held writes a free, muttasil or lazim
 * madd that was held no longer than a natural one as a run of three, a length no class has,
 * so the grader can tell a madd measured short from one the model wrote as natural (which it
 * also does to a long madd read fast). Measured on obadx/qdat_bench, the madd of لنآ إنك read
 * by 159 ordinary people: of 39 a hafiz marked as 2 counts or fewer, 30 come out short; of
 * 103 marked as 4 or more, none. On five EveryAyah reciters the model never heard, no
 * muttasil or lazim madd does. A natural madd is not told from a short vowel this way.
 *
 * The same for ghunnah, which the model writes wherever the mushaf has one: a doubled noon
 * or meem after a short vowel, held (from that vowel to the token after the letter) for less
 * than TSM_HOLD_GHUNNAH, is followed by the sign TSM_NO_GHUNNAH. On obadx/qdat, the نّ of
 * إنّك read by 1,505 people: of 298 a hafiz marked as said with no ghunnah, 81 come out so; of
 * 1,206 marked as said with it, 2; and 1 of 353 from the five studio reciters. The measure
 * is coarse (a token's time is a step of 40 ms), so the cut is set where it is nearly never
 * wrong, and most ghunnahs left out pass. In plain seconds it tells the 1,505 apart far
 * better and is useless: it marks half of a fast reciter's.
 *
 * What the times miss, the encoder holds (tsm_recognizer_nasal, fitted by tools/fit_nasal.py):
 * tsm_script_convert_heard also writes TSM_NO_GHUNNAH after a doubled noon or meem, and after a
 * hidden noon, whose rows say no ghunnah was said. On the 159 readers of obadx/qdat_bench, none
 * of them fitted on: 28 of the 40 doubled noons a hafiz marked as said with no ghunnah and none
 * of the 118 said with it; 52 of the 93 hidden noons marked as not hidden and 1 of the 64 that
 * were. The figures of the whole engine are tsm_tajweed's.
 */
#include "tsm_grader.h"

#include <stdlib.h>

#define FATHA 0x064E
#define DAMMA 0x064F
#define KASRA 0x0650

static tsm_cp vowel(char v) { return v == 'a' ? FATHA : v == 'i' ? KASRA : DAMMA; }
static tsm_cp long_of(char v) { return v == 'a' ? 0x0627 : v == 'i' ? 0x06E6 : 0x06E5; }

static bool is_short(tsm_cp c) { return c == 'a' || c == 'i' || c == 'u'; }
static bool is_letter(tsm_cp c) { return tsm_script_is_consonant(&c, 1); }
static int by_value(const void *a, const void *b) {
    const float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

void tsm_script_hold(const tsm_cp *tokens, const float *times, int n, float *hold) {
    for (int i = 0; i < n; i++) hold[i] = 0;
    if (n < 3) return;
    float *spans = tsm_xalloc(sizeof(float) * (size_t)n);
    int syllables = 0;
    for (int i = 1; i + 1 < n; i++) {
        /* Not one closed by a doubled letter: that letter is held, and its token comes late. */
        const bool doubled = i + 2 < n && (tokens[i + 2] == ':' || tokens[i + 2] == '~');
        if (is_short(tokens[i]) && is_letter(tokens[i - 1]) && is_letter(tokens[i + 1]) && !doubled) spans[syllables++] = times[i + 1] - times[i - 1];
    }
    if (syllables >= TSM_HOLD_MIN_SYLLABLES) {
        qsort(spans, (size_t)syllables, sizeof(float), by_value);
        const float unit = syllables & 1 ? spans[syllables / 2] : (spans[syllables / 2 - 1] + spans[syllables / 2]) / 2;
        for (int i = 1; unit > 0 && i + 1 < n; i++) {
            /* A doubled letter is two tokens, and is measured whole. */
            const int from = i - (tokens[i] == ':' || tokens[i] == '~' ? 2 : 1);
            /* Not from the opening of a take: with nothing before them the model gives its
             * first tokens late and all at once (a take that opens on إِنَّ after a breath had
             * the four of ءِنّ inside 0.3 s, where the same sound mid-take took 0.9). */
            if (from >= TSM_HOLD_LEAD) hold[i] = (times[i + 1] - times[from]) / unit;
        }
    }
    free(spans);
}

static void convert(const tsm_cp *tokens, const float *hold, const float *nasal, int n, tsm_buf *out);

void tsm_script_convert(const tsm_cp *tokens, int n, tsm_buf *out) { convert(tokens, NULL, NULL, n, out); }

void tsm_script_convert_held(const tsm_cp *tokens, const float *times, int n, tsm_buf *out) {
    tsm_script_convert_heard(tokens, times, NULL, n, out);
}

void tsm_script_convert_heard(const tsm_cp *tokens, const float *times, const float *nasal, int n, tsm_buf *out) {
    float *hold = tsm_xalloc(sizeof(float) * (size_t)(n > 0 ? n : 1));
    tsm_script_hold(tokens, times, n, hold);
    convert(tokens, hold, nasal, n, out);
    free(hold);
}

static void convert(const tsm_cp *tokens, const float *hold, const float *nasal, int n, tsm_buf *out) {
    const int start = out->n;
    for (int i = 0; i < n; i++) {
        tsm_cp c = tokens[i];
        if (c == 'a' || c == 'i' || c == 'u') {
            tsm_buf_push(out, vowel((char)c));
        } else if (c == 'A' || c == 'I' || c == 'U') {
            char v = (char)(c + ('a' - 'A'));
            tsm_buf_push(out, vowel(v));
            tsm_buf_push(out, long_of(v));
            tsm_buf_push(out, long_of(v));
        } else if (c >= '1' && c <= '9') {
            char v = "aiu"[(c - '1') % 3];
            tsm_buf_push(out, vowel(v));
            /* Only after a plain letter, as it was checked: after a doubled one the time
             * runs from the shadda sign, which comes late, and the madd reads short. */
            const bool cut_short = hold && hold[i] > 0 && hold[i] < TSM_HOLD_SHORT && i >= 1 && is_letter(tokens[i - 1]);
            for (int k = cut_short ? 3 : c >= '7' ? 6 : c >= '4' ? 4 : 5; k > 0; k--) tsm_buf_push(out, long_of(v));
        } else if (c == ':' || c == '~') {
            if (out->n > start) tsm_buf_push(out, out->p[out->n - 1]);
            /* Where the labelled readers were measured: a noon or meem after a short vowel. */
            const bool brief = c == '~' && hold && hold[i] > 0 && hold[i] < TSM_HOLD_GHUNNAH && i >= 2 &&
                               (tokens[i - 1] == 0x0646 || tokens[i - 1] == 0x0645) && is_short(tokens[i - 2]);
            const bool unheard = c == '~' && nasal && i >= 1 && (tokens[i - 1] == 0x0646 || tokens[i - 1] == 0x0645) && nasal[i - 1] < 0;
            if (brief || unheard) tsm_buf_push(out, TSM_NO_GHUNNAH);
        } else if (c == 'N') {
            tsm_buf_push(out, 0x06BA);
            if (nasal && nasal[i] < 0) tsm_buf_push(out, TSM_NO_GHUNNAH);
        } else if (c == 'M') {
            tsm_buf_push(out, 0x06FE);
        } else {
            tsm_buf_push(out, c);
        }
    }
}

bool tsm_script_is_consonant(const tsm_cp *token, int n) {
    return n == 1 && ((token[0] >= 0x0621 && token[0] <= 0x064A) || token[0] == 'N' || token[0] == 'M');
}
