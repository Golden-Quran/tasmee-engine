/*
 * TasmeePhonemeText: a phoneme string (the span table's script) back into Arabic a reciter
 * can read. The script is phonetic: madd is a run of the long vowel, gemination a repeated
 * consonant, long u/i a small waw/yeh, every wasl or hamza a hamza. A best-effort
 * orthography, not a spelling: it keeps the short vowels, because a wrong one is often the
 * whole report.
 */
#include "tsm_grader.h"

#define FATHA 0x064E
#define DAMMA 0x064F
#define KASRA 0x0650
#define SHADDA 0x0651

static bool is_vowel(tsm_cp c) { return c == FATHA || c == DAMMA || c == KASRA; }

/* Tajweed-only marks with no letter of their own. */
static bool dropped(tsm_cp c) { return c == 0x0687 || c == 0x06EA || c == 0x06DC || c == 0x0640 || c == 0x0619 || c == TSM_NO_GHUNNAH || c == TSM_NO_QALQALAH || c == TSM_HEAD_HEARD; }

/* Sun letters: a hamza with fatha + a geminated one is the assimilated article. */
static bool sun(tsm_cp c) { return c == 0x062A || c == 0x062B || (c >= 0x062F && c <= 0x0638) || c == 0x0644; }

void tsm_text_readable(const tsm_cp *phonemes, int n, tsm_buf *out) {
    tsm_buf s = {0};
    for (int i = 0; i < n; i++) {
        tsm_cp c = phonemes[i];
        if (dropped(c)) continue;
        if (c == 0x06BA || c == 0x06FE) c = 0x0646;
        else if (c == 0x0672) c = 0x0627;
        tsm_buf_push(&s, c);
    }
    int i = 0;
    /* Word-initial hamza: the article, or a real hamza carried by the vowel. */
    if (s.n > 1 && s.p[0] == 0x0621 && is_vowel(s.p[1])) {
        bool has_after = s.n > 2;
        tsm_cp after = has_after ? s.p[2] : 0;
        bool third_vowel = s.n > 3 && is_vowel(s.p[3]);
        bool geminate = has_after && s.n > 3 && s.p[3] == after;
        if (s.p[1] == FATHA && has_after && after == 0x0644 && !third_vowel) {
            tsm_buf_push(out, 0x0627);
        } else if (s.p[1] == FATHA && geminate && sun(after)) {
            tsm_buf_push(out, 0x0627);
            tsm_buf_push(out, 0x0644);
        } else {
            tsm_buf_push(out, s.p[1] == KASRA ? 0x0625 : 0x0623);
            tsm_buf_push(out, s.p[1]);
        }
        i = 2;
    }
    while (i < s.n) {
        tsm_cp c = s.p[i];
        int run = 1;
        while (i + run < s.n && s.p[i + run] == c) run++;
        if (c == 0x0627 || c == 0x06E5 || c == 0x06E6) {
            tsm_buf_push(out, c == 0x06E5 ? 0x0648 : c == 0x06E6 ? 0x064A : 0x0627);
        } else if (run >= 2 && !is_vowel(c)) {
            tsm_buf_push(out, c);
            tsm_buf_push(out, SHADDA);
        } else {
            for (int k = 0; k < run; k++) tsm_buf_push(out, c);
        }
        i += run;
    }
    tsm_buf_free(&s);
}

bool tsm_text_ends_in_ta_marbuta(const tsm_cp *text, int n) {
    for (int i = n - 1; i >= 0; i--)
        if (text[i] >= 0x0621 && text[i] <= 0x064A) return text[i] == 0x0629;
    return false;
}
