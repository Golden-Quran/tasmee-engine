/*
 * TasmeeScript: the model's tokens written in the phoneme script of the span table, so the
 * lane, locator and matcher grade them as they are. The table itself is the phonemizer's text
 * through the same rules (tools/build_tables.py, `convert`); test_grader checks every ayah.
 *
 * Madd classes become runs of the long letter (free and muttasil 4, lazim 6). Shadda doubles
 * the consonant; ghunnah is not written.
 */
#include "tsm_grader.h"

#define FATHA 0x064E
#define DAMMA 0x064F
#define KASRA 0x0650

static tsm_cp vowel(char v) { return v == 'a' ? FATHA : v == 'i' ? KASRA : DAMMA; }
static tsm_cp long_of(char v) { return v == 'a' ? 0x0627 : v == 'i' ? 0x06E6 : 0x06E5; }

void tsm_script_convert(const tsm_cp *tokens, int n, tsm_buf *out) {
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
            for (int k = c >= '7' ? 6 : 4; k > 0; k--) tsm_buf_push(out, long_of(v));
        } else if (c == ':' || c == '~') {
            if (out->n > start) tsm_buf_push(out, out->p[out->n - 1]);
        } else if (c == 'N') {
            tsm_buf_push(out, 0x06BA);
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
