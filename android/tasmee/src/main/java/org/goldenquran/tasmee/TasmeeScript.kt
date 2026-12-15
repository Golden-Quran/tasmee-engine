package org.goldenquran.tasmee

/**
 * The model's tokens written in the phoneme script of the span table, so the lane, locator and
 * matcher grade them as they are. The table itself (assets tasmee/word_spans.json) is our
 * phonemizer's text through the same rules: tools/build_tables.py, `convert`.
 * Keep both in step (TasmeeScriptTest checks every ayah).
 *
 * Madd classes become runs of the long letter (free 4, muttasil 5, lazim 6). The engine's own
 * text writes a long madd it measured as held no longer than a natural one as a run of 3, and
 * the grader marks that on a muttasil or lazim madd; other lengths are information only. It
 * also writes U+06E1 after a doubled noon or meem it measured as said with no ghunnah.
 * Shadda doubles the consonant; ghunnah is not written.
 */
internal object TasmeeScript {
    /** The tokens (one character each) as one string in the span table's script. */
    fun convert(tokens: CharSequence): String = TasmeeNative.scriptConvert(tokens.toString())

    /** A letter (or a hidden nasal): where a cut between two tokens may fall. */
    fun isConsonant(token: String): Boolean = TasmeeNative.scriptIsConsonant(token)
}
