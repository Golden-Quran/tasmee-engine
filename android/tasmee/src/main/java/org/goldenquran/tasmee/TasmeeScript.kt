package org.goldenquran.tasmee

/**
 * The model's tokens written in the phoneme script of the span table, so the lane, locator and
 * matcher grade them as they are. The table itself (assets tasmee/word_spans.json) is our
 * phonemizer's text through the same rules: tools/build_tables.py, `convert`.
 * Keep both in step (TasmeeScriptTest checks every ayah).
 *
 * Madd classes become runs of the long letter (free and muttasil 4, lazim 6): the lane reports
 * madd length as information only. Shadda doubles the consonant; ghunnah is not written.
 */
internal object TasmeeScript {
    private const val FATHA = 'َ'
    private const val KASRA = 'ِ'
    private const val DAMMA = 'ُ'

    private fun vowel(v: Char) = when (v) { 'a' -> FATHA; 'i' -> KASRA; else -> DAMMA }
    private fun long(v: Char) = when (v) { 'a' -> 'ا'; 'i' -> 'ۦ'; else -> 'ۥ' }

    /** The tokens (one character each) as one string in the span table's script. */
    fun convert(tokens: CharSequence): String = buildString {
        for (c in tokens) when (c) {
            'a', 'i', 'u' -> append(vowel(c))
            'A', 'I', 'U' -> c.lowercaseChar().let { append(vowel(it)).append(long(it)).append(long(it)) }
            in '1'..'9' -> {
                val v = "aiu"[(c - '1') % 3]
                append(vowel(v))
                repeat(if (c >= '7') 6 else 4) { append(long(v)) }
            }
            ':', '~' -> if (isNotEmpty()) append(last())
            'N' -> append('ں')
            'M' -> append('۾')
            else -> append(c)
        }
    }

    /** A letter (or a hidden nasal): where a cut between two tokens may fall. */
    fun isConsonant(token: String): Boolean =
        token.length == 1 && (token[0] in 'ء'..'ي' || token[0] == 'N' || token[0] == 'M')
}
