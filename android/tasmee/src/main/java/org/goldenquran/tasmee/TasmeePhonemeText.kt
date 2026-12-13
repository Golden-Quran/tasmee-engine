package org.goldenquran.tasmee

/**
 * Turns a phoneme string (the span table's script) back into Arabic a reciter can read.
 *
 * The model's alphabet is phonetic: madd is written as a run of the long
 * vowel (`لَااهِ`), gemination as a repeated consonant (`رَببِ`), long u/i as a
 * small waw/yeh (`مِۦۦۦۦن`), and every wasl or hamza as `ء`. Shown raw in the
 * error card it read as garbage — and the small marks are not even in the
 * mushaf page font. This is a best-effort orthography, not a spelling: it
 * keeps the short vowels, because a wrong one is often the whole report.
 */
object TasmeePhonemeText {

    private const val FATHA = 'َ'
    private const val DAMMA = 'ُ'
    private const val KASRA = 'ِ'
    private const val SHADDA = 'ّ'

    /** Tajweed-only marks with no letter of their own. */
    private val DROPPED = setOf('ڇ', '۪', 'ۜ', 'ـ', 'ؙ')

    /** Sun letters: `ءَ` + a geminated one is the assimilated article. */
    private val SUN = setOf('ت', 'ث', 'د', 'ذ', 'ر', 'ز', 'س', 'ش', 'ص', 'ض', 'ط', 'ظ', 'ل')

    fun readable(phonemes: String): String {
        val s = phonemes.filterNot { it in DROPPED }.map {
            when (it) {
                'ں', '۾' -> 'ن'
                'ٲ' -> 'ا'
                else -> it
            }
        }.joinToString("")
        if (s.isEmpty()) return ""

        val out = StringBuilder(s.length)
        var i = 0
        // Word-initial hamza: the article, or a real hamza carried by the vowel.
        if (s[0] == 'ء' && s.length > 1 && s[1] in VOWELS) {
            val after = s.getOrNull(2)
            val geminate = after != null && s.getOrNull(3) == after
            when {
                s[1] == FATHA && after == 'ل' && s.getOrNull(3) !in VOWELS -> { out.append('ا'); i = 2 }
                s[1] == FATHA && geminate && after in SUN -> { out.append("ال"); i = 2 }
                else -> {
                    out.append(
                        when (s[1]) {
                            KASRA -> 'إ'
                            else -> 'أ'
                        }
                    ).append(s[1])
                    i = 2
                }
            }
        }
        while (i < s.length) {
            val c = s[i]
            var run = 1
            while (i + run < s.length && s[i + run] == c) run++
            when {
                c == 'ا' || c == 'ۥ' || c == 'ۦ' -> out.append(
                    when (c) {
                        'ۥ' -> 'و'
                        'ۦ' -> 'ي'
                        else -> 'ا'
                    }
                )
                run >= 2 && c !in VOWELS -> out.append(c).append(SHADDA)
                else -> repeat(run) { out.append(c) }
            }
            i += run
        }
        return out.toString()
    }

    private val VOWELS = setOf(FATHA, DAMMA, KASRA)
}
