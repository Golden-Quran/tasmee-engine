package org.goldenquran.tasmee

import org.goldenquran.tasmee.TasmeePhonemeMatcher.DROPPED
import org.goldenquran.tasmee.TasmeePhonemeMatcher.Grade
import org.goldenquran.tasmee.TasmeePhonemeMatcher.UNSURE
import org.goldenquran.tasmee.TasmeePhonemeMatcher.VOWELS

/**
 * The two halves of [TasmeePhonemeMatcher.grade] that work on raw indices:
 * landing the heard skeleton on the expected one, and comparing the vowels
 * and madd of a word once its consonants have landed.
 */
internal object TasmeePhonemeAlignment {

    /**
     * Monotone alignment of [heard] onto [expected]: per index of
     * [expected], the index in [heard] it consumed (-1 where nothing was
     * said), and the stretch of [heard], from [start] until [end], that
     * [expected] covers.
     */
    class Alignment(val land: IntArray, val start: Int, val end: Int)

    /**
     * Plain Levenshtein traceback — both strings are one ayah, so the matrix
     * is at most about 1100 x 1100 and runs in well under a frame.
     *
     * Free at both ends of [heard]. At the far end [expected] may finish
     * anywhere in [heard], and what follows costs nothing. A segment is not
     * bounded by the ayah it started in — the reciter runs on into the next
     * one — and a global alignment reached for the last consonant of the
     * ayah anywhere in that surplus (the ن of للمتقين landed on the ن of
     * الذين three words on) and dragged the next ayah into the last word.
     * The surplus is reported as the point where the ayah ended instead;
     * ties go to the earliest end.
     *
     * At the near end, what [heard] has before [expected] begins costs
     * nothing either. A reciter talks, or reads from the wrong page, and
     * then finds their place without the pause an endpoint needs, so one
     * segment carries both. Anchored at the start, the alignment did not
     * skip the wrong words: substituting the ayah over them one for one
     * was cheaper than inserting them all and deleting the words not
     * reached yet, so the ayah lay scattered across them, the segment read
     * as noise, and nothing was graded until the stream was reset by hand.
     * Whether the skipped stretch may be let go is the matcher's call
     * ([TasmeePhonemeMatcher.AyahResult.anchored]); here it is reported as
     * [Alignment.start].
     *
     * Ties inside the traceback go the same way: a heard consonant that
     * could land in two places at equal cost lands on the EARLIER one.
     * Checking the match before the deletion did the opposite, and on a
     * partial that ends in a repeated consonant — every hypothesis that
     * stops mid-ayah is one — the last heard consonant landed on the last
     * such consonant of the ayah: the ا of ذلك الكتا closed لا three words
     * on, the head of الذين يؤمنون landed scattered across all of 2:4, and
     * the word being spoken was judged as if the reciter had passed it.
     */
    fun alignTo(expected: String, heard: String): Alignment {
        val dp = matrix(expected, heard)
        val end = freeEnd(dp, expected.length)
        return traceback(dp, expected, heard, end)
    }

    /**
     * The Levenshtein matrix of [expected] (rows) against [heard] (columns).
     * Row 0 stays at zero: a heard prefix is free, see [alignTo].
     */
    fun matrix(expected: String, heard: String): Array<IntArray> {
        val n = expected.length
        val m = heard.length
        val dp = Array(n + 1) { IntArray(m + 1) }
        for (i in 1..n) dp[i][0] = i
        for (i in 1..n) {
            val e = expected[i - 1]
            val row = dp[i]
            val prev = dp[i - 1]
            for (j in 1..m) {
                val sub = prev[j - 1] + if (e == heard[j - 1]) 0 else 1
                val del = prev[j] + 1
                val ins = row[j - 1] + 1
                row[j] = minOf(sub, del, ins)
            }
        }
        return dp
    }

    /** The cheapest point in the heard string for the expected one to end; ties to the earliest. */
    fun freeEnd(dp: Array<IntArray>, n: Int): Int {
        var end = 0
        val last = dp[n]
        for (j in 1 until last.size) if (last[j] < last[end]) end = j
        return end
    }

    /** Landings of [expected] on [heard] for an alignment that ends at [end] in [heard], and where it starts. */
    fun traceback(dp: Array<IntArray>, expected: String, heard: String, end: Int): Alignment {
        val n = expected.length
        val land = IntArray(n) { -1 }
        var i = n
        var j = end
        while (i > 0 && j > 0) {
            val e = expected[i - 1]
            when {
                dp[i][j] == dp[i - 1][j] + 1 -> i--          // expected, not said
                dp[i][j] == dp[i - 1][j - 1] + if (e == heard[j - 1]) 0 else 1 -> {
                    land[i - 1] = j - 1; i--; j--
                }
                else -> j--                                  // said, not expected
            }
        }
        // Out of expected consonants at column j: what [heard] has before
        // it was never reached for. (Out of heard first: it starts at 0.)
        return Alignment(land, j, end)
    }

    /**
     * Edit distance of [pattern] to its best-matching substring of [text]:
     * free at both ends of [text], so a reciter's repeat of a few words is
     * found wherever in the ayah those words sit. O(|pattern| x |text|), on
     * skeletons of a run and an ayah or two.
     */
    fun substringCost(pattern: String, text: String): Int {
        val n = pattern.length
        if (n == 0) return 0
        var prev = IntArray(text.length + 1)          // row i-1; row 0 is all zeros (free start)
        var row = IntArray(text.length + 1)
        for (i in 1..n) {
            row[0] = i
            val p = pattern[i - 1]
            for (j in 1..text.length) {
                val sub = prev[j - 1] + if (p == text[j - 1]) 0 else 1
                row[j] = minOf(sub, prev[j] + 1, row[j - 1] + 1)
            }
            val t = prev; prev = row; row = t
        }
        return prev.min()
    }

    /**
     * Edit distance of [pattern] to the best-matching PREFIX of [text]:
     * anchored at the start of both, free at the end of [text]. Whether a
     * stretch is said again right after itself, the second time possibly
     * running on into what follows.
     */
    fun prefixCost(pattern: String, text: String): Int {
        // Two rolling rows of the full matrix: the repeat search calls this
        // dozens of times per skeleton position on every partial.
        val m = text.length
        var prev = IntArray(m + 1) { it }                 // row 0: anchored start, j deletions
        var row = IntArray(m + 1)
        for (i in 1..pattern.length) {
            row[0] = i
            val p = pattern[i - 1]
            for (j in 1..m) {
                val sub = prev[j - 1] + if (p == text[j - 1]) 0 else 1
                row[j] = minOf(sub, prev[j] + 1, row[j - 1] + 1)
            }
            val t = prev; prev = row; row = t
        }
        return prev.min()
    }

    /**
     * The stretch of [heard] from the skeleton position after [prevLast] up to
     * the one before [end] (-1 for the end of the string). Runs to the char
     * before that consonant, so the vowels and madd marks after the last one
     * are included — they are what is graded.
     */
    fun heardSlice(
        hSkel: String,
        hIdx: IntArray,
        heard: String,
        prevLast: Int,
        end: Int,
    ): String {
        val first = prevLast + 1
        if (first >= hSkel.length) return ""
        val start = hIdx[first]
        val end = if (end in 0 until hSkel.length) hIdx[end] else heard.length
        if (end <= start) return ""
        return heard.substring(start.coerceAtMost(heard.length), end.coerceAtMost(heard.length))
    }

    fun compare(
        expected: String,
        heard: String,
        eSkel: String,
        hSkel: String,
        eIdx: IntArray,
        hIdx: IntArray,
        land: IntArray,
        lo: Int,
        hi: Int,
    ): Grade {
        var matched = 0
        var total = 0
        var harakat = false
        var madd = false
        var maddDropped = 0

        // Compare position by position, pairing each expected consonant with
        // the heard consonant the alignment matched it to. Comparing the two
        // word SLICES instead looks simpler and is wrong: a word's slice
        // boundary drifts by a symbol wherever speech merges it into its
        // neighbour (وَءِييَااكَ heard as ءِييَااكَ because the و fell into the
        // previous slice), and every one of those drifts read as a harakat
        // error. Pairing by consonant has no boundary to drift.
        for (k in lo..hi) {
            total++
            val h = land.getOrElse(k) { -1 }
            if (h < 0 || h >= hSkel.length) {
                if (expected[eIdx[k]] in LONG) maddDropped++
                continue
            }
            if (eSkel[k] != hSkel[h]) {
                // Another letter in this one's place is another word: تؤمنون for يؤمنون is
                // the commonest slip of memory there is, and one letter in six passed the
                // share test below as correct. A letter the model did not hear, heard as
                // its near twin, or was not sure of (it wrote the نَ of يتكلمونَ إلا as a ه
                // on a clean recording) is still left to that test.
                if (!near(eSkel[k], hSkel[h]) && heard.getOrNull(hIdx[h] + 1) != UNSURE) return Grade.WRONG
                continue
            }
            matched++
            val ev = vowelAfter(expected, eIdx[k])
            val hv = vowelAfter(heard, hIdx[h])
            // A wrong vowel is one that was heard. None heard is a stop on the word (ريبْ
            // for a breath: the table writes every word joined to the next), or a short
            // vowel the model let slip (the فَ of فَأَلهَمَها, read fast) — not a mistake to
            // report. Nor is the vowel that joins the ayah's last word to the next ayah,
            // where the table has the stop.
            val joined = ev == null && k == hi && hi == eSkel.lastIndex
            if (hv != null && ev != hv && !joined) harakat = true
            if (maddRun(expected, eIdx[k]) != maddRun(heard, hIdx[h])) madd = true
        }

        // A madd not said at all (مَلِكِ for مَاالِكِ) is a vowel cut short, not another word: in
        // Hafs that is a clear mistake whatever its length, unlike a madd held 2 counts for 4,
        // which stays MADD below. A word of only its madd and one letter (ما) would otherwise
        // fail the share test as WRONG.
        if (maddDropped > 0 && matched + maddDropped == total) return Grade.HARAKAT
        // A word whose consonants mostly did not land is a different word, and
        // its vowels are not worth reporting.
        if (total > 0 && matched.toDouble() / total < 0.75) return Grade.WRONG
        if (harakat || maddDropped > 0) return Grade.HARAKAT
        if (madd) return Grade.MADD
        return Grade.CORRECT
    }

    /**
     * Letters a phone mic and the model trade for each other without the reciter having said
     * a different word: a letter and its heavy twin, and neighbours in the throat. And the ة,
     * a ه when stopped on and a ت when joined to what follows.
     * ponytail: a list by ear, not measured; replace with the model's own confusion counts
     * once there are recordings of mistakes to take them from.
     */
    /** The long-vowel letters of the phoneme script: a madd, never a consonant (the hamza is ء). */
    private const val LONG = "\u0627\u06e6\u06e5"

    private val NEAR = setOf("سص", "تط", "دض", "ذظ", "ذز", "زظ", "ضظ", "ثس", "ثت", "كق", "هح", "حخ", "غخ", "اع", "هت")

    private fun near(a: Char, b: Char): Boolean = "$a$b" in NEAR || "$b$a" in NEAR

    /**
     * The short vowel written on the consonant at [at], or null for a sukun.
     *
     * Steps over a repeat run first. The skeleton collapses gemination to a
     * single position, so for رَببِ it points at the first ب while the kasra
     * being graded sits on the second — reading the very next character found
     * only another ب and reported every geminate as correctly vowelled.
     */
    private fun vowelAfter(s: String, at: Int): Char? {
        val c0 = s.getOrNull(at) ?: return null
        var i = at + 1
        while (i < s.length && s[i] == c0) i++
        while (i < s.length) {
            val c = s[i]
            if (c in VOWELS) return c
            if (c in DROPPED) { i++; continue }   // qalqalah sits before the vowel
            return null
        }
        return null
    }

    /**
     * Length of the madd run starting at [at] — `اا` is 2, `ۦۦۦۦ` 4, `اااااا` 6,
     * which is the harakat count the model transcribed for that elongation.
     */
    private fun maddRun(s: String, at: Int): Int {
        val c = s.getOrNull(at) ?: return 0
        if (c != '\u0627' && c != '\u06E5' && c != '\u06E6') return 0
        var n = 0
        var i = at
        while (i < s.length && s[i] == c) { n++; i++ }
        return n
    }
}
