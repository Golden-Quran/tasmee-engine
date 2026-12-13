package org.goldenquran.tasmee

import android.content.Context

/**
 * Finds where in the Quran a reciter is from the phonemes heard so far, so a
 * Tasmee session can start without the sura and ayah being picked first.
 *
 * The whole mushaf is one consonant skeleton (the same reduction
 * [TasmeePhonemeMatcher] aligns on — vowels and madd length are exactly what
 * a reciter gets wrong, so they must not decide where they are), and the
 * heard skeleton is aligned against it with free ends on the mushaf side:
 * the reciter may start anywhere and run across ayah boundaries.
 *
 * A place is only reported once it is unambiguous. Quran text repeats itself
 * — فبأي آلاء ربكما تكذبان is 31 ayat, الحمد لله رب العالمين opens six — so
 * the best landing must be both close (few edits for its length) and clearly
 * better than the best landing anywhere else. Until then the caller keeps
 * listening and asks again with more phonemes; offline, over every ayah,
 * that settles after four or five words on average and never on noise.
 *
 * Pure: built from the span table rows, no Android dependency beyond the
 * convenience loader.
 */
class TasmeeAyahLocator(rows: List<Row>) {

    /** One ayah's span-table row: phoneme string and word cut offsets. */
    class Row(val sura: Int, val ayah: Int, val phonemes: String, val cuts: IntArray)

    /**
     * Where the recitation started: [word] of [sura]:[ayah] (0-based), and the
     * index in the whitespace-free heard string at which that recitation
     * begins — everything before it was an opening (isti'adha, basmala) or
     * noise and must not be graded against the ayah.
     */
    data class Hit(val sura: Int, val ayah: Int, val word: Int, val heardStart: Int)

    sealed class Result {
        data class Found(val hit: Hit) : Result()

        /** Not enough heard yet to tell; ask again with more. */
        data object Listening : Result()

        /**
         * What was heard fits the mushaf closely, but in more than one place
         * (الحمد لله رب العالمين opens six ayat); more will settle it. The
         * reciter should be told to go on rather than wait.
         */
        data object Ambiguous : Result()

        /** Heard as much as is ever searched and still ambiguous or unmatched. */
        data object GaveUp : Result()
    }

    private val text: CharArray
    private val rowOf: IntArray
    private val wordOf: ShortArray
    private val keys: List<Row> = rows

    init {
        val total = rows.sumOf { it.phonemes.length }
        val t = CharArray(total)
        val r = IntArray(total)
        val w = ShortArray(total)
        var n = 0
        for ((ri, row) in rows.withIndex()) {
            val (skel, idx) = TasmeePhonemeMatcher.skeleton(row.phonemes)
            var word = 0
            for (k in skel.indices) {
                while (word < row.cuts.size - 1 && idx[k] >= row.cuts[word]) word++
                t[n] = skel[k]
                r[n] = ri
                w[n] = word.toShort()
                n++
            }
        }
        text = t.copyOf(n)
        rowOf = r.copyOf(n)
        wordOf = w.copyOf(n)
    }

    /** Skeleton length of the whole mushaf; for logs and tests. */
    val size: Int get() = text.size

    /*
     * The last DP row of the previous search and the pattern it was for.
     * DP rows run over the pattern, and a reciter's heard text only grows,
     * so the next search usually starts from this row and pays only for the
     * letters added since — not for the whole pattern again over 300k
     * mushaf positions. Two row buffers are reused rather than allocating
     * 1.2 MB pairs per partial. Guarded by [locate]'s lock.
     */
    private var cachedPattern = ""
    private var cachedRow: IntArray? = null
    private var spareRow: IntArray? = null

    /**
     * Search with everything heard so far ([heard], whitespace ignored).
     * Cost is linear in the mushaf times the heard skeleton, capped at
     * [MAX_PATTERN], plus [TAIL] once the head has not settled it — run it
     * off the main thread.
     */
    @Synchronized
    fun locate(heard: String): Result {
        val flat = heard.filterNot { it.isWhitespace() }
        val (hSkel, hIdx) = TasmeePhonemeMatcher.skeleton(flat)
        val opening = stripOpenings(hSkel)
        if (opening.start < 0) return Result.Listening
        val content = hSkel.substring(opening.start)
        if (content.length < MIN_PATTERN) return Result.Listening

        // From the head of what was heard: the common case, and cheap — the
        // heard text only grows, so the search resumes from the last row.
        val head = content.take(MAX_PATTERN)
        val headFit = fit(head, search(head))
        if (headFit.found) return found(headFit, head, opening, hIdx, 0)

        // The head may be what the mic caught before the recitation — a
        // word to someone, a cough, a false start — which no stretch of the
        // mushaf matches, so it sinks every alignment that has to include
        // it. Search the most recent stretch on its own as well.
        var ambiguous = headFit.close
        if (content.length > TAIL) {
            val tail = content.substring(content.length - TAIL)
            val tailFit = fit(tail, searchOnce(tail))
            if (tailFit.found) {
                // The tail says where the reciter is; where they started may
                // be further back than its window. Trace the start over the
                // longest stretch searched — the noise in front of it is what
                // alignStart is built to skip.
                val offset = maxOf(0, content.length - MAX_PATTERN)
                return found(tailFit, content.substring(offset), opening, hIdx, offset)
            }
            ambiguous = tailFit.close
        }
        return when {
            ambiguous -> Result.Ambiguous
            content.length >= MAX_PATTERN -> Result.GaveUp
            else -> Result.Listening
        }
    }

    /** The best landing of a pattern of length [m] and whether it is [close] and [found] (close and unique). */
    private class Fit(val m: Int, val best: Int, val close: Boolean, val found: Boolean)

    private fun fit(pattern: String, last: IntArray): Fit {
        val m = pattern.length
        var best = 1
        for (j in 2..text.size) if (last[j] < last[best]) best = j
        val d1 = last[best]
        var d2 = Int.MAX_VALUE
        for (j in 1..text.size) {
            if (j > best - m && j < best + m) continue
            if (last[j] < d2) d2 = last[j]
        }
        val close = d1 <= m * MAX_EDIT_RATIO
        val unique = d2 - d1 >= maxOf(MIN_MARGIN, Math.round(m * MARGIN_RATIO).toInt())
        return Fit(m, best, close, close && unique)
    }

    /**
     * The hit for the landing of [fit], traced back over [pattern] — the
     * heard skeleton from [offset] characters after the end of the opening.
     */
    private fun found(fit: Fit, pattern: String, opening: Opening, hIdx: IntArray, offset: Int): Result {
        val (start, patternStart) = alignStart(pattern, fit.best)
        var row = keys[rowOf[start]]
        val word = wordOf[start].toInt()
        var heardStart = hIdx[opening.start + offset + patternStart]
        // Al-Fatiha's first ayah IS the basmala: having stripped it as an
        // opening, give it back when the recitation goes on into 1:2.
        if (offset == 0 && opening.basmalaAt >= 0 && row.sura == 1 && row.ayah == 2 && word == 0) {
            row = keys.first { it.sura == 1 && it.ayah == 1 }
            heardStart = hIdx[opening.basmalaAt]
        }
        return Result.Found(Hit(row.sura, row.ayah, word, heardStart))
    }

    /**
     * [search] for a pattern that is not an extension of the cached one,
     * leaving the cache alone so the head search keeps resuming. Uses its
     * own buffers, kept like the cache's.
     */
    private fun searchOnce(pattern: String): IntArray {
        val n = text.size
        var prev = tailRow ?: IntArray(n + 1)
        var cur = tailSpare ?: IntArray(n + 1)
        prev.fill(0)
        for (i in 1..pattern.length) {
            step(pattern[i - 1], i, prev, cur)
            val t = prev; prev = cur; cur = t
        }
        tailRow = prev
        tailSpare = cur
        return prev
    }

    /** One DP row: [cur] from [prev] for pattern char [c] at row [i]. */
    private fun step(c: Char, i: Int, prev: IntArray, cur: IntArray) {
        cur[0] = i
        var left = i
        for (j in 1..text.size) {
            var v = prev[j - 1] + if (text[j - 1] == c) 0 else 1
            val up = prev[j] + 1
            if (up < v) v = up
            if (left + 1 < v) v = left + 1
            cur[j] = v
            left = v
        }
    }

    private var tailRow: IntArray? = null
    private var tailSpare: IntArray? = null

    /**
     * Semi-global edit distance: [pattern] in full against any stretch of the
     * mushaf. Returns the last DP row — entry j is the cost of the best
     * alignment ending just before mushaf position j. The row is the cache's
     * own buffer: read it before the next search.
     */
    private fun search(pattern: String): IntArray {
        val n = text.size
        val cached = cachedRow
        val resume = cached != null && pattern.startsWith(cachedPattern)
        var prev = cached ?: IntArray(n + 1)
        if (!resume) prev.fill(0)               // row 0: free start anywhere
        val from = if (resume) cachedPattern.length else 0
        var cur = spareRow ?: IntArray(n + 1)
        for (i in from + 1..pattern.length) {
            step(pattern[i - 1], i, prev, cur)
            val t = prev; prev = cur; cur = t
        }
        cachedPattern = pattern
        cachedRow = prev
        spareRow = cur
        return prev
    }

    /**
     * Where the recitation in the best alignment ending at [end] begins, as
     * (mushaf position, pattern index): a small traceback over a window just
     * wide enough for [pattern].
     *
     * Not simply where the alignment begins. Whatever the mic caught before
     * the reciter started — a cough, a word to someone, room noise the model
     * turned into consonants — is at the head of the pattern, and the
     * alignment lays it over the mushaf just before the real start as
     * readily as it leaves it unaligned: on the emulator eight such
     * consonants put an 18:10 start on the last word of 18:9. So the start is
     * the first landing that opens an unbroken run of [RUN] exact matches,
     * and the heard text before it is dropped with it — then moved to a word
     * boundary ([toWordStart]).
     */
    private fun alignStart(pattern: String, end: Int): Pair<Int, Int> {
        val m = pattern.length
        val from = maxOf(0, end - 2 * m - 4)
        val w = end - from
        val dp = Array(m + 1) { IntArray(w + 1) }
        for (i in 1..m) dp[i][0] = i
        for (i in 1..m) {
            val c = pattern[i - 1]
            for (j in 1..w) {
                var v = dp[i - 1][j - 1] + if (text[from + j - 1] == c) 0 else 1
                if (dp[i - 1][j] + 1 < v) v = dp[i - 1][j] + 1
                if (dp[i][j - 1] + 1 < v) v = dp[i][j - 1] + 1
                dp[i][j] = v
            }
        }
        // Diagonal landings, back to front: pattern index, mushaf index, exact.
        val landings = ArrayList<Triple<Int, Int, Boolean>>(m)
        var i = m
        var j = w
        while (i > 0 && j > 0) {
            val exact = text[from + j - 1] == pattern[i - 1]
            val sub = dp[i - 1][j - 1] + if (exact) 0 else 1
            when {
                dp[i][j] == sub -> { landings += Triple(i - 1, from + j - 1, exact); i--; j-- }
                dp[i][j] == dp[i - 1][j] + 1 -> i--
                else -> j--
            }
        }
        landings.reverse()
        if (landings.isEmpty()) return (end - 1).coerceIn(0, text.size - 1) to 0
        val run = landings.indices.firstOrNull { k ->
            k + RUN <= landings.size && (k until k + RUN).all { t ->
                val (p, x, exact) = landings[t]
                exact && (t == k || (p == landings[t - 1].first + 1 && x == landings[t - 1].second + 1))
            }
        } ?: 0
        return landings[toWordStart(landings, run)].let { it.second to it.first }
    }

    /**
     * A reciter starts on a word, so a start inside one is moved to the
     * nearer word boundary the alignment passes through. Back, when the
     * word's first letters were misheard and the exact run only began a
     * letter or two in. Forward, when the run opens in the last letter or
     * two of a word: a stray consonant that happened to equal the end of
     * the word before — most often the previous ayah's last word.
     */
    private fun toWordStart(landings: List<Triple<Int, Int, Boolean>>, run: Int): Int {
        val x0 = landings[run].second
        if (wordStart(x0)) return run
        var ws = x0
        while (!wordStart(ws)) ws--
        var next = x0 + 1
        while (next < text.size && !wordStart(next)) next++
        val back = (run - 1 downTo 0).firstOrNull { landings[it].second == ws }
        val fwd = (run + 1 until landings.size).firstOrNull { landings[it].second == next }
        val backBy = x0 - ws
        val fwdBy = next - x0
        // At the end of an ayah a tie goes forward: a recitation starts on
        // an ayah far more often than on its last word.
        val forwardFirst = fwdBy < backBy || (fwdBy == backBy && rowOf[next] != rowOf[x0])
        return when {
            fwd != null && fwdBy <= SNAP && (forwardFirst || back == null) -> fwd
            back != null && backBy <= SNAP -> back
            else -> run
        }
    }

    private fun wordStart(x: Int): Boolean =
        x == 0 || rowOf[x] != rowOf[x - 1] || wordOf[x] != wordOf[x - 1]

    /**
     * [start] is the heard-skeleton index where the recitation proper begins,
     * or -1 while the heard text is still inside an opening and the search
     * would only be fed the isti'adha. [basmalaAt] is where a stripped
     * basmala began, -1 if none was.
     */
    private class Opening(val start: Int, val basmalaAt: Int)

    private val openings: List<String> by lazy {
        listOf(
            TasmeePhonemeMatcher.skeleton(ISTIADHA).first,
            keys.firstOrNull { it.sura == 1 && it.ayah == 1 }
                ?.let { TasmeePhonemeMatcher.skeleton(it.phonemes).first }.orEmpty(),
        )
    }

    private fun stripOpenings(h: String): Opening {
        var pos = 0
        var basmalaAt = -1
        for ((k, opening) in openings.withIndex()) {
            if (opening.isEmpty()) continue
            val rest = h.substring(pos)
            if (rest.isEmpty()) return Opening(-1, -1)
            val (full, end, partial) = prefixAlign(opening, rest)
            if (full <= opening.length * OPENING_EDIT_RATIO) {
                if (k == openings.lastIndex) basmalaAt = pos
                pos += end
                continue
            }
            // Still saying it: wait rather than search a half opening.
            if (rest.length < opening.length && partial <= maxOf(1.0, rest.length * OPENING_EDIT_RATIO)) {
                return Opening(-1, -1)
            }
        }
        return Opening(pos, basmalaAt)
    }

    /**
     * [opening] aligned against the head of [h]: the cost of the whole
     * opening and where in [h] it ends, and the cost of [h] read as the
     * start of the opening.
     */
    private fun prefixAlign(opening: String, h: String): Triple<Int, Int, Int> {
        val n = opening.length
        val m = h.length
        val dp = Array(n + 1) { i -> IntArray(m + 1) { j -> if (i == 0) j else if (j == 0) i else 0 } }
        for (i in 1..n) for (j in 1..m) {
            dp[i][j] = minOf(
                dp[i - 1][j - 1] + if (opening[i - 1] == h[j - 1]) 0 else 1,
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1
            )
        }
        var end = 0
        for (j in 1..m) if (dp[n][j] < dp[n][end]) end = j
        var partial = Int.MAX_VALUE
        for (i in 0..n) if (dp[i][m] < partial) partial = dp[i][m]
        return Triple(dp[n][end], end, partial)
    }

    companion object {
        /** Heard consonants before the first search; fewer match half the mushaf. */
        const val MIN_PATTERN = 10

        /** Longest heard skeleton searched; past it, an ambiguity is given up on. */
        const val MAX_PATTERN = 96

        /**
         * The most recent stretch searched on its own when the head does not
         * fit: about eight words, which places all but repeated ayat, and
         * short enough that a few words of chatter before the recitation
         * have left it after a couple of seconds.
         */
        const val TAIL = 32

        private const val MAX_EDIT_RATIO = 0.2
        private const val MARGIN_RATIO = 0.2
        private const val MIN_MARGIN = 3
        private const val OPENING_EDIT_RATIO = 0.3

        /**
         * A start opens this many exact landings back to back, on both sides.
         * Noise does land a consonant or two (the حد of a stray حمدن on
         * أحد), but with gaps between them.
         */
        private const val RUN = 4

        /** How far a start inside a word may be moved to reach the word's boundary. */
        private const val SNAP = 2

        /** أعوذ بالله من الشيطان الرجيم, in the model's phonetic script (113:1 + 16:98). */
        internal const val ISTIADHA = "ءَعُۥۥذُبِللَااهِمِنَششَيطَاانِررَجِۦۦۦۦم"

        @Volatile
        private var cached: TasmeeAyahLocator? = null

        /**
         * The locator over the downloaded span table, built once (a few
         * hundred ms on a mid phone, off the main thread). Null while the
         * table is not on the device.
         */
        fun get(context: Context): TasmeeAyahLocator? {
            cached?.let { return it }
            val table = TasmeePhonemeSpans.load(context) ?: return null
            synchronized(this) {
                cached?.let { return it }
                val rows = ArrayList<Row>(table.size)
                for (sura in 1..114) {
                    var ayah = 1
                    while (true) {
                        val a = table["$sura:$ayah"] ?: break
                        rows += Row(sura, ayah, a.phonemes, a.cuts)
                        ayah++
                    }
                }
                return TasmeeAyahLocator(rows).also { cached = it }
            }
        }
    }
}
