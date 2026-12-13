package org.goldenquran.tasmee

import org.goldenquran.tasmee.TasmeePhonemeAlignment.alignTo
import org.goldenquran.tasmee.TasmeePhonemeAlignment.prefixCost
import org.goldenquran.tasmee.TasmeePhonemeAlignment.compare
import org.goldenquran.tasmee.TasmeePhonemeAlignment.heardSlice
import org.goldenquran.tasmee.TasmeePhonemeAlignment.substringCost

/**
 * Aligns a phoneme stream against one ayah and grades it.
 *
 * The model emits a continuous phoneme string with no word breaks
 * (`ءَلحَمدُلِللَااهِرَببِلعَاالَمِۦۦۦۦن`), so the rasm matcher in TasmeeViewModel —
 * which aligns whitespace-separated word tokens — has nothing to work with.
 * This is the lane that replaces it while that model is active.
 *
 * Two passes, and the split between them is the whole design:
 *
 *  1. **Position** is decided by the consonant skeleton alone, with short
 *     vowels thrown away. A reciter who says الحَمدَ for الحَمدُ has made exactly
 *     the mistake we are here to report, and it must not cost them the cursor.
 *  2. **Grading** then compares the vowels inside each finished word.
 *
 * Word boundaries come from the offline span table (scripts/
 * tasmee_build_word_spans.py): connected speech merges words wherever idghaam
 * or tanween bridges them, so a word owns a cut point in the ayah's phoneme
 * string rather than a slice of its own.
 *
 * Madd length is reported but deliberately marked [Grade.MADD] rather than an
 * error: the model's own card says free-choice madd (munfasil, aared) is
 * unreliable in the token stream because training fixed it at 4 harakat while
 * reciters legitimately choose 2, 4 or 6.
 */
object TasmeePhonemeMatcher {

    /** Short vowels — graded, never aligned on. */
    private const val FATHA = 'َ'
    private const val DAMMA = 'ُ'
    private const val KASRA = 'ِ'

    internal val VOWELS = charArrayOf(FATHA, DAMMA, KASRA)

    /** Tajweed-only marks: qalqalah, and the two small positional signs. */
    internal val DROPPED = charArrayOf('ڇ', '۪', 'ۜ', 'ـ')

    /**
     * Written after a consonant the recognizer was not sure of (none writes it yet). One of [DROPPED],
     * so it is nothing to the alignment or to the text shown; [TasmeePhonemeAlignment.compare]
     * reads it before calling a word wrong over that one letter.
     */
    const val UNSURE = 'ـ'

    /**
     * Symbols that mean the same consonant on the two sides of the alignment.
     * Long vowels are written as a small waw/ya in the phonetic script, and an
     * assimilated noon as an ikhfaa or iqlab mark; none of those is a different
     * sound from the plain letter for the purpose of finding our place.
     */
    private fun fold(c: Char): Char = when (c) {
        'ۥ' -> 'و'   // ۥ  -> و
        'ۦ' -> 'ي'   // ۦ  -> ي
        'ں' -> 'ن'   // ں  -> ن  (ikhfaa)
        // The م sounded before a ب, from a ن (iqlab) or a م (ikhfa shafawi). A model may
        // write it as the م it is: folded to ن, ربهم بذنبهم never landed its م.
        '۾' -> 'م'
        'ٲ' -> 'ا'   // ٲ  -> ا
        'ء' -> 'ا'   // ء  -> ا  (wasl alif is written, then elided)
        else -> c
    }

    enum class Grade {
        /** Said as written. */
        CORRECT,

        /** Right consonants, wrong short vowel — the harakat report. */
        HARAKAT,

        /** Madd length differs. Informational: see the class comment. */
        MADD,

        /** Consonants do not match: a different word. */
        WRONG,

        /** Passed over without being said. */
        SKIPPED,

        /** Not reached yet. */
        PENDING,
    }

    /**
     * One graded word. [expected] and [heard] are the phoneme substrings, so
     * the UI can show الحَمدُ against الحَمدَ rather than a bare verdict.
     */
    data class WordResult(
        val wordIndex: Int,
        val grade: Grade,
        val expected: String,
        val heard: String,
        /**
         * The word's last consonant was heard. A word graded without it is
         * one the reciter is still inside — or left early — and a verdict
         * reached on a settled partial waits for it: see
         * [TasmeePhonemeLane]'s tentative tail.
         */
        val endHeard: Boolean = false,
    )

    data class AyahResult(
        /** Index of the word the reciter is on; equals word count when done. */
        val cursor: Int,
        val words: List<WordResult>,
        /** Expected consonants the alignment matched exactly. */
        val matched: Int = 0,
        /** Consonants in the heard stream from where the ayah began in it to where it ended. */
        val heardLength: Int = 0,
        /** Expected consonants between the first and last match, inclusive. */
        val spanLength: Int = 0,
        /**
         * What was heard after the ayah's last consonant landed: the head of
         * the next ayah when the segment ran across the boundary, a stray
         * sound, or nothing. Not graded here — see [TasmeePhonemeLane].
         */
        val remainder: String = "",
        /** Consonants in [remainder]. */
        val remainderLength: Int = 0,
        /**
         * Heard consonants before the ayah began: words read from the wrong
         * place, talk, an opening. Not graded; let go only to a landing that
         * is unmistakably recitation — see [anchored].
         */
        val prefixLength: Int = 0,
        /**
         * Heard consonants set aside before alignment as the reciter going
         * back over a word or a phrase: a first attempt said again, or a
         * run-up from words before the cursor. Speech, not noise, and not
         * part of [heardLength]. See [grade].
         */
        val repeated: Int = 0,
    ) {
        /**
         * Whether the segment has earned the right to mark anything.
         *
         * A recognizer left open on a quiet room emits a trickle of stray
         * consonants, and Levenshtein will happily scatter three or four of
         * them across an ayah — every word between the landings then reads as
         * SKIPPED and the reciter watches a verse they have not started turn
         * red. Real recitation matches nearly every consonant it produces
         * (the model's PER is under 4%), and its matches sit in one dense
         * run; noise fails on both counts. This is the phoneme lane's version
         * of the rasm matcher's cheap insertions: an unanchored segment
         * leaves the page untouched.
         *
         * Measured over what the ayah consumed, not the [remainder]: a
         * reciter who ran on into the next ayah has not made this one any
         * less certain. Whether the remainder is speech is for the next
         * ayah to say — or [anchoredWithRemainder] when it is not.
         *
         * Nor over what came before the ayah began, once the landing is a
         * strong one: ten exact consonants in a dense run over two words
         * are recitation whatever preceded them, and a reciter who read
         * from the wrong place and then found theirs — without the pause an
         * endpoint needs, so one segment holds both — must not have to
         * restart the mic to be heard. A weaker landing after a long
         * unexplained stretch is as likely chance as the stretch is, and
         * answers for it as it always did.
         */
        val anchored: Boolean get() = dense(heardLength + unexplainedPrefix)

        /**
         * [anchored] with the [remainder] counted against the segment: the
         * verdict for a tail that no ayah recognizes, which is then as likely
         * to be noise as the rest, and must not get the words before it
         * marked on the strength of a dense landing at the front.
         */
        val anchoredWithRemainder: Boolean get() = dense(heardLength + unexplainedPrefix + remainderLength)

        /** The [prefixLength], unless a strong landing lets it go. */
        private val unexplainedPrefix: Int
            get() = if (strong && dense(heardLength)) 0 else prefixLength

        private fun dense(heard: Int): Boolean =
            matched >= MIN_ANCHOR &&
                matched >= (heard * ANCHOR_RATIO).toInt() &&
                matched >= (spanLength * ANCHOR_RATIO).toInt()

        /** A real quantity of matched sound, over more than one word: see [strongAnchor]. */
        private val strong: Boolean
            get() = matched >= STRONG_MIN_ANCHOR && judgedWords >= STRONG_MIN_WORDS

        /** Every word has a verdict: the reciter is past the end of the ayah. */
        val finished: Boolean get() = cursor >= words.size

        /** The first expected word was said: the segment starts at the top. */
        val startsAtFirstWord: Boolean
            get() = words.firstOrNull()?.grade.let {
                it == Grade.CORRECT || it == Grade.HARAKAT || it == Grade.MADD
            }

        /** Words this segment actually reached a verdict on. */
        val judgedWords: Int get() = words.count { it.grade != Grade.PENDING }

        /**
         * Evidence enough to write off an ayah the reciter never finished.
         *
         * [anchored] measures density — how much of what was heard landed,
         * and how tightly — but says nothing about how MUCH was heard, since
         * [spanLength] only spans the first match to the last. A five
         * consonant burst of speech from across the room lands densely
         * somewhere in almost any ayah and passes it. That is harmless while
         * the segment only marks the words it reached (everything past the
         * last match stays PENDING), and destructive on the one path that
         * concludes the reciter moved on and paints a whole unread ayah red.
         *
         * Seen on a phone: a conversation near an idle session turned the
         * basmala red and skipped the cursor to the second ayah. So that
         * path asks for a real quantity of matched sound, over more than one
         * word, on top of the density test.
         */
        val strongAnchor: Boolean get() = anchored && strong
    }

    private const val MIN_ANCHOR = 3
    private const val ANCHOR_RATIO = 0.6

    /** Matched consonants before a segment may write off an unfinished ayah. */
    private const val STRONG_MIN_ANCHOR = 10

    /** ...spread over at least this many words of the ayah it claims. */
    private const val STRONG_MIN_WORDS = 2

    /**
     * Shortest stretch of consonants treated as a repeat. One or two are a
     * breath or a recognition slip and cost nothing either way, and match
     * somewhere in any text by chance.
     */
    private const val REPEAT_MIN = 3

    /** Longest stretch tried as a repeat: four or five words. */
    private const val REPEAT_MAX = 24

    /** Edits allowed, per consonant, between a stretch and its repeat. */
    private const val TANDEM_SLACK = 0.25

    /** Skeleton of [s] plus, for each kept char, its index in [s]. */
    internal fun skeleton(s: String): Pair<String, IntArray> {
        val sb = StringBuilder(s.length)
        val idx = IntArray(s.length)
        var n = 0
        for (i in s.indices) {
            val c = s[i]
            if (c in VOWELS || c in DROPPED || c.isWhitespace()) continue
            val f = fold(c)
            // Collapse runs: gemination and madd length are not identity, and
            // letting them into the skeleton makes a 6-count madd outweigh a
            // whole short word in the alignment.
            if (n > 0 && sb[n - 1] == f) continue
            sb.append(f)
            idx[n++] = i
        }
        return sb.toString() to idx.copyOf(n)
    }

    /**
     * Grade [heard] against one ayah.
     *
     * @param expected the ayah's phoneme string
     * @param cuts end offset in [expected] of each word, from the span table
     * @param complete true once the segment is final; until then the last word
     *   the reciter is still inside stays [Grade.PENDING] rather than being
     *   judged on a half-spoken hypothesis.
     * @param before the phonemes said before [expected] — the ayah up to the
     *   cursor and the ayah before it — which a reciter's run-up repeats.
     *
     * **Repeats.** A reciter goes back: رب العا… رب العالمين, a vowel fixed
     * by saying the word again, a run-up from a word an earlier final
     * settled. Levenshtein has no notion of that. It scatters the extra
     * consonants over the ayah as substitutions, or drops the ayah's tail
     * when the repeat is longer than it, and the density test then reads
     * the segment as noise and the reciter's progress is lost. So before
     * alignment [reduceRepeats] sets aside a stretch said twice in a row
     * (the first attempt; the second is the one graded) and a leading
     * run-up found in [before] — and only when the alignment is cheaper
     * without them, so إن مع العسر يسرا said twice because the text says
     * it twice stays.
     */
    fun grade(
        expected: String,
        cuts: IntArray,
        heard: String,
        complete: Boolean,
        before: String = "",
    ): AyahResult {
        val (eSkel, eIdx) = skeleton(expected)
        if (eSkel.isEmpty()) return AyahResult(0, emptyList())
        val reduced = reduceRepeats(eSkel, heard, before, complete)
        val repeated = reduced.second
        val (hSkel, hIdx) = skeleton(reduced.first)
        @Suppress("NAME_SHADOWING") val heard = reduced.first

        val alignment = alignTo(eSkel, hSkel)
        val land = alignment.land
        val end = alignment.end
        val remainder = if (end < hSkel.length) heard.substring(hIdx[end]) else ""
        val remainderLength = hSkel.length - end

        // A consonant sounded after the last one that landed means the
        // reciter has left the word they were in, partial or not: there is
        // nothing left to wait for on it. Without this the last word of an
        // ayah stayed PENDING — and held the cursor — while the next ayah was
        // already being said.
        val spoken = complete || remainderLength > 0

        // How far the reciter got, as a SKELETON position. Char offsets are
        // the wrong unit here: a word's span ends after its final short vowel,
        // which is not in the skeleton, so comparing raw offsets left every
        // completed word looking like it was still being spoken.
        var lastMatched = -1
        var firstMatched = -1
        var matched = 0
        // Landings are the alignment's monotone pairing; only exact ones
        // count for anchoring, and the span runs between exact ones.
        var lastExact = -1
        for (k in land.indices) {
            val h = land[k]
            if (h < 0) continue
            lastMatched = k
            if (h < hSkel.length && eSkel[k] == hSkel[h]) {
                matched++
                lastExact = k
                if (firstMatched < 0) firstMatched = k
            }
        }
        val spanLength = if (firstMatched < 0) 0 else lastExact - firstMatched + 1

        // Skeleton range each word covers, and the heard positions its
        // consonants landed on.
        val los = IntArray(cuts.size) { -1 }
        val his = IntArray(cuts.size) { -1 }
        val firstLand = IntArray(cuts.size) { -1 }
        val lastLand = IntArray(cuts.size) { -1 }
        run {
            var from = 0
            for (w in cuts.indices) {
                val to = cuts[w]
                // eIdx is strictly increasing, so the skeleton positions in
                // [from, to) are one contiguous run: start at its head rather
                // than scanning the whole skeleton again for every word.
                val found = eIdx.binarySearch(from)
                var k = if (found >= 0) found else -found - 1
                while (k < eIdx.size && eIdx[k] < to) {
                    if (los[w] < 0) los[w] = k
                    his[w] = k
                    val h = land[k]
                    if (h >= 0) {
                        if (firstLand[w] < 0) firstLand[w] = h
                        lastLand[w] = h
                    }
                    k++
                }
                from = to
            }
        }

        val words = ArrayList<WordResult>(cuts.size)
        var cursor = cuts.size
        var from = 0
        // The first slot starts where the ayah began in the heard stream,
        // not at whatever was said before it.
        var prevLast = alignment.start - 1
        for (w in cuts.indices) {
            val to = cuts[w]
            val expWord = expected.substring(from.coerceAtMost(expected.length), to.coerceAtMost(expected.length))
            val lo = los[w]
            val hi = his[w]

            // What was heard in this word's slot: from after the previous
            // word's last landed consonant through this word's own last one —
            // or, when nothing landed, up to the next word's first. A slot
            // owns the consonants before it that nobody matched: the onset of
            // a wrong word used to fall into the correct word before it, and
            // مَلِكِ said for رَبِّ came back as لِكِ.
            val end = if (lastLand[w] >= 0) lastLand[w] + 1
            else (w + 1 until cuts.size).firstOrNull { firstLand[it] >= 0 }?.let { firstLand[it] } ?: -1
            val heardWord = heardSlice(hSkel, hIdx, heard, prevLast, end)
            if (lastLand[w] >= 0) prevLast = lastLand[w]

            val grade = when {
                lo < 0 -> Grade.CORRECT                 // no skeleton (marks only)
                lo > lastMatched -> Grade.PENDING       // not reached yet
                // Still inside the word being spoken: judging a half-said word
                // paints it red for the length of a breath.
                !spoken && hi >= lastMatched -> Grade.PENDING
                heardWord.isEmpty() -> Grade.SKIPPED
                else -> compare(expected, heard, eSkel, hSkel, eIdx, hIdx, land, lo, hi).let {
                    // The segment ends inside this word: a pause for breath (an endpoint
                    // is one second of silence), or the one consonant two words share
                    // (فيهِ هُدى is a single ه, and the table gives it to هدى). Not a wrong
                    // word: it stays open, and [TasmeePhonemeLane] carries what was heard
                    // of it into the next segment.
                    if (it == Grade.WRONG && remainderLength == 0 && hi > lastMatched) Grade.PENDING else it
                }
            }
            if (grade == Grade.PENDING && cursor == cuts.size) cursor = w
            val endHeard = hi >= 0 && land[hi].let { h -> h >= 0 && h < hSkel.length && eSkel[hi] == hSkel[h] }
            words += WordResult(w, grade, expWord, heardWord, endHeard)
            from = to
        }

        return AyahResult(
            cursor = cursor,
            words = words,
            matched = matched,
            heardLength = end - alignment.start,
            spanLength = spanLength,
            remainder = remainder,
            remainderLength = remainderLength,
            prefixLength = alignment.start,
            repeated = repeated,
        )
    }

    /**
     * [heard] with the reciter's repeats set aside, and how many consonants
     * that was. See [grade]. Two kinds, in this order:
     *
     *  1. A stretch said twice in a row — the first copy goes, so the second
     *     attempt is the one graded. Also catches a word restarted (رب العا
     *     رب العالمين) and a repeat still in progress on a partial.
     *  2. A leading run-up: a prefix that is a copy of something in
     *     [before], longest first.
     *
     * Each is kept only if aligning the reduced string to [eSkel] costs
     * no more than aligning the full one — a real repeat is pure surplus,
     * so taking it out pays for itself — and a tie goes to the full string
     * on a final: the text itself can say a thing twice (إن مع العسر يسرا,
     * 94:5–6), and then the second copy is the next ayah, which the lane
     * grades from the remainder. On a partial the tie goes the other way,
     * since the second copy may simply not have got past the first yet
     * (رب العا… رب العا), and a partial is re-judged on the next chunk
     * anyway. A run-up must pay for itself outright: a first word that
     * happens to occur earlier in the sura is not one.
     */
    private fun reduceRepeats(eSkel: String, heard: String, before: String, complete: Boolean): Pair<String, Int> {
        var cur = heard
        var (curSkel, curIdx) = skeleton(heard)
        if (curSkel.length < 2 * REPEAT_MIN) return heard to 0
        var cost = alignCost(eSkel, curSkel)
        var repeated = 0

        // Of every stretch that reads as said twice, take out the one that
        // leaves the cheapest alignment, and go again: a word said three
        // times, or two different words each said twice. Chosen over all
        // of them rather than the first found, because a repeat offset by a
        // consonant (اهربلع ≈ اربلعا, one letter into the word before) also
        // passes the test, and taking THAT out loses the ه.
        while (true) {
            var best: Tandem? = null
            var bestCost = cost
            var a = 0
            while (a + 2 * REPEAT_MIN <= curSkel.length) {
                val len = tandemAt(curSkel, a)
                if (len == 0) { a++; continue }
                val cut = curIdx.getOrElse(a + len) { cur.length }
                val candidate = cur.substring(0, curIdx[a]) + cur.substring(cut)
                val c = alignCost(eSkel, skeleton(candidate).first)
                // Two rotations of the same repeat (بلاري at 8, لاريب at 9)
                // leave the same consonants; the one whose copy also agrees
                // on the vowels is the one that starts on a word.
                val removed = cur.substring(curIdx[a], cut)
                val vowels = prefixCost(removed, cur.substring(cut, minOf(cur.length, cut + removed.length + 4)))
                val better = c < bestCost ||
                    c == bestCost && (if (best == null) !complete else len > best.len || len == best.len && vowels < best.vowels)
                if (better) { bestCost = c; best = Tandem(len, vowels, candidate) }
                a++
            }
            val b = best ?: break
            cost = bestCost
            cur = b.candidate
            skeleton(cur).let { curSkel = it.first; curIdx = it.second }
            repeated += b.len
        }

        // A restart still being said. Partials only: the reciter has gone
        // back and the second attempt has not caught up with the first, and
        // graded as one pass the surplus read as "moved on" — the last word
        // was judged on the restart's opening and the ayah closed. A final
        // keeps the full-copy rule above; a partial is re-judged on the next
        // chunk, so a wrong guess here does not stick.
        if (!complete) restartInProgress(curSkel)?.let { (a, len) ->
            val candidate = cur.substring(0, curIdx[a]) + cur.substring(curIdx.getOrElse(a + len) { cur.length })
            val (cSkel, cIdx) = skeleton(candidate)
            if (prefixAlignCost(eSkel, cSkel) < prefixAlignCost(eSkel, curSkel)) {
                cur = candidate; curSkel = cSkel; curIdx = cIdx
                cost = alignCost(eSkel, curSkel)
                repeated += len
            }
        }

        // The run-up: the shortest prefix that is a copy of earlier text and
        // leaves the cheapest alignment. Shortest, because a longer copy
        // can only be the run-up plus the start of the ayah itself.
        if (before.isNotEmpty()) {
            val bSkel = skeleton(before).first
            var bestP = 0
            for (p in REPEAT_MIN..minOf(REPEAT_MAX, curSkel.length - REPEAT_MIN)) {
                if (substringCost(curSkel.substring(0, p), bSkel) > (p * TANDEM_SLACK).toInt()) continue
                val c = alignCost(eSkel, curSkel.substring(p))
                if (c < cost) { cost = c; bestP = p }
            }
            if (bestP > 0) {
                repeated += bestP
                cur = cur.substring(curIdx[bestP])
            }
        }
        return cur to repeated
    }

    private class Tandem(val len: Int, val vowels: Int, val candidate: String)

    /**
     * Length of the stretch of [h] starting at [a] that is said again right
     * after itself, longest first, or 0. The copies must match nearly
     * exactly — the first attempt at a word is the same consonants, not
     * merely similar ones — but not necessarily in their first consonant:
     * a restart often drops its onset (the hamza of ٱلحمد) or has it merged
     * into the consonant before it (ربِل|لحمد). Every candidate is only
     * kept if it makes the alignment cheaper, which is what stops a loose
     * match inside ordinary text.
     */
    private fun tandemAt(h: String, a: Int): Int {
        for (len in minOf(REPEAT_MAX, (h.length - a) / 2 + 1) downTo REPEAT_MIN) {
            val b = a + len
            if (h.length - b < REPEAT_MIN) continue
            val rest = h.substring(b, minOf(h.length, b + len + 2))
            if (prefixCost(h.substring(a, b), rest) <= (len * TANDEM_SLACK).toInt()) return len
        }
        return 0
    }

    /**
     * A restart the heard text ends inside: a stretch from [a] whose re-say
     * runs to the end of [h] but is still shorter than the stretch itself
     * (at least [REPEAT_MIN]), so [tandemAt] cannot see it. Returns the
     * first copy's start and length, or null.
     */
    private fun restartInProgress(h: String): Pair<Int, Int>? {
        for (b in h.length - REPEAT_MIN downTo 2 * REPEAT_MIN) {
            val rest = h.substring(b)
            for (a in maxOf(0, b - REPEAT_MAX)..b - rest.length - 1) {
                if (prefixCost(rest, h.substring(a, b)) <= (rest.length * TANDEM_SLACK).toInt()) return a to b - a
            }
        }
        return null
    }

    /**
     * Cost of the best alignment of ALL of [hSkel] against SOME prefix of
     * [eSkel]: how well a recitation that stops part-way reads, where
     * [alignCost] would charge for every word not reached yet.
     */
    // Unit-cost edit distance is symmetric, so the last column of
    // matrix(e, h) is the last row of matrix(h, e): prefixCost's rolling rows.
    private fun prefixAlignCost(eSkel: String, hSkel: String): Int = prefixCost(hSkel, eSkel)

    /** Cost of the free-end alignment of [eSkel] onto [hSkel]: see [TasmeePhonemeAlignment.alignTo]. */
    private fun alignCost(eSkel: String, hSkel: String): Int = prefixCost(eSkel, hSkel)
}
