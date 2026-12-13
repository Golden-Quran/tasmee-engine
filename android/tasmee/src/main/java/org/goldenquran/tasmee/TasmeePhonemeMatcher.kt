package org.goldenquran.tasmee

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
 *
 * The alignment and the grading are the C library's (c/src/tsm_matcher.c, tsm_align.c);
 * this object hands the strings over and reads the result back.
 */
object TasmeePhonemeMatcher {

    /**
     * Written after a consonant the recognizer was not sure of (none writes it yet). Nothing
     * to the alignment or to the text shown; the comparison reads it before calling a word
     * wrong over that one letter.
     */
    const val UNSURE = 'ـ'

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
        val heardOut = arrayOfNulls<String>(1)
        val v = TasmeeNative.grade(expected, cuts, heard, complete, before, heardOut)
        val said = heardOut[0].orEmpty()
        val words = List(v[8]) { i ->
            val o = 9 + 7 * i
            WordResult(
                wordIndex = v[o],
                grade = Grade.entries[v[o + 1]],
                expected = expected.substring(v[o + 2], v[o + 3]),
                heard = said.substring(v[o + 4], v[o + 5]),
                endHeard = v[o + 6] != 0,
            )
        }
        return AyahResult(
            cursor = v[0],
            words = words,
            matched = v[1],
            heardLength = v[2],
            spanLength = v[3],
            remainder = said.substring(v[7]),
            remainderLength = v[4],
            prefixLength = v[5],
            repeated = v[6],
        )
    }
}
