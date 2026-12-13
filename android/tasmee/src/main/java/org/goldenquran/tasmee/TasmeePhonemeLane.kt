package org.goldenquran.tasmee

import android.content.Context
import android.util.Log
import org.goldenquran.tasmee.TasmeePhonemeMatcher.AyahResult
import org.goldenquran.tasmee.TasmeePhonemeMatcher.Grade

/**
 * Phoneme lane for [TasmeeEngine]'s model.
 *
 * A segment is whatever the recognizer produced between two endpoints, and
 * an endpoint is a second of silence — which a reciter takes to breathe in
 * the middle of a long ayah as readily as between ayat. So a segment is NOT
 * one ayah's worth of phonemes, and grading it against the whole ayah was
 * the bug: the continuation after a breath had nothing heard for the words
 * already said, and painted them SKIPPED. Words judged by an earlier final
 * are settled; each segment is graded against the ayah from the committed
 * cursor onward.
 *
 * A segment must also [TasmeePhonemeMatcher.AyahResult.anchored] before it
 * may mark anything. Otherwise the stray consonants a quiet room produces
 * turn an unread verse red — which is the other way this lane used to show
 * a whole ayah wrong for a reciter who had not started it.
 *
 * When the tail does not anchor, two other readings are tried before the
 * segment is dropped as noise: the ayah from its first word (the reciter
 * went back and re-read it) and, on a final, the next ayah from its first
 * word (they skipped the rest of this one and moved on).
 *
 * Nor is a segment bounded by the ayah it started in: a reciter who runs
 * one ayah straight into the next gives the per-ayah stream reset no gap
 * to land in, and the text carries the head of the next ayah. Whatever is
 * left past the end of an ayah is graded against the one after it — see
 * [chain].
 *
 * A wrong short vowel comes back as [WordMatchStatus.HARAKAT], which is the
 * reason this model replaced our transducer — that one was trained on
 * tashkeel-stripped labels and structurally could not report one.
 */
class TasmeePhonemeLane(
    /** Span-table row for an ayah, or null when there is none. */
    private val spans: (sura: Int, ayah: Int) -> TasmeePhonemeSpans.Ayah?,
    /** Whether the lane grades at all (an app with a second, text-based lane can turn it off). */
    private val available: () -> Boolean = { true },
) {

    constructor(context: Context) : this(
        spans = { sura, ayah -> TasmeePhonemeSpans.get(context, sura, ayah) },
        available = { true },
    )

    enum class Outcome {
        /** The lane does not apply; the rasm matcher takes this utterance. */
        NOT_APPLICABLE,

        /** Handled, but nothing on the page changed (empty segment, or noise). */
        UNCHANGED,

        /** Verdicts were written into the session. */
        GRADED
    }

    val isAvailable: Boolean get() = available()

    /**
     * What the last final heard and could not settle: the start of a word the segment ended
     * inside, or a whole segment too short to place (لا, said alone between two breaths, is
     * two consonants, and a segment needs three to anchor). The reciter said it, and the next
     * segment starts after it, so dropping it marked the word wrong as soon as that segment
     * landed. It leads the next segment instead.
     */
    private var carry = ""

    /** The mic stopped, or a new session began: nothing heard before carries over. */
    fun reset() {
        carry = ""
    }

    fun judge(session: TrackedSession, sura: Int, fullText: String, isFinal: Boolean, judgeTail: Boolean): Outcome {
        if (!isAvailable) return Outcome.NOT_APPLICABLE
        val ayahIdx = session.firstIncompleteIndex.takeIf { it >= 0 } ?: return Outcome.NOT_APPLICABLE

        val said = fullText.filterNot { it.isWhitespace() }
        if (said.isEmpty()) return Outcome.UNCHANGED

        // With what was carried first; when that does not read as recitation, without it,
        // so a carried stray sound can never cost the segment after it.
        val carried = carry
        if (carried.isNotEmpty() && judge(session, sura, ayahIdx, carried + said, isFinal, judgeTail) == Outcome.GRADED) {
            return Outcome.GRADED
        }
        val out = judge(session, sura, ayahIdx, said, isFinal, judgeTail)
        if (isFinal && out == Outcome.UNCHANGED) {
            carry = said.takeIf { TasmeePhonemeMatcher.skeleton(it).first.length <= CARRY_MAX }.orEmpty()
        }
        return out
    }

    private fun judge(session: TrackedSession, sura: Int, ayahIdx: Int, text: String, isFinal: Boolean, judgeTail: Boolean): Outcome {
        val from = session[ayahIdx].firstUnjudgedIndex.coerceAtLeast(0)
        // Before the first word of a session a reciter says the isti'adha and the basmala.
        // A long first ayah anchors past them; a short one (الم) does not, and stayed
        // unmarked until the next ayah's final wrote it off.
        val heard = if (ayahIdx == 0 && from == 0) stripOpenings(sura, session[0].ayahNumber, text) else text
        if (heard.isEmpty()) return Outcome.UNCHANGED

        // A tail judged before the final says so is provisional: the reciter
        // has only gone quiet, not finished the session, so a bad verdict on
        // the word they just said is withheld rather than flashed red.
        val tentativeTail = judgeTail && !isFinal

        // 1. Continue from where the last final left off.
        chain(session, sura, ayahIdx, from, heard, judgeTail) { it.anchored }
            ?.let { return apply(session, sura, it, isFinal, tentativeTail) }

        // 2. Re-read from the top of the ayah.
        if (from > 0) {
            chain(session, sura, ayahIdx, 0, heard, judgeTail) { it.anchored && it.startsAtFirstWord }
                ?.let { return apply(session, sura, it, isFinal, tentativeTail) }
        }

        // 3. Moved on to the next ayah, leaving the rest of this one unsaid.
        //    Finals only: a partial that merely starts like the next ayah is
        //    not evidence enough to write off the words still expected here.
        //    Nor is a short burst that merely lands densely — this is the one
        //    branch that marks words the reciter never reached, so it asks
        //    for TasmeePhonemeMatcher's stronger anchor.
        val next = ayahIdx + 1
        if (isFinal && next < session.size) {
            chain(session, sura, next, 0, heard, true) { it.strongAnchor && it.startsAtFirstWord }
                ?.let { links ->
                    val current = session[ayahIdx]
                    val words = current.words.toMutableList()
                    // The segment may hold words of this ayah too, said before the reciter
                    // moved on: those are graded as said. Only the words after them were
                    // left out. (Four words of 2:2 and then 2:3 marked all seven wrong.)
                    grade(sura, current, from, heard, complete = false)
                        ?.takeIf { it.matched >= OWN_MIN }
                        ?.words?.takeWhile { it.grade == Grade.CORRECT || it.grade == Grade.HARAKAT || it.grade == Grade.MADD }
                        ?.forEach { r -> words[from + r.wordIndex] = words[from + r.wordIndex].graded(r) }
                    session[ayahIdx] = current.copy(
                        words = words.map { w ->
                            if (w.status.isUnjudged) w.copy(status = WordMatchStatus.WRONG, spokenText = "") else w
                        },
                        isComplete = true
                    )
                    return apply(session, sura, links, isFinal = true, tentativeTail = false)
                }
        }

        // 4. Noise. The page stays as it is.
        if (Tasmee.debugLogging && isFinal) {
            Log.d(TAG, "phoneme segment dropped at $sura:${session[ayahIdx].ayahNumber} from=$from: \"$heard\"")
        }
        return Outcome.UNCHANGED
    }

    /** One ayah's share of a segment: [result] grades [ayahIdx] from word [from]. */
    private class Link(val ayahIdx: Int, val from: Int, val result: AyahResult)

    /**
     * Grade [heard] against [ayahIdx] from word [from], then whatever it
     * leaves past the end of that ayah against the next, and so on while it
     * keeps reading as recitation.
     *
     * The per-ayah stream reset waits for a gap between words, and a reciter
     * who runs ذلك الكتاب … للمتقين straight into الذين يؤمنون gives it none
     * for seconds, so both the partials and the final of the first ayah carry
     * the head of the second. Graded against the first ayah alone, its last
     * word came back HARAKAT with three words of the next ayah in its slot,
     * the cursor jumped from the next ayah back onto it, and when the new
     * stream finally opened mid-ayah those words were never seen again.
     *
     * The first link must pass [accept]; every later one must anchor and
     * start at its first word, and a link only hands its remainder on when
     * its own ayah is finished. A remainder nobody recognizes is let go when
     * short (a breath, a stray consonant) and otherwise counted against the
     * segment as it always was, so a long unmatched tail cannot get the
     * words before it marked. Null when not even the first link holds.
     */
    private fun chain(
        session: TrackedSession,
        sura: Int,
        ayahIdx: Int,
        from: Int,
        heard: String,
        judgeTail: Boolean,
        accept: (AyahResult) -> Boolean,
    ): List<Link>? {
        val links = ArrayList<Link>(2)
        var idx = ayahIdx
        var start = from
        var result = grade(sura, session[idx], start, heard, judgeTail) ?: return null
        while (true) {
            val holds = if (links.isEmpty()) accept(result) else result.anchored && result.startsAtFirstWord
            if (!holds) break
            val nextIdx = idx + 1
            val next = if (result.finished && result.remainderLength > 0 && nextIdx < session.size) {
                grade(sura, session[nextIdx], 0, handOn(sura, session[idx], session[nextIdx], result.remainder), judgeTail)
                    ?.takeIf { it.anchored && it.startsAtFirstWord }
            } else null
            if (next == null && result.remainderLength > REMAINDER_SLACK && !result.anchoredWithRemainder) break
            links += Link(idx, start, result)
            if (next == null) break
            idx = nextIdx
            start = 0
            result = next
        }
        return links.takeIf { it.isNotEmpty() }
    }

    /**
     * Grade [heard] against [ayah] from word [from] onward, or null when the
     * span table cannot supply a row that agrees with the glyph DB on word
     * count — grading the wrong word is worse than not grading.
     */
    private fun grade(sura: Int, ayah: TrackedAyah, from: Int, heard: String, complete: Boolean): AyahResult? {
        val span = spans(sura, ayah.ayahNumber) ?: return null
        if (span.cuts.size != ayah.words.size) {
            Log.w(TAG, "phoneme span/word mismatch at $sura:${ayah.ayahNumber}: ${span.cuts.size} vs ${ayah.words.size}")
            return null
        }
        if (from >= span.cuts.size) return null
        // The table writes a ة with tanween fath at the end of an ayah as a ت and the alif of
        // the tanween (حَامِيَتَاا). It is stopped on as any ة is: حَامِيَه.
        val stopsOnTa = span.phonemes.endsWith(TA_FATH) && ayah.words.last().text.lastOrNull { it in 'ء'..'ي' } == 'ة'
        val phonemes = if (stopsOnTa) span.phonemes.dropLast(TA_FATH.length) + 'ه' else span.phonemes
        val start = if (from == 0) 0 else span.cuts[from - 1]
        val expected = phonemes.substring(start.coerceAtMost(phonemes.length))
        val cuts = IntArray(span.cuts.size - from) { minOf(span.cuts[from + it], phonemes.length) - start }
        // What a run-up repeats: the words before the cursor, in this ayah
        // and the one before it, so going back over a settled word or over
        // the boundary still reads as recitation.
        val before = (spans(sura, ayah.ayahNumber - 1)?.phonemes ?: "") + span.phonemes.substring(0, start.coerceAtMost(span.phonemes.length))
        return TasmeePhonemeMatcher.grade(expected, cuts, heard, complete, before)
    }

    /**
     * Write every link of a [chain] onto the session. Only the last link can
     * carry a [tentativeTail]: the ones before it were finished by the
     * reciter going on to the next ayah, which settles their tail as surely
     * as a final would.
     */
    private fun apply(session: TrackedSession, sura: Int, links: List<Link>, isFinal: Boolean, tentativeTail: Boolean): Outcome {
        for ((i, link) in links.withIndex()) {
            apply(session, sura, link.ayahIdx, link.from, link.result, isFinal, tentativeTail && i == links.lastIndex)
        }
        if (isFinal) {
            // The word the segment ended inside (see TasmeePhonemeMatcher.grade): what was
            // heard of it leads the next segment.
            // So does what was heard past the end of the last ayah and not placed: the ayah
            // reset cuts at a pause between two consonants, and after an ayah that ends in a
            // vowel the first one is inside the next ayah (…وَتَقوَااهَاا قَد | ءَفلَحَ), too
            // short there to anchor on its own.
            val last = links.last().result
            val lastIdx = links.last().ayahIdx
            val open = when {
                last.remainderLength == 0 -> last.words.getOrNull(last.cursor)?.heard
                !last.finished -> null
                lastIdx + 1 < session.size -> handOn(sura, session[lastIdx], session[lastIdx + 1], last.remainder)
                else -> last.remainder
            }
            carry = open?.takeIf { TasmeePhonemeMatcher.skeleton(it).first.length <= CARRY_MAX }.orEmpty()
        }
        return Outcome.GRADED
    }

    /**
     * What a segment has left after [prev], as the head of [next].
     *
     * The skeleton keeps one place for a run of one letter, and ء is an ا in it. So when
     * [prev] ends on the letter [next] begins with (طغواها | إذ انبعث), the first letter of
     * [next] went to [prev] with the run, and the short first word after it was marked wrong
     * for the lack of it. It is given back.
     */
    private fun handOn(sura: Int, prev: TrackedAyah, next: TrackedAyah, remainder: String): String {
        val first = spans(sura, next.ayahNumber)?.phonemes?.firstOrNull() ?: return remainder
        val last = spans(sura, prev.ayahNumber)?.phonemes?.let { TasmeePhonemeMatcher.skeleton(it).first.lastOrNull() }
        return if (last != null && last == TasmeePhonemeMatcher.skeleton(first.toString()).first.firstOrNull()) first + remainder else remainder
    }

    /** [text] without a leading isti'adha and basmala. 1:1 is the basmala itself and keeps it. */
    private fun stripOpenings(sura: Int, ayahNumber: Int, text: String): String {
        var rest = text
        val basmala = if (sura == 1 && ayahNumber == 1) null else spans(1, 1)?.phonemes
        for (opening in listOfNotNull(TasmeeAyahLocator.ISTIADHA, basmala)) {
            val r = TasmeePhonemeMatcher.grade(opening, intArrayOf(opening.length), rest, complete = true)
            val said = r.words.singleOrNull()?.grade.let { it == Grade.CORRECT || it == Grade.HARAKAT || it == Grade.MADD }
            if (said && r.prefixLength == 0) rest = r.remainder
        }
        return rest
    }

    private fun TrackedWord.graded(r: TasmeePhonemeMatcher.WordResult): TrackedWord {
        // A correct word is shown as written; only a verdict against it
        // needs what was actually heard, in readable Arabic.
        val status = r.grade.toStatus()
        return copy(status = status, spokenText = if (status == WordMatchStatus.CORRECT) "" else TasmeePhonemeText.readable(r.heard))
    }

    /**
     * Write [graded] (whose word 0 is [from]) onto [ayahIdx].
     *
     * With [tentativeTail] the tail word was judged on a settled partial
     * rather than a final. A CORRECT tail is shown at once — that is the
     * point — but a WRONG or SKIPPED one is left PENDING: the reciter may
     * simply be pausing inside the word, and the final will say so a moment
     * later.
     *
     * So is a tail whose last consonant has not been heard, whatever its
     * grade. The grader passes a word on three consonants in four, which is
     * right for a final with a recognition error in it and wrong for a
     * partial that has stopped growing because the reciter is holding a
     * madd: الكتاب went green on ذَاالِكَلكِتَاا before the ب, and الم on
     * ءَلِفلَااااااممممِ with the last م still to come — in memorization mode
     * that reveals the word while it is being said.
     */
    private fun apply(
        session: TrackedSession,
        sura: Int,
        ayahIdx: Int,
        from: Int,
        graded: AyahResult,
        isFinal: Boolean,
        tentativeTail: Boolean
    ) {
        val words = session[ayahIdx].words.toMutableList()
        val tailIdx = if (tentativeTail) graded.words.indexOfLast { it.grade != Grade.PENDING } else -1
        var withheldTail = -1
        for (r in graded.words) {
            val wi = from + r.wordIndex
            if (r.wordIndex == tailIdx && (r.grade == Grade.WRONG || r.grade == Grade.SKIPPED || !r.endHeard)) {
                withheldTail = r.wordIndex
                words[wi] = words[wi].copy(status = WordMatchStatus.PENDING, spokenText = "")
                continue
            }
            words[wi] = words[wi].graded(r)
        }
        val cursor = from + if (withheldTail >= 0) minOf(graded.cursor, withheldTail) else graded.cursor
        if (cursor in words.indices) words[cursor] = words[cursor].copy(status = WordMatchStatus.CURRENT)
        val ayahDone = cursor >= words.size
        session[ayahIdx] = session[ayahIdx].copy(words = words, isComplete = ayahDone)
        // Closing an ayah must hand the cursor to the next one; the grader
        // has no cursor left to place.
        if (ayahDone) session.seedCursor(ayahIdx + 1)

        if (Tasmee.debugLogging) logGrades(sura, session[ayahIdx].ayahNumber, from, cursor, graded, isFinal)
    }

    /**
     * One machine-readable line per graded segment. scripts/tasmee_eval
     * parses these to build the confusion matrix, so keep the shape stable:
     * "grades <sura>:<ayah> cursor=<n> <G,G,G>". The cursor and the grade
     * list are ayah-absolute; words before `from` are the ones an earlier
     * final settled.
     */
    private fun logGrades(sura: Int, ayahNumber: Int, from: Int, cursor: Int, graded: AyahResult, isFinal: Boolean) {
        if (isFinal) {
            val settled = List(from) { "SETTLED" }
            Log.d(TAG, "grades $sura:$ayahNumber cursor=$cursor " + (settled + graded.words.map { it.grade.name }).joinToString(","))
        }
        val notes = graded.words.filter { it.grade == Grade.HARAKAT || it.grade == Grade.MADD }
        if (notes.isNotEmpty()) {
            Log.d(TAG, "phoneme notes: " + notes.joinToString { "${it.grade} expected=${it.expected} heard=${it.heard}" })
        }
    }

    private fun Grade.toStatus(): WordMatchStatus = when (this) {
        Grade.CORRECT -> WordMatchStatus.CORRECT
        // Madd length is informational — the model's own card calls
        // free-choice madd unreliable in the token stream — so it is not
        // allowed to mark a word wrong.
        Grade.MADD -> WordMatchStatus.CORRECT
        Grade.HARAKAT -> WordMatchStatus.HARAKAT
        Grade.WRONG, Grade.SKIPPED -> WordMatchStatus.WRONG
        Grade.PENDING -> WordMatchStatus.PENDING
    }

    private companion object {
        const val TAG = "Tasmee"

        /**
         * Consonants past the end of an ayah that may go unexplained. A
         * breath or a stray sound at a verse boundary is that long; the head
         * of the next ayah anchors on its own by the third or fourth.
         */
        const val REMAINDER_SLACK = 2

        /** Longest stretch, in consonants, a final hands on to the next segment: one long word. */
        const val CARRY_MAX = 10

        /** How the span table ends an ayah whose last word is a ة with tanween fath. */
        const val TA_FATH = "تَاا"

        /** Matched consonants before an ayah the reciter left early gets its first words graded. */
        const val OWN_MIN = 3
    }
}
