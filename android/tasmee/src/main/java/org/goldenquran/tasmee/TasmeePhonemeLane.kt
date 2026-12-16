package org.goldenquran.tasmee

import android.content.Context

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
 * went back and re-read it) and, on stronger evidence, the next ayah from its first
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

    /** What the last partial of the take showed, which the next may not take back (tsm_lane.c). */
    private var shown: IntArray? = null

    private val bridge = SpanBridge(spans)

    /** The mic stopped, or a new session began: nothing heard before carries over. */
    fun reset() {
        carry = ""
        shown = null
    }

    /**
     * Grade [fullText] (a cumulative partial, or a final) into [session]. The rules are the C
     * library's (c/src/tsm_lane.c): the session goes over as numbers, comes back with the
     * verdicts, and only the words the lane wrote are replaced here, so every word keeps its
     * text and its extra.
     */
    fun judge(session: TrackedSession, sura: Int, fullText: String, isFinal: Boolean, judgeTail: Boolean): Outcome {
        if (!isAvailable) return Outcome.NOT_APPLICABLE
        var words = 0
        for (a in 0 until session.size) words += session[a].words.size
        val meta = IntArray(1 + 3 * session.size + words)
        meta[0] = session.size
        var at = 1
        for (a in 0 until session.size) {
            val ayah = session[a]
            meta[at] = ayah.ayahNumber
            meta[at + 1] = if (ayah.isComplete) 1 else 0
            meta[at + 2] = ayah.words.size
            for ((w, word) in ayah.words.withIndex()) {
                // The one thing the grader reads from a word's text: an ayah that ends on a ة.
                val taEnd = w == ayah.words.lastIndex && word.text.lastOrNull { it in 'ء'..'ي' } == 'ة'
                meta[at + 3 + w] = word.status.ordinal or (if (word.excluded) EXCLUDED else 0) or (if (taEnd) TA_END else 0) or
                    (word.reason.ordinal shl REASON_SHIFT)
            }
            at += 3 + ayah.words.size
        }
        val before = meta.copyOf()
        val spoken = arrayOfNulls<String>(words)
        val carried = arrayOf(carry)
        val showing = arrayOf(shown)
        val outcome = TasmeeNative.laneJudge(bridge, carried, showing, Tasmee.debugLogging, meta, sura, fullText, isFinal, judgeTail, spoken)
        carry = carried[0]
        shown = showing[0]

        at = 1
        var flat = 0
        for (a in 0 until session.size) {
            val ayah = session[a]
            val n = ayah.words.size
            var changed: MutableList<TrackedWord>? = null
            for (w in 0 until n) {
                val f = meta[at + 3 + w]
                val text = spoken[flat + w]
                if (f == before[at + 3 + w] && text == null) continue
                val list = changed ?: ayah.words.toMutableList().also { changed = it }
                val word = list[w]
                list[w] = word.copy(
                    status = WordMatchStatus.entries[f and STATUS],
                    excluded = f and EXCLUDED != 0,
                    reason = MistakeReason.entries[(f shr REASON_SHIFT) and 3],
                    spokenText = text ?: word.spokenText,
                )
            }
            val complete = meta[at + 1] != 0
            if (changed != null || complete != ayah.isComplete) {
                session[a] = ayah.copy(words = changed ?: ayah.words, isComplete = complete)
            }
            at += 3 + n
            flat += n
        }
        return Outcome.entries[outcome]
    }

    /** One row at a time for the C side: it asks for the phonemes, then for that row's cuts. */
    private class SpanBridge(private val spans: (sura: Int, ayah: Int) -> TasmeePhonemeSpans.Ayah?) : TasmeeNative.Spans {
        private var row: TasmeePhonemeSpans.Ayah? = null

        override fun phonemes(sura: Int, ayah: Int): String? {
            row = spans(sura, ayah)
            return row?.phonemes
        }

        override fun cuts(): IntArray? = row?.cuts
    }

    private companion object {
        // The word flags of TasmeeNative.laneJudge.
        const val STATUS = 7
        const val EXCLUDED = 8
        const val TA_END = 16
        const val REASON_SHIFT = 5
    }
}
