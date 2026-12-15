package org.goldenquran.tasmee

import android.content.Context

/** Position of a word across the ayah list of a session. */
data class WordRef(val ayahIdx: Int, val wordIdx: Int)

/**
 * A mutable working copy of a session's ayahs. The matchers write verdicts
 * and move the cursor through this; the ViewModel snapshots it into UI state
 * and, on finals, keeps it as the committed baseline.
 */
class TrackedSession(ayahs: List<TrackedAyah>) {

    private val ayahs: MutableList<TrackedAyah> = ayahs.toMutableList()

    val size: Int get() = ayahs.size

    operator fun get(ayahIdx: Int): TrackedAyah = ayahs[ayahIdx]

    operator fun set(ayahIdx: Int, ayah: TrackedAyah) {
        ayahs[ayahIdx] = ayah
    }

    fun getOrNull(ayahIdx: Int): TrackedAyah? = ayahs.getOrNull(ayahIdx)

    fun wordAt(ref: WordRef): TrackedWord = ayahs[ref.ayahIdx].words[ref.wordIdx]

    /** Immutable snapshot for UI state / the committed baseline. */
    fun snapshot(): List<TrackedAyah> = ayahs.toList()

    val allComplete: Boolean get() = ayahs.all { it.isComplete }

    /** Index of the first ayah still being recited, or -1 when all are done. */
    val firstIncompleteIndex: Int get() = ayahs.indexOfFirst { !it.isComplete }

    /** Position of the CURRENT cursor word, or null when everything is judged. */
    fun findCursor(): WordRef? {
        for (ai in ayahs.indices) {
            val wi = ayahs[ai].cursorIndex
            if (wi >= 0) return WordRef(ai, wi)
        }
        return null
    }

    /**
     * The ayah the reciter is on. The CURRENT word is the truth. When no ayah
     * carries one, fall back to the first unjudged ayah — NOT to the end of
     * the list: a lane that has just closed an ayah without seeding the next
     * cursor would otherwise flash the counter to 7/7, fill the progress bar
     * and jump the highlight to the last verse for one hypothesis, then snap
     * back.
     */
    fun currentAyahIndex(): Int =
        findCursor()?.ayahIdx
            ?: firstIncompleteIndex.takeIf { it >= 0 }
            ?: (ayahs.size - 1)

    /** Mark the word at [ref] in place. */
    fun mark(ref: WordRef, spokenText: String, status: WordMatchStatus) {
        val words = ayahs[ref.ayahIdx].words.toMutableList()
        words[ref.wordIdx] = words[ref.wordIdx].copy(spokenText = spokenText, status = status, reason = MistakeReason.NONE)
        ayahs[ref.ayahIdx] = ayahs[ref.ayahIdx].copy(words = words)
    }

    /** Pass over the word at [ref] ungraded: it was never heard. See [TrackedWord.excluded]. */
    fun exclude(ref: WordRef) {
        val words = ayahs[ref.ayahIdx].words.toMutableList()
        words[ref.wordIdx] = words[ref.wordIdx].copy(spokenText = "", status = WordMatchStatus.CORRECT, excluded = true, reason = MistakeReason.NONE)
        ayahs[ref.ayahIdx] = ayahs[ref.ayahIdx].copy(words = words)
    }

    /**
     * Move the cursor to the word after [ref] within its ayah, or — when
     * that was the ayah's last word — close the ayah and seed the cursor on
     * the first word of the next one.
     */
    fun advanceCursorAfter(ref: WordRef) {
        val ayah = ayahs[ref.ayahIdx]
        val nextIdx = ref.wordIdx + 1
        if (nextIdx < ayah.words.size) {
            setStatus(ref.ayahIdx, nextIdx, WordMatchStatus.CURRENT)
        } else {
            ayahs[ref.ayahIdx] = ayah.copy(isComplete = true)
            seedCursor(ref.ayahIdx + 1)
        }
    }

    /**
     * Place the cursor on the first word of [ayahIdx], if that ayah exists
     * and its first word is still [WordMatchStatus.PENDING].
     *
     * Closing an ayah must hand the cursor to the next one: an ayah list with
     * no CURRENT word reads downstream as "nothing is being recited", which
     * is what made the verse counter jump to the end of the sura between
     * verses.
     */
    fun seedCursor(ayahIdx: Int) {
        val first = ayahs.getOrNull(ayahIdx)?.words?.firstOrNull() ?: return
        if (first.status == WordMatchStatus.PENDING) setStatus(ayahIdx, 0, WordMatchStatus.CURRENT)
    }

    /** Flag fully-judged ayahs in [fromAyah, toAyah) complete after a cross-ayah jump. */
    fun completeCrossedAyahs(fromAyah: Int, toAyah: Int) {
        for (a in fromAyah until toAyah.coerceAtMost(ayahs.size)) {
            val ayah = ayahs[a]
            if (!ayah.isComplete && ayah.firstUnjudgedIndex < 0) ayahs[a] = ayah.copy(isComplete = true)
        }
    }

    /** Up to [span] judged word positions immediately before [cursor], nearest first. */
    fun refsBefore(cursor: WordRef, span: Int): List<WordRef> {
        val refs = ArrayList<WordRef>(span)
        var ai = cursor.ayahIdx
        var wi = cursor.wordIdx - 1
        while (refs.size < span && ai >= 0) {
            if (wi >= 0) {
                refs.add(WordRef(ai, wi--))
            } else {
                ai--
                if (ai >= 0) wi = ayahs[ai].words.size - 1
            }
        }
        return refs
    }

    /**
     * Up to [span] word positions following [ref], crossing into subsequent
     * ayahs. A small span only reaches the next ayah when the cursor sits on
     * the last words of the current one — the exact verse-boundary window
     * where recognizers drop or merge words.
     */
    fun refsAfter(ref: WordRef, span: Int): List<WordRef> {
        val refs = ArrayList<WordRef>(span)
        var ai = ref.ayahIdx
        var wi = ref.wordIdx + 1
        while (refs.size < span && ai < ayahs.size) {
            if (wi < ayahs[ai].words.size) {
                refs.add(WordRef(ai, wi++))
            } else {
                ai++
                wi = 0
            }
        }
        return refs
    }

    /** [ref] itself followed by up to [span] words after it. */
    fun window(ref: WordRef, span: Int): List<WordRef> =
        ArrayList<WordRef>(span + 1).apply {
            add(ref)
            addAll(refsAfter(ref, span))
        }

    private fun setStatus(ayahIdx: Int, wordIdx: Int, status: WordMatchStatus) {
        val words = ayahs[ayahIdx].words.toMutableList()
        words[wordIdx] = words[wordIdx].copy(status = status, reason = MistakeReason.NONE)
        ayahs[ayahIdx] = ayahs[ayahIdx].copy(words = words)
    }

    companion object {
        /**
         * The ayahs [fromAyah]..[toAyah] of [sura], one word per mushaf word of the span table,
         * cursor on the very first word; empty when the table cannot be read. [text] gives a
         * word's mushaf text (ayah number, word index) for an app that shows it; the grader
         * never reads it.
         */
        fun of(
            context: Context,
            sura: Int,
            fromAyah: Int,
            toAyah: Int,
            text: (ayah: Int, word: Int) -> String = { _, _ -> "" },
        ): TrackedSession {
            val table = TasmeePhonemeSpans.load(context) ?: return TrackedSession(emptyList())
            return TrackedSession(ayahs(sura, fromAyah, toAyah, text) { a -> table["$sura:$a"] })
        }

        /** [of] over any span lookup (a test's table, an app's own copy). */
        fun ayahs(
            sura: Int,
            fromAyah: Int,
            toAyah: Int,
            text: (ayah: Int, word: Int) -> String = { _, _ -> "" },
            spans: (ayah: Int) -> TasmeePhonemeSpans.Ayah?,
        ): List<TrackedAyah> = (fromAyah..toAyah).mapNotNull { a ->
            val words = spans(a)?.cuts?.size ?: return@mapNotNull null
            TrackedAyah(a, List(words) { TrackedWord(text(a, it)) })
        }.mapIndexed { i, ayah ->
            if (i == 0) ayah.copy(words = ayah.words.mapIndexed { w, word -> if (w == 0) word.copy(status = WordMatchStatus.CURRENT) else word })
            else ayah
        }
    }
}
