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
 * The search is the C library's (c/src/tsm_locator.c); this class owns one native locator
 * and frees it when it is collected.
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

    private val native: Long

    init {
        val keys = IntArray(2 * rows.size)
        val counts = IntArray(rows.size)
        var total = 0
        for ((i, row) in rows.withIndex()) {
            keys[2 * i] = row.sura
            keys[2 * i + 1] = row.ayah
            counts[i] = row.cuts.size
            total += row.cuts.size
        }
        val cuts = IntArray(total)
        var at = 0
        for (row in rows) {
            row.cuts.copyInto(cuts, at)
            at += row.cuts.size
        }
        native = TasmeeNative.locatorNew(keys, Array(rows.size) { rows[it].phonemes }, counts, cuts)
    }

    /** Length of the whole mushaf's consonant skeleton. */
    val size: Int get() = TasmeeNative.locatorSize(native)

    /**
     * Search with everything heard so far ([heard], whitespace ignored).
     * Cost is linear in the mushaf times the heard skeleton, capped at
     * [MAX_PATTERN], plus [TAIL] once the head has not settled it — run it
     * off the main thread.
     */
    @Synchronized
    fun locate(heard: String): Result {
        val r = TasmeeNative.locatorLocate(native, heard)
        return when (r[0]) {
            0 -> Result.Found(Hit(r[1], r[2], r[3], r[4]))
            1 -> Result.Listening
            2 -> Result.Ambiguous
            else -> Result.GaveUp
        }
    }

    // The native locator holds a few MB; there is no close() in this API to free it sooner.
    @Suppress("unused")
    protected fun finalize() {
        TasmeeNative.locatorFree(native)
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
