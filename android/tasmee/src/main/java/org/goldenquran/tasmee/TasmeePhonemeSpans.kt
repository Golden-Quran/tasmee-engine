package org.goldenquran.tasmee

import android.content.Context
import android.util.Log

/**
 * The phoneme/word-span table for [TasmeePhonemeMatcher]: each ayah's expected phonemes, in the
 * script [TasmeeScript] writes the model's output in, and the offset at which each mushaf word
 * ends. Built from the phonemizer by tools/build_tables.py and shipped
 * in the APK (assets/tasmee/word_spans.json). One row per ayah, all 6236.
 *
 * Connected speech merges words wherever idghaam or tanween bridges them, so a word owns a cut
 * point in the ayah's phoneme string rather than a slice of its own:
 *
 *     { "1:2": { "p": "ءَلحَمدُلِللَااهِرَببِلعَاالَمِۦۦۦۦن", "cuts": [8,17,22,36] } }
 */
object TasmeePhonemeSpans {

    private const val TAG = "TasmeeSpans"

    data class Ayah(val phonemes: String, val cuts: IntArray) {
        // IntArray in a data class: identity equals is wrong and the warning is
        // real, so spell both out. Rows are cached and compared by key anyway.
        override fun equals(other: Any?): Boolean =
            this === other ||
                (other is Ayah && phonemes == other.phonemes && cuts.contentEquals(other.cuts))

        override fun hashCode(): Int = 31 * phonemes.hashCode() + cuts.contentHashCode()
    }

    private const val ASSET = "tasmee/word_spans.json"

    @Volatile
    private var table: Map<String, Ayah>? = null

    /** Parse the table, once. Call off the main thread: ~1.7 MB, some tens of ms on a mid phone. */
    fun load(context: Context): Map<String, Ayah>? = table ?: synchronized(this) {
        table ?: runCatching { parse(context.assets.open(ASSET).use { it.readBytes() }) }
            .onFailure { Log.e(TAG, "span table unreadable", it) }
            .getOrNull()
            ?.also {
                table = it
                Log.d(TAG, "loaded ${it.size} ayat")
            }
    }

    /** A table in the format above. Throws IllegalArgumentException when it is not. */
    fun parse(json: String): Map<String, Ayah> = parse(json.toByteArray())

    private fun parse(json: ByteArray): Map<String, Ayah> {
        val parsed = TasmeeNative.parseSpans(json) ?: throw IllegalArgumentException("malformed span table")
        val keys = parsed[0] as IntArray
        @Suppress("UNCHECKED_CAST")
        val phonemes = parsed[1] as Array<String>
        val counts = parsed[2] as IntArray
        val cuts = parsed[3] as IntArray
        val out = HashMap<String, Ayah>(phonemes.size * 2)
        var at = 0
        for (i in phonemes.indices) {
            out["${keys[2 * i]}:${keys[2 * i + 1]}"] = Ayah(phonemes[i], cuts.copyOfRange(at, at + counts[i]))
            at += counts[i]
        }
        return out
    }

    fun get(context: Context, sura: Int, ayah: Int): Ayah? =
        load(context)?.get("$sura:$ayah")
}
