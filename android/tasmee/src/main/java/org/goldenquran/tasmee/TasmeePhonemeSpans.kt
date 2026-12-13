package org.goldenquran.tasmee

import android.content.Context
import android.util.Log
import org.json.JSONObject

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

    /** Parse the table, once. Call off the main thread: ~1.7 MB, a few hundred ms on a mid phone. */
    fun load(context: Context): Map<String, Ayah>? = table ?: synchronized(this) {
        table ?: runCatching { parse(context.assets.open(ASSET).bufferedReader().use { it.readText() }) }
            .onFailure { Log.e(TAG, "span table unreadable", it) }
            .getOrNull()
            ?.also {
                table = it
                Log.d(TAG, "loaded ${it.size} ayat")
            }
    }

    /** A table in the format above. */
    fun parse(json: String): Map<String, Ayah> {
        val root = JSONObject(json)
        val out = HashMap<String, Ayah>(root.length())
        val keys = root.keys()
        while (keys.hasNext()) {
            val k = keys.next()
            val o = root.getJSONObject(k)
            val arr = o.getJSONArray("cuts")
            out[k] = Ayah(o.getString("p"), IntArray(arr.length()) { arr.getInt(it) })
        }
        return out
    }

    fun get(context: Context, sura: Int, ayah: Int): Ayah? =
        load(context)?.get("$sura:$ayah")
}
