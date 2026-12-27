package org.goldenquran.tasmee

import android.util.Log

/**
 * The C library (c/include/tasmee.h) through JNI (src/main/cpp/tasmee_jni.c): the recognizer
 * and the grader both live there, and the classes of this package are thin wrappers over
 * these calls. Kept by name for the native side (consumer-rules.pro).
 */
internal object TasmeeNative {
    init {
        System.loadLibrary("tasmee")
    }

    /** A span-table lookup for the lane: the phonemes of a row, then that row's cuts. */
    interface Spans {
        fun phonemes(sura: Int, ayah: Int): String?
        fun cuts(): IntArray?
    }

    /** What the engine has to say after a chunk, in order, on the calling thread. */
    interface Events {
        fun onPartial(text: String)
        fun onFinal(text: String)
        fun onLevel(level: Float, speech: Boolean)
        fun onError(reason: String)
    }

    @JvmStatic external fun scriptConvert(tokens: String): String
    @JvmStatic external fun scriptIsConsonant(token: String): Boolean
    @JvmStatic external fun readable(phonemes: String): String

    /** { (sura, ayah) pairs, phonemes, cuts per row, all cuts }, or null when the JSON is malformed. */
    @JvmStatic external fun parseSpans(json: ByteArray): Array<Any>?

    /** See tasmee_jni.c for the layout of the result. */
    @JvmStatic external fun grade(
        expected: String, cuts: IntArray, heard: String, complete: Boolean, before: String, heardOut: Array<String?>,
    ): IntArray

    /** See tasmee_jni.c: [meta] is the session and is rewritten in place. */
    @JvmStatic external fun laneJudge(
        spans: Spans, carry: Array<String>, shown: Array<IntArray?>, debug: Boolean, meta: IntArray, sura: Int, text: String,
        isFinal: Boolean, judgeTail: Boolean, spokenOut: Array<String?>,
    ): Int

    @JvmStatic external fun locatorNew(keys: IntArray, phonemes: Array<String>, counts: IntArray, cuts: IntArray): Long
    @JvmStatic external fun locatorFree(handle: Long)
    @JvmStatic external fun locatorSize(handle: Long): Int

    /** { kind, sura, ayah, word, heardStart } */
    @JvmStatic external fun locatorLocate(handle: Long, heard: String): IntArray

    @JvmStatic external fun policyChunkSamples(rate: Int): Int
    @JvmStatic external fun policyReportDue(fedSamples: Long, lastReportSamples: Long, rate: Int): Boolean
    @JvmStatic external fun policyMicLooksSilent(sessionPeak: Float): Boolean
    @JvmStatic external fun policySilentLongEnough(fedSamples: Long, rate: Int): Boolean
    @JvmStatic external fun policyPcm16ToFloat(shorts: ShortArray, count: Int, out: FloatArray)

    /** The model loaders throw IllegalStateException with the reason. */
    @JvmStatic external fun modelLoadPath(path: String): Long
    @JvmStatic external fun modelLoadBytes(bytes: ByteArray): Long
    @JvmStatic external fun modelLoadFd(fd: Int, offset: Long, length: Long): Long
    @JvmStatic external fun modelFree(handle: Long)

    @JvmStatic external fun engineNew(model: Long): Long
    @JvmStatic external fun engineFree(handle: Long)
    @JvmStatic external fun engineFeed(handle: Long, samples: FloatArray, count: Int, events: Events)
    @JvmStatic external fun engineEnd(handle: Long, events: Events)
    @JvmStatic external fun engineResetAyah(handle: Long)
    @JvmStatic external fun engineExpect(handle: Long, phonemes: Array<String>, counts: IntArray, cuts: IntArray)

    @JvmStatic external fun resamplerNew(fromRate: Int, toRate: Int): Long
    @JvmStatic external fun resamplerFree(handle: Long)
    @JvmStatic external fun resamplerReset(handle: Long)
    @JvmStatic external fun resamplerProcess(handle: Long, input: FloatArray, count: Int): FloatArray
    @JvmStatic external fun resamplerFlush(handle: Long): FloatArray
    @JvmStatic external fun floatToPcm16Le(input: FloatArray, count: Int): ByteArray
    @JvmStatic external fun wavHeader(sampleRate: Int, dataBytes: Int): ByteArray
    @JvmStatic external fun readPcm16WavBytes(wav: ByteArray): FloatArray?

    /** The lane's log lines: 0 = the [Tasmee.debugLogging] lines, 1 = a warning. */
    @JvmStatic
    fun log(level: Int, line: String) {
        if (level == 0) Log.d("Tasmee", line) else Log.w("Tasmee", line)
    }
}
