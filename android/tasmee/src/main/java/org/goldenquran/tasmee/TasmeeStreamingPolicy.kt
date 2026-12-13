package org.goldenquran.tasmee

/**
 * The mic rules of [TasmeeEngine], as plain numbers and pure
 * decisions so they can be read — and tested — apart from the recognizer.
 * Chunks are the engine's 100ms mic reads.
 */
internal object TasmeeStreamingPolicy {

    /** Seconds of audio between progress reports (and silent-mic checks). */
    const val REPORT_EVERY_SECONDS = 5

    /** A session whose loudest chunk stays under this peak is a capture problem. */
    const val SILENT_MIC_PEAK = 0.005f

    /** Seconds of such silence before the session is handed to the system recognizer. */
    const val SILENT_MIC_FALLBACK_SECONDS = 10

    /** 100ms of audio at [rate] Hz. */
    fun chunkSamples(rate: Int): Int = rate / 10

    /** Whether [fedSamples] has moved a report interval past [lastReportSamples]. */
    fun reportDue(fedSamples: Long, lastReportSamples: Long, rate: Int): Boolean =
        fedSamples - lastReportSamples >= rate * REPORT_EVERY_SECONDS

    /** The mic has only ever delivered near-silence this session. */
    fun micLooksSilent(sessionPeak: Float): Boolean = sessionPeak < SILENT_MIC_PEAK

    /** Long enough of it to give up on this mic. */
    fun silentLongEnough(fedSamples: Long, rate: Int): Boolean =
        fedSamples >= rate * SILENT_MIC_FALLBACK_SECONDS

    /** 1/32768 is a power of two, so this multiply is bit-identical to the division. */
    private const val PCM16_SCALE = 1f / 32768f

    /** PCM16 [count] samples of [shorts] into [out] as -1..1 floats; negative counts copy nothing. */
    fun pcm16ToFloat(shorts: ShortArray, count: Int, out: FloatArray) {
        val n = maxOf(count, 0)
        for (i in 0 until n) out[i] = shorts[i] * PCM16_SCALE
    }
}
