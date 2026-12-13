package org.goldenquran.tasmee

/**
 * The mic rules of [TasmeeEngine] as plain decisions (the C library's tsm_policy_*), so they
 * can be read and tested apart from the recognizer. Chunks are the engine's 100 ms mic reads.
 */
internal object TasmeeStreamingPolicy {

    /** 100ms of audio at [rate] Hz. */
    fun chunkSamples(rate: Int): Int = TasmeeNative.policyChunkSamples(rate)

    /** Whether [fedSamples] has moved a report interval (5 s) past [lastReportSamples]. */
    fun reportDue(fedSamples: Long, lastReportSamples: Long, rate: Int): Boolean =
        TasmeeNative.policyReportDue(fedSamples, lastReportSamples, rate)

    /** The mic has only ever delivered near-silence this session (peak under 0.005). */
    fun micLooksSilent(sessionPeak: Float): Boolean = TasmeeNative.policyMicLooksSilent(sessionPeak)

    /** Long enough of it (10 s) to give up on this mic. */
    fun silentLongEnough(fedSamples: Long, rate: Int): Boolean = TasmeeNative.policySilentLongEnough(fedSamples, rate)

    /** PCM16 [count] samples of [shorts] into [out] as -1..1 floats; negative counts copy nothing. */
    fun pcm16ToFloat(shorts: ShortArray, count: Int, out: FloatArray) = TasmeeNative.policyPcm16ToFloat(shorts, count, out)
}
