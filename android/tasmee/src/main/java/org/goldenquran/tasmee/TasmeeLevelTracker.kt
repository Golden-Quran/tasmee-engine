package org.goldenquran.tasmee

import android.util.Log

/**
 * Per-chunk level bookkeeping for [TasmeeEngine]: the energy gate,
 * the level posts to the UI, and the periodic progress report with its
 * silent-mic watchdog. Lives as long as the engine — the counters run across
 * sessions, as they always have.
 *
 * Not thread-safe: the engine only touches it under its decode lock.
 */
internal class TasmeeLevelTracker(
    private val gate: TasmeeSpeechGate,
    private val levelPoster: MainThreadLevelPoster,
) {
    /** Samples fed since the engine was built. */
    var fedSamples = 0L
        private set

    /** Loudest sample of the whole engine lifetime. */
    var sessionPeak = 0f
        private set

    private var lastReportSamples = 0L

    /** Last speech flag posted, so a change is posted even on a quiet level. */
    private var lastPostedSpeech = false

    /** Scores one chunk at [rate] Hz and posts the level when the UI should hear of it. */
    fun track(samples: FloatArray): TasmeeSpeechGate.Reading {
        val reading = gate.track(samples)
        fedSamples += samples.size
        if (reading.peak > sessionPeak) sessionPeak = reading.peak
        if (reading.report || reading.speech != lastPostedSpeech) {
            lastPostedSpeech = reading.speech
            levelPoster.post(reading.level, reading.speech)
        }
        return reading
    }

    /** True once per report interval; see [TasmeeStreamingPolicy.reportDue]. */
    fun takeReportDue(rate: Int): Boolean {
        if (!TasmeeStreamingPolicy.reportDue(fedSamples, lastReportSamples, rate)) return false
        lastReportSamples = fedSamples
        return true
    }

    /**
     * The silent-mic watchdog, checked at each report. A mic that opens and
     * returns silence is indistinguishable from a model that recognizes
     * nothing, unless we say so. True once the session has been silent long
     * enough to hand it to the system recognizer.
     */
    fun micGaveUp(rate: Int): Boolean {
        if (!TasmeeStreamingPolicy.micLooksSilent(sessionPeak)) return false
        Log.w(TAG, "mic delivering near-silence (peak $sessionPeak) — capture problem, not decoding")
        // Some devices open an AudioRecord that only ever yields
        // silence (seen on HONOR/Huawei with certain source/encoding
        // combos). Nothing will ever be recognized on such a session.
        // sessionPeak is the whole-session maximum, so one loud word
        // ever spoken permanently disarms this.
        return TasmeeStreamingPolicy.silentLongEnough(fedSamples, rate)
    }

    private companion object {
        const val TAG = "TasmeeStreaming"
    }
}
