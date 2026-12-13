package org.goldenquran.tasmee

import android.os.Handler
import android.os.Looper
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Input level and a speech/quiet flag from a cheap energy gate, per 100ms
 * chunk. The gate is plain energy against a noise floor taken as the
 * quietest recent chunk (minimum statistics): between-word dips keep the
 * floor low through a long verse, steady room noise lifts it within the
 * window, and no model is needed for something the UI only uses as a hint
 * and the reset logic only uses to pick a gap.
 */
internal class TasmeeSpeechGate {
    companion object {
        /**
         * Energy gate for the speech/quiet signal: RMS below this is never
         * speech even in a dead-quiet room (about -44 dBFS). Above it the
         * tracked noise floor decides.
         */
        private const val SPEECH_RMS_MIN = 0.006f

        /** Speech must exceed the noise floor by this factor. */
        private const val SPEECH_FLOOR_RATIO = 3f

        /** Chunks (100ms each) of energy before speech is declared... */
        private const val SPEECH_ON_CHUNKS = 2

        /** ...and of quiet before it is declared over. */
        private const val SPEECH_OFF_CHUNKS = 4

        /**
         * The noise floor is the quietest 100ms in this many recent chunks
         * (4s). Minimum statistics: the dips between words keep it low
         * through a long verse, and steady room noise lifts it within the
         * window.
         */
        private const val FLOOR_WINDOW_CHUNKS = 40
    }

    /** One chunk's verdict; [report] says whether the UI should hear about it. */
    class Reading(val rms: Float, val floor: Float, val peak: Float, val level: Float, val speech: Boolean, val report: Boolean)

    private val rmsWindow = FloatArray(FLOOR_WINDOW_CHUNKS) { 1f }
    private var rmsIdx = 0
    private var speechRun = 0
    private var speechActive = false
    private var lastLevel = -1f
    private var lastSpeechReported = false

    /** Consecutive quiet chunks; the reset logic waits for a gap. */
    var silenceRun = 0
        private set

    fun reset() {
        rmsWindow.fill(1f)
        rmsIdx = 0
        speechRun = 0
        silenceRun = 0
        speechActive = false
        lastLevel = -1f
        lastSpeechReported = false
    }

    fun track(samples: FloatArray): Reading {
        var peak = 0f
        var sumSq = 0.0
        for (v in samples) {
            val a = abs(v)
            if (a > peak) peak = a
            sumSq += (v * v).toDouble()
        }
        val rms = if (samples.isEmpty()) 0f else sqrt(sumSq / samples.size).toFloat()

        rmsWindow[rmsIdx] = rms
        rmsIdx = (rmsIdx + 1) % rmsWindow.size
        var floor = rmsWindow[0]
        for (v in rmsWindow) if (v < floor) floor = v
        floor = max(floor, 1e-4f)

        val threshold = max(floor * SPEECH_FLOOR_RATIO, SPEECH_RMS_MIN)
        if (rms > threshold) {
            speechRun++
            silenceRun = 0
        } else {
            silenceRun++
            speechRun = 0
        }
        if (!speechActive && speechRun >= SPEECH_ON_CHUNKS) speechActive = true
        else if (speechActive && silenceRun >= SPEECH_OFF_CHUNKS) speechActive = false

        // -50 dBFS → 0, -5 dBFS → 1: the range a phone mic actually spans
        // between a quiet room and loud recitation.
        val level = ((20f * log10(max(rms, 1e-5f)) + 50f) / 45f).coerceIn(0f, 1f)
        // Every chunk while speaking (the ViewModel times speech out from
        // these), only on change while quiet.
        val report = speechActive || abs(level - lastLevel) >= 0.02f || speechActive != lastSpeechReported
        if (report) {
            lastLevel = level
            lastSpeechReported = speechActive
        }
        return Reading(rms, floor, peak, level, speechActive, report)
    }
}

/**
 * Hands a level to the UI without waiting for it. The decode path must
 * never block on the main thread: a hop per chunk while the halo is
 * animating measured 20x slower decoding on the emulator, and on a
 * phone it would let the AudioRecord buffer fill. Posts coalesce, so a
 * busy frame only ever sees the latest reading.
 */
internal class MainThreadLevelPoster(private val onLevel: (level: Float, speech: Boolean) -> Unit) {
    private val mainHandler = Handler(Looper.getMainLooper())
    private val queued = AtomicBoolean(false)
    @Volatile private var pendingLevel = 0f
    @Volatile private var pendingSpeech = false

    fun post(level: Float, speech: Boolean) {
        pendingLevel = level
        pendingSpeech = speech
        if (queued.compareAndSet(false, true)) {
            mainHandler.post {
                queued.set(false)
                onLevel(pendingLevel, pendingSpeech)
            }
        }
    }
}
