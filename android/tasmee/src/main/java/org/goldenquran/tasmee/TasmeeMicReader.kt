package org.goldenquran.tasmee

import android.media.AudioFormat
import android.media.AudioRecord
import android.util.Log

/**
 * A recording [MicSession] read in 100ms float chunks for
 * [TasmeeEngine]'s mic loop. The chunk buffers are allocated once
 * per session and reused on every read.
 */
internal class TasmeeMicReader private constructor(private val mic: MicSession) {

    companion object {
        private const val TAG = "TasmeeStreaming"

        /**
         * Starts recording on [mic], or releases it and returns null when the
         * device will not deliver (the engine then reports mic-unavailable).
         */
        fun start(mic: MicSession): TasmeeMicReader? {
            val record = mic.record
            try {
                record.startRecording()
            } catch (e: Exception) {
                Log.e(TAG, "startRecording failed", e)
                record.release()
                return null
            }
            if (record.recordingState != AudioRecord.RECORDSTATE_RECORDING) {
                Log.e(TAG, "recordingState=${record.recordingState} after startRecording")
                record.release()
                return null
            }
            return TasmeeMicReader(mic)
        }
    }

    // 100ms at whatever rate the device handed us.
    private val floats = FloatArray(TasmeeStreamingPolicy.chunkSamples(mic.rate))
    private val shorts =
        if (mic.encoding == AudioFormat.ENCODING_PCM_16BIT) ShortArray(floats.size) else null

    /** Blocks for one chunk; returns the sample count, or ≤ 0 when nothing was read. */
    fun read(): Int {
        val record = mic.record
        return if (shorts != null) {
            val read = record.read(shorts, 0, shorts.size, AudioRecord.READ_BLOCKING)
            TasmeeStreamingPolicy.pcm16ToFloat(shorts, read, floats)
            read
        } else {
            record.read(floats, 0, floats.size, AudioRecord.READ_BLOCKING)
        }
    }

    /** The last [read]'s [n] samples: the shared buffer when full, a copy when short. */
    fun chunk(n: Int): FloatArray = if (n == floats.size) floats else floats.copyOf(n)

    fun close() {
        runCatching { mic.record.stop() }
        mic.record.release()
    }
}
