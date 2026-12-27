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

    private val pcm = TasmeeMicPcm(mic.rate)
    private val floats = FloatArray(pcm.needed)
    private val shorts =
        if (mic.encoding == AudioFormat.ENCODING_PCM_16BIT) ShortArray(floats.size) else null

    /** Blocks for one chunk; returns the sample count, or ≤ 0 when nothing was read. */
    fun read(): Int {
        val record = mic.record
        return if (shorts != null) {
            val read = record.read(shorts, 0, pcm.needed, AudioRecord.READ_BLOCKING)
            TasmeeStreamingPolicy.pcm16ToFloat(shorts, read, floats)
            read
        } else {
            record.read(floats, 0, pcm.needed, AudioRecord.READ_BLOCKING)
        }
    }

    fun chunk(n: Int): FloatArray? = pcm.accept(floats, n)

    /** Sends what is left of the audio and frees the resampler; call it last, after [close]. */
    fun finish(send: (FloatArray) -> Unit) = pcm.finish(send)

    /** Lets go of the mic. The resampler still holds the last samples, for [finish]. */
    fun close() {
        runCatching { mic.record.stop() }
        mic.record.release()
    }
}
