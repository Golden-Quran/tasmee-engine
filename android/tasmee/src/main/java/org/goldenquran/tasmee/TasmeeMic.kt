package org.goldenquran.tasmee

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** An open microphone and the format it opened in. */
internal class MicSession(val record: AudioRecord, val encoding: Int, val rate: Int)

/** Opening the microphone for the streaming engine, and the debug wav feed. */
internal object TasmeeMic {
    private const val TAG = "TasmeeStreaming"

    /**
     * Open the mic, trying every combination this device might accept.
     *
     * A single (source, encoding, rate) triple is not portable. Seen on a
     * Huawei EMUI device: VOICE_RECOGNITION at 16kHz returns an AudioRecord
     * in STATE_UNINITIALIZED for both float and 16-bit, while the same
     * device records fine from MIC. Falling back matters more than usual
     * here, because the system recognizer this would defer to has no Arabic
     * on that device at all — a failed mic open means Tasmee simply cannot
     * work.
     *
     * Try all sources at the model rate first. TasmeeMicPcm resamples
     * if the device only accepts 48 kHz or 44.1 kHz.
     *
     * No NoiseSuppressor/AutomaticGainControl effects on purpose: the model
     * was trained on unprocessed recitation audio, and both effects distort
     * exactly the low-energy consonant tails the matcher depends on.
     * VOICE_RECOGNITION is already the source tuned for this.
     */
    @SuppressLint("MissingPermission")
    fun open(preferredRate: Int): MicSession? {
        val sources = intArrayOf(MediaRecorder.AudioSource.VOICE_RECOGNITION, MediaRecorder.AudioSource.MIC, MediaRecorder.AudioSource.DEFAULT)
        // 16-bit FIRST. Float is convenient (no conversion) but not what
        // every HAL actually implements: on this MediaTek-based HONOR the
        // float record opens happily and then delivers pure silence
        // (peak ~1e-4 while reciting), which looks exactly like a broken
        // model. 16-bit PCM is the format every device really supports.
        val encodings = intArrayOf(AudioFormat.ENCODING_PCM_16BIT, AudioFormat.ENCODING_PCM_FLOAT)
        val rates = intArrayOf(preferredRate, 48000, 44100)

        for (rate in rates) for (source in sources) for (encoding in encodings) {
            val bytesPerSample = if (encoding == AudioFormat.ENCODING_PCM_FLOAT) 4 else 2
            val minBuf = AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, encoding)
            if (minBuf <= 0) continue
            val record = try {
                // ~4s of audio — headroom against scheduling stalls.
                AudioRecord(source, rate, AudioFormat.CHANNEL_IN_MONO, encoding, maxOf(minBuf, rate * bytesPerSample * 4))
            } catch (e: Exception) {
                Log.w(TAG, "AudioRecord create failed src=$source rate=$rate enc=$encoding: ${e.message}")
                continue
            }
            if (record.state != AudioRecord.STATE_INITIALIZED) {
                Log.w(TAG, "AudioRecord uninitialized src=$source rate=$rate enc=$encoding")
                record.release()
                continue
            }
            Log.d(TAG, "mic opened src=$source rate=$rate enc=$encoding")
            return MicSession(record, encoding, rate)
        }
        Log.e(TAG, "no (source, rate, encoding) combination opened the mic")
        return null
    }

    /** Minimal 16-bit PCM wav reader: finds `data`, scales to [-1, 1]. */
    fun readPcm16Wav(path: String): FloatArray {
        val bytes = File(path).readBytes()
        var pos = 12 // past "RIFF" size "WAVE"
        var dataOff = -1
        var dataLen = 0
        while (pos + 8 <= bytes.size) {
            val id = String(bytes, pos, 4, Charsets.US_ASCII)
            val size = ByteBuffer.wrap(bytes, pos + 4, 4).order(ByteOrder.LITTLE_ENDIAN).int
            if (id == "data") {
                dataOff = pos + 8
                dataLen = size
                break
            }
            require(size >= 0) { "damaged chunk in $path" }
            pos += 8 + size + (size and 1)
        }
        require(dataOff >= 0) { "no data chunk in $path" }
        val n = minOf(dataLen, bytes.size - dataOff) / 2
        val out = FloatArray(n)
        val bb = ByteBuffer.wrap(bytes, dataOff, n * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (k in 0 until n) out[k] = bb.short / 32768.0f
        return out
    }
}
