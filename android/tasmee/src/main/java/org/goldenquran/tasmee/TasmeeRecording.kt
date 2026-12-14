package org.goldenquran.tasmee

import java.io.BufferedOutputStream
import java.io.Closeable
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile

/**
 * The audio a [TasmeeEngine] hears, kept on the phone: 16 kHz mono 16-bit little-endian PCM,
 * appended to [file] chunk by chunk as the decoder takes it, across every run of the engine it
 * is set on. Each partial and final carries where it was heard ([eventSample]), and every final
 * ends a take ([takeEnds]), so an app can cut the audio a word was judged from.
 *
 * Nothing leaves the phone from here. The file is the app's to send, keep or delete.
 */
class TasmeeRecording(val file: File) : Closeable {

    companion object {
        const val RATE = TasmeeMicPcm.RATE
    }

    private val out = BufferedOutputStream(FileOutputStream(file), 64 * 1024)
    private val ends = ArrayList<Long>()
    private var closed = false

    /** Samples written so far. Written on the decoder thread. */
    @Volatile
    var samples: Long = 0L
        private set

    /**
     * Where the event being delivered was heard, in samples from the start of [file]. Set on the
     * main thread just before [TasmeeEngine]'s onPartial or onFinal runs, so read it there.
     */
    var eventSample: Long = 0L
        internal set

    /** Decoder thread: the chunk the engine is about to hear. */
    @Synchronized
    internal fun append(chunk: FloatArray) {
        if (closed) return
        val bytes = ByteArray(chunk.size * 2)
        for (i in chunk.indices) {
            val s = (chunk[i].coerceIn(-1f, 1f) * 32767f).toInt()
            bytes[2 * i] = s.toByte()
            bytes[2 * i + 1] = (s shr 8).toByte()
        }
        try {
            out.write(bytes)
        } catch (e: java.io.IOException) {
            // A full disk stops the recording, never the recitation.
            closed = true
            return
        }
        samples += chunk.size
    }

    /** Decoder thread: a final was just posted, so a take ends here. */
    @Synchronized
    internal fun markTakeEnd() {
        if (ends.lastOrNull() != samples) ends += samples
    }

    /** Where each take ended so far, in samples, ascending. */
    @Synchronized
    fun takeEnds(): LongArray = ends.toLongArray()

    /**
     * The audio between [from] and [to] (samples, clamped to what was written) as a 16 kHz mono
     * 16-bit WAV file.
     */
    @Synchronized
    fun wav(from: Long, to: Long): ByteArray {
        if (!closed) out.flush()
        val start = from.coerceIn(0L, samples)
        val end = to.coerceIn(start, samples)
        val data = ByteArray(((end - start) * 2).toInt())
        RandomAccessFile(file, "r").use {
            it.seek(start * 2)
            it.readFully(data)
        }
        return wavHeader(data.size) + data
    }

    @Synchronized
    override fun close() {
        if (closed) return
        closed = true
        runCatching { out.close() }
    }
}

/** A 44-byte RIFF header for [dataBytes] of 16 kHz mono 16-bit PCM. */
internal fun wavHeader(dataBytes: Int): ByteArray {
    val rate = TasmeeRecording.RATE
    val b = java.nio.ByteBuffer.allocate(44).order(java.nio.ByteOrder.LITTLE_ENDIAN)
    b.put("RIFF".toByteArray(Charsets.US_ASCII)).putInt(36 + dataBytes)
    b.put("WAVE".toByteArray(Charsets.US_ASCII))
    b.put("fmt ".toByteArray(Charsets.US_ASCII)).putInt(16).putShort(1).putShort(1)
    b.putInt(rate).putInt(rate * 2).putShort(2).putShort(16)
    b.put("data".toByteArray(Charsets.US_ASCII)).putInt(dataBytes)
    return b.array()
}
