package org.goldenquran.tasmee

/**
 * One mic session. Assemble short reads into the 100 ms blocks the engine counts for
 * silence, delegating fallback-rate resampling to the C engine's windowed-sinc resampler
 * (c/src/tsm_audio.c).
 */
internal class TasmeeMicPcm(private val rate: Int) {
    companion object {
        const val RATE = 16000
        private const val BLOCK = RATE / 10
    }

    private var resampler: Long =
        if (rate == RATE) 0L
        else TasmeeNative.resamplerNew(rate, RATE).also {
            check(it != 0L) { "Unsupported microphone rate: $rate" }
        }
    private val initialNeeded =
        if (rate == RATE) BLOCK else ((BLOCK.toLong() * rate) / RATE).toInt().coerceAtLeast(1)
    private var outBuf = FloatArray(BLOCK * 2)
    private var outLen = 0

    val needed: Int
        get() =
            if (rate == RATE) BLOCK - outLen
            else (((BLOCK - outLen).toLong() * rate) / RATE).toInt().coerceIn(1, initialNeeded)

    /** Consume at most [needed] samples. Each returned array belongs to the decoder. */
    fun accept(samples: FloatArray, count: Int): FloatArray? {
        if (count <= 0) return null
        if (rate == RATE) {
            appendOut(samples, count)
        } else {
            val resampled = TasmeeNative.resamplerProcess(resampler, samples, count)
            if (resampled.isNotEmpty()) appendOut(resampled, resampled.size)
        }
        return if (outLen >= BLOCK) takeBlock() else null
    }

    /** Flush any buffered resampler state and emit the remaining blocks. */
    fun finish(send: (FloatArray) -> Unit) {
        if (resampler != 0L) {
            val tail = TasmeeNative.resamplerFlush(resampler)
            if (tail.isNotEmpty()) appendOut(tail, tail.size)
            close()
        }
        while (outLen >= BLOCK) send(takeBlock())
        if (outLen > 0) {
            send(outBuf.copyOf(outLen))
            outLen = 0
        }
    }

    fun close() {
        val h = resampler
        if (h != 0L) {
            resampler = 0L
            TasmeeNative.resamplerFree(h)
        }
    }

    private fun appendOut(src: FloatArray, count: Int) {
        if (outLen + count > outBuf.size) {
            outBuf = outBuf.copyOf(maxOf(outBuf.size * 2, outLen + count))
        }
        src.copyInto(outBuf, outLen, 0, count)
        outLen += count
    }

    private fun takeBlock(): FloatArray {
        val out = outBuf.copyOf(BLOCK)
        val left = outLen - BLOCK
        if (left > 0) outBuf.copyInto(outBuf, 0, BLOCK, outLen)
        outLen = left
        return out
    }
}
