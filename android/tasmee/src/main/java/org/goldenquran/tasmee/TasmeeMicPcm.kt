package org.goldenquran.tasmee

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/**
 * One mic session. Assemble short reads into the 100 ms blocks the engine counts for
 * silence. At fallback rates, keep the neighbouring samples for a low-pass filter across
 * blocks. The first read includes about 1.5 ms of lookahead, subsequent reads are 100 ms.
 */
internal class TasmeeMicPcm(private val rate: Int) {
    companion object {
        const val RATE = 16000
        private const val BLOCK = RATE / 10
        private const val RADIUS = 64
    }

    private val block = rate / 10
    private val lookahead = if (rate == RATE) 0 else RADIUS
    private val window = FloatArray(block + 2 * lookahead)
    private var filled = lookahead // zero history before the first sample

    // 48 kHz advances three input samples per output. At 44.1 kHz the fractional
    // position repeats every 160 outputs (441 inputs). Both cycles fit exactly in 100 ms.
    private val kernels = when (rate) {
        RATE -> emptyArray()
        48000 -> arrayOf(kernel(0.0))
        44100 -> Array(160) { kernel((it * 441 % 160) / 160.0) }
        else -> error("Unsupported microphone rate: $rate")
    }

    val needed: Int get() = window.size - filled

    /** Consume at most [needed] samples. Each returned array belongs to the decoder. */
    fun accept(samples: FloatArray, count: Int): FloatArray? {
        samples.copyInto(window, filled, 0, count)
        filled += count
        return if (needed == 0) takeBlock() else null
    }

    /** At stop we may have a full block plus part of the next block's lookahead. */
    fun finish(send: (FloatArray) -> Unit) {
        window.fill(0f, filled)
        if (filled >= lookahead + block) send(takeBlock())
        val remaining = filled - lookahead
        if (remaining > 0) send(convert((remaining * RATE + rate - 1) / rate))
        filled = lookahead
    }

    private fun takeBlock(): FloatArray {
        val out = convert(BLOCK)
        if (lookahead > 0) window.copyInto(window, 0, block, window.size)
        filled -= block
        return out
    }

    private fun convert(count: Int): FloatArray {
        if (rate == RATE) return window.copyOf(count)
        return FloatArray(count) { i ->
            val start = i * rate / RATE
            val weights = kernels[i % kernels.size]
            var value = 0f
            for (k in weights.indices) value += window[start + k] * weights[k]
            value.coerceIn(-1f, 1f)
        }
    }

    // Blackman-windowed sinc. Roll off before the 8 kHz output Nyquist frequency
    // so high-frequency input cannot fold back into the speech band.
    private fun kernel(fraction: Double): FloatArray {
        val cutoff = 2.0 * 7000 / rate
        val weights = FloatArray(2 * RADIUS + 1) { k ->
            val x = k - RADIUS - fraction
            val angle = PI * x / RADIUS
            val window = 0.42 + 0.5 * cos(angle) + 0.08 * cos(2 * angle)
            val sinc = if (x == 0.0) cutoff else sin(PI * cutoff * x) / (PI * x)
            (sinc * window).toFloat()
        }
        val sum = weights.sum()
        for (i in weights.indices) weights[i] /= sum
        return weights
    }
}
