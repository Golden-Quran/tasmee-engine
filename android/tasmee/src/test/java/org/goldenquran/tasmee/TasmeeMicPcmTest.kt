package org.goldenquran.tasmee

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class TasmeeMicPcmTest {
    private fun feed(rate: Int, input: FloatArray, maxRead: Int = Int.MAX_VALUE): FloatArray {
        val pcm = TasmeeMicPcm(rate)
        val buffer = FloatArray(pcm.needed)
        val chunks = mutableListOf<FloatArray>()
        var offset = 0
        while (offset < input.size) {
            val n = minOf(pcm.needed, input.size - offset, maxRead)
            input.copyInto(buffer, 0, offset, offset + n)
            pcm.accept(buffer, n)?.let { chunks.add(it) }
            offset += n
        }
        pcm.finish { chunks.add(it) }
        val size = (input.size * 16000L + rate - 1) / rate
        assertEquals(size, chunks.sumOf { it.size.toLong() })
        val result = FloatArray(size.toInt())
        chunks.forEachIndexed { index, samples ->
            val start = index * 1600
            assertEquals(minOf(1600, result.size - start), samples.size)
            samples.copyInto(result, start)
        }
        return result
    }

    private fun tone(rate: Int, hz: Int, length: Int) =
        FloatArray(length) { (0.8 * sin(2 * PI * it * hz / rate)).toFloat() }

    @Test
    fun nativeRateIsBitExactEvenWithShortReads() {
        val input = tone(16000, 997, 16000 + 137)
        assertArrayEquals(input, feed(16000, input, 37), 0f)
    }

    @Test
    fun fallbackRatesPreserveTimingAndSpeechAcrossBlockBoundaries() {
        for (rate in listOf(44100, 48000)) {
            val input = tone(rate, 5101, 2 * rate + 173)
            val out = feed(rate, input)
            assertArrayEquals(out, feed(rate, input, 113), 0f)
            val expected = tone(16000, 5101, out.size)
            for (i in 32 until out.size - 32) assertEquals(expected[i], out[i], 0.002f)
        }
    }

    @Test
    fun fallbackRatesFilterOutFrequenciesThatWouldAliasIntoSpeech() {
        for (rate in listOf(44100, 48000)) {
            val out = feed(rate, tone(rate, 10000, rate))
            for (i in 32 until out.size - 32) assertTrue(abs(out[i]) < 0.001f)
        }
    }

    @Test
    fun stopDuringLookaheadFlushesOnlyCapturedAudio() {
        for (rate in listOf(44100, 48000)) {
            val block = rate / 10
            for (size in listOf(0, 1, 63, block - 1, block, block + 63, block + 64, 2 * block + 19)) {
                val out = feed(rate, FloatArray(size) { 0.5f })
                if (size >= block) assertTrue(out.last() > 0.25f)
            }
        }
    }
}
