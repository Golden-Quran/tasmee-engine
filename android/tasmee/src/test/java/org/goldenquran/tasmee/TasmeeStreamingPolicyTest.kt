package org.goldenquran.tasmee

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The engine's mic rules. The level bookkeeping they feed is inside the C engine now and is
 * tested there (c/tests/test_engine.c) and through it in [TasmeeNativeEngineTest].
 */
class TasmeeStreamingPolicyTest {

    private val rate = 16_000

    @Test
    fun `reports come every five seconds of audio`() {
        assertFalse(TasmeeStreamingPolicy.reportDue(79_999L, 0L, rate))
        assertTrue(TasmeeStreamingPolicy.reportDue(80_000L, 0L, rate))
        assertFalse(TasmeeStreamingPolicy.reportDue(150_000L, 80_000L, rate))
    }

    @Test
    fun `a silent mic is given up on after ten seconds`() {
        assertTrue(TasmeeStreamingPolicy.micLooksSilent(0.004f))
        assertFalse(TasmeeStreamingPolicy.micLooksSilent(0.005f))
        assertFalse(TasmeeStreamingPolicy.silentLongEnough(159_999L, rate))
        assertTrue(TasmeeStreamingPolicy.silentLongEnough(160_000L, rate))
    }

    @Test
    fun `chunks are a tenth of a second at the device rate`() {
        assertEquals(1_600, TasmeeStreamingPolicy.chunkSamples(16_000))
        assertEquals(4_800, TasmeeStreamingPolicy.chunkSamples(48_000))
    }

    @Test
    fun `pcm16 converts only what was read`() {
        val out = FloatArray(4) { 9f }
        TasmeeStreamingPolicy.pcm16ToFloat(shortArrayOf(16_384, -32_768, 0, 1), 2, out)
        assertArrayEquals(floatArrayOf(0.5f, -1f, 9f, 9f), out, 0f)

        // A failed read (negative count) leaves the buffer untouched.
        TasmeeStreamingPolicy.pcm16ToFloat(shortArrayOf(1, 1, 1, 1), -3, out)
        assertArrayEquals(floatArrayOf(0.5f, -1f, 9f, 9f), out, 0f)
    }
}
