package org.goldenquran.tasmee

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The recognizer through JNI: the shipped model on the made-up voice of c/tests/test_engine.c
 * must give exactly the events the C test expects there, on this machine's build of the
 * library. (Accuracy on recitation is measured with tools/compare_engines.py.)
 */
class TasmeeNativeEngineTest {

    private class Trace : TasmeeNative.Events {
        var partials = 0
        var finals = 0
        var levels = 0
        val errors = ArrayList<String>()
        var hash = 0xcbf29ce484222325uL

        private fun mix(byte: Int) {
            hash = (hash xor (byte and 0xff).toULong()) * 0x100000001b3uL
        }

        private fun mix32(v: Int) {
            for (shift in 0..24 step 8) mix(v ushr shift)
        }

        // FNV-1a over the event kind and the text's code points, as test_takes does.
        private fun event(kind: Int, text: String) {
            mix32(kind)
            text.codePoints().forEach { mix32(it) }
        }

        override fun onPartial(text: String) { partials++; event(0, text) }
        override fun onFinal(text: String) { finals++; event(1, text) }
        override fun onLevel(level: Float, speech: Boolean) { levels++ }
        override fun onError(reason: String) { errors += reason }
    }

    /** test_engine.c's voice(): integer arithmetic only, so the samples are the same everywhere. */
    private fun voice(n: Int): FloatArray {
        val pcm = FloatArray(n)
        var lcg = 12345
        for (i in 0 until n) {
            val t = i % 48000
            var v = 0
            if (t < 32000) {
                val pitch = 90 + (i / 4000 % 7) * 11
                for (h in 1..5) {
                    val phase = (i.toLong() * h % pitch).toInt()
                    val tri = if (phase * 2 < pitch) phase * 4 - pitch else 3 * pitch - phase * 4
                    v += tri * 6000 / (pitch * h)
                }
                val env = minOf(t % 4000, 400)
                v = v * env / 400
            }
            lcg = lcg * 1664525 + 1013904223
            v += (lcg ushr 24) - 128
            pcm[i] = v / 32768f
        }
        return pcm
    }

    @Test
    fun `the shipped model hears the same through JNI as in C`() {
        val model = TasmeeNative.modelLoadPath(System.getProperty("tasmee.model")!!)
        val engine = TasmeeNative.engineNew(model)
        val trace = Trace()
        val pcm = voice(9 * 16000)
        var at = 0
        while (at < pcm.size) {
            val chunk = pcm.copyOfRange(at, minOf(at + 1600, pcm.size))
            TasmeeNative.engineFeed(engine, chunk, chunk.size, trace)
            at += 1600
        }
        TasmeeNative.engineEnd(engine, trace)
        TasmeeNative.engineFree(engine)
        TasmeeNative.modelFree(model)

        // As c/tests/test_engine.c: on this buzz the two arithmetics end in different takes.
        // arm64 fuses a * b + c (tsm_math.h), x86-64 does not.
        val fused = System.getProperty("os.arch") in setOf("aarch64", "arm64")
        assertEquals(emptyList<String>(), trace.errors)
        assertEquals(1, trace.partials)
        assertEquals(if (fused) 2 else 1, trace.finals)
        assertTrue(trace.levels > 0)
        assertEquals(if (fused) 0xb1926cd40236e3c5uL else 0xf43f4763c8d64708uL, trace.hash)
    }

    @Test
    fun `a damaged model file is refused with a reason`() {
        val e = runCatching { TasmeeNative.modelLoadBytes(ByteArray(4096)) }.exceptionOrNull()
        assertTrue(e is IllegalStateException && !e.message.isNullOrEmpty())
    }

    @Test
    fun `ten seconds of silence from a fresh engine is a silent mic`() {
        val model = TasmeeNative.modelLoadPath(System.getProperty("tasmee.model")!!)
        val engine = TasmeeNative.engineNew(model)
        val trace = Trace()
        val quiet = FloatArray(1600)
        repeat(99) { TasmeeNative.engineFeed(engine, quiet, quiet.size, trace) }
        assertEquals(emptyList<String>(), trace.errors)
        TasmeeNative.engineFeed(engine, quiet, quiet.size, trace)
        assertEquals(listOf("mic-silent"), trace.errors)
        TasmeeNative.engineFree(engine)
        TasmeeNative.modelFree(model)
    }
}
