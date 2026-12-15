package org.goldenquran.tasmee

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class TasmeeRecordingTest {

    @Test
    fun keepsTheAudioAndCutsAWavBetweenTakes() {
        val file = File.createTempFile("rec", ".pcm")
        val rec = TasmeeRecording(file)
        rec.append(FloatArray(1600) { 0.5f })
        rec.markTakeEnd()
        rec.markTakeEnd() // a second final at the same place is one take end
        rec.append(FloatArray(800) { -1f })
        rec.append(FloatArray(800) { 2f }) // clipped to full scale
        rec.markTakeEnd()

        assertEquals(3200L, rec.samples)
        assertArrayEquals(longArrayOf(1600L, 3200L), rec.takeEnds())

        val wav = rec.wav(1600, 99_999)
        val b = ByteBuffer.wrap(wav).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals("RIFF", String(wav, 0, 4))
        assertEquals("WAVE", String(wav, 8, 4))
        assertEquals(16000, b.getInt(24))
        assertEquals(1, b.getShort(22).toInt())
        assertEquals(16, b.getShort(34).toInt())
        assertEquals(1600 * 2, b.getInt(40))
        assertEquals(44 + 3200, wav.size)
        assertEquals(-32767, b.getShort(44).toInt())
        assertEquals(32767, b.getShort(44 + 2 * 800).toInt())

        rec.close()
        assertEquals(1600 * 2, rec.wav(0, 1600).size - 44)
        file.delete()
    }
}
