package org.goldenquran.tasmee

import org.junit.Assert.assertEquals
import org.junit.Test
import java.text.Normalizer

class TasmeePhonemeTextTest {

    /** Shadda and a short vowel render the same in either order; compare canonically. */
    private fun reads(expected: String, phonemes: String) = assertEquals(
        Normalizer.normalize(expected, Normalizer.Form.NFC),
        Normalizer.normalize(TasmeePhonemeText.readable(phonemes), Normalizer.Form.NFC)
    )

    @Test
    fun `fatiha words read as arabic`() {
        reads("الحَمدُ", "ءَلحَمدُ")
        reads("لِلَّاهِ", "لِللَااهِ")
        reads("رَبِّ", "رَببِ")
        reads("لعَالَمِين", "لعَاالَمِۦۦۦۦن")
        reads("الرَّحمَانِ", "ءَررَحمَاانِ")
        reads("مَالِكِ", "مَاالِكِ")
        reads("نَستَعِين", "نَستَعِۦۦۦۦن")
    }

    @Test
    fun `hamza keeps its seat when it is not the article`() {
        reads("إِيَّاكَ", "ءِييَااكَ")
        reads("أَنعَمتَ", "ءَنعَمتَ")
        reads("أَلَم", "ءَلَم")
    }

    @Test
    fun `tajweed marks and nasal signs are folded away`() {
        reads("أَحَد", "ءَحَدڇ")
        reads("مِن", "مِں")
        reads("", "")
    }
}
