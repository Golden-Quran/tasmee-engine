package org.goldenquran.tasmee

import org.goldenquran.tasmee.TasmeeAyahLocator.Result
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * The locator over a small mushaf: Al-Fatiha, Al-Ikhlas and 55:12–17, which
 * holds the repeated فبأي آلاء ربكما تكذبان twice. Rows as in the span table.
 */
class TasmeeAyahLocatorTest {

    private val rows = listOf(
        row(1, 1, "بِسمِللَااهِررَحمَاانِررَحِۦۦۦۦم", 5, 12, 22, 32),
        row(1, 2, "ءَلحَمدُلِللَااهِرَببِلعَاالَمِۦۦۦۦن", 8, 17, 22, 36),
        row(1, 3, "ءَررَحمَاانِررَحِۦۦۦۦم", 12, 22),
        row(1, 4, "مَاالِكِيَومِددِۦۦۦۦن", 8, 13, 21),
        row(1, 5, "ءِييَااكَنَعبُدُوَءِييَااكَنَستَعِۦۦۦۦن", 9, 16, 27, 39),
        row(1, 6, "ءِهدِنَصصِرَااطَلمُستَقِۦۦۦۦم", 7, 16, 29),
        row(1, 7, "صِرَااطَللَذِۦۦنَءَنعَمتَعَلَيهِمغَيرِلمَغضُۥۥبِعَلَيهِموَلَضضَااااااللِۦۦۦۦن", 8, 17, 25, 33, 38, 48, 56, 58, 77),
        row(55, 12, "وَلحَببُذُلعَصفِوَررَيحَاااان", 8, 10, 16, 29),
        row(55, 13, "فَبِءَييِءَاالَااااءِرَببِكُمَااتُكَذذِبَاااان", 9, 21, 32, 46),
        row(55, 14, "خَلَقَلءِںںںسَاانَمِںںںصَلصَاالِںںںكَلفَخخَاااار", 6, 18, 23, 32, 48),
        row(55, 15, "وَخَلَقَلجَااااااننننَمِممممَاارِجِممممِننننَاااار", 8, 17, 22, 35, 40, 50),
        row(55, 16, "فَبِءَييِءَاالَااااءِرَببِكُمَااتُكَذذِبَاااان", 9, 21, 32, 46),
        row(55, 17, "رَببُلمَشرِقَينِوَرَببُلمَغرِبَييين", 5, 16, 23, 35),
        row(112, 1, "قُلهُوَللَااهُءَحَدڇ", 3, 7, 14, 20),
        row(112, 2, "ءَللَااهُصصَمَدڇ", 9, 16),
        row(112, 3, "لَميَلِدڇوَلَميُۥۥلَدڇ", 3, 9, 14, 22),
        row(112, 4, "وَلَميَكُللَهُۥۥكُفُوَنءَحَدڇ", 5, 9, 14, 23, 29),
    )

    private val locator = TasmeeAyahLocator(rows)

    private fun row(sura: Int, ayah: Int, p: String, vararg cuts: Int) =
        TasmeeAyahLocator.Row(sura, ayah, p, cuts)

    private fun p(sura: Int, ayah: Int) = rows.first { it.sura == sura && it.ayah == ayah }.phonemes

    private fun found(r: Result): TasmeeAyahLocator.Hit {
        assertTrue("expected a hit, got $r", r is Result.Found)
        return (r as Result.Found).hit
    }

    @Test
    fun `a couple of words are not enough`() {
        assertEquals(Result.Listening, locator.locate("قُلهُو"))
    }

    @Test
    fun `ikhlas from its first word`() {
        val hit = found(locator.locate(p(112, 1) + p(112, 2)))
        assertEquals(TasmeeAyahLocator.Hit(112, 1, 0, 0), hit)
    }

    @Test
    fun `istiadha before the recitation is skipped, not graded`() {
        val istiadha = "ءَعُۥۥذُبِللَااهِمِنَششَيطَاانِررَجِۦۦۦۦم"
        val hit = found(locator.locate(istiadha + p(112, 1) + p(112, 2)))
        assertEquals(112, hit.sura)
        assertEquals(1, hit.ayah)
        assertEquals(0, hit.word)
        assertEquals(istiadha.length, hit.heardStart)
    }

    @Test
    fun `still inside the istiadha keeps listening`() {
        assertEquals(Result.Listening, locator.locate("ءَعُۥۥذُبِللَااهِمِنَشش"))
    }

    @Test
    fun `basmala then al-hamd starts al-fatiha at its first ayah`() {
        val hit = found(locator.locate(p(1, 1) + p(1, 2) + p(1, 3)))
        assertEquals(TasmeeAyahLocator.Hit(1, 1, 0, 0), hit)
    }

    @Test
    fun `basmala before another sura is an opening`() {
        val hit = found(locator.locate(p(1, 1) + p(55, 14)))
        assertEquals(55, hit.sura)
        assertEquals(14, hit.ayah)
        assertEquals(p(1, 1).length, hit.heardStart)
    }

    @Test
    fun `mid-ayah start reports the word`() {
        // رَببِلعَاالَمِۦۦۦۦن — the third word of 1:2 — then 1:3.
        val heard = p(1, 2).substring(17) + p(1, 3) + p(1, 4)
        val hit = found(locator.locate(heard))
        assertEquals(1, hit.sura)
        assertEquals(2, hit.ayah)
        assertEquals(2, hit.word)
    }

    @Test
    fun `noise before the recitation is not where it starts`() {
        // What the emulator mic produced before an 18:10 clip, ahead of 112:2.
        val noise = "كَشتَتحَمُدَن"
        val hit = found(locator.locate(noise + p(112, 2) + p(112, 3) + p(112, 4)))
        assertEquals(TasmeeAyahLocator.Hit(112, 2, 0, noise.length), hit)
    }

    @Test
    fun `AU-TASMEEMATCH-K2-902 talk before the recitation does not stop it being found`() {
        // A few words to someone before starting: before the tail search the
        // whole heard text had to fit the mushaf, so this was never placed.
        val talk = "كَيفَحَالُكَيَاأَخِيتَعَالَهُنَاشُوفهَذَاالصَّوت"
        val heard = talk + p(55, 14) + p(55, 15)
        val hit = found(locator.locate(heard))
        assertEquals(55, hit.sura)
        assertEquals(14, hit.ayah)
        assertEquals(0, hit.word)
        assertEquals(talk.length, hit.heardStart)
    }

    @Test
    fun `AU-TASMEEMATCH-K2-903 a stray consonant matching the ayah before does not start there`() {
        // Noise ending in د — the last letter of 112:1 — ahead of 112:2.
        val noise = "كَشتَتسُد"
        val hit = found(locator.locate(noise + p(112, 2) + p(112, 3) + p(112, 4)))
        assertEquals(TasmeeAyahLocator.Hit(112, 2, 0, noise.length), hit)
    }

    @Test
    fun `AU-TASMEEMATCH-K2-903 a misheard first letter still starts on its word`() {
        // قل heard as كل: the exact run only begins a letter in.
        val heard = "كُلهُوَللَااهُءَحَدڇ" + p(112, 2) + p(112, 3)
        assertEquals(TasmeeAyahLocator.Hit(112, 1, 0, 0), found(locator.locate(heard)))
    }

    @Test
    fun `AU-TASMEEMATCH-K2-904 repeated ayah waits for what follows it`() {
        assertEquals(Result.Ambiguous, locator.locate(p(55, 13)))
        val hit = found(locator.locate(p(55, 13) + p(55, 14)))
        assertEquals(TasmeeAyahLocator.Hit(55, 13, 0, 0), hit)
        val other = found(locator.locate(p(55, 16) + p(55, 17)))
        assertEquals(16, other.ayah)
    }

    @Test
    fun `a misread word does not stop the search`() {
        // الصمد heard as الصمت, plus a dropped consonant in لم يلد.
        val heard = "ءَللَااهُصصَمَت" + "لَمیَلِدوَلَمیُۥۥلَدڇ" + p(112, 4)
        val hit = found(locator.locate(heard))
        assertEquals(112, hit.sura)
        assertEquals(2, hit.ayah)
    }

    /**
     * The whole-mushaf check, when the real table is at hand:
     * TASMEE_SPANS=/path/word_spans.json ./gradlew testPlayDebugUnitTest
     */
    /** The real span table, when TASMEE_SPANS points at it; null otherwise. */
    private fun wholeMushaf(): List<TasmeeAyahLocator.Row>? {
        val path = System.getenv("TASMEE_SPANS") ?: return null
        val entry = Regex("\"(\\d+):(\\d+)\": \\{\"p\": \"([^\"]*)\", \"cuts\": \\[([\\d, ]*)]")
        return entry.findAll(File(path).readText()).map { m ->
            val (sura, ayah, p, cuts) = m.destructured
            TasmeeAyahLocator.Row(sura.toInt(), ayah.toInt(), p, cuts.split(", ").map { it.toInt() }.toIntArray())
        }.sortedWith(compareBy({ it.sura }, { it.ayah })).toList()
    }

    @Test
    fun `whole mushaf finds every sampled ayah`() {
        val all = wholeMushaf() ?: return
        val big = TasmeeAyahLocator(all)
        val random = java.util.Random(5)
        repeat(30) {
            val i = random.nextInt(all.size - 3)
            val heard = all[i].phonemes + all[i + 1].phonemes + all[i + 2].phonemes
            var hit: TasmeeAyahLocator.Hit? = null
            var len = 8
            while (hit == null && len <= heard.length) {
                hit = (big.locate(heard.take(len)) as? Result.Found)?.hit
                len += 6
            }
            assertTrue("no hit for ${all[i].sura}:${all[i].ayah}", hit != null)
            assertEquals("${all[i].sura}:${all[i].ayah}", "${hit!!.sura}:${hit.ayah}")
        }
    }

    /**
     * Whole mushaf, word by word as the engine delivers it, behind a few
     * words of chatter the recognizer turned into consonants and with one
     * consonant in seven misheard. The search used to be pinned to the
     * start of what was heard: past about twenty stray consonants it found
     * almost nothing. Never the wrong ayah; nearly always found.
     */
    @Test
    fun `AU-TASMEEMATCH-K2-902 whole mushaf finds the ayah behind chatter and mishearing`() {
        val all = wholeMushaf() ?: return
        val big = TasmeeAyahLocator(all)
        val random = java.util.Random(11)
        val consonants = "بتثجحخدذرزسشصضطظعغفقكلمنهوي"
        fun misheard(w: String) =
            w.map { if (it in consonants && random.nextDouble() < 0.15) consonants[random.nextInt(consonants.length)] else it }.joinToString("")
        var found = 0
        val trials = 60
        repeat(trials) {
            val i = random.nextInt(all.size - 3)
            val chatter = (1..30).joinToString("") { consonants[random.nextInt(consonants.length)] + "َ" }
            val words = (i..i + 2).flatMap { k ->
                var prev = 0
                all[k].cuts.map { c -> all[k].phonemes.substring(prev, c).also { prev = c } }
            }.map(::misheard)
            var heard = chatter
            var result: Result = Result.Listening
            for (w in words) {
                heard += w
                result = big.locate(heard)
                if (result is Result.Found || result is Result.GaveUp) break
            }
            val hit = (result as? Result.Found)?.hit ?: return@repeat
            assertEquals("${all[i].sura}:${all[i].ayah}", "${hit.sura}:${hit.ayah}")
            found++
        }
        assertTrue("found $found of $trials", found >= trials * 9 / 10)
    }
}
