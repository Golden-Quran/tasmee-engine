package org.goldenquran.tasmee

import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File

class TasmeeScriptTest {

    private val phonemes = File("../../Tests/fixtures/phonemes.txt")
    private val table = File("../../Sources/TasmeeEngine/Resources/tasmee/word_spans.json")

    /** The model's text on the device and the table it is graded against go through the same rules. */
    @Test
    fun converterMatchesTheSpanTable() {
        // org.json is a stub in unit tests; json.dump writes {"s:a": {"p": "…", "cuts": […]}, …}.
        val rows = Regex(""""(\d+:\d+)": \{"p": "([^"]*)"""").findAll(table.readText())
            .associate { it.groupValues[1] to it.groupValues[2] }
        var n = 0
        phonemes.forEachLine { line ->
            val (key, own) = line.split('\t')
            assertEquals(key, rows[key], TasmeeScript.convert(own))
            n++
        }
        assertEquals(6236, n)
    }

    @Test
    fun consonants() {
        assert(TasmeeScript.isConsonant("ب") && TasmeeScript.isConsonant("N") && TasmeeScript.isConsonant("ء"))
        assert(!TasmeeScript.isConsonant("a") && !TasmeeScript.isConsonant(":") && !TasmeeScript.isConsonant("5"))
    }
}
