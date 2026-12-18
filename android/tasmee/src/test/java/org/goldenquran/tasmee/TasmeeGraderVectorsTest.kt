package org.goldenquran.tasmee

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.cancel
import org.junit.Assert.assertEquals
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.util.Random

/**
 * The grader replayed over c/tests/fixtures/grader_vectors.txt: the same file the C grader is
 * checked against (c/tests/test_grader.c), so the two cannot drift apart. The inputs are built
 * from our own span table by a seeded generator: readings of ayat with letters and vowels
 * dropped, changed and added, repeats, restarts, skipped words, noise. The outputs were written
 * by the v0.1 Kotlin grader.
 *
 * TASMEE_WRITE_VECTORS=1 regenerates the file (inputs and outputs) instead of comparing; only
 * do that for a deliberate change of grading, and say so in CHANGELOG.md.
 *
 * Format: UTF-8, one record per line, fields separated by a tab. A line that starts with a
 * capital letter is an input, `#` a comment; the lines after an input that start with `=`,
 * `w` or `a` are its expected output. Booleans are 0/1.
 *
 *     T  phonemes                         TasmeePhonemeText.readable
 *       =  readable
 *     M  complete  cuts(a,b,c)  expected  heard  before        TasmeePhonemeMatcher.grade
 *       =  cursor matched heardLength spanLength remainderLength prefixLength repeated
 *          anchored anchoredWithRemainder strongAnchor finished startsAtFirstWord judgedWords
 *          (one field, space separated)  remainder
 *       w  wordIndex grade endHeard expectedLength  heard      one per word
 *     S  sura  number:words:ta ...  hidden(a,b)   a new session and a new lane. Each ayah has
 *          `words` words, the first one CURRENT; `ta` = its last word's text ends in a ta
 *          marbuta. The lane's span lookup is the table without the `hidden` ayat.
 *       a  number complete  word  word ...   the session, one line per ayah; a word is its
 *          status (P pending, C current, K correct, H harakat, W wrong), `x` if excluded, `:`
 *          and its spokenText
 *     E  ayahIdx wordIdx                  exclude                       then the session (a lines)
 *     A  ayahIdx wordIdx                  advanceCursorAfter            "
 *     D  ayahIdx                          seedCursor                    "
 *     C  from to                          completeCrossedAyahs          "
 *     X  ayahIdx wordIdx status  spoken   mark                          "
 *     Q  ayahIdx wordIdx span             refsBefore, refsAfter, window
 *       =  before  after  window          each a space-separated list of ayahIdx.wordIdx
 *     R                                   lane.reset()
 *     J  isFinal judgeTail  text          lane.judge on a copy of the session, as TasmeeChecker
 *          does; a final that is GRADED becomes the session
 *       =  outcome currentAyahIndex allComplete cursor(ayahIdx.wordIdx or -)
 *       a  ...                            the judged copy
 *     B  sura from to                     TrackedSession.ayahs over the table: a lines
 *     N                                   a new TasmeeAyahLocator over the whole table
 *     L  heard                            locate
 *       =  FOUND sura ayah word heardStart | LISTENING | AMBIGUOUS | GAVE_UP
 *     G                                   a new TasmeeAutoDetector (its heard text)
 *     P  text    /    F  text             onPartial / onFinal
 *       =  heard                          everything heard so far (the onHeard callback)
 *     O  heardStart                       handOff
 *       =  hasFinal dropPrefix  final  partial
 */
class TasmeeGraderVectorsTest {

    private val fixture = File("../../c/tests/fixtures/grader_vectors.txt")
    private val tableFile = File("../../Sources/TasmeeEngine/Resources/tasmee/word_spans.json")

    private class Row(val sura: Int, val ayah: Int, val p: String, val cuts: IntArray)

    private val rows: List<Row> by lazy {
        val entry = Regex("\"(\\d+):(\\d+)\": \\{\"p\": \"([^\"]*)\", \"cuts\": \\[([\\d, ]*)]")
        entry.findAll(tableFile.readText()).map { m ->
            val (sura, ayah, p, cuts) = m.destructured
            Row(sura.toInt(), ayah.toInt(), p, cuts.split(", ").map { it.toInt() }.toIntArray())
        }.sortedWith(compareBy({ it.sura }, { it.ayah })).toList()
    }

    private val table: Map<String, TasmeePhonemeSpans.Ayah> by lazy {
        rows.associate { "${it.sura}:${it.ayah}" to TasmeePhonemeSpans.Ayah(it.p, it.cuts) }
    }

    @Test
    fun `the reason of a harakat word reaches the session`() {
        // 5:109 as written, but for the engine's sign of no ghunnah after the noon of إِنَّكَ, word 11.
        val ayah = table.getValue("5:109")
        val at = ayah.phonemes.indexOf("نن", ayah.cuts[10])
        val said = ayah.phonemes.substring(0, at + 2) + "\u06E1" + ayah.phonemes.substring(at + 2)
        val session = TrackedSession(TrackedSession.ayahs(5, 109, 109) { a -> table["5:$a"] })
        val lane = TasmeePhonemeLane({ s, a -> table["$s:$a"] })
        assertEquals(TasmeePhonemeLane.Outcome.GRADED, lane.judge(session, 5, said, isFinal = true, judgeTail = true))
        assertEquals(WordMatchStatus.HARAKAT, session[0].words[11].status)
        assertEquals(MistakeReason.GHUNNAH, session[0].words[11].reason)
        assertEquals(MistakeReason.NONE, session[0].words[10].reason)
        // Kept through a call that does not touch the word, cleared when it is marked by hand.
        lane.judge(session, 5, said, isFinal = true, judgeTail = true)
        assertEquals(MistakeReason.GHUNNAH, session[0].words[11].reason)
        session.mark(WordRef(0, 11), "", WordMatchStatus.CORRECT)
        assertEquals(MistakeReason.NONE, session[0].words[11].reason)
    }

    @Test
    fun `a stop said with no qalqalah is marked`() {
        // 5:109 as written, with the engine's sign of no qalqalah after its last letter, the ب of
        // ٱلۡغُيُوبِ (word 14): the fifth reason, past the two bits the lane once packed it in.
        val ayah = table.getValue("5:109")
        val session = TrackedSession(TrackedSession.ayahs(5, 109, 109) { a -> table["5:$a"] })
        val lane = TasmeePhonemeLane({ s, a -> table["$s:$a"] })
        assertEquals(TasmeePhonemeLane.Outcome.GRADED, lane.judge(session, 5, ayah.phonemes + "\u06E0", isFinal = true, judgeTail = true))
        assertEquals(WordMatchStatus.HARAKAT, session[0].words[14].status)
        assertEquals(MistakeReason.QALQALAH, session[0].words[14].reason)
        assertEquals(WordMatchStatus.CORRECT, session[0].words[13].status)
    }

    @Test
    fun `the grader reproduces the shared vectors`() {
        assertEquals(6236, rows.size)
        if (System.getenv("TASMEE_WRITE_VECTORS") == "1") {
            fixture.parentFile?.mkdirs()
            fixture.writeText(replay(Generator().build()).joinToString("\n", postfix = "\n"))
        }
        val expected = fixture.readLines()
        val inputs = expected.filter { it.isEmpty() || it[0] == '#' || it[0] in 'A'..'Z' }
        val actual = replay(inputs)
        for (i in 0 until minOf(expected.size, actual.size)) {
            if (expected[i] != actual[i]) fail("line ${i + 1}:\nexpected: ${expected[i]}\n  actual: ${actual[i]}")
        }
        assertEquals(expected.size, actual.size)
    }

    // ---- Replay ---------------------------------------------------------------------------

    private fun b(v: Boolean) = if (v) "1" else "0"

    private fun letter(s: WordMatchStatus) = when (s) {
        WordMatchStatus.PENDING -> 'P'
        WordMatchStatus.CURRENT -> 'C'
        WordMatchStatus.CORRECT -> 'K'
        WordMatchStatus.HARAKAT -> 'H'
        WordMatchStatus.WRONG -> 'W'
    }

    private fun status(c: Char) = WordMatchStatus.values().first { letter(it) == c }

    private fun refs(list: List<WordRef>) = list.joinToString(" ") { "${it.ayahIdx}.${it.wordIdx}" }

    private fun dump(out: MutableList<String>, ayahs: List<TrackedAyah>) {
        for (a in ayahs) {
            out += "a\t${a.ayahNumber} ${b(a.isComplete)}" +
                a.words.joinToString("") { "\t${letter(it.status)}${if (it.excluded) "x" else ""}:${it.spokenText}" }
        }
    }

    private fun replay(inputs: List<String>): List<String> {
        val out = ArrayList<String>(inputs.size * 4)
        var sura = 0
        var committed: List<TrackedAyah> = emptyList()
        var lane = TasmeePhonemeLane({ _, _ -> null })
        var locator: TasmeeAyahLocator? = null
        val scope = CoroutineScope(Dispatchers.Unconfined + Job())
        var detector: TasmeeAutoDetector? = null
        var heard = ""

        fun edit(change: (TrackedSession) -> Unit) {
            val session = TrackedSession(committed)
            change(session)
            committed = session.snapshot()
            dump(out, committed)
        }

        for (line in inputs) {
            out += line
            if (line.isEmpty() || line[0] == '#') continue
            val f = line.split('\t')
            fun ints(i: Int) = f[i].split(' ').map { it.toInt() }
            when (f[0]) {
                "T" -> out += "=\t" + TasmeePhonemeText.readable(f[1])
                "M" -> {
                    val cuts = if (f[2].isEmpty()) IntArray(0) else f[2].split(',').map { it.toInt() }.toIntArray()
                    val r = TasmeePhonemeMatcher.grade(f[3], cuts, f[4], f[1] == "1", f[5])
                    out += "=\t${r.cursor} ${r.matched} ${r.heardLength} ${r.spanLength} ${r.remainderLength} " +
                        "${r.prefixLength} ${r.repeated} ${b(r.anchored)} ${b(r.anchoredWithRemainder)} " +
                        "${b(r.strongAnchor)} ${b(r.finished)} ${b(r.startsAtFirstWord)} ${r.judgedWords}\t${r.remainder}"
                    for (w in r.words) {
                        out += "w\t${w.wordIndex} ${w.grade.name} ${b(w.endHeard)} ${w.expected.length}\t${w.heard}"
                    }
                }
                "S" -> {
                    sura = f[1].toInt()
                    val hidden = if (f[3].isEmpty()) emptySet() else f[3].split(',').map { it.toInt() }.toSet()
                    committed = f[2].split(' ').mapIndexed { i, spec ->
                        val (number, words, ta) = spec.split(':').map { it.toInt() }
                        TrackedAyah(
                            number,
                            List(words) { w ->
                                TrackedWord(
                                    text = if (ta == 1 && w == words - 1) "حَامِيَةً" else "",
                                    status = if (i == 0 && w == 0) WordMatchStatus.CURRENT else WordMatchStatus.PENDING,
                                )
                            },
                        )
                    }
                    lane = TasmeePhonemeLane({ s, a -> if (a in hidden) null else table["$s:$a"] })
                    dump(out, committed)
                }
                "E" -> edit { it.exclude(WordRef(ints(1)[0], ints(1)[1])) }
                "A" -> edit { it.advanceCursorAfter(WordRef(ints(1)[0], ints(1)[1])) }
                "D" -> edit { it.seedCursor(f[1].toInt()) }
                "C" -> edit { it.completeCrossedAyahs(ints(1)[0], ints(1)[1]) }
                "X" -> f[1].split(' ').let { a -> edit { it.mark(WordRef(a[0].toInt(), a[1].toInt()), f[2], status(a[2][0])) } }
                "Q" -> {
                    val (ai, wi, span) = ints(1)
                    val session = TrackedSession(committed)
                    val ref = WordRef(ai, wi)
                    out += "=\t${refs(session.refsBefore(ref, span))}\t${refs(session.refsAfter(ref, span))}\t${refs(session.window(ref, span))}"
                }
                "R" -> lane.reset()
                "J" -> {
                    val flags = f[1].split(' ')
                    val isFinal = flags[0] == "1"
                    val session = TrackedSession(committed)
                    val outcome = lane.judge(session, sura, f[2], isFinal, flags[1] == "1")
                    val cursor = session.findCursor()?.let { "${it.ayahIdx}.${it.wordIdx}" } ?: "-"
                    out += "=\t${outcome.name} ${session.currentAyahIndex()} ${b(session.allComplete)} $cursor"
                    dump(out, session.snapshot())
                    if (isFinal && outcome == TasmeePhonemeLane.Outcome.GRADED) committed = session.snapshot()
                }
                "B" -> {
                    val (s, from, to) = ints(1)
                    dump(out, TrackedSession.ayahs(s, from, to) { a -> table["$s:$a"] })
                }
                "N" -> locator = TasmeeAyahLocator(rows.map { TasmeeAyahLocator.Row(it.sura, it.ayah, it.p, it.cuts) })
                "L" -> out += "=\t" + when (val r = locator!!.locate(f[1])) {
                    is TasmeeAyahLocator.Result.Found -> "FOUND ${r.hit.sura} ${r.hit.ayah} ${r.hit.word} ${r.hit.heardStart}"
                    TasmeeAyahLocator.Result.Listening -> "LISTENING"
                    TasmeeAyahLocator.Result.Ambiguous -> "AMBIGUOUS"
                    TasmeeAyahLocator.Result.GaveUp -> "GAVE_UP"
                }
                "G" -> detector = TasmeeAutoDetector(scope, { null }, { heard = it }, {}, {}, quietMillis = 3_600_000L)
                "P" -> { detector!!.onPartial(f[1]); out += "=\t$heard" }
                "F" -> { detector!!.onFinal(f[1]); out += "=\t$heard" }
                "O" -> {
                    val h = detector!!.handOff(f[1].toInt())
                    out += "=\t${b(h.final != null)} ${h.dropPrefix}\t${h.final.orEmpty()}\t${h.partial}"
                }
                else -> fail("unknown record: $line")
            }
        }
        scope.cancel()
        return out
    }

    // ---- Generator ------------------------------------------------------------------------

    private inner class Generator {
        private val r = Random(20261213)
        private val out = ArrayList<String>()
        private val consonants = "بتثجحخدذرزسشصضطظعغفقكلمنهوي"
        private val vowels = "\u064E\u064F\u0650"
        private val longs = "\u0627\u06E6\u06E5"
        private val near = listOf("سص", "تط", "دض", "ذظ", "ذز", "زظ", "ضظ", "ثس", "ثت", "كق", "هح", "حخ", "غخ", "هت")
        private val spaces = " \u00A0\u2003\u202F\u3000"
        private val taFath = "تَاا"
        private val istiadha = "ءَعُۥۥذُبِللَااهِمِنَششَيطَاانِررَجِۦۦۦۦم"
        private val short = rows.indices.filter { rows[it].p.length <= 70 }
        private val taRows = rows.indices.filter { rows[it].p.endsWith(taFath) }

        private fun pick(s: String) = s[r.nextInt(s.length)]
        private fun chance(percent: Int) = r.nextInt(100) < percent

        private fun words(row: Row): List<String> {
            var prev = 0
            return row.cuts.map { c -> row.p.substring(prev, c).also { prev = c } }
        }

        /** First index at or after a random place (wrapping) whose character passes [test], or -1. */
        private fun find(s: String, test: (Char) -> Boolean): Int {
            if (s.isEmpty()) return -1
            val from = r.nextInt(s.length)
            for (k in s.indices) {
                val i = (from + k) % s.length
                if (test(s[i])) return i
            }
            return -1
        }

        private fun isLetter(c: Char) = c in 'ء'..'ي'

        private fun mutate(text: String, edits: Int): String {
            var s = text
            repeat(edits) {
                when (r.nextInt(10)) {
                    0 -> find(s) { true }.let { if (it >= 0) s = s.removeRange(it, it + 1) }
                    1 -> find(s, ::isLetter).let { if (it >= 0) s = s.replaceRange(it, it + 1, pick(consonants).toString()) }
                    2 -> find(s) { it in vowels }.let { if (it >= 0) s = s.replaceRange(it, it + 1, pick(vowels).toString()) }
                    3 -> find(s) { it in vowels }.let { if (it >= 0) s = s.removeRange(it, it + 1) }
                    4 -> r.nextInt(s.length + 1).let { s = s.substring(0, it) + pick(consonants) + pick(vowels) + s.substring(it) }
                    5, 6 -> {
                        val at = find(s) { it in longs }
                        if (at >= 0) {
                            var a = at
                            while (a > 0 && s[a - 1] == s[at]) a--
                            var e = at
                            while (e < s.length && s[e] == s[at]) e++
                            val keep = if (r.nextInt(10) < 5) 0 else if (r.nextBoolean()) 2 else 6
                            s = s.substring(0, a) + s[at].toString().repeat(keep) + s.substring(e)
                        }
                    }
                    7 -> {
                        val at = find(s) { c -> near.any { c in it } }
                        if (at >= 0) {
                            val pair = near.filter { s[at] in it }.let { it[r.nextInt(it.size)] }
                            s = s.replaceRange(at, at + 1, (if (pair[0] == s[at]) pair[1] else pair[0]).toString())
                        }
                    }
                    8 -> find(s, ::isLetter).let {
                        if (it >= 0) s = s.replaceRange(it, it + 1, pick(consonants).toString() + TasmeePhonemeMatcher.UNSURE)
                    }
                    else -> find(s, ::isLetter).let { if (it >= 0) s = s.substring(0, it + 1) + s[it] + s.substring(it + 1) }
                }
            }
            return s
        }

        private fun junk(syllables: Int) = buildString { repeat(syllables) { append(pick(consonants)).append(pick(vowels)) } }

        private fun spaced(s: String) = buildString {
            for (c in s) {
                append(c)
                if (chance(8)) append(pick(spaces))
            }
        }

        /** A reading of [row] from word [from]: [events] percent of the words repeated, restarted, skipped or swapped. */
        private fun reading(row: Row, from: Int, events: Int, stopOnTa: Boolean = false): String {
            val ws = words(row).toMutableList()
            if (stopOnTa && row.p.endsWith(taFath)) ws[ws.lastIndex] = ws.last().dropLast(taFath.length) + 'ه'
            val sb = StringBuilder()
            for (w in from until ws.size) {
                val word = ws[w]
                if (!chance(events)) { sb.append(word); continue }
                when (r.nextInt(6)) {
                    0 -> sb.append(word).append(word)
                    1 -> sb.append(word.take(word.length / 2 + 1)).append(word)
                    2 -> {}
                    3 -> sb.append(words(rows[r.nextInt(rows.size)]).let { it[r.nextInt(it.size)] })
                    4 -> sb.append(ws.subList(maxOf(0, w - 2), w).joinToString("")).append(word)
                    else -> sb.append(mutate(word, 1 + r.nextInt(2)))
                }
            }
            return sb.toString()
        }

        fun build(): List<String> {
            out += "# Grader vectors: inputs from the span table (seeded generator), outputs from the v0.1 Kotlin grader."
            out += "# Format and regeneration: android/tasmee/src/test/java/org/goldenquran/tasmee/TasmeeGraderVectorsTest.kt"
            text()
            repeat(1400) { matcher() }
            // No consonant to align on; the folded alif; a table that cuts past its own text.
            out += "M\t1\t3\t\u064E\u0650\u064F\t" + rows[0].p + "\t"
            out += "M\t0\t2,4\t\u064E\u0650\u064F\u064E\t\t" + rows[0].p
            out += "M\t1\t3,6\tبَٲلَٲم\tبَالَٲم\t"
            out += "M\t1\t5,12,22,40\t" + rows[0].p + "\t" + rows[0].p + rows[1].p + "\t"
            sessionOps()
            builders()
            repeat(230) { lane() }
            locator()
            detector()
            return out
        }

        private fun text() {
            out += "T\t"
            repeat(250) {
                val w = words(rows[r.nextInt(rows.size)]).let { it[r.nextInt(it.size)] }
                out += "T\t" + if (chance(30)) mutate(w, 1 + r.nextInt(2)) else w
            }
            for (s in listOf("ءَ", "ء", "ءَل", "ءَلَ", "ءَلل", "ءَشش", "ءَبب", "ءُمم", "ءِ", "اا", "ۥۥۥۥ", "مِں", "مِ۾بَ", "ٲ", "َُِ", "ڇ", "بببب", "ءَلۦ")) out += "T\t$s"
        }

        private fun matcher() {
            val i = if (chance(75)) short[r.nextInt(short.size)] else r.nextInt(rows.size)
            val row = rows[i]
            val from = if (chance(30) && row.cuts.size > 1) 1 + r.nextInt(row.cuts.size - 1) else 0
            val start = if (from == 0) 0 else row.cuts[from - 1]
            val expected = row.p.substring(start)
            var cuts = IntArray(row.cuts.size - from) { row.cuts[from + it] - start }
            val prev = rows.getOrNull(i - 1)?.takeIf { it.sura == row.sura }?.p.orEmpty()
            val next = rows.getOrNull(i + 1)?.p.orEmpty()
            val before = if (chance(50)) "" else prev + row.p.substring(0, start)
            val heard = when (r.nextInt(14)) {
                0 -> expected
                1 -> expected.take(r.nextInt(expected.length + 1))
                2 -> mutate(expected, 1 + r.nextInt(3))
                3 -> expected + next.take(r.nextInt(next.length + 1))
                4 -> junk(1 + r.nextInt(10)) + expected
                5 -> reading(row, from, 30)
                6 -> (prev + row.p.substring(0, start)).takeLast(4 + r.nextInt(30)) + expected.take(r.nextInt(expected.length + 1))
                7 -> mutate(expected.take(r.nextInt(expected.length + 1)), 1 + r.nextInt(3))
                8 -> expected.take(r.nextInt(expected.length + 1)) + expected.take(r.nextInt(expected.length + 1))
                9 -> junk(r.nextInt(14))
                10 -> if (r.nextBoolean()) "" else "\u064E\u0650\u064F"
                11 -> expected.substring(r.nextInt(expected.length)) + next.take(r.nextInt(next.length + 1))
                12 -> reading(row, from, 30) + mutate(next.take(r.nextInt(next.length + 1)), r.nextInt(2))
                else -> mutate(reading(row, from, 15), r.nextInt(3)).let { if (chance(20)) spaced(it) else it }
            }
            // An opening is graded as one word (the lane's stripOpenings).
            if (chance(4)) cuts = intArrayOf(expected.length)
            out += "M\t${if (r.nextBoolean()) 1 else 0}\t${cuts.joinToString(",")}\t$expected\t$heard\t$before"
        }

        private fun sessionOps() {
            repeat(12) {
                val i = r.nextInt(rows.size - 4)
                val sel = (i until i + 1 + r.nextInt(4)).map { rows[it] }.filter { it.sura == rows[i].sura }
                out += "S\t${sel[0].sura}\t" + sel.joinToString(" ") { "${it.ayah}:${it.cuts.size}:0" } + "\t"
                // Walk the cursor through the session with every operation, in order.
                var ai = 0
                var wi = 0
                repeat(4 + r.nextInt(30)) {
                    if (ai >= sel.size) return@repeat
                    val words = sel[ai].cuts.size
                    out += "Q\t$ai $wi ${r.nextInt(6)}"
                    when (r.nextInt(8)) {
                        0 -> out += "E\t$ai $wi"
                        1 -> out += "X\t$ai $wi W\t" + TasmeePhonemeText.readable(junk(1 + r.nextInt(3)))
                        2 -> out += "X\t$ai $wi H\t" + TasmeePhonemeText.readable(junk(1 + r.nextInt(3)))
                        else -> out += "X\t$ai $wi K\t"
                    }
                    out += "A\t$ai $wi"
                    wi++
                    if (wi >= words) { ai++; wi = 0 }
                    if (chance(10)) out += "D\t${r.nextInt(sel.size + 1)}"
                    if (chance(10)) out += "C\t${r.nextInt(sel.size)} ${r.nextInt(sel.size + 2)}"
                }
            }
        }

        private fun builders() {
            out += "B\t1 1 7"
            out += "B\t112 1 4"
            out += "B\t2 284 290"
            out += "B\t114 6 6"
            out += "B\t3 0 2"
            out += "B\t115 1 3"
        }

        private fun lane() {
            // Where: anywhere, the top of a sura (openings), Al-Fatiha, or an ayah that stops on a ta marbuta.
            var i = when (r.nextInt(10)) {
                0, 1 -> rows.indices.filter { rows[it].ayah == 1 }.let { it[r.nextInt(it.size)] }
                2 -> r.nextInt(3)
                3, 4 -> taRows[r.nextInt(taRows.size)].let { maxOf(0, it - r.nextInt(3)) }
                5, 6, 7 -> short[r.nextInt(short.size)]
                else -> r.nextInt(rows.size)
            }
            if (rows[i].p.length > 260) i = short[r.nextInt(short.size)]
            val sel = (i until minOf(rows.size, i + 1 + r.nextInt(4))).map { rows[it] }
                .filter { it.sura == rows[i].sura }.takeWhile { it.p.length <= 260 }.ifEmpty { listOf(rows[i]) }
            val sura = sel[0].sura
            val ta = sel.map { it.p.endsWith(taFath) && chance(80) || chance(3) }
            val mismatch = if (chance(3)) r.nextInt(sel.size) else -1
            val hidden = if (chance(3)) listOf(sel[r.nextInt(sel.size)].ayah + r.nextInt(2) - 1) else emptyList()
            out += "S\t$sura\t" + sel.indices.joinToString(" ") { k ->
                "${sel[k].ayah}:${sel[k].cuts.size + if (k == mismatch) 1 else 0}:${if (ta[k]) 1 else 0}"
            } + "\t" + hidden.joinToString(",")

            val firstWords = sel[0].cuts.size + if (mismatch == 0) 1 else 0
            val startWord = if (chance(25) && firstWords > 1) 1 + r.nextInt(firstWords - 1) else 0
            if (startWord > 0) {
                for (w in 0 until startWord) out += "E\t0 $w"
                out += "A\t0 ${startWord - 1}"
            }

            // What the reciter says: each ayah read through (or left early), cut into the
            // recognizer's segments. A break falls at an ayah's end about half the time.
            val events = listOf(0, 0, 5, 12, 25)[r.nextInt(5)]
            val edits = listOf(0, 0, 1, 2, 4)[r.nextInt(5)]
            val pieces = ArrayList<String>()
            if (startWord == 0) {
                var opening = ""
                if (chance(20)) opening += istiadha
                if (chance(30)) opening += rows[0].p
                if (chance(8)) opening = junk(2 + r.nextInt(10)) + opening
                if (opening.isNotEmpty()) pieces += if (chance(30)) mutate(opening, 1) else opening
            }
            for ((k, row) in sel.withIndex()) {
                val from = if (k == 0) minOf(startWord, row.cuts.size - 1) else 0
                var said = reading(row, from, events, stopOnTa = ta[k] && chance(80))
                // Left early for the next ayah.
                if (chance(14) && row.cuts.size > 2) {
                    val upTo = if (r.nextBoolean()) from + 1 else maxOf(from, row.cuts.size - 1 - r.nextInt(row.cuts.size - 1))
                    said = words(row).subList(from, minOf(upTo, row.cuts.size)).joinToString("")
                }
                // Went back over the ayah from its top.
                if (chance(6)) pieces += words(row).take(1 + r.nextInt(row.cuts.size)).joinToString("")
                pieces += mutate(said, r.nextInt(edits + 1))
            }
            if (chance(15)) pieces += junk(1 + r.nextInt(8))

            val segments = ArrayList<String>()
            val open = StringBuilder()
            for (piece in pieces) {
                var rest = piece
                while (rest.isNotEmpty()) {
                    val n = minOf(rest.length, 6 + r.nextInt(70))
                    open.append(rest, 0, n)
                    rest = rest.substring(n)
                    if (rest.isNotEmpty() || chance(50)) { segments += open.toString(); open.setLength(0) }
                }
            }
            if (open.isNotEmpty()) segments += open.toString()

            for (segment in segments) {
                if (chance(5)) out += "R"
                if (chance(5)) out += "J\t1 1\t" + junk(1 + r.nextInt(7))
                val stops = List(r.nextInt(4)) { 1 + r.nextInt(segment.length) }.sorted().distinct()
                for (stop in stops) {
                    val partial = segment.substring(0, stop)
                    out += "J\t0 ${if (chance(30)) 1 else 0}\t" + if (chance(10)) spaced(partial) else partial
                }
                out += "J\t1 ${if (chance(93)) 1 else 0}\t" + if (chance(10)) spaced(segment) else segment
            }
        }

        private fun locator() {
            repeat(6) { group ->
                out += "N"
                repeat(14) {
                    val i = if (group == 0) r.nextInt(8) else r.nextInt(rows.size - 8)
                    // One sequence in five runs past the longest pattern searched.
                    val long = chance(20)
                    var heard = (i..i + if (long) 7 else 2).joinToString("") { rows[it].p }
                    // From a word's start, or a letter or two to either side of one.
                    var from = if (chance(45) && rows[i].cuts.size > 1) rows[i].cuts[r.nextInt(rows[i].cuts.size - 1)] else 0
                    if (chance(50)) from = (from + r.nextInt(7) - 3).coerceIn(0, heard.length - 1)
                    heard = heard.substring(from).take(if (long) 520 else 200)
                    if (chance(50)) heard = mutate(heard, 1 + r.nextInt(5))
                    if (chance(25)) heard = mutate(heard.take(6), 1 + r.nextInt(2)) + heard.drop(6)
                    var opening = ""
                    if (chance(20)) opening += istiadha
                    if (chance(25)) opening += rows[0].p
                    if (chance(40)) opening = junk(1 + r.nextInt(if (chance(50)) 4 else 28)) + opening
                    heard = opening + heard
                    // As the engine delivers it: the heard text grows.
                    var len = 8 + r.nextInt(30)
                    repeat(if (long) 6 else 4) {
                        out += "L\t" + heard.take(len).let { if (chance(10)) spaced(it) else it }
                        len += if (long) 40 + r.nextInt(120) else 10 + r.nextInt(60)
                    }
                }
            }
            out += "L\t"
            out += "L\t" + junk(60)
            out += "L\t" + junk(110)
            // Around the longest pattern searched, and the recitation found by its tail
            // behind more talk than that.
            for (k in 86..104 step 2) out += "L\t" + junk(k)
            repeat(24) {
                val i = r.nextInt(rows.size - 4)
                val talk = junk(40 + r.nextInt(90))
                val said = (i..i + 3).joinToString("") { rows[it].p }.take(260)
                var len = 20 + r.nextInt(40)
                repeat(3) {
                    out += "L\t" + talk + said.take(len)
                    len += 30 + r.nextInt(80)
                }
            }
            out += "L\t" + rows[1].p + rows[2].p + junk(110)
        }

        private fun detector() {
            repeat(8) {
                out += "G"
                out += "O\t0"
                var total = 0
                repeat(1 + r.nextInt(5)) {
                    val text = reading(rows[r.nextInt(rows.size)], 0, 0).take(4 + r.nextInt(40))
                    out += "P\t" + spaced(text.take(1 + r.nextInt(text.length)))
                    out += "O\t${r.nextInt(total + text.length + 4)}"
                    if (chance(70)) {
                        out += "F\t" + if (chance(30)) spaced(text) else text
                        total += text.length
                    }
                    out += "O\t${r.nextInt(total + 6)}"
                }
            }
        }
    }
}
