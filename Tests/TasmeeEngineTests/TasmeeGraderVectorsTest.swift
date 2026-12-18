import XCTest
@testable import TasmeeEngine

/// The grader replayed over c/tests/fixtures/grader_vectors.txt: the same file the C grader
/// (c/tests/test_grader.c) and the Kotlin wrappers (TasmeeGraderVectorsTest.kt, which documents
/// the format and holds the generator) are checked against, so the three cannot drift apart.
/// Everything is split and compared scalar by scalar: Swift's own String equality would call
/// two orders of the same combining marks equal.
final class TasmeeGraderVectorsTest: XCTestCase {

    private typealias Line = [Unicode.Scalar]

    private func split(_ s: Line, _ sep: Unicode.Scalar) -> [Line] {
        s.split(separator: sep, omittingEmptySubsequences: false).map(Array.init)
    }

    private func int(_ s: Line) -> Int { Int(s.string)! }
    private func ints(_ s: Line) -> [Int] { split(s, " ").map(int) }
    private func b(_ v: Bool) -> String { v ? "1" : "0" }

    private let letters: [(WordMatchStatus, String)] = [(.pending, "P"), (.current, "C"), (.correct, "K"), (.harakat, "H"), (.wrong, "W")]
    private func letter(_ s: WordMatchStatus) -> String { letters.first { $0.0 == s }!.1 }
    private func status(_ c: Unicode.Scalar) -> WordMatchStatus { letters.first { $0.1.unicodeScalars.first == c }!.0 }

    private func refs(_ list: [WordRef]) -> String { list.map { "\($0.ayahIdx).\($0.wordIdx)" }.joined(separator: " ") }

    private func dump(_ out: inout [Line], _ ayahs: [TrackedAyah]) {
        for a in ayahs {
            out.append(("a\t\(a.ayahNumber) \(b(a.isComplete))" +
                a.words.map { "\t\(letter($0.status))\($0.excluded ? "x" : ""):\($0.spokenText)" }.joined()).scalars)
        }
    }

    func test_the_reason_of_a_harakat_word_reaches_the_session() throws {
        // 5:109 as written, but for the engine's sign of no ghunnah after the noon of إِنَّكَ, word 11.
        let table = try XCTUnwrap(TasmeePhonemeSpans.load())
        let ayah = try XCTUnwrap(table["5:109"])
        var said = Array(ayah.phonemes.unicodeScalars)
        var at = ayah.cuts[10]
        while !(said[at] == "ن" && said[at + 1] == "ن") { at += 1 }
        said.insert("\u{06E1}", at: at + 2)
        var text = String.UnicodeScalarView()
        text.append(contentsOf: said)
        let session = TrackedSession(TrackedSession.ayahs(sura: 5, from: 109, to: 109) { table["5:\($0)"] })
        let lane = TasmeePhonemeLane(spans: { table["\($0):\($1)"] })
        XCTAssertEqual(.graded, lane.judge(session, sura: 5, text: String(text), isFinal: true, judgeTail: true))
        XCTAssertEqual(.harakat, session[0].words[11].status)
        XCTAssertEqual(.ghunnah, session[0].words[11].reason)
        XCTAssertEqual(MistakeReason.none, session[0].words[10].reason)
        // Kept through a call that does not touch the word, cleared when it is marked by hand.
        _ = lane.judge(session, sura: 5, text: String(text), isFinal: true, judgeTail: true)
        XCTAssertEqual(.ghunnah, session[0].words[11].reason)
        session.mark(WordRef(0, 11), spokenText: "", status: .correct)
        XCTAssertEqual(MistakeReason.none, session[0].words[11].reason)
    }

    func test_a_stop_said_with_no_qalqalah_is_marked() throws {
        // 5:109 as written, with the engine's sign of no qalqalah after its last letter, the ب of
        // ٱلۡغُيُوبِ (word 14).
        let table = try XCTUnwrap(TasmeePhonemeSpans.load())
        let ayah = try XCTUnwrap(table["5:109"])
        let session = TrackedSession(TrackedSession.ayahs(sura: 5, from: 109, to: 109) { table["5:\($0)"] })
        let lane = TasmeePhonemeLane(spans: { table["\($0):\($1)"] })
        XCTAssertEqual(.graded, lane.judge(session, sura: 5, text: ayah.phonemes + "\u{06E0}", isFinal: true, judgeTail: true))
        XCTAssertEqual(.harakat, session[0].words[14].status)
        XCTAssertEqual(.qalqalah, session[0].words[14].reason)
        XCTAssertEqual(.correct, session[0].words[13].status)
    }

    func test_the_grader_reproduces_the_shared_vectors() throws {
        let table = try XCTUnwrap(TasmeePhonemeSpans.load())
        XCTAssertEqual(6236, table.count)
        let rows = table.map { key, a -> TasmeeAyahLocator.Row in
            let parts = key.split(separator: ":").map { Int($0)! }
            return TasmeeAyahLocator.Row(parts[0], parts[1], a.phonemes, a.cuts)
        }.sorted { ($0.sura, $0.ayah) < ($1.sura, $1.ayah) }

        var expected = split(try String(contentsOf: Repo.file("c/tests/fixtures/grader_vectors.txt"), encoding: .utf8).scalars, "\n")
        if expected.last?.isEmpty == true { expected.removeLast() }
        let inputs = expected.filter { $0.isEmpty || $0[0] == "#" || ("A"..."Z").contains($0[0]) }

        var out = [Line]()
        out.reserveCapacity(expected.count)
        var sura = 0
        var committed = [TrackedAyah]()
        var lane = TasmeePhonemeLane(spans: { _, _ in nil })
        var locator: TasmeeAyahLocator?
        var detector: TasmeeAutoDetector?
        var heard = ""

        func edit(_ change: (TrackedSession) -> Void) {
            let session = TrackedSession(committed)
            change(session)
            committed = session.snapshot()
            dump(&out, committed)
        }

        for line in inputs {
            out.append(line)
            if line.isEmpty || line[0] == "#" { continue }
            let f = split(line, "\t")
            switch f[0].string {
            case "T":
                out.append(("=\t" + TasmeePhonemeText.readable(f[1].string)).scalars)
            case "M":
                let cuts = f[2].isEmpty ? [] : split(f[2], ",").map(int)
                let r = TasmeePhonemeMatcher.grade(f[3].string, cuts, f[4].string, complete: f[1].string == "1", before: f[5].string)
                out.append(("=\t\(r.cursor) \(r.matched) \(r.heardLength) \(r.spanLength) \(r.remainderLength) " +
                    "\(r.prefixLength) \(r.repeated) \(b(r.anchored)) \(b(r.anchoredWithRemainder)) " +
                    "\(b(r.strongAnchor)) \(b(r.finished)) \(b(r.startsAtFirstWord)) \(r.judgedWords)\t\(r.remainder)").scalars)
                for w in r.words {
                    out.append("w\t\(w.wordIndex) \(w.grade.rawValue) \(b(w.endHeard)) \(w.expected.unicodeScalars.count)\t\(w.heard)".scalars)
                }
            case "S":
                sura = int(f[1])
                let hidden = Set(f[3].isEmpty ? [] : split(f[3], ",").map(int))
                committed = split(f[2], " ").enumerated().map { i, spec in
                    let v = split(spec, ":").map(int)
                    let (number, words, ta) = (v[0], v[1], v[2])
                    return TrackedAyah(ayahNumber: number, words: (0..<words).map { w in
                        TrackedWord(ta == 1 && w == words - 1 ? "حَامِيَةً" : "", status: i == 0 && w == 0 ? .current : .pending)
                    })
                }
                lane = TasmeePhonemeLane(spans: { s, a in hidden.contains(a) ? nil : table["\(s):\(a)"] })
                dump(&out, committed)
            case "E": let v = ints(f[1]); edit { $0.exclude(WordRef(v[0], v[1])) }
            case "A": let v = ints(f[1]); edit { $0.advanceCursorAfter(WordRef(v[0], v[1])) }
            case "D": edit { $0.seedCursor(int(f[1])) }
            case "C": let v = ints(f[1]); edit { $0.completeCrossedAyahs(v[0], v[1]) }
            case "X":
                let a = split(f[1], " ")
                edit { $0.mark(WordRef(int(a[0]), int(a[1])), spokenText: f[2].string, status: status(a[2][0])) }
            case "Q":
                let v = ints(f[1])
                let session = TrackedSession(committed)
                let ref = WordRef(v[0], v[1])
                out.append("=\t\(refs(session.refsBefore(ref, v[2])))\t\(refs(session.refsAfter(ref, v[2])))\t\(refs(session.window(ref, v[2])))".scalars)
            case "R":
                lane.reset()
            case "J":
                let flags = split(f[1], " ").map { $0.string == "1" }
                let session = TrackedSession(committed)
                let outcome = lane.judge(session, sura: sura, text: f[2].string, isFinal: flags[0], judgeTail: flags[1])
                let name = outcome == .graded ? "GRADED" : outcome == .unchanged ? "UNCHANGED" : "NOT_APPLICABLE"
                let cursor = session.findCursor().map { "\($0.ayahIdx).\($0.wordIdx)" } ?? "-"
                out.append("=\t\(name) \(session.currentAyahIndex()) \(b(session.allComplete)) \(cursor)".scalars)
                dump(&out, session.snapshot())
                if flags[0] && outcome == .graded { committed = session.snapshot() }
            case "B":
                let v = ints(f[1])
                dump(&out, TrackedSession.ayahs(sura: v[0], from: v[1], to: v[2]) { table["\(v[0]):\($0)"] })
            case "N":
                locator = TasmeeAyahLocator(rows)
            case "L":
                switch locator!.locate(f[1].string) {
                case .found(let hit): out.append("=\tFOUND \(hit.sura) \(hit.ayah) \(hit.word) \(hit.heardStart)".scalars)
                case .listening: out.append("=\tLISTENING".scalars)
                case .ambiguous: out.append("=\tAMBIGUOUS".scalars)
                case .gaveUp: out.append("=\tGAVE_UP".scalars)
                }
            case "G":
                detector = TasmeeAutoDetector(locator: { nil }, onHeard: { heard = $0 }, onAmbiguous: { _ in }, onResult: { _ in }, quietMillis: 3_600_000)
            case "P":
                detector!.onPartial(f[1].string)
                out.append(("=\t" + heard).scalars)
            case "F":
                detector!.onFinal(f[1].string)
                out.append(("=\t" + heard).scalars)
            case "O":
                let h = detector!.handOff(int(f[1]))
                out.append("=\t\(b(h.final != nil)) \(h.dropPrefix)\t\(h.final ?? "")\t\(h.partial)".scalars)
            default:
                return XCTFail("unknown record: \(line.string)")
            }
        }

        for i in 0..<min(expected.count, out.count) where expected[i] != out[i] {
            return XCTFail("line \(i + 1):\nexpected: \(expected[i].string)\n  actual: \(out[i].string)")
        }
        XCTAssertEqual(expected.count, out.count)
    }
}
