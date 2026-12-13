import XCTest
@testable import TasmeeEngine

private typealias Result = TasmeeAyahLocator.Result
private typealias Hit = TasmeeAyahLocator.Hit

/// The locator over a small mushaf: Al-Fatiha, Al-Ikhlas and 55:12–17, which
/// holds the repeated فبأي آلاء ربكما تكذبان twice. Rows as in the span table.
final class TasmeeAyahLocatorTest: XCTestCase {

    private let rows: [TasmeeAyahLocator.Row] = [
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
    ]

    private lazy var locator = TasmeeAyahLocator(rows)

    private func p(_ sura: Int, _ ayah: Int) -> String { rows.first { $0.sura == sura && $0.ayah == ayah }!.phonemes }

    private func found(_ r: Result, file: StaticString = #filePath, line: UInt = #line) -> Hit? {
        guard case .found(let hit) = r else {
            XCTFail("expected a hit, got \(r)", file: file, line: line)
            return nil
        }
        return hit
    }

    func test_a_couple_of_words_are_not_enough() {
        XCTAssertEqual(.listening, locator.locate("قُلهُو"))
    }

    func test_ikhlas_from_its_first_word() {
        let hit = found(locator.locate(p(112, 1) + p(112, 2)))
        XCTAssertEqual(Hit(112, 1, 0, 0), hit)
    }

    func test_istiadha_before_the_recitation_is_skipped_not_graded() {
        let istiadha = "ءَعُۥۥذُبِللَااهِمِنَششَيطَاانِررَجِۦۦۦۦم"
        let hit = found(locator.locate(istiadha + p(112, 1) + p(112, 2)))
        XCTAssertEqual(112, hit?.sura)
        XCTAssertEqual(1, hit?.ayah)
        XCTAssertEqual(0, hit?.word)
        XCTAssertEqual(istiadha.length, hit?.heardStart)
    }

    func test_still_inside_the_istiadha_keeps_listening() {
        XCTAssertEqual(.listening, locator.locate("ءَعُۥۥذُبِللَااهِمِنَشش"))
    }

    func test_basmala_then_al_hamd_starts_al_fatiha_at_its_first_ayah() {
        let hit = found(locator.locate(p(1, 1) + p(1, 2) + p(1, 3)))
        XCTAssertEqual(Hit(1, 1, 0, 0), hit)
    }

    func test_basmala_before_another_sura_is_an_opening() {
        let hit = found(locator.locate(p(1, 1) + p(55, 14)))
        XCTAssertEqual(55, hit?.sura)
        XCTAssertEqual(14, hit?.ayah)
        XCTAssertEqual(p(1, 1).length, hit?.heardStart)
    }

    func test_mid_ayah_start_reports_the_word() {
        // رَببِلعَاالَمِۦۦۦۦن — the third word of 1:2 — then 1:3.
        let heard = p(1, 2).substring(17) + p(1, 3) + p(1, 4)
        let hit = found(locator.locate(heard))
        XCTAssertEqual(1, hit?.sura)
        XCTAssertEqual(2, hit?.ayah)
        XCTAssertEqual(2, hit?.word)
    }

    func test_noise_before_the_recitation_is_not_where_it_starts() {
        // What the emulator mic produced before an 18:10 clip, ahead of 112:2.
        let noise = "كَشتَتحَمُدَن"
        let hit = found(locator.locate(noise + p(112, 2) + p(112, 3) + p(112, 4)))
        XCTAssertEqual(Hit(112, 2, 0, noise.length), hit)
    }

    func test_AU_TASMEEMATCH_K2_902_talk_before_the_recitation_does_not_stop_it_being_found() {
        // A few words to someone before starting: before the tail search the
        // whole heard text had to fit the mushaf, so this was never placed.
        let talk = "كَيفَحَالُكَيَاأَخِيتَعَالَهُنَاشُوفهَذَاالصَّوت"
        let heard = talk + p(55, 14) + p(55, 15)
        let hit = found(locator.locate(heard))
        XCTAssertEqual(55, hit?.sura)
        XCTAssertEqual(14, hit?.ayah)
        XCTAssertEqual(0, hit?.word)
        XCTAssertEqual(talk.length, hit?.heardStart)
    }

    func test_AU_TASMEEMATCH_K2_903_a_stray_consonant_matching_the_ayah_before_does_not_start_there() {
        // Noise ending in د — the last letter of 112:1 — ahead of 112:2.
        let noise = "كَشتَتسُد"
        let hit = found(locator.locate(noise + p(112, 2) + p(112, 3) + p(112, 4)))
        XCTAssertEqual(Hit(112, 2, 0, noise.length), hit)
    }

    func test_AU_TASMEEMATCH_K2_903_a_misheard_first_letter_still_starts_on_its_word() {
        // قل heard as كل: the exact run only begins a letter in.
        let heard = "كُلهُوَللَااهُءَحَدڇ" + p(112, 2) + p(112, 3)
        XCTAssertEqual(Hit(112, 1, 0, 0), found(locator.locate(heard)))
    }

    func test_AU_TASMEEMATCH_K2_904_repeated_ayah_waits_for_what_follows_it() {
        XCTAssertEqual(.ambiguous, locator.locate(p(55, 13)))
        let hit = found(locator.locate(p(55, 13) + p(55, 14)))
        XCTAssertEqual(Hit(55, 13, 0, 0), hit)
        let other = found(locator.locate(p(55, 16) + p(55, 17)))
        XCTAssertEqual(16, other?.ayah)
    }

    func test_a_misread_word_does_not_stop_the_search() {
        // الصمد heard as الصمت, plus a dropped consonant in لم يلد.
        let heard = "ءَللَااهُصصَمَت" + "لَمیَلِدوَلَمیُۥۥلَدڇ" + p(112, 4)
        let hit = found(locator.locate(heard))
        XCTAssertEqual(112, hit?.sura)
        XCTAssertEqual(2, hit?.ayah)
    }

    /// The real span table, when TASMEE_SPANS points at it; nil otherwise:
    /// TASMEE_SPANS=/path/word_spans.json swift test
    private func wholeMushaf() -> [TasmeeAyahLocator.Row]? {
        guard let path = ProcessInfo.processInfo.environment["TASMEE_SPANS"],
              let data = FileManager.default.contents(atPath: path),
              let table = try? TasmeePhonemeSpans.parse(data) else { return nil }
        return table.map { key, a -> TasmeeAyahLocator.Row in
            let parts = key.split(separator: ":").map { Int($0)! }
            return TasmeeAyahLocator.Row(parts[0], parts[1], a.phonemes, a.cuts)
        }.sorted { ($0.sura, $0.ayah) < ($1.sura, $1.ayah) }
    }

    func test_whole_mushaf_finds_every_sampled_ayah() {
        guard let all = wholeMushaf() else { return }
        let big = TasmeeAyahLocator(all)
        var random = SeededRandom(seed: 5)
        for _ in 0..<30 {
            let i = Int.random(in: 0..<(all.count - 3), using: &random)
            let heard = all[i].phonemes + all[i + 1].phonemes + all[i + 2].phonemes
            var hit: Hit?
            var len = 8
            while hit == nil && len <= heard.length {
                if case .found(let h) = big.locate(heard.substring(0, len)) { hit = h }
                len += 6
            }
            XCTAssertNotNil(hit, "no hit for \(all[i].sura):\(all[i].ayah)")
            XCTAssertEqual("\(all[i].sura):\(all[i].ayah)", hit.map { "\($0.sura):\($0.ayah)" })
        }
    }

    /// Whole mushaf, word by word as the engine delivers it, behind a few
    /// words of chatter the recognizer turned into consonants and with one
    /// consonant in seven misheard. The search used to be pinned to the
    /// start of what was heard: past about twenty stray consonants it found
    /// almost nothing. Never the wrong ayah; nearly always found.
    func test_AU_TASMEEMATCH_K2_902_whole_mushaf_finds_the_ayah_behind_chatter_and_mishearing() {
        guard let all = wholeMushaf() else { return }
        let big = TasmeeAyahLocator(all)
        var random = SeededRandom(seed: 11)
        let consonants = Array("بتثجحخدذرزسشصضطظعغفقكلمنهوي".unicodeScalars)
        func misheard(_ w: String) -> String {
            var out = String.UnicodeScalarView()
            for c in w.unicodeScalars {
                out.append(consonants.contains(c) && Double.random(in: 0..<1, using: &random) < 0.15 ? consonants.randomElement(using: &random)! : c)
            }
            return String(out)
        }
        var foundCount = 0
        let trials = 60
        for _ in 0..<trials {
            let i = Int.random(in: 0..<(all.count - 3), using: &random)
            var chatter = String.UnicodeScalarView()
            for _ in 1...30 { chatter.append(consonants.randomElement(using: &random)!); chatter.append("\u{064E}") }
            let words = (i...(i + 2)).flatMap { k -> [String] in
                var prev = 0
                return all[k].cuts.map { c in defer { prev = c }; return all[k].phonemes.substring(prev, c) }
            }.map(misheard)
            var heard = String(chatter)
            var result: Result = .listening
            for w in words {
                heard += w
                result = big.locate(heard)
                if case .found = result { break }
                if result == .gaveUp { break }
            }
            guard case .found(let hit) = result else { continue }
            XCTAssertEqual("\(all[i].sura):\(all[i].ayah)", "\(hit.sura):\(hit.ayah)")
            foundCount += 1
        }
        XCTAssertTrue(foundCount >= trials * 9 / 10, "found \(foundCount) of \(trials)")
    }
}

/// SplitMix64: a seeded generator for the sampled whole-mushaf checks (java.util.Random's
/// sequence is not reproduced, so the samples differ from the Kotlin run's).
private struct SeededRandom: RandomNumberGenerator {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

private func row(_ sura: Int, _ ayah: Int, _ p: String, _ cuts: Int...) -> TasmeeAyahLocator.Row {
    TasmeeAyahLocator.Row(sura, ayah, p, cuts)
}
