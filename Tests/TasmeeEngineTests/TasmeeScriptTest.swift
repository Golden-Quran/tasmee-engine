import XCTest
@testable import TasmeeEngine

final class TasmeeScriptTest: XCTestCase {

    private let phonemes = Repo.file("Tests/fixtures/phonemes.txt")

    /// The model's text on the device and the table it is graded against go through the same rules.
    func test_converterMatchesTheSpanTable() throws {
        // The bundled table, through the library's own loader; compared scalar for scalar.
        let rows = try XCTUnwrap(TasmeePhonemeSpans.load())
        var n = 0
        for line in try String(contentsOf: phonemes, encoding: .utf8).components(separatedBy: "\n") where !line.isEmpty {
            let parts = line.split(separator: "\t", maxSplits: 1).map(String.init)
            let (key, own) = (parts[0], parts[1])
            XCTAssertEqual(rows[key]?.phonemes.scalars, TasmeeScript.convert(own).scalars, key)
            n += 1
        }
        XCTAssertEqual(6236, n)
    }

    func test_consonants() {
        XCTAssertTrue(TasmeeScript.isConsonant("ب") && TasmeeScript.isConsonant("N") && TasmeeScript.isConsonant("ء"))
        XCTAssertTrue(!TasmeeScript.isConsonant("a") && !TasmeeScript.isConsonant(":") && !TasmeeScript.isConsonant("5"))
    }
}
