import XCTest
@testable import TasmeeEngine

final class TasmeePhonemeTextTest: XCTestCase {

    /// Shadda and a short vowel render the same in either order; compare canonically (Swift's String ==).
    private func reads(_ expected: String, _ phonemes: String, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(expected, TasmeePhonemeText.readable(phonemes), file: file, line: line)
    }

    func test_fatiha_words_read_as_arabic() {
        reads("الحَمدُ", "ءَلحَمدُ")
        reads("لِلَّاهِ", "لِللَااهِ")
        reads("رَبِّ", "رَببِ")
        reads("لعَالَمِين", "لعَاالَمِۦۦۦۦن")
        reads("الرَّحمَانِ", "ءَررَحمَاانِ")
        reads("مَالِكِ", "مَاالِكِ")
        reads("نَستَعِين", "نَستَعِۦۦۦۦن")
    }

    func test_hamza_keeps_its_seat_when_it_is_not_the_article() {
        reads("إِيَّاكَ", "ءِييَااكَ")
        reads("أَنعَمتَ", "ءَنعَمتَ")
        reads("أَلَم", "ءَلَم")
    }

    func test_tajweed_marks_and_nasal_signs_are_folded_away() {
        reads("أَحَد", "ءَحَدڇ")
        reads("مِن", "مِں")
        reads("", "")
    }
}
