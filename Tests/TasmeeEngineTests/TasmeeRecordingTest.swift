import XCTest
@testable import TasmeeEngine

final class TasmeeRecordingTest: XCTestCase {

    func testWritesPcmAndCutsWav() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("rec-\(UUID()).pcm")
        defer { try? FileManager.default.removeItem(at: url) }
        let rec = try TasmeeRecording(url: url)

        rec.append([0, 0.5, -0.5, 2])
        rec.markTakeEnd()
        rec.markTakeEnd() // no second end at the same place
        rec.append([0.25, -2])
        XCTAssertEqual(rec.samples, 6)
        XCTAssertEqual(rec.takeEnds(), [4])

        let wav = rec.wav(from: 1, to: 99)
        XCTAssertEqual(wav.count, 44 + 5 * 2)
        XCTAssertEqual(String(decoding: wav.prefix(4), as: UTF8.self), "RIFF")
        XCTAssertEqual(String(decoding: wav[36..<40], as: UTF8.self), "data")
        let pcm = wav.dropFirst(44).withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) }.map { Int16(littleEndian: $0) }
        XCTAssertEqual(pcm, [16383, -16383, 32767, 8191, -32767])

        rec.close()
        rec.append([1]) // ignored after close
        XCTAssertEqual(rec.samples, 6)
        XCTAssertEqual(rec.wav(from: 0, to: 6).count, 44 + 12, "still readable after close")
        XCTAssertEqual(rec.wav(from: 5, to: 2).count, 44, "an empty range is a header alone")
    }

    func testEngineRecordsWhatItHears() throws {
        let dir = FileManager.default.temporaryDirectory
        let wavURL = dir.appendingPathComponent("silence-\(UUID()).wav")
        let recURL = dir.appendingPathComponent("rec-\(UUID()).pcm")
        defer {
            try? FileManager.default.removeItem(at: wavURL)
            try? FileManager.default.removeItem(at: recURL)
        }
        let n = TasmeeRecording.rate
        try (TasmeeRecording.wavHeader(dataBytes: n * 2) + Data(count: n * 2)).write(to: wavURL)

        let engine = TasmeeEngine(onPartial: { _ in }, onFinal: { _ in }, onError: { _ in },
                                  onListening: {}, onLevel: { _, _ in })
        let rec = try TasmeeRecording(url: recURL)
        engine.recording = rec
        engine.feedTestWav(wavURL)
        let heard = expectation(description: "every sample recorded")
        Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { timer in
            if rec.samples == Int64(n) { timer.invalidate(); heard.fulfill() }
        }
        wait(for: [heard], timeout: 10)
        engine.release()
    }
}
