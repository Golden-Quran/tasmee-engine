import XCTest
@testable import TasmeeEngine

/// The engine's mic rules and its per-chunk level bookkeeping.
final class TasmeeStreamingPolicyTest: XCTestCase {

    private let rate = 16_000

    func test_reports_come_every_five_seconds_of_audio() {
        XCTAssertFalse(TasmeeStreamingPolicy.reportDue(79_999, 0, rate))
        XCTAssertTrue(TasmeeStreamingPolicy.reportDue(80_000, 0, rate))
        XCTAssertFalse(TasmeeStreamingPolicy.reportDue(150_000, 80_000, rate))
    }

    func test_a_silent_mic_is_given_up_on_after_ten_seconds() {
        XCTAssertTrue(TasmeeStreamingPolicy.micLooksSilent(0.004))
        XCTAssertFalse(TasmeeStreamingPolicy.micLooksSilent(0.005))
        XCTAssertFalse(TasmeeStreamingPolicy.silentLongEnough(159_999, rate))
        XCTAssertTrue(TasmeeStreamingPolicy.silentLongEnough(160_000, rate))
    }

    func test_chunks_are_a_tenth_of_a_second_at_the_device_rate() {
        XCTAssertEqual(1_600, TasmeeStreamingPolicy.chunkSamples(16_000))
        XCTAssertEqual(4_800, TasmeeStreamingPolicy.chunkSamples(48_000))
    }

    func test_pcm16_converts_only_what_was_read() {
        var out = [Float](repeating: 9, count: 4)
        TasmeeStreamingPolicy.pcm16ToFloat([16_384, -32_768, 0, 1], 2, &out)
        XCTAssertEqual([0.5, -1, 9, 9], out)

        // A failed read (negative count) leaves the buffer untouched.
        TasmeeStreamingPolicy.pcm16ToFloat([1, 1, 1, 1], -3, &out)
        XCTAssertEqual([0.5, -1, 9, 9], out)
    }

    func test_the_tracker_counts_samples_and_reports_once_per_interval() {
        let tracker = TasmeeLevelTracker(TasmeeSpeechGate(), MainThreadLevelPoster { _, _ in })
        let quiet = [Float](repeating: 0, count: 1_600)

        for _ in 0..<49 { _ = tracker.track(quiet) }
        XCTAssertEqual(49 * 1_600, tracker.fedSamples)
        XCTAssertFalse(tracker.takeReportDue(rate))

        _ = tracker.track(quiet)
        XCTAssertTrue(tracker.takeReportDue(rate))
        XCTAssertFalse(tracker.takeReportDue(rate))
        XCTAssertEqual(0, tracker.sessionPeak)
    }
}
