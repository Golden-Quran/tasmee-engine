import CTasmee
import XCTest

/// The C engine as this package builds it gives the bits c/tests/test_engine.c expects: the
/// same made-up signal, the same takes, the same hash of every partial and final. A build that
/// fused multiply-adds or reordered float sums would decode something else.
final class TasmeeEngineTraceTest: XCTestCase {

    /// test_engine.c's voice(): bursts of a few harmonics under an envelope, with pauses.
    /// Integer arithmetic only, so the samples are the same everywhere.
    private func voice(_ n: Int) -> [Float] {
        var pcm = [Float](repeating: 0, count: n)
        var lcg: UInt32 = 12345
        for i in 0..<n {
            let t = i % 48000
            var v = 0
            if t < 32000 {
                let pitch = 90 + (i / 4000) % 7 * 11
                for h in 1...5 {
                    let phase = (i * h) % pitch
                    let tri = phase * 2 < pitch ? phase * 4 - pitch : 3 * pitch - phase * 4
                    v += tri * 6000 / (pitch * h)
                }
                v = v * min(t % 4000, 400) / 400
            }
            lcg = lcg &* 1664525 &+ 1013904223
            v += Int(lcg >> 24) - 128
            pcm[i] = Float(v) / 32768
        }
        return pcm
    }

    func test_the_package_build_decodes_the_same_bits() throws {
        let path = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources/TasmeeEngine/Model/tasmee/model.tsm").path
        let model = try XCTUnwrap(tsm_model_load(path, nil))
        defer { tsm_model_free(model) }
        let engine = try XCTUnwrap(tsm_engine_new(model))
        defer { tsm_engine_free(engine) }

        let pcm = voice(9 * 16000)
        var partials = 0, finals = 0, errors = 0
        var trace: UInt64 = 14695981039346656037
        func hash(_ value: UInt32) {
            for shift in stride(from: 0, to: 32, by: 8) { trace = (trace ^ UInt64((value >> UInt32(shift)) & 0xFF)) &* 1099511628211 }
        }
        func drain() {
            var event = tsm_event()
            while tsm_engine_poll(engine, &event) {
                if event.kind == TSM_EVENT_LEVEL { continue }
                if event.kind == TSM_EVENT_PARTIAL { partials += 1 } else if event.kind == TSM_EVENT_FINAL { finals += 1 } else { errors += 1 }
                hash(event.kind.rawValue)
                for i in 0..<Int(event.n) { hash(event.text[i]) }
            }
        }
        for at in stride(from: 0, to: pcm.count, by: 1600) {
            pcm.withUnsafeBufferPointer { tsm_engine_feed(engine, $0.baseAddress! + at, min(1600, pcm.count - at)) }
            drain()
        }
        tsm_engine_end(engine)
        drain()

        // As c/tests/test_engine.c: on this buzz the two arithmetics end in different takes.
        #if arch(arm64)
        let (wantFinals, wantTrace): (Int, UInt64) = (2, 0xb1926cd40236e3c5)
        #else
        let (wantFinals, wantTrace): (Int, UInt64) = (1, 0xf43f4763c8d64708)
        #endif
        XCTAssertEqual(0, errors)
        XCTAssertEqual(1, partials)
        XCTAssertEqual(wantFinals, finals)
        XCTAssertEqual(wantTrace, trace)
    }
}
