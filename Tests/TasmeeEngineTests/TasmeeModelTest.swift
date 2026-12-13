import SherpaOnnxC
import XCTest
@testable import TasmeeEngine

/// The bundled model and token list are found and load in sherpa-onnx.
final class TasmeeModelTest: XCTestCase {
    func testModelLoads() throws {
        let recognizer = try XCTUnwrap(TasmeeEngine.recognizer())
        SherpaOnnxDestroyOnlineRecognizer(recognizer)
    }

    func testSpanTableLoads() {
        XCTAssertEqual(TasmeePhonemeSpans.load()?.count, 6236)
    }
}
