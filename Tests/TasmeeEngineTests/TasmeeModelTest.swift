import CTasmee
import XCTest
@testable import TasmeeEngine

/// The bundled model and span table are found and load.
final class TasmeeModelTest: XCTestCase {
    func testModelLoads() throws {
        let model = try XCTUnwrap(TasmeeEngine.loadModel())
        let engine = try XCTUnwrap(tsm_engine_new(model))
        tsm_engine_free(engine)
        tsm_model_free(model)
    }

    func testSpanTableLoads() {
        XCTAssertEqual(TasmeePhonemeSpans.load()?.count, 6236)
    }
}
