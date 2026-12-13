/// The mic rules of [TasmeeEngine], as plain numbers and pure
/// decisions so they can be read — and tested — apart from the recognizer.
/// Chunks are the engine's 100ms mic reads.
enum TasmeeStreamingPolicy {

    /// Seconds of audio between progress reports (and silent-mic checks).
    static let REPORT_EVERY_SECONDS = 5

    /// A session whose loudest chunk stays under this peak is a capture problem.
    static let SILENT_MIC_PEAK: Float = 0.005

    /// Seconds of such silence before the session is handed to the system recognizer.
    static let SILENT_MIC_FALLBACK_SECONDS = 10

    /// 100ms of audio at [rate] Hz.
    static func chunkSamples(_ rate: Int) -> Int { rate / 10 }

    /// Whether [fedSamples] has moved a report interval past [lastReportSamples].
    static func reportDue(_ fedSamples: Int, _ lastReportSamples: Int, _ rate: Int) -> Bool {
        fedSamples - lastReportSamples >= rate * REPORT_EVERY_SECONDS
    }

    /// The mic has only ever delivered near-silence this session.
    static func micLooksSilent(_ sessionPeak: Float) -> Bool { sessionPeak < SILENT_MIC_PEAK }

    /// Long enough of it to give up on this mic.
    static func silentLongEnough(_ fedSamples: Int, _ rate: Int) -> Bool {
        fedSamples >= rate * SILENT_MIC_FALLBACK_SECONDS
    }

    /// 1/32768 is a power of two, so this multiply is bit-identical to the division.
    private static let PCM16_SCALE: Float = 1 / 32768

    /// PCM16 [count] samples of [shorts] into [out] as -1..1 floats; negative counts copy nothing.
    static func pcm16ToFloat(_ shorts: [Int16], _ count: Int, _ out: inout [Float]) {
        let n = max(count, 0)
        for i in 0..<n { out[i] = Float(shorts[i]) * PCM16_SCALE }
    }
}
