import CTasmee

/// The mic rules of [TasmeeEngine], as plain numbers and pure
/// decisions so they can be read — and tested — apart from the recognizer.
/// Chunks are the engine's 100ms mic reads.
enum TasmeeStreamingPolicy {

    /// 100ms of audio at [rate] Hz.
    static func chunkSamples(_ rate: Int) -> Int { Int(tsm_policy_chunk_samples(Int32(rate))) }

    /// Whether [fedSamples] has moved a report interval (5 s) past [lastReportSamples].
    static func reportDue(_ fedSamples: Int, _ lastReportSamples: Int, _ rate: Int) -> Bool {
        tsm_policy_report_due(Int64(fedSamples), Int64(lastReportSamples), Int32(rate))
    }

    /// The mic has only ever delivered near-silence this session (peak under 0.005).
    static func micLooksSilent(_ sessionPeak: Float) -> Bool { tsm_policy_mic_looks_silent(sessionPeak) }

    /// Long enough of it (10 s) to give up on this mic.
    static func silentLongEnough(_ fedSamples: Int, _ rate: Int) -> Bool {
        tsm_policy_silent_long_enough(Int64(fedSamples), Int32(rate))
    }

    /// PCM16 [count] samples of [shorts] into [out] as -1..1 floats; negative counts copy nothing.
    static func pcm16ToFloat(_ shorts: [Int16], _ count: Int, _ out: inout [Float]) {
        tsm_policy_pcm16_to_float(shorts, Int32(min(count, shorts.count, out.count)), &out)
    }
}
