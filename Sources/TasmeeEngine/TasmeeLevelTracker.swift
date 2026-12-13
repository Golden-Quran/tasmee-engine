/// Per-chunk level bookkeeping for [TasmeeEngine]: the energy gate,
/// the level posts to the UI, and the periodic progress report with its
/// silent-mic watchdog. Lives as long as the engine — the counters run across
/// sessions, as they always have.
///
/// Not thread-safe: the engine only touches it on its decoding queue.
final class TasmeeLevelTracker {
    private let gate: TasmeeSpeechGate
    private let levelPoster: MainThreadLevelPoster
    private static let log = Tasmee.logger("TasmeeStreaming")

    init(_ gate: TasmeeSpeechGate, _ levelPoster: MainThreadLevelPoster) {
        self.gate = gate
        self.levelPoster = levelPoster
    }

    /// Samples fed since the engine was built.
    private(set) var fedSamples = 0

    /// Loudest sample of the whole engine lifetime.
    private(set) var sessionPeak: Float = 0

    private var lastReportSamples = 0

    /// Last speech flag posted, so a change is posted even on a quiet level.
    private var lastPostedSpeech = false

    /// Scores one chunk and posts the level when the UI should hear of it.
    func track(_ samples: [Float]) -> TasmeeSpeechGate.Reading {
        let reading = gate.track(samples)
        fedSamples += samples.count
        if reading.peak > sessionPeak { sessionPeak = reading.peak }
        if reading.report || reading.speech != lastPostedSpeech {
            lastPostedSpeech = reading.speech
            levelPoster.post(reading.level, reading.speech)
        }
        return reading
    }

    /// True once per report interval; see [TasmeeStreamingPolicy.reportDue].
    func takeReportDue(_ rate: Int) -> Bool {
        if !TasmeeStreamingPolicy.reportDue(fedSamples, lastReportSamples, rate) { return false }
        lastReportSamples = fedSamples
        return true
    }

    /// The silent-mic watchdog, checked at each report. A mic that opens and
    /// returns silence is indistinguishable from a model that recognizes
    /// nothing, unless we say so. True once the session has been silent long
    /// enough to hand it to the system recognizer.
    func micGaveUp(_ rate: Int) -> Bool {
        if !TasmeeStreamingPolicy.micLooksSilent(sessionPeak) { return false }
        Self.log.warning("mic delivering near-silence (peak \(self.sessionPeak)) — capture problem, not decoding")
        // Some devices open a mic that only ever yields silence (seen on HONOR/Huawei).
        // Nothing will ever be recognized on such a session. sessionPeak is the
        // whole-session maximum, so one loud word ever spoken permanently disarms this.
        return TasmeeStreamingPolicy.silentLongEnough(fedSamples, rate)
    }
}
