import Foundation

/// Input level and a speech/quiet flag from a cheap energy gate, per 100ms
/// chunk. The gate is plain energy against a noise floor taken as the
/// quietest recent chunk (minimum statistics): between-word dips keep the
/// floor low through a long verse, steady room noise lifts it within the
/// window, and no model is needed for something the UI only uses as a hint
/// and the reset logic only uses to pick a gap.
final class TasmeeSpeechGate {
    /// Energy gate for the speech/quiet signal: RMS below this is never
    /// speech even in a dead-quiet room (about -44 dBFS). Above it the
    /// tracked noise floor decides.
    private static let SPEECH_RMS_MIN: Float = 0.006

    /// Speech must exceed the noise floor by this factor.
    private static let SPEECH_FLOOR_RATIO: Float = 3

    /// Chunks (100ms each) of energy before speech is declared...
    private static let SPEECH_ON_CHUNKS = 2

    /// ...and of quiet before it is declared over.
    private static let SPEECH_OFF_CHUNKS = 4

    /// The noise floor is the quietest 100ms in this many recent chunks
    /// (4s). Minimum statistics: the dips between words keep it low
    /// through a long verse, and steady room noise lifts it within the
    /// window.
    private static let FLOOR_WINDOW_CHUNKS = 40

    /// One chunk's verdict; [report] says whether the UI should hear about it.
    struct Reading {
        let rms: Float
        let floor: Float
        let peak: Float
        let level: Float
        let speech: Bool
        let report: Bool
    }

    private var rmsWindow = [Float](repeating: 1, count: FLOOR_WINDOW_CHUNKS)
    private var rmsIdx = 0
    private var speechRun = 0
    private var speechActive = false
    private var lastLevel: Float = -1
    private var lastSpeechReported = false

    /// Consecutive quiet chunks; the reset logic waits for a gap.
    private(set) var silenceRun = 0

    func reset() {
        for i in rmsWindow.indices { rmsWindow[i] = 1 }
        rmsIdx = 0
        speechRun = 0
        silenceRun = 0
        speechActive = false
        lastLevel = -1
        lastSpeechReported = false
    }

    func track(_ samples: [Float]) -> Reading {
        var peak: Float = 0
        var sumSq = 0.0
        for v in samples {
            let a = abs(v)
            if a > peak { peak = a }
            sumSq += Double(v * v)
        }
        let rms: Float = samples.isEmpty ? 0 : Float((sumSq / Double(samples.count)).squareRoot())

        rmsWindow[rmsIdx] = rms
        rmsIdx = (rmsIdx + 1) % rmsWindow.count
        var floor = rmsWindow[0]
        for v in rmsWindow where v < floor { floor = v }
        floor = max(floor, 1e-4)

        let threshold = max(floor * Self.SPEECH_FLOOR_RATIO, Self.SPEECH_RMS_MIN)
        if rms > threshold {
            speechRun += 1
            silenceRun = 0
        } else {
            silenceRun += 1
            speechRun = 0
        }
        if !speechActive && speechRun >= Self.SPEECH_ON_CHUNKS { speechActive = true }
        else if speechActive && silenceRun >= Self.SPEECH_OFF_CHUNKS { speechActive = false }

        // -50 dBFS → 0, -5 dBFS → 1: the range a phone mic actually spans
        // between a quiet room and loud recitation.
        let level = min(max((20 * log10(max(rms, 1e-5)) + 50) / 45, 0), 1)
        // Every chunk while speaking (the app times speech out from
        // these), only on change while quiet.
        let report = speechActive || abs(level - lastLevel) >= 0.02 || speechActive != lastSpeechReported
        if report {
            lastLevel = level
            lastSpeechReported = speechActive
        }
        return Reading(rms: rms, floor: floor, peak: peak, level: level, speech: speechActive, report: report)
    }
}

/// Hands a level to the UI without waiting for it. The decode path must
/// never block on the main thread: a hop per chunk while the halo is
/// animating measured 20x slower decoding on the emulator, and on a
/// phone it would let the mic buffer fill. Posts coalesce, so a
/// busy frame only ever sees the latest reading.
final class MainThreadLevelPoster {
    private let onLevel: (Float, Bool) -> Void
    private let lock = NSLock()
    private var queued = false
    private var pendingLevel: Float = 0
    private var pendingSpeech = false

    init(_ onLevel: @escaping (Float, Bool) -> Void) {
        self.onLevel = onLevel
    }

    func post(_ level: Float, _ speech: Bool) {
        lock.lock()
        pendingLevel = level
        pendingSpeech = speech
        let schedule = !queued
        queued = true
        lock.unlock()
        guard schedule else { return }
        DispatchQueue.main.async {
            self.lock.lock()
            self.queued = false
            let (level, speech) = (self.pendingLevel, self.pendingSpeech)
            self.lock.unlock()
            self.onLevel(level, speech)
        }
    }
}
