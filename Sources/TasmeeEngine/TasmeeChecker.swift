import Foundation

/// What a [TasmeeChecker] reports, on the main queue.
public protocol TasmeeCheckerDelegate: AnyObject {
    /// The grades changed. [currentAyah] indexes [ayahs].
    func checker(_ checker: TasmeeChecker, didProgress ayahs: [TrackedAyah], currentAyah: Int)
    /// Every word of every ayah has a verdict. The engine has stopped.
    func checker(_ checker: TasmeeChecker, didComplete ayahs: [TrackedAyah])
    func checker(_ checker: TasmeeChecker, didFail message: String)
    /// The mic is open and the model is loaded.
    func checkerDidStartListening(_ checker: TasmeeChecker)
    /// Mic level 0..1 and whether the speech gate hears a voice, about ten times a second.
    func checker(_ checker: TasmeeChecker, level: Float, speech: Bool)
}

public extension TasmeeCheckerDelegate {
    func checker(_ checker: TasmeeChecker, didFail message: String) {}
    func checkerDidStartListening(_ checker: TasmeeChecker) {}
    func checker(_ checker: TasmeeChecker, level: Float, speech: Bool) {}
}

/// The whole checker for one passage: [TasmeeEngine] listening, [TasmeePhonemeLane] grading,
/// and what joins them. Everything is called and reported on the main queue.
///
///     let checker = TasmeeChecker(sura: 1, ayahs: TrackedSession.of(sura: 1, from: 1, to: 7).snapshot())
///     checker.delegate = self
///     checker.start()   // after microphone permission is granted
///     ...
///     checker.release()
///
/// Every hypothesis is graded on a copy of the committed baseline: a partial may still be
/// rewritten, so only a final moves the baseline on. A partial that stops growing for
/// [TAIL_SETTLE_MS] has its last word judged early (shown if right, held back if not), so the
/// page keeps up with the voice. Each new ayah gets a fresh recognizer stream.
public final class TasmeeChecker {
    public weak var delegate: TasmeeCheckerDelegate?

    private let sura: Int
    private let lane: TasmeePhonemeLane
    private var committed: [TrackedAyah]
    private var lastResetAyah = 0
    /// The ayah number the engine was last told to expect.
    private var expecting = 0
    private var pendingPartial = ""
    private var done = false
    private var settle: DispatchWorkItem?
    /// What a partial completed, while the take's own final is still to come; see `judge`.
    private var finishing: [TrackedAyah]?
    private var finishWait: DispatchWorkItem?
    private lazy var engine = TasmeeEngine(
        onPartial: { [weak self] in self?.onPartial($0) },
        onFinal: { [weak self] in self?.onFinal($0) },
        onError: { [weak self] message in
            guard let self else { return }
            self.delegate?.checker(self, didFail: message)
        },
        onListening: { [weak self] in
            guard let self else { return }
            self.delegate?.checkerDidStartListening(self)
        },
        onLevel: { [weak self] level, speech in
            guard let self else { return }
            self.delegate?.checker(self, level: level, speech: speech)
        }
    )

    public init(sura: Int, ayahs: [TrackedAyah], lane: TasmeePhonemeLane = TasmeePhonemeLane()) {
        self.sura = sura
        self.committed = ayahs
        self.lane = lane
    }

    /// The grades as they stand.
    public var ayahs: [TrackedAyah] { committed }

    public var isRunning: Bool { engine.isRunning }

    /// Load the model ahead of [start] (a few seconds on a mid-range phone).
    public func prepare() { engine.prepare() }

    /// Open the mic and listen. Needs microphone permission.
    public func start() {
        if done { return }
        lane.reset()
        expect(TrackedSession(committed).currentAyahIndex())
        engine.start()
    }

    /// Close the mic. What was still being heard arrives as one last final, and is graded.
    public func stop() {
        settle?.cancel()
        engine.stop()
    }

    /// Stream a 16 kHz mono PCM16 wav through the engine instead of the mic (tests, demos).
    public func feedTestWav(_ url: URL) {
        if done { return }
        lane.reset()
        expect(TrackedSession(committed).currentAyahIndex())
        engine.feedTestWav(url)
    }

    private func expect(_ index: Int) {
        guard committed.indices.contains(index) else { return }
        let number = committed[index].ayahNumber
        if number == expecting { return }
        expecting = number
        engine.expect(sura: sura, ayah: number)
    }

    public func release() {
        settle?.cancel()
        finishWait?.cancel()
        engine.release()
    }

    private func onPartial(_ text: String) {
        if finishing != nil { return }
        pendingPartial = text
        judge(text, isFinal: false, judgeTail: false)
        settle?.cancel()
        if !text.unicodeScalars.allSatisfy(\.isWhitespace) {
            let item = DispatchWorkItem { [weak self] in
                guard let self else { return }
                self.judge(self.pendingPartial, isFinal: false, judgeTail: true)
            }
            settle = item
            DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(Self.TAIL_SETTLE_MS), execute: item)
        }
    }

    private func onFinal(_ text: String) {
        settle?.cancel()
        pendingPartial = ""
        judge(text, isFinal: true, judgeTail: true)
        // The take's final did not complete the session: the partial's verdicts stand.
        if let ayahs = finishing { complete(ayahs) }
    }

    private func judge(_ text: String, isFinal: Bool, judgeTail: Bool) {
        if done { return }
        let session = TrackedSession(committed)
        if lane.judge(session, sura: sura, text: text, isFinal: isFinal, judgeTail: judgeTail) != .graded { return }
        let now = session.snapshot()
        let current = session.currentAyahIndex()
        if isFinal { committed = now }
        delegate?.checker(self, didProgress: now, currentAyah: current)
        if session.allComplete && !isFinal {
            // A partial completed the session. A madd or ghunnah is measured in finals only:
            // close the mic, and complete on the take's final, judged from the committed session.
            if finishing == nil {
                stop()
                let item = DispatchWorkItem { [weak self] in
                    guard let self, let ayahs = self.finishing else { return }
                    self.complete(ayahs)
                }
                finishWait = item
                DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(Self.FINISH_WAIT_MS), execute: item)
            }
            finishing = now
            return
        }
        if session.allComplete {
            complete(now)
            return
        }
        expect(current)
        // A fresh stream per ayah, once: the index only moves forward. For an ayah the reciter
        // is about to begin: one they are already inside (the lane wrote off the ayah before
        // it) has no pause coming, and the cut would fall inside a word.
        if current > lastResetAyah && now[current].firstUnjudgedIndex <= 0 {
            lastResetAyah = current
            engine.resetStream()
        }
    }

    private func complete(_ ayahs: [TrackedAyah]) {
        finishWait?.cancel()
        finishing = nil
        committed = ayahs
        done = true
        stop()
        delegate?.checker(self, didComplete: ayahs)
    }

    /// How long a partial must stay unchanged before its last word is judged.
    public static let TAIL_SETTLE_MS = 350
    /// How long a session a partial completed waits for the take's final.
    public static let FINISH_WAIT_MS = 1500
}
