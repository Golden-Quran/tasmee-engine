import CTasmee
import Foundation

/// Collects what the phoneme recognizer hears before a sura is chosen and asks
/// [TasmeeAyahLocator] where it is, one search at a time.
///
/// Text arrives as the engine's cumulative partials, cut into segments by its
/// endpoints: every final closes a segment and the next partial starts empty.
/// The heard text is all closed segments plus the open one, so a reciter who
/// pauses for breath before the place is clear loses nothing.
///
/// Call it, and hear from it, on the main queue; searches run on [work] and are
/// conflated — a partial that lands while one runs only marks the
/// buffer dirty, and the next search takes everything heard by then.
///
/// A reciter who stops before the place is clear — one ayah that opens
/// several, a few words the recognizer garbled — is not left listening for
/// ever: once nothing new has been heard for [quietMillis], the detection
/// ends as [TasmeeAyahLocator.Result.gaveUp] so the screen can say so.
public final class TasmeeAutoDetector {
    private let locator: () -> TasmeeAyahLocator?
    /// The heard text changed; for the live feedback line.
    private let onHeard: (String) -> Void
    /// Whether what was heard fits several places, so the reciter should go on.
    private let onAmbiguous: (Bool) -> Void
    private let onResult: (TasmeeAyahLocator.Result) -> Void
    private let quietMillis: Int
    private let work: DispatchQueue

    public init(
        locator: @escaping () -> TasmeeAyahLocator? = { TasmeeAyahLocator.get() },
        onHeard: @escaping (String) -> Void,
        onAmbiguous: @escaping (Bool) -> Void,
        onResult: @escaping (TasmeeAyahLocator.Result) -> Void,
        quietMillis: Int = TasmeeAutoDetector.QUIET_MILLIS,
        work: DispatchQueue = .global(qos: .userInitiated)
    ) {
        self.locator = locator
        self.onHeard = onHeard
        self.onAmbiguous = onAmbiguous
        self.onResult = onResult
        self.quietMillis = quietMillis
        self.work = work
    }

    deinit { tsm_heard_free(&heardBuf) }

    /// What a session started from a detection is handed: [final] is heard
    /// text from closed segments to grade at once (nil if none), [partial]
    /// the open segment, and [dropPrefix] how many of its leading scalars
    /// came before the recitation and must not be graded.
    public struct HandOff: Sendable {
        public let final: String?
        public let partial: String
        public let dropPrefix: Int
    }

    private static let log = Tasmee.logger("TasmeeDetect")

    /// Heard text accumulation and hand-off splitting live in C (c/src/tsm_locator.c).
    private var heardBuf = tsm_heard()
    /// A search is in flight (Kotlin's job?.isActive).
    private var searching = false
    /// Bumped by [reset]: a search from before it is dropped when it comes back (Kotlin's cancel).
    private var generation = 0
    private var quietItem: DispatchWorkItem?
    /// The quiet clock ran out while a search was in flight: give up once it is back (Kotlin's job?.join()).
    private var quietWaiting = false
    private var dirty = false
    private var done = false
    private var ambiguous = false

    public func reset() {
        generation += 1
        searching = false
        quietItem?.cancel()
        quietItem = nil
        quietWaiting = false
        ambiguous = false
        tsm_heard_reset(&heardBuf)
        dirty = false
        done = false
    }

    public func onPartial(_ text: String) {
        let cp = text.codePoints
        tsm_heard_partial(&heardBuf, cp, Int32(cp.count))
        changed()
    }

    public func onFinal(_ text: String) {
        let cp = text.codePoints
        tsm_heard_final(&heardBuf, cp, Int32(cp.count))
        changed()
    }

    /// Split everything heard at [heardStart] (an index into the text the hit
    /// was found in, which has only grown since) for the session to grade.
    public func handOff(_ heardStart: Int) -> HandOff {
        let h = tsm_heard_handoff(&heardBuf, Int32(heardStart))
        let final = h.final != nil ? String(codePoints: h.final, Int(h.final_len)) : nil
        let partial = String(codePoints: h.partial, Int(h.partial_len))
        return HandOff(final: final, partial: partial, dropPrefix: Int(h.drop_prefix))
    }

    private func heard() -> String {
        var out = tsm_buf()
        defer { tsm_buf_free(&out) }
        tsm_heard_text(&heardBuf, &out)
        return String(codePoints: out.p, Int(out.n))
    }

    private func changed() {
        if done { return }
        let heard = heard()
        onHeard(heard)
        if !heard.isEmpty { armQuiet() }
        if searching {
            dirty = true
            return
        }
        search(heard)
    }

    /// (Re)start the quiet clock: heard text that stops changing for [quietMillis] ends the detection.
    private func armQuiet() {
        quietItem?.cancel()
        quietWaiting = false
        let item = DispatchWorkItem { [weak self] in
            guard let self else { return }
            // A search still running may yet find the place; let it finish.
            if self.searching { self.quietWaiting = true } else { self.finish(.gaveUp) }
        }
        quietItem = item
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(quietMillis), execute: item)
    }

    private func search(_ heard: String? = nil) {
        let heard = heard ?? self.heard()
        dirty = false
        searching = true
        let gen = generation
        let locator = self.locator
        work.async { [weak self] in
            let loc = locator()
            let started = DispatchTime.now()
            let result = loc?.locate(heard)
            if let result, Tasmee.debugLogging {
                let ms = (DispatchTime.now().uptimeNanoseconds - started.uptimeNanoseconds) / 1_000_000
                Self.log.debug("locate \(heard.unicodeScalars.count) chars in \(ms) ms: \(String(describing: result))")
            }
            DispatchQueue.main.async { self?.searched(result, gen) }
        }
    }

    private func searched(_ result: TasmeeAyahLocator.Result?, _ gen: Int) {
        guard gen == generation else { return }
        searching = false
        if let result, !done {
            switch result {
            case .listening, .ambiguous:
                setAmbiguous(result == .ambiguous)
                if dirty { search() }
            default:
                finish(result)
            }
        }
        if quietWaiting {
            quietWaiting = false
            finish(.gaveUp)
        }
    }

    private func setAmbiguous(_ value: Bool) {
        if ambiguous == value { return }
        ambiguous = value
        onAmbiguous(value)
    }

    private func finish(_ result: TasmeeAyahLocator.Result) {
        if done { return }
        done = true
        quietItem?.cancel()
        quietWaiting = false
        setAmbiguous(false)
        onResult(result)
    }

    /// Nothing new heard for this long ends a detection that has not
    /// found the place. Longer than any breath between ayat (the
    /// engine's endpoint fires after about one second of quiet), short
    /// enough that a reciter who has stopped is not left waiting.
    public static let QUIET_MILLIS = 6_000
}
