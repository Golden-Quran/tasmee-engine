import CTasmee

/// Phoneme lane for [TasmeeEngine]'s model.
///
/// A segment is whatever the recognizer produced between two endpoints, and
/// an endpoint is a second of silence — which a reciter takes to breathe in
/// the middle of a long ayah as readily as between ayat. So a segment is NOT
/// one ayah's worth of phonemes, and grading it against the whole ayah was
/// the bug: the continuation after a breath had nothing heard for the words
/// already said, and painted them SKIPPED. Words judged by an earlier final
/// are settled; each segment is graded against the ayah from the committed
/// cursor onward.
///
/// A segment must also [TasmeePhonemeMatcher.AyahResult.anchored] before it
/// may mark anything. Otherwise the stray consonants a quiet room produces
/// turn an unread verse red — which is the other way this lane used to show
/// a whole ayah wrong for a reciter who had not started it.
///
/// When the tail does not anchor, two other readings are tried before the
/// segment is dropped as noise: the ayah from its first word (the reciter
/// went back and re-read it) and, on stronger evidence, the next ayah from its first
/// word (they skipped the rest of this one and moved on).
///
/// Nor is a segment bounded by the ayah it started in: a reciter who runs
/// one ayah straight into the next gives the per-ayah stream reset no gap
/// to land in, and the text carries the head of the next ayah. Whatever is
/// left past the end of an ayah is graded against the one after it — see
/// [chain].
///
/// A wrong short vowel comes back as [WordMatchStatus.harakat], which is the
/// reason this model replaced our transducer — that one was trained on
/// tashkeel-stripped labels and structurally could not report one.
public final class TasmeePhonemeLane {
    public typealias Grade = TasmeePhonemeMatcher.Grade

    private let available: () -> Bool
    private let rows: SpanRows
    /// The grader itself (c/src/tsm_lane.c). It keeps what the last final heard and could not
    /// settle (the start of a word the segment ended inside, or a segment too short to place),
    /// which leads the next segment.
    private let lane: OpaquePointer

    public init(
        /// Span-table row for an ayah, or nil when there is none.
        spans: @escaping (_ sura: Int, _ ayah: Int) -> TasmeePhonemeSpans.Ayah?,
        /// Whether the lane grades at all (an app with a second, text-based lane can turn it off).
        available: @escaping () -> Bool = { true }
    ) {
        self.available = available
        rows = SpanRows(spans)
        lane = tsm_lane_new({ ctx, sura, ayah, out in
            Unmanaged<SpanRows>.fromOpaque(ctx!).takeUnretainedValue().row(Int(sura), Int(ayah), out!)
        }, Unmanaged.passUnretained(rows).toOpaque())
    }

    public convenience init() {
        self.init(spans: { TasmeePhonemeSpans.get(sura: $0, ayah: $1) })
    }

    deinit { tsm_lane_free(lane) }

    public enum Outcome: Sendable {
        /// The lane does not apply; the rasm matcher takes this utterance.
        case notApplicable
        /// Handled, but nothing on the page changed (empty segment, or noise).
        case unchanged
        /// Verdicts were written into the session.
        case graded
    }

    public var isAvailable: Bool { available() }

    private static let log = Tasmee.logger("Tasmee")

    /// The mic stopped, or a new session began: nothing heard before carries over.
    public func reset() {
        tsm_lane_reset(lane)
    }

    @discardableResult
    public func judge(_ session: TrackedSession, sura: Int, text fullText: String, isFinal: Bool, judgeTail: Bool) -> Outcome {
        if !isAvailable { return .notApplicable }
        tsm_lane_set_log(lane, { _, level, line in
            let line = String(cString: line!)
            if level == 0 { TasmeePhonemeLane.log.debug("\(line)") } else { TasmeePhonemeLane.log.warning("\(line)") }
        }, nil, Tasmee.debugLogging)

        // The session as the C grader reads it, and back: status, reason, excluded, spoken text, complete.
        let before = session.snapshot()
        let s = tsm_session_new()!
        defer { tsm_session_free(s) }
        for ayah in before {
            let ai = Int(tsm_session_add_ayah(s, Int32(ayah.ayahNumber), Int32(ayah.words.count)))
            let a = s.pointee.ayahs + ai      // read after the call: adding an ayah moves the array
            a.pointee.complete = ayah.isComplete
            for (wi, word) in ayah.words.enumerated() {
                let w = a.pointee.words + wi
                w.pointee.status = tsm_word_status(UInt32(Self.statuses.firstIndex(of: word.status)!))
                w.pointee.excluded = word.excluded
                w.pointee.reason = tsm_reason(UInt32(word.reason.rawValue))
                if !word.spokenText.isEmpty {
                    let spoken = word.spokenText.codePoints
                    tsm_word_set_spoken(w, spoken, Int32(spoken.count))
                }
            }
            // All the grader reads of a word's mushaf text: whether the ayah stops on a ta marbuta.
            if let last = ayah.words.last {
                let text = last.text.codePoints
                a.pointee.words[ayah.words.count - 1].ta_end = tsm_text_ends_in_ta_marbuta(text, Int32(text.count))
            }
        }

        let text = fullText.codePoints
        let outcome = tsm_lane_judge(lane, s, Int32(sura), text, Int32(text.count), isFinal, judgeTail)

        for (ai, old) in before.enumerated() {
            let a = s.pointee.ayahs[ai]
            var ayah = old
            ayah.isComplete = a.complete
            for wi in old.words.indices {
                let w = a.words[wi]
                ayah.words[wi].status = Self.statuses[Int(w.status.rawValue)]
                ayah.words[wi].excluded = w.excluded
                ayah.words[wi].reason = MistakeReason(rawValue: Int(w.reason.rawValue)) ?? .none
                ayah.words[wi].spokenText = w.spoken_len > 0 ? String(codePoints: w.spoken, Int(w.spoken_len)) : ""
            }
            if ayah != old { session[ai] = ayah }
        }
        return outcome == TSM_OUTCOME_GRADED ? .graded : outcome == TSM_OUTCOME_UNCHANGED ? .unchanged : .notApplicable
    }

    /// tsm_word_status, in its order.
    private static let statuses: [WordMatchStatus] = [.pending, .current, .correct, .harakat, .wrong]
}

/// The app's span lookup as the C grader calls it. A row handed out stays valid until the
/// next one is asked for, which is all the grader needs (it copies first).
private final class SpanRows {
    private let spans: (_ sura: Int, _ ayah: Int) -> TasmeePhonemeSpans.Ayah?
    private var phonemes: UnsafeMutablePointer<UInt32>?
    private var cuts: UnsafeMutablePointer<Int32>?

    init(_ spans: @escaping (_ sura: Int, _ ayah: Int) -> TasmeePhonemeSpans.Ayah?) {
        self.spans = spans
    }

    deinit {
        phonemes?.deallocate()
        cuts?.deallocate()
    }

    func row(_ sura: Int, _ ayah: Int, _ out: UnsafeMutablePointer<tsm_span>) -> Bool {
        guard let row = spans(sura, ayah) else { return false }
        phonemes?.deallocate()
        cuts?.deallocate()
        let p = UnsafeMutablePointer<UInt32>.allocate(capacity: max(row.codePoints.count, 1))
        p.initialize(from: row.codePoints, count: row.codePoints.count)
        let c = UnsafeMutablePointer<Int32>.allocate(capacity: max(row.cuts.count, 1))
        for (i, cut) in row.cuts.enumerated() { c[i] = Int32(clamping: cut) }
        phonemes = p
        cuts = c
        out.pointee = tsm_span(phonemes: p, n: Int32(row.codePoints.count), cuts: c, n_cuts: Int32(row.cuts.count))
        return true
    }
}
