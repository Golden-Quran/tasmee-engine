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
/// went back and re-read it) and, on a final, the next ayah from its first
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
    typealias AyahResult = TasmeePhonemeMatcher.AyahResult

    /// Span-table row for an ayah, or nil when there is none.
    private let spans: (_ sura: Int, _ ayah: Int) -> TasmeePhonemeSpans.Ayah?
    /// Whether the lane grades at all (an app with a second, text-based lane can turn it off).
    private let available: () -> Bool

    public init(
        spans: @escaping (_ sura: Int, _ ayah: Int) -> TasmeePhonemeSpans.Ayah?,
        available: @escaping () -> Bool = { true }
    ) {
        self.spans = spans
        self.available = available
    }

    /// The lane over the bundled span table.
    public convenience init() {
        self.init(spans: { TasmeePhonemeSpans.get(sura: $0, ayah: $1) })
    }

    public enum Outcome: Sendable {
        /// The lane does not apply; another matcher takes this utterance.
        case notApplicable
        /// Handled, but nothing on the page changed (empty segment, or noise).
        case unchanged
        /// Verdicts were written into the session.
        case graded
    }

    public var isAvailable: Bool { available() }

    private static let log = Tasmee.logger("Tasmee")

    /// What the last final heard and could not settle: the start of a word the segment ended
    /// inside, or a whole segment too short to place (لا, said alone between two breaths, is
    /// two consonants, and a segment needs three to anchor). The reciter said it, and the next
    /// segment starts after it, so dropping it marked the word wrong as soon as that segment
    /// landed. It leads the next segment instead.
    private var carry = Scalars()

    /// The mic stopped, or a new session began: nothing heard before carries over.
    public func reset() {
        carry = []
    }

    @discardableResult
    public func judge(_ session: TrackedSession, sura: Int, text fullText: String, isFinal: Bool, judgeTail: Bool) -> Outcome {
        if !isAvailable { return .notApplicable }
        let ayahIdx = session.firstIncompleteIndex
        if ayahIdx < 0 { return .notApplicable }

        let said = withoutWhitespace(fullText)
        if said.isEmpty { return .unchanged }

        // With what was carried first; when that does not read as recitation, without it,
        // so a carried stray sound can never cost the segment after it.
        let carried = carry
        if !carried.isEmpty && judge(session, sura, ayahIdx, carried + said, isFinal, judgeTail) == .graded {
            return .graded
        }
        let out = judge(session, sura, ayahIdx, said, isFinal, judgeTail)
        if isFinal && out == .unchanged {
            carry = TasmeePhonemeMatcher.skeleton(said).skel.count <= Self.CARRY_MAX ? said : []
        }
        return out
    }

    private func judge(_ session: TrackedSession, _ sura: Int, _ ayahIdx: Int, _ text: Scalars, _ isFinal: Bool, _ judgeTail: Bool) -> Outcome {
        let from = max(session[ayahIdx].firstUnjudgedIndex, 0)
        // Before the first word of a session a reciter says the isti'adha and the basmala.
        // A long first ayah anchors past them; a short one (الم) does not, and stayed
        // unmarked until the next ayah's final wrote it off.
        let heard = ayahIdx == 0 && from == 0 ? stripOpenings(sura, session[0].ayahNumber, text) : text
        if heard.isEmpty { return .unchanged }

        // A tail judged before the final says so is provisional: the reciter
        // has only gone quiet, not finished the session, so a bad verdict on
        // the word they just said is withheld rather than flashed red.
        let tentativeTail = judgeTail && !isFinal

        // 1. Continue from where the last final left off.
        if let links = chain(session, sura, ayahIdx, from, heard, judgeTail, { $0.anchored }) {
            return apply(session, sura, links, isFinal, tentativeTail)
        }

        // 2. Re-read from the top of the ayah.
        if from > 0, let links = chain(session, sura, ayahIdx, 0, heard, judgeTail, { $0.anchored && $0.startsAtFirstWord }) {
            return apply(session, sura, links, isFinal, tentativeTail)
        }

        // 3. Moved on to the next ayah, leaving the rest of this one unsaid.
        //    Finals only: a partial that merely starts like the next ayah is
        //    not evidence enough to write off the words still expected here.
        //    Nor is a short burst that merely lands densely — this is the one
        //    branch that marks words the reciter never reached, so it asks
        //    for TasmeePhonemeMatcher's stronger anchor.
        let next = ayahIdx + 1
        if isFinal && next < session.size,
           let links = chain(session, sura, next, 0, heard, true, { $0.strongAnchor && $0.startsAtFirstWord }) {
            var current = session[ayahIdx]
            // The segment may hold words of this ayah too, said before the reciter
            // moved on: those are graded as said. Only the words after them were
            // left out. (Four words of 2:2 and then 2:3 marked all seven wrong.)
            if let own = grade(sura, current, from, heard, false), own.matched >= Self.OWN_MIN {
                for r in own.words.prefix(while: { $0.grade == .correct || $0.grade == .harakat || $0.grade == .madd }) {
                    current.words[from + r.wordIndex] = graded(current.words[from + r.wordIndex], r)
                }
            }
            current.words = current.words.map { w in
                var w = w
                if w.status.isUnjudged { w.status = .wrong; w.spokenText = "" }
                return w
            }
            current.isComplete = true
            session[ayahIdx] = current
            return apply(session, sura, links, true, false)
        }

        // 4. Noise. The page stays as it is.
        if Tasmee.debugLogging && isFinal {
            Self.log.debug("phoneme segment dropped at \(sura):\(session[ayahIdx].ayahNumber) from=\(from): \"\(heard.string)\"")
        }
        return .unchanged
    }

    /// One ayah's share of a segment: [result] grades [ayahIdx] from word [from].
    private struct Link {
        let ayahIdx: Int
        let from: Int
        let result: AyahResult
    }

    /// Grade [heard] against [ayahIdx] from word [from], then whatever it
    /// leaves past the end of that ayah against the next, and so on while it
    /// keeps reading as recitation.
    ///
    /// The per-ayah stream reset waits for a gap between words, and a reciter
    /// who runs ذلك الكتاب … للمتقين straight into الذين يؤمنون gives it none
    /// for seconds, so both the partials and the final of the first ayah carry
    /// the head of the second. Graded against the first ayah alone, its last
    /// word came back HARAKAT with three words of the next ayah in its slot,
    /// the cursor jumped from the next ayah back onto it, and when the new
    /// stream finally opened mid-ayah those words were never seen again.
    ///
    /// The first link must pass [accept]; every later one must anchor and
    /// start at its first word, and a link only hands its remainder on when
    /// its own ayah is finished. A remainder nobody recognizes is let go when
    /// short (a breath, a stray consonant) and otherwise counted against the
    /// segment as it always was, so a long unmatched tail cannot get the
    /// words before it marked. Nil when not even the first link holds.
    private func chain(
        _ session: TrackedSession,
        _ sura: Int,
        _ ayahIdx: Int,
        _ from: Int,
        _ heard: Scalars,
        _ judgeTail: Bool,
        _ accept: (AyahResult) -> Bool
    ) -> [Link]? {
        var links = [Link]()
        var idx = ayahIdx
        var start = from
        guard var result = grade(sura, session[idx], start, heard, judgeTail) else { return nil }
        while true {
            let holds = links.isEmpty ? accept(result) : result.anchored && result.startsAtFirstWord
            if !holds { break }
            let nextIdx = idx + 1
            var next: AyahResult?
            if result.finished && result.remainderLength > 0 && nextIdx < session.size {
                next = grade(sura, session[nextIdx], 0, handOn(sura, session[idx], session[nextIdx], result.remainder.scalars), judgeTail)
                if let n = next, !(n.anchored && n.startsAtFirstWord) { next = nil }
            }
            if next == nil && result.remainderLength > Self.REMAINDER_SLACK && !result.anchoredWithRemainder { break }
            links.append(Link(ayahIdx: idx, from: start, result: result))
            guard let n = next else { break }
            idx = nextIdx
            start = 0
            result = n
        }
        return links.isEmpty ? nil : links
    }

    /// Grade [heard] against [ayah] from word [from] onward, or nil when the
    /// span table cannot supply a row that agrees with the session on word
    /// count — grading the wrong word is worse than not grading.
    private func grade(_ sura: Int, _ ayah: TrackedAyah, _ from: Int, _ heard: Scalars, _ complete: Bool) -> AyahResult? {
        guard let span = spans(sura, ayah.ayahNumber) else { return nil }
        if span.cuts.count != ayah.words.count {
            Self.log.warning("phoneme span/word mismatch at \(sura):\(ayah.ayahNumber): \(span.cuts.count) vs \(ayah.words.count)")
            return nil
        }
        if from >= span.cuts.count { return nil }
        let p = span.scalars
        // The table writes a ة with tanween fath at the end of an ayah as a ت and the alif of
        // the tanween (حَامِيَتَاا). It is stopped on as any ة is: حَامِيَه.
        let lastLetter = ayah.words.last!.text.unicodeScalars.last { ("\u{0621}"..."\u{064A}").contains($0) }
        let stopsOnTa = p.count >= Self.TA_FATH.count && Array(p.suffix(Self.TA_FATH.count)) == Self.TA_FATH && lastLetter == "\u{0629}"
        let phonemes: Scalars = stopsOnTa ? Array(p.dropLast(Self.TA_FATH.count)) + ["\u{0647}"] : p
        let start = from == 0 ? 0 : span.cuts[from - 1]
        let expected = phonemes.slice(from: min(start, phonemes.count))
        let cuts = (0..<(span.cuts.count - from)).map { min(span.cuts[from + $0], phonemes.count) - start }
        // What a run-up repeats: the words before the cursor, in this ayah
        // and the one before it, so going back over a settled word or over
        // the boundary still reads as recitation.
        let before = (spans(sura, ayah.ayahNumber - 1)?.scalars ?? []) + p.slice(0, min(start, p.count))
        return TasmeePhonemeMatcher.grade(expected, cuts, heard, complete: complete, before: before)
    }

    /// Write every link of a [chain] onto the session. Only the last link can
    /// carry a [tentativeTail]: the ones before it were finished by the
    /// reciter going on to the next ayah, which settles their tail as surely
    /// as a final would.
    private func apply(_ session: TrackedSession, _ sura: Int, _ links: [Link], _ isFinal: Bool, _ tentativeTail: Bool) -> Outcome {
        for (i, link) in links.enumerated() {
            apply(session, sura, link.ayahIdx, link.from, link.result, isFinal, tentativeTail && i == links.count - 1)
        }
        if isFinal {
            // The word the segment ended inside (see TasmeePhonemeMatcher.grade): what was
            // heard of it leads the next segment.
            // So does what was heard past the end of the last ayah and not placed: the ayah
            // reset cuts at a pause between two consonants, and after an ayah that ends in a
            // vowel the first one is inside the next ayah (…وَتَقوَااهَاا قَد | ءَفلَحَ), too
            // short there to anchor on its own.
            let last = links.last!.result
            let lastIdx = links.last!.ayahIdx
            let open: Scalars?
            if last.remainderLength == 0 {
                open = last.cursor < last.words.count ? last.words[last.cursor].heard.scalars : nil
            } else if !last.finished {
                open = nil
            } else if lastIdx + 1 < session.size {
                open = handOn(sura, session[lastIdx], session[lastIdx + 1], last.remainder.scalars)
            } else {
                open = last.remainder.scalars
            }
            if let open, TasmeePhonemeMatcher.skeleton(open).skel.count <= Self.CARRY_MAX { carry = open } else { carry = [] }
        }
        return .graded
    }

    /// What a segment has left after [prev], as the head of [next].
    ///
    /// The skeleton keeps one place for a run of one letter, and ء is an ا in it. So when
    /// [prev] ends on the letter [next] begins with (طغواها | إذ انبعث), the first letter of
    /// [next] went to [prev] with the run, and the short first word after it was marked wrong
    /// for the lack of it. It is given back.
    private func handOn(_ sura: Int, _ prev: TrackedAyah, _ next: TrackedAyah, _ remainder: Scalars) -> Scalars {
        guard let first = spans(sura, next.ayahNumber)?.scalars.first else { return remainder }
        let last = spans(sura, prev.ayahNumber).flatMap { TasmeePhonemeMatcher.skeleton($0.scalars).skel.last }
        if let last, last == TasmeePhonemeMatcher.skeleton([first]).skel.first { return [first] + remainder }
        return remainder
    }

    /// [text] without a leading isti'adha and basmala. 1:1 is the basmala itself and keeps it.
    private func stripOpenings(_ sura: Int, _ ayahNumber: Int, _ text: Scalars) -> Scalars {
        var rest = text
        let basmala = sura == 1 && ayahNumber == 1 ? nil : spans(1, 1)?.scalars
        for opening in [TasmeeAyahLocator.ISTIADHA.scalars, basmala].compactMap({ $0 }) {
            let r = TasmeePhonemeMatcher.grade(opening, [opening.count], rest, complete: true)
            let g = r.words.count == 1 ? r.words[0].grade : nil
            let said = g == .correct || g == .harakat || g == .madd
            if said && r.prefixLength == 0 { rest = r.remainder.scalars }
        }
        return rest
    }

    private func graded(_ word: TrackedWord, _ r: TasmeePhonemeMatcher.WordResult) -> TrackedWord {
        // A correct word is shown as written; only a verdict against it
        // needs what was actually heard, in readable Arabic.
        var w = word
        w.status = Self.toStatus(r.grade)
        w.spokenText = w.status == .correct ? "" : TasmeePhonemeText.readable(r.heard)
        return w
    }

    /// Write [graded] (whose word 0 is [from]) onto [ayahIdx].
    ///
    /// With [tentativeTail] the tail word was judged on a settled partial
    /// rather than a final. A CORRECT tail is shown at once — that is the
    /// point — but a WRONG or SKIPPED one is left PENDING: the reciter may
    /// simply be pausing inside the word, and the final will say so a moment
    /// later.
    ///
    /// So is a tail whose last consonant has not been heard, whatever its
    /// grade. The grader passes a word on three consonants in four, which is
    /// right for a final with a recognition error in it and wrong for a
    /// partial that has stopped growing because the reciter is holding a
    /// madd: الكتاب went green on ذَاالِكَلكِتَاا before the ب, and الم on
    /// ءَلِفلَااااااممممِ with the last م still to come — in memorization mode
    /// that reveals the word while it is being said.
    private func apply(
        _ session: TrackedSession,
        _ sura: Int,
        _ ayahIdx: Int,
        _ from: Int,
        _ graded: AyahResult,
        _ isFinal: Bool,
        _ tentativeTail: Bool
    ) {
        var words = session[ayahIdx].words
        let tailIdx = tentativeTail ? (graded.words.lastIndex { $0.grade != .pending } ?? -1) : -1
        var withheldTail = -1
        for r in graded.words {
            let wi = from + r.wordIndex
            if r.wordIndex == tailIdx && (r.grade == .wrong || r.grade == .skipped || !r.endHeard) {
                withheldTail = r.wordIndex
                words[wi].status = .pending
                words[wi].spokenText = ""
                continue
            }
            words[wi] = self.graded(words[wi], r)
        }
        let cursor = from + (withheldTail >= 0 ? min(graded.cursor, withheldTail) : graded.cursor)
        if cursor >= 0 && cursor < words.count { words[cursor].status = .current }
        let ayahDone = cursor >= words.count
        session[ayahIdx].words = words
        session[ayahIdx].isComplete = ayahDone
        // Closing an ayah must hand the cursor to the next one; the grader
        // has no cursor left to place.
        if ayahDone { session.seedCursor(ayahIdx + 1) }

        if Tasmee.debugLogging { logGrades(sura, session[ayahIdx].ayahNumber, from, cursor, graded, isFinal) }
    }

    /// One machine-readable line per graded segment. scripts/tasmee_eval
    /// parses these to build the confusion matrix, so keep the shape stable:
    /// "grades <sura>:<ayah> cursor=<n> <G,G,G>". The cursor and the grade
    /// list are ayah-absolute; words before `from` are the ones an earlier
    /// final settled.
    private func logGrades(_ sura: Int, _ ayahNumber: Int, _ from: Int, _ cursor: Int, _ graded: AyahResult, _ isFinal: Bool) {
        if isFinal {
            let line = (Array(repeating: "SETTLED", count: from) + graded.words.map { $0.grade.rawValue }).joined(separator: ",")
            Self.log.debug("grades \(sura):\(ayahNumber) cursor=\(cursor) \(line)")
        }
        let notes = graded.words.filter { $0.grade == .harakat || $0.grade == .madd }
        if !notes.isEmpty {
            let line = notes.map { "\($0.grade.rawValue) expected=\($0.expected) heard=\($0.heard)" }.joined(separator: ", ")
            Self.log.debug("phoneme notes: \(line)")
        }
    }

    private static func toStatus(_ g: Grade) -> WordMatchStatus {
        switch g {
        case .correct: return .correct
        // Madd length is informational — the model's own card calls
        // free-choice madd unreliable in the token stream — so it is not
        // allowed to mark a word wrong.
        case .madd: return .correct
        case .harakat: return .harakat
        case .wrong, .skipped: return .wrong
        case .pending: return .pending
        }
    }

    /// Consonants past the end of an ayah that may go unexplained. A
    /// breath or a stray sound at a verse boundary is that long; the head
    /// of the next ayah anchors on its own by the third or fourth.
    private static let REMAINDER_SLACK = 2

    /// Longest stretch, in consonants, a final hands on to the next segment: one long word.
    private static let CARRY_MAX = 10

    /// How the span table ends an ayah whose last word is a ة with tanween fath.
    private static let TA_FATH: Scalars = ["\u{062A}", "\u{064E}", "\u{0627}", "\u{0627}"]

    /// Matched consonants before an ayah the reciter left early gets its first words graded.
    private static let OWN_MIN = 3
}
