/// Aligns a phoneme stream against one ayah and grades it.
///
/// The model emits a continuous phoneme string with no word breaks
/// (`ءَلحَمدُلِللَااهِرَببِلعَاالَمِۦۦۦۦن`), so a matcher that aligns
/// whitespace-separated word tokens has nothing to work with.
///
/// Two passes, and the split between them is the whole design:
///
///  1. **Position** is decided by the consonant skeleton alone, with short
///     vowels thrown away. A reciter who says الحَمدَ for الحَمدُ has made exactly
///     the mistake we are here to report, and it must not cost them the cursor.
///  2. **Grading** then compares the vowels inside each finished word.
///
/// Word boundaries come from the offline span table: connected speech merges words wherever
/// idghaam or tanween bridges them, so a word owns a cut point in the ayah's phoneme
/// string rather than a slice of its own.
///
/// Madd length is reported but deliberately marked [Grade.madd] rather than an
/// error: the model's own card says free-choice madd (munfasil, aared) is
/// unreliable in the token stream because training fixed it at 4 harakat while
/// reciters legitimately choose 2, 4 or 6.
///
/// Everything here works on Unicode scalars (see TasmeeModels.swift).
public enum TasmeePhonemeMatcher {

    /// Short vowels — graded, never aligned on.
    private static let FATHA: Unicode.Scalar = "\u{064E}"
    private static let DAMMA: Unicode.Scalar = "\u{064F}"
    private static let KASRA: Unicode.Scalar = "\u{0650}"

    static let VOWELS: Set<Unicode.Scalar> = [FATHA, DAMMA, KASRA]

    /// Tajweed-only marks: qalqalah, and the two small positional signs.
    static let DROPPED: Set<Unicode.Scalar> = ["\u{0687}", "\u{06EA}", "\u{06DC}", "\u{0640}"]

    /// Written after a consonant the recognizer was not sure of (none writes it yet). One of [DROPPED],
    /// so it is nothing to the alignment or to the text shown; [TasmeePhonemeAlignment.compare]
    /// reads it before calling a word wrong over that one letter.
    public static let UNSURE: Unicode.Scalar = "\u{0640}"

    /// Symbols that mean the same consonant on the two sides of the alignment.
    /// Long vowels are written as a small waw/ya in the phonetic script, and an
    /// assimilated noon as an ikhfaa or iqlab mark; none of those is a different
    /// sound from the plain letter for the purpose of finding our place.
    private static func fold(_ c: Unicode.Scalar) -> Unicode.Scalar {
        switch c {
        case "\u{06E5}": return "\u{0648}"   // ۥ  -> و
        case "\u{06E6}": return "\u{064A}"   // ۦ  -> ي
        case "\u{06BA}": return "\u{0646}"   // ں  -> ن  (ikhfaa)
        // The م sounded before a ب, from a ن (iqlab) or a م (ikhfa shafawi). A model may
        // write it as the م it is: folded to ن, ربهم بذنبهم never landed its م.
        case "\u{06FE}": return "\u{0645}"
        case "\u{0672}": return "\u{0627}"   // ٲ  -> ا
        case "\u{0621}": return "\u{0627}"   // ء  -> ا  (wasl alif is written, then elided)
        default: return c
        }
    }

    public enum Grade: String, Sendable {
        /// Said as written.
        case correct = "CORRECT"
        /// Right consonants, wrong short vowel — the harakat report.
        case harakat = "HARAKAT"
        /// Madd length differs. Informational: see the type comment.
        case madd = "MADD"
        /// Consonants do not match: a different word.
        case wrong = "WRONG"
        /// Passed over without being said.
        case skipped = "SKIPPED"
        /// Not reached yet.
        case pending = "PENDING"
    }

    /// One graded word. [expected] and [heard] are the phoneme substrings, so
    /// the UI can show الحَمدُ against الحَمدَ rather than a bare verdict.
    public struct WordResult: Sendable {
        public let wordIndex: Int
        public let grade: Grade
        public let expected: String
        public let heard: String
        /// The word's last consonant was heard. A word graded without it is
        /// one the reciter is still inside — or left early — and a verdict
        /// reached on a settled partial waits for it: see
        /// [TasmeePhonemeLane]'s tentative tail.
        public let endHeard: Bool
    }

    public struct AyahResult: Sendable {
        /// Index of the word the reciter is on; equals word count when done.
        public let cursor: Int
        public let words: [WordResult]
        /// Expected consonants the alignment matched exactly.
        public var matched: Int = 0
        /// Consonants in the heard stream from where the ayah began in it to where it ended.
        public var heardLength: Int = 0
        /// Expected consonants between the first and last match, inclusive.
        public var spanLength: Int = 0
        /// What was heard after the ayah's last consonant landed: the head of
        /// the next ayah when the segment ran across the boundary, a stray
        /// sound, or nothing. Not graded here — see [TasmeePhonemeLane].
        public var remainder: String = ""
        /// Consonants in [remainder].
        public var remainderLength: Int = 0
        /// Heard consonants before the ayah began: words read from the wrong
        /// place, talk, an opening. Not graded; let go only to a landing that
        /// is unmistakably recitation — see [anchored].
        public var prefixLength: Int = 0
        /// Heard consonants set aside before alignment as the reciter going
        /// back over a word or a phrase: a first attempt said again, or a
        /// run-up from words before the cursor. Speech, not noise, and not
        /// part of [heardLength]. See [grade].
        public var repeated: Int = 0

        /// Whether the segment has earned the right to mark anything.
        ///
        /// A recognizer left open on a quiet room emits a trickle of stray
        /// consonants, and Levenshtein will happily scatter three or four of
        /// them across an ayah — every word between the landings then reads as
        /// SKIPPED and the reciter watches a verse they have not started turn
        /// red. Real recitation matches nearly every consonant it produces
        /// (the model's PER is under 4%), and its matches sit in one dense
        /// run; noise fails on both counts. An unanchored segment leaves the
        /// page untouched.
        ///
        /// Measured over what the ayah consumed, not the [remainder]: a
        /// reciter who ran on into the next ayah has not made this one any
        /// less certain. Whether the remainder is speech is for the next
        /// ayah to say — or [anchoredWithRemainder] when it is not.
        ///
        /// Nor over what came before the ayah began, once the landing is a
        /// strong one: ten exact consonants in a dense run over two words
        /// are recitation whatever preceded them, and a reciter who read
        /// from the wrong place and then found theirs — without the pause an
        /// endpoint needs, so one segment holds both — must not have to
        /// restart the mic to be heard. A weaker landing after a long
        /// unexplained stretch is as likely chance as the stretch is, and
        /// answers for it as it always did.
        public var anchored: Bool { dense(heardLength + unexplainedPrefix) }

        /// [anchored] with the [remainder] counted against the segment: the
        /// verdict for a tail that no ayah recognizes, which is then as likely
        /// to be noise as the rest, and must not get the words before it
        /// marked on the strength of a dense landing at the front.
        public var anchoredWithRemainder: Bool { dense(heardLength + unexplainedPrefix + remainderLength) }

        /// The [prefixLength], unless a strong landing lets it go.
        private var unexplainedPrefix: Int { strong && dense(heardLength) ? 0 : prefixLength }

        private func dense(_ heard: Int) -> Bool {
            matched >= MIN_ANCHOR &&
                matched >= Int(Double(heard) * ANCHOR_RATIO) &&
                matched >= Int(Double(spanLength) * ANCHOR_RATIO)
        }

        /// A real quantity of matched sound, over more than one word: see [strongAnchor].
        private var strong: Bool { matched >= STRONG_MIN_ANCHOR && judgedWords >= STRONG_MIN_WORDS }

        /// Every word has a verdict: the reciter is past the end of the ayah.
        public var finished: Bool { cursor >= words.count }

        /// The first expected word was said: the segment starts at the top.
        public var startsAtFirstWord: Bool {
            guard let g = words.first?.grade else { return false }
            return g == .correct || g == .harakat || g == .madd
        }

        /// Words this segment actually reached a verdict on.
        public var judgedWords: Int { words.filter { $0.grade != .pending }.count }

        /// Evidence enough to write off an ayah the reciter never finished.
        ///
        /// [anchored] measures density — how much of what was heard landed,
        /// and how tightly — but says nothing about how MUCH was heard, since
        /// [spanLength] only spans the first match to the last. A five
        /// consonant burst of speech from across the room lands densely
        /// somewhere in almost any ayah and passes it. That is harmless while
        /// the segment only marks the words it reached (everything past the
        /// last match stays PENDING), and destructive on the one path that
        /// concludes the reciter moved on and paints a whole unread ayah red.
        ///
        /// Seen on a phone: a conversation near an idle session turned the
        /// basmala red and skipped the cursor to the second ayah. So that
        /// path asks for a real quantity of matched sound, over more than one
        /// word, on top of the density test.
        public var strongAnchor: Bool { anchored && strong }
    }

    private static let MIN_ANCHOR = 3
    private static let ANCHOR_RATIO = 0.6

    /// Matched consonants before a segment may write off an unfinished ayah.
    private static let STRONG_MIN_ANCHOR = 10

    /// ...spread over at least this many words of the ayah it claims.
    private static let STRONG_MIN_WORDS = 2

    /// Shortest stretch of consonants treated as a repeat. One or two are a
    /// breath or a recognition slip and cost nothing either way, and match
    /// somewhere in any text by chance.
    private static let REPEAT_MIN = 3

    /// Longest stretch tried as a repeat: four or five words.
    private static let REPEAT_MAX = 24

    /// Edits allowed, per consonant, between a stretch and its repeat.
    private static let TANDEM_SLACK = 0.25

    /// Skeleton of [s] plus, for each kept scalar, its index in [s].
    static func skeleton(_ s: Scalars) -> (skel: Scalars, idx: [Int]) {
        var sb = Scalars()
        sb.reserveCapacity(s.count)
        var idx = [Int]()
        idx.reserveCapacity(s.count)
        for i in s.indices {
            let c = s[i]
            if VOWELS.contains(c) || DROPPED.contains(c) || c.isWhitespace { continue }
            let f = fold(c)
            // Collapse runs: gemination and madd length are not identity, and
            // letting them into the skeleton makes a 6-count madd outweigh a
            // whole short word in the alignment.
            if let last = sb.last, last == f { continue }
            sb.append(f)
            idx.append(i)
        }
        return (sb, idx)
    }

    static func skeleton(_ s: String) -> (skel: Scalars, idx: [Int]) { skeleton(s.scalars) }

    /// Grade [heard] against one ayah.
    ///
    /// - Parameters:
    ///   - expected: the ayah's phoneme string
    ///   - cuts: end offset (Unicode scalars) in [expected] of each word, from the span table
    ///   - complete: true once the segment is final; until then the last word
    ///     the reciter is still inside stays [Grade.pending] rather than being
    ///     judged on a half-spoken hypothesis.
    ///   - before: the phonemes said before [expected] — the ayah up to the
    ///     cursor and the ayah before it — which a reciter's run-up repeats.
    ///
    /// **Repeats.** A reciter goes back: رب العا… رب العالمين, a vowel fixed
    /// by saying the word again, a run-up from a word an earlier final
    /// settled. Levenshtein has no notion of that. It scatters the extra
    /// consonants over the ayah as substitutions, or drops the ayah's tail
    /// when the repeat is longer than it, and the density test then reads
    /// the segment as noise and the reciter's progress is lost. So before
    /// alignment [reduceRepeats] sets aside a stretch said twice in a row
    /// (the first attempt; the second is the one graded) and a leading
    /// run-up found in [before] — and only when the alignment is cheaper
    /// without them, so إن مع العسر يسرا said twice because the text says
    /// it twice stays.
    public static func grade(_ expected: String, _ cuts: [Int], _ heard: String, complete: Bool, before: String = "") -> AyahResult {
        grade(expected.scalars, cuts, heard.scalars, complete: complete, before: before.scalars)
    }

    static func grade(_ expected: Scalars, _ cuts: [Int], _ heardIn: Scalars, complete: Bool, before: Scalars = []) -> AyahResult {
        let (eSkel, eIdx) = skeleton(expected)
        if eSkel.isEmpty { return AyahResult(cursor: 0, words: []) }
        let reduced = reduceRepeats(eSkel, heardIn, before, complete)
        let repeated = reduced.1
        let heard = reduced.0
        let (hSkel, hIdx) = skeleton(heard)

        let alignment = TasmeePhonemeAlignment.alignTo(eSkel, hSkel)
        let land = alignment.land
        let end = alignment.end
        let remainder = end < hSkel.count ? heard.slice(from: hIdx[end]) : []
        let remainderLength = hSkel.count - end

        // A consonant sounded after the last one that landed means the
        // reciter has left the word they were in, partial or not: there is
        // nothing left to wait for on it. Without this the last word of an
        // ayah stayed PENDING — and held the cursor — while the next ayah was
        // already being said.
        let spoken = complete || remainderLength > 0

        // How far the reciter got, as a SKELETON position. Char offsets are
        // the wrong unit here: a word's span ends after its final short vowel,
        // which is not in the skeleton, so comparing raw offsets left every
        // completed word looking like it was still being spoken.
        var lastMatched = -1
        var firstMatched = -1
        var matched = 0
        // Landings are the alignment's monotone pairing; only exact ones
        // count for anchoring, and the span runs between exact ones.
        var lastExact = -1
        for k in land.indices {
            let h = land[k]
            if h < 0 { continue }
            lastMatched = k
            if h < hSkel.count && eSkel[k] == hSkel[h] {
                matched += 1
                lastExact = k
                if firstMatched < 0 { firstMatched = k }
            }
        }
        let spanLength = firstMatched < 0 ? 0 : lastExact - firstMatched + 1

        // Skeleton range each word covers, and the heard positions its
        // consonants landed on.
        var los = [Int](repeating: -1, count: cuts.count)
        var his = [Int](repeating: -1, count: cuts.count)
        var firstLand = [Int](repeating: -1, count: cuts.count)
        var lastLand = [Int](repeating: -1, count: cuts.count)
        do {
            var from = 0
            for w in cuts.indices {
                let to = cuts[w]
                // eIdx is strictly increasing, so the skeleton positions in
                // [from, to) are one contiguous run: start at its head rather
                // than scanning the whole skeleton again for every word.
                var k = lowerBound(eIdx, from)
                while k < eIdx.count && eIdx[k] < to {
                    if los[w] < 0 { los[w] = k }
                    his[w] = k
                    let h = land[k]
                    if h >= 0 {
                        if firstLand[w] < 0 { firstLand[w] = h }
                        lastLand[w] = h
                    }
                    k += 1
                }
                from = to
            }
        }

        var words = [WordResult]()
        words.reserveCapacity(cuts.count)
        var cursor = cuts.count
        var from = 0
        // The first slot starts where the ayah began in the heard stream,
        // not at whatever was said before it.
        var prevLast = alignment.start - 1
        for w in cuts.indices {
            let to = cuts[w]
            let expWord = expected.slice(min(from, expected.count), min(to, expected.count))
            let lo = los[w]
            let hi = his[w]

            // What was heard in this word's slot: from after the previous
            // word's last landed consonant through this word's own last one —
            // or, when nothing landed, up to the next word's first. A slot
            // owns the consonants before it that nobody matched: the onset of
            // a wrong word used to fall into the correct word before it, and
            // مَلِكِ said for رَبِّ came back as لِكِ.
            let slotEnd: Int
            if lastLand[w] >= 0 {
                slotEnd = lastLand[w] + 1
            } else {
                slotEnd = ((w + 1)..<cuts.count).first { firstLand[$0] >= 0 }.map { firstLand[$0] } ?? -1
            }
            let heardWord = TasmeePhonemeAlignment.heardSlice(hSkel, hIdx, heard, prevLast, slotEnd)
            if lastLand[w] >= 0 { prevLast = lastLand[w] }

            let grade: Grade
            if lo < 0 {
                grade = .correct                 // no skeleton (marks only)
            } else if lo > lastMatched {
                grade = .pending                 // not reached yet
            } else if !spoken && hi >= lastMatched {
                // Still inside the word being spoken: judging a half-said word
                // paints it red for the length of a breath.
                grade = .pending
            } else if heardWord.isEmpty {
                grade = .skipped
            } else {
                let g = TasmeePhonemeAlignment.compare(expected, heard, eSkel, hSkel, eIdx, hIdx, land, lo, hi)
                // The segment ends inside this word: a pause for breath (an endpoint
                // is one second of silence), or the one consonant two words share
                // (فيهِ هُدى is a single ه, and the table gives it to هدى). Not a wrong
                // word: it stays open, and [TasmeePhonemeLane] carries what was heard
                // of it into the next segment.
                grade = (g == .wrong && remainderLength == 0 && hi > lastMatched) ? .pending : g
            }
            if grade == .pending && cursor == cuts.count { cursor = w }
            var endHeard = false
            if hi >= 0 {
                let h = land[hi]
                endHeard = h >= 0 && h < hSkel.count && eSkel[hi] == hSkel[h]
            }
            words.append(WordResult(wordIndex: w, grade: grade, expected: expWord.string, heard: heardWord.string, endHeard: endHeard))
            from = to
        }

        return AyahResult(
            cursor: cursor,
            words: words,
            matched: matched,
            heardLength: end - alignment.start,
            spanLength: spanLength,
            remainder: remainder.string,
            remainderLength: remainderLength,
            prefixLength: alignment.start,
            repeated: repeated
        )
    }

    /// First index of the sorted [a] whose value is at least [x] (Kotlin's binarySearch insertion point).
    private static func lowerBound(_ a: [Int], _ x: Int) -> Int {
        var lo = 0
        var hi = a.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if a[mid] < x { lo = mid + 1 } else { hi = mid }
        }
        return lo
    }

    /// [heard] with the reciter's repeats set aside, and how many consonants
    /// that was. See [grade]. Two kinds, in this order:
    ///
    ///  1. A stretch said twice in a row — the first copy goes, so the second
    ///     attempt is the one graded. Also catches a word restarted (رب العا
    ///     رب العالمين) and a repeat still in progress on a partial.
    ///  2. A leading run-up: a prefix that is a copy of something in
    ///     [before], longest first.
    ///
    /// Each is kept only if aligning the reduced string to [eSkel] costs
    /// no more than aligning the full one — a real repeat is pure surplus,
    /// so taking it out pays for itself — and a tie goes to the full string
    /// on a final: the text itself can say a thing twice (إن مع العسر يسرا,
    /// 94:5–6), and then the second copy is the next ayah, which the lane
    /// grades from the remainder. On a partial the tie goes the other way,
    /// since the second copy may simply not have got past the first yet
    /// (رب العا… رب العا), and a partial is re-judged on the next chunk
    /// anyway. A run-up must pay for itself outright: a first word that
    /// happens to occur earlier in the sura is not one.
    private static func reduceRepeats(_ eSkel: Scalars, _ heard: Scalars, _ before: Scalars, _ complete: Bool) -> (Scalars, Int) {
        var cur = heard
        var (curSkel, curIdx) = skeleton(heard)
        if curSkel.count < 2 * REPEAT_MIN { return (heard, 0) }
        var cost = alignCost(eSkel, curSkel)
        var repeated = 0

        // Of every stretch that reads as said twice, take out the one that
        // leaves the cheapest alignment, and go again: a word said three
        // times, or two different words each said twice. Chosen over all
        // of them rather than the first found, because a repeat offset by a
        // consonant (اهربلع ≈ اربلعا, one letter into the word before) also
        // passes the test, and taking THAT out loses the ه.
        while true {
            var best: Tandem?
            var bestCost = cost
            var a = 0
            while a + 2 * REPEAT_MIN <= curSkel.count {
                let len = tandemAt(curSkel, a)
                if len == 0 { a += 1; continue }
                let cut = a + len < curIdx.count ? curIdx[a + len] : cur.count
                let candidate = cur.slice(0, curIdx[a]) + cur.slice(from: cut)
                let c = alignCost(eSkel, skeleton(candidate).skel)
                // Two rotations of the same repeat (بلاري at 8, لاريب at 9)
                // leave the same consonants; the one whose copy also agrees
                // on the vowels is the one that starts on a word.
                let removed = cur.slice(curIdx[a], cut)
                let vowels = TasmeePhonemeAlignment.prefixCost(removed, cur.slice(cut, min(cur.count, cut + removed.count + 4)))
                let better: Bool
                if c < bestCost {
                    better = true
                } else if c == bestCost {
                    if let b = best { better = len > b.len || (len == b.len && vowels < b.vowels) } else { better = !complete }
                } else {
                    better = false
                }
                if better { bestCost = c; best = Tandem(len: len, vowels: vowels, candidate: candidate) }
                a += 1
            }
            guard let b = best else { break }
            cost = bestCost
            cur = b.candidate
            (curSkel, curIdx) = skeleton(cur)
            repeated += b.len
        }

        // A restart still being said. Partials only: the reciter has gone
        // back and the second attempt has not caught up with the first, and
        // graded as one pass the surplus read as "moved on" — the last word
        // was judged on the restart's opening and the ayah closed. A final
        // keeps the full-copy rule above; a partial is re-judged on the next
        // chunk, so a wrong guess here does not stick.
        if !complete, let restart = restartInProgress(curSkel) {
            let (a, len) = restart
            let cut = a + len < curIdx.count ? curIdx[a + len] : cur.count
            let candidate = cur.slice(0, curIdx[a]) + cur.slice(from: cut)
            let (cSkel, cIdx) = skeleton(candidate)
            if prefixAlignCost(eSkel, cSkel) < prefixAlignCost(eSkel, curSkel) {
                cur = candidate; curSkel = cSkel; curIdx = cIdx
                cost = alignCost(eSkel, curSkel)
                repeated += len
            }
        }

        // The run-up: the shortest prefix that is a copy of earlier text and
        // leaves the cheapest alignment. Shortest, because a longer copy
        // can only be the run-up plus the start of the ayah itself.
        if !before.isEmpty {
            let bSkel = skeleton(before).skel
            var bestP = 0
            for p in stride(from: REPEAT_MIN, through: min(REPEAT_MAX, curSkel.count - REPEAT_MIN), by: 1) {
                if TasmeePhonemeAlignment.substringCost(curSkel.slice(0, p), bSkel) > Int(Double(p) * TANDEM_SLACK) { continue }
                let c = alignCost(eSkel, curSkel.slice(from: p))
                if c < cost { cost = c; bestP = p }
            }
            if bestP > 0 {
                repeated += bestP
                cur = cur.slice(from: curIdx[bestP])
            }
        }
        return (cur, repeated)
    }

    private struct Tandem {
        let len: Int
        let vowels: Int
        let candidate: Scalars
    }

    /// Length of the stretch of [h] starting at [a] that is said again right
    /// after itself, longest first, or 0. The copies must match nearly
    /// exactly — the first attempt at a word is the same consonants, not
    /// merely similar ones — but not necessarily in their first consonant:
    /// a restart often drops its onset (the hamza of ٱلحمد) or has it merged
    /// into the consonant before it (ربِل|لحمد). Every candidate is only
    /// kept if it makes the alignment cheaper, which is what stops a loose
    /// match inside ordinary text.
    private static func tandemAt(_ h: Scalars, _ a: Int) -> Int {
        for len in stride(from: min(REPEAT_MAX, (h.count - a) / 2 + 1), through: REPEAT_MIN, by: -1) {
            let b = a + len
            if h.count - b < REPEAT_MIN { continue }
            let rest = h.slice(b, min(h.count, b + len + 2))
            if TasmeePhonemeAlignment.prefixCost(h.slice(a, b), rest) <= Int(Double(len) * TANDEM_SLACK) { return len }
        }
        return 0
    }

    /// A restart the heard text ends inside: a stretch from [a] whose re-say
    /// runs to the end of [h] but is still shorter than the stretch itself
    /// (at least [REPEAT_MIN]), so [tandemAt] cannot see it. Returns the
    /// first copy's start and length, or nil.
    private static func restartInProgress(_ h: Scalars) -> (Int, Int)? {
        for b in stride(from: h.count - REPEAT_MIN, through: 2 * REPEAT_MIN, by: -1) {
            let rest = h.slice(from: b)
            for a in stride(from: max(0, b - REPEAT_MAX), through: b - rest.count - 1, by: 1) {
                if TasmeePhonemeAlignment.prefixCost(rest, h.slice(a, b)) <= Int(Double(rest.count) * TANDEM_SLACK) { return (a, b - a) }
            }
        }
        return nil
    }

    /// Cost of the best alignment of ALL of [hSkel] against SOME prefix of
    /// [eSkel]: how well a recitation that stops part-way reads, where
    /// [alignCost] would charge for every word not reached yet.
    // Unit-cost edit distance is symmetric, so the last column of
    // matrix(e, h) is the last row of matrix(h, e): prefixCost's rolling rows.
    private static func prefixAlignCost(_ eSkel: Scalars, _ hSkel: Scalars) -> Int { TasmeePhonemeAlignment.prefixCost(hSkel, eSkel) }

    /// Cost of the free-end alignment of [eSkel] onto [hSkel]: see [TasmeePhonemeAlignment.alignTo].
    private static func alignCost(_ eSkel: Scalars, _ hSkel: Scalars) -> Int { TasmeePhonemeAlignment.prefixCost(eSkel, hSkel) }
}
