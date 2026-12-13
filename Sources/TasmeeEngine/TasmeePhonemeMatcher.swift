import CTasmee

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

    /// Written after a consonant the recognizer was not sure of (none writes it yet). One of the
    /// dropped marks, so it is nothing to the alignment or to the text shown; the grader
    /// reads it before calling a word wrong over that one letter.
    public static let UNSURE: Unicode.Scalar = "\u{0640}"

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
        grade(expected.codePoints, cuts.map { Int32(clamping: $0) }, heard.codePoints, complete: complete, before: before.codePoints)
    }

    /// The grading itself is c/src/tsm_matcher.c.
    static func grade(_ expected: [UInt32], _ cuts: [Int32], _ heard: [UInt32], complete: Bool, before: [UInt32] = []) -> AyahResult {
        let r = tsm_matcher_grade(expected, Int32(expected.count), cuts, Int32(cuts.count), heard, Int32(heard.count), complete, before, Int32(before.count))!
        defer { tsm_ayah_result_free(r) }
        let res = r.pointee
        let words = (0..<Int(res.n_words)).map { i -> WordResult in
            let w = res.words[i]
            return WordResult(
                wordIndex: Int(w.word_index),
                grade: grades[Int(w.grade.rawValue)],
                expected: String(codePoints: res.expected.map { $0 + Int(w.exp_from) }, Int(w.exp_to - w.exp_from)),
                heard: String(codePoints: res.heard.map { $0 + Int(w.heard_from) }, Int(w.heard_to - w.heard_from)),
                endHeard: w.end_heard
            )
        }
        return AyahResult(
            cursor: Int(res.cursor),
            words: words,
            matched: Int(res.matched),
            heardLength: Int(res.heard_length),
            spanLength: Int(res.span_length),
            remainder: String(codePoints: res.heard.map { $0 + Int(res.remainder_start) }, Int(res.heard_len - res.remainder_start)),
            remainderLength: Int(res.remainder_length),
            prefixLength: Int(res.prefix_length),
            repeated: Int(res.repeated)
        )
    }

    /// tsm_grade, in its order.
    private static let grades: [Grade] = [.correct, .harakat, .madd, .wrong, .skipped, .pending]
}
