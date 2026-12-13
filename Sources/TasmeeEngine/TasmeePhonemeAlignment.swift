/// The two halves of [TasmeePhonemeMatcher.grade] that work on raw indices:
/// landing the heard skeleton on the expected one, and comparing the vowels
/// and madd of a word once its consonants have landed. All on Unicode scalars.
enum TasmeePhonemeAlignment {
    typealias Grade = TasmeePhonemeMatcher.Grade

    /// Monotone alignment of [heard] onto [expected]: per index of
    /// [expected], the index in [heard] it consumed (-1 where nothing was
    /// said), and the stretch of [heard], from [start] until [end], that
    /// [expected] covers.
    struct Alignment {
        let land: [Int]
        let start: Int
        let end: Int
    }

    /// Plain Levenshtein traceback — both strings are one ayah, so the matrix
    /// is at most about 1100 x 1100 and runs in well under a frame.
    ///
    /// Free at both ends of [heard]. At the far end [expected] may finish
    /// anywhere in [heard], and what follows costs nothing. A segment is not
    /// bounded by the ayah it started in — the reciter runs on into the next
    /// one — and a global alignment reached for the last consonant of the
    /// ayah anywhere in that surplus (the ن of للمتقين landed on the ن of
    /// الذين three words on) and dragged the next ayah into the last word.
    /// The surplus is reported as the point where the ayah ended instead;
    /// ties go to the earliest end.
    ///
    /// At the near end, what [heard] has before [expected] begins costs
    /// nothing either. A reciter talks, or reads from the wrong page, and
    /// then finds their place without the pause an endpoint needs, so one
    /// segment carries both. Anchored at the start, the alignment did not
    /// skip the wrong words: substituting the ayah over them one for one
    /// was cheaper than inserting them all and deleting the words not
    /// reached yet, so the ayah lay scattered across them, the segment read
    /// as noise, and nothing was graded until the stream was reset by hand.
    /// Whether the skipped stretch may be let go is the matcher's call
    /// ([TasmeePhonemeMatcher.AyahResult.anchored]); here it is reported as
    /// [Alignment.start].
    ///
    /// Ties inside the traceback go the same way: a heard consonant that
    /// could land in two places at equal cost lands on the EARLIER one.
    /// Checking the match before the deletion did the opposite, and on a
    /// partial that ends in a repeated consonant — every hypothesis that
    /// stops mid-ayah is one — the last heard consonant landed on the last
    /// such consonant of the ayah: the ا of ذلك الكتا closed لا three words
    /// on, the head of الذين يؤمنون landed scattered across all of 2:4, and
    /// the word being spoken was judged as if the reciter had passed it.
    static func alignTo(_ expected: Scalars, _ heard: Scalars) -> Alignment {
        let dp = matrix(expected, heard)
        let end = freeEnd(dp, expected.count)
        return traceback(dp, expected, heard, end)
    }

    /// The Levenshtein matrix of [expected] (rows) against [heard] (columns).
    /// Row 0 stays at zero: a heard prefix is free, see [alignTo].
    static func matrix(_ expected: Scalars, _ heard: Scalars) -> [[Int]] {
        let n = expected.count
        let m = heard.count
        var dp = [[Int]](repeating: [Int](repeating: 0, count: m + 1), count: n + 1)
        if n == 0 { return dp }
        for i in 1...n { dp[i][0] = i }
        if m == 0 { return dp }
        for i in 1...n {
            let e = expected[i - 1]
            let prev = dp[i - 1]
            var row = dp[i]
            for j in 1...m {
                let sub = prev[j - 1] + (e == heard[j - 1] ? 0 : 1)
                let del = prev[j] + 1
                let ins = row[j - 1] + 1
                row[j] = min(sub, del, ins)
            }
            dp[i] = row
        }
        return dp
    }

    /// The cheapest point in the heard string for the expected one to end; ties to the earliest.
    static func freeEnd(_ dp: [[Int]], _ n: Int) -> Int {
        var end = 0
        let last = dp[n]
        for j in 1..<max(last.count, 1) where last[j] < last[end] { end = j }
        return end
    }

    /// Landings of [expected] on [heard] for an alignment that ends at [end] in [heard], and where it starts.
    static func traceback(_ dp: [[Int]], _ expected: Scalars, _ heard: Scalars, _ end: Int) -> Alignment {
        let n = expected.count
        var land = [Int](repeating: -1, count: n)
        var i = n
        var j = end
        while i > 0 && j > 0 {
            let e = expected[i - 1]
            if dp[i][j] == dp[i - 1][j] + 1 {
                i -= 1                                   // expected, not said
            } else if dp[i][j] == dp[i - 1][j - 1] + (e == heard[j - 1] ? 0 : 1) {
                land[i - 1] = j - 1; i -= 1; j -= 1
            } else {
                j -= 1                                   // said, not expected
            }
        }
        // Out of expected consonants at column j: what [heard] has before
        // it was never reached for. (Out of heard first: it starts at 0.)
        return Alignment(land: land, start: j, end: end)
    }

    /// Edit distance of [pattern] to its best-matching substring of [text]:
    /// free at both ends of [text], so a reciter's repeat of a few words is
    /// found wherever in the ayah those words sit. O(|pattern| x |text|), on
    /// skeletons of a run and an ayah or two.
    static func substringCost(_ pattern: Scalars, _ text: Scalars) -> Int {
        let n = pattern.count
        if n == 0 { return 0 }
        let m = text.count
        var prev = [Int](repeating: 0, count: m + 1)          // row i-1; row 0 is all zeros (free start)
        var row = [Int](repeating: 0, count: m + 1)
        for i in 1...n {
            row[0] = i
            let p = pattern[i - 1]
            if m > 0 {
                for j in 1...m {
                    let sub = prev[j - 1] + (p == text[j - 1] ? 0 : 1)
                    row[j] = min(sub, prev[j] + 1, row[j - 1] + 1)
                }
            }
            swap(&prev, &row)
        }
        return prev.min()!
    }

    /// Edit distance of [pattern] to the best-matching PREFIX of [text]:
    /// anchored at the start of both, free at the end of [text]. Whether a
    /// stretch is said again right after itself, the second time possibly
    /// running on into what follows.
    static func prefixCost(_ pattern: Scalars, _ text: Scalars) -> Int {
        // Two rolling rows of the full matrix: the repeat search calls this
        // dozens of times per skeleton position on every partial.
        let m = text.count
        var prev = Array(0...m)                           // row 0: anchored start, j deletions
        var row = [Int](repeating: 0, count: m + 1)
        if !pattern.isEmpty {
            for i in 1...pattern.count {
                row[0] = i
                let p = pattern[i - 1]
                if m > 0 {
                    for j in 1...m {
                        let sub = prev[j - 1] + (p == text[j - 1] ? 0 : 1)
                        row[j] = min(sub, prev[j] + 1, row[j - 1] + 1)
                    }
                }
                swap(&prev, &row)
            }
        }
        return prev.min()!
    }

    /// The stretch of [heard] from the skeleton position after [prevLast] up to
    /// the one before [end] (-1 for the end of the string). Runs to the char
    /// before that consonant, so the vowels and madd marks after the last one
    /// are included — they are what is graded.
    static func heardSlice(_ hSkel: Scalars, _ hIdx: [Int], _ heard: Scalars, _ prevLast: Int, _ end: Int) -> Scalars {
        let first = prevLast + 1
        if first >= hSkel.count { return [] }
        let start = hIdx[first]
        let stop = (end >= 0 && end < hSkel.count) ? hIdx[end] : heard.count
        if stop <= start { return [] }
        return heard.slice(min(start, heard.count), min(stop, heard.count))
    }

    static func compare(
        _ expected: Scalars,
        _ heard: Scalars,
        _ eSkel: Scalars,
        _ hSkel: Scalars,
        _ eIdx: [Int],
        _ hIdx: [Int],
        _ land: [Int],
        _ lo: Int,
        _ hi: Int
    ) -> Grade {
        var matched = 0
        var total = 0
        var harakat = false
        var madd = false
        var maddDropped = 0

        // Compare position by position, pairing each expected consonant with
        // the heard consonant the alignment matched it to. Comparing the two
        // word SLICES instead looks simpler and is wrong: a word's slice
        // boundary drifts by a symbol wherever speech merges it into its
        // neighbour (وَءِييَااكَ heard as ءِييَااكَ because the و fell into the
        // previous slice), and every one of those drifts read as a harakat
        // error. Pairing by consonant has no boundary to drift.
        for k in lo...hi {
            total += 1
            let h = k < land.count ? land[k] : -1
            if h < 0 || h >= hSkel.count {
                if LONG.contains(expected[eIdx[k]]) { maddDropped += 1 }
                continue
            }
            if eSkel[k] != hSkel[h] {
                // Another letter in this one's place is another word: تؤمنون for يؤمنون is
                // the commonest slip of memory there is, and one letter in six passed the
                // share test below as correct. A letter the model did not hear, heard as
                // its near twin, or was not sure of (it wrote the نَ of يتكلمونَ إلا as a ه
                // on a clean recording) is still left to that test.
                if !near(eSkel[k], hSkel[h]) && heard.at(hIdx[h] + 1) != TasmeePhonemeMatcher.UNSURE { return .wrong }
                continue
            }
            matched += 1
            let ev = vowelAfter(expected, eIdx[k])
            let hv = vowelAfter(heard, hIdx[h])
            // A wrong vowel is one that was heard. None heard is a stop on the word (ريبْ
            // for a breath: the table writes every word joined to the next), or a short
            // vowel the model let slip (the فَ of فَأَلهَمَها, read fast) — not a mistake to
            // report. Nor is the vowel that joins the ayah's last word to the next ayah,
            // where the table has the stop.
            let joined = ev == nil && k == hi && hi == eSkel.count - 1
            if hv != nil && ev != hv && !joined { harakat = true }
            if maddRun(expected, eIdx[k]) != maddRun(heard, hIdx[h]) { madd = true }
        }

        // A madd not said at all (مَلِكِ for مَاالِكِ) is a vowel cut short, not another word: in
        // Hafs that is a clear mistake whatever its length, unlike a madd held 2 counts for 4,
        // which stays MADD below. A word of only its madd and one letter (ما) would otherwise
        // fail the share test as WRONG.
        if maddDropped > 0 && matched + maddDropped == total { return .harakat }
        // A word whose consonants mostly did not land is a different word, and
        // its vowels are not worth reporting.
        if total > 0 && Double(matched) / Double(total) < 0.75 { return .wrong }
        if harakat || maddDropped > 0 { return .harakat }
        if madd { return .madd }
        return .correct
    }

    /// The long-vowel letters of the phoneme script: a madd, never a consonant (the hamza is ء).
    private static let LONG: Set<Unicode.Scalar> = ["\u{0627}", "\u{06E6}", "\u{06E5}"]

    /// Letters a phone mic and the model trade for each other without the reciter having said
    /// a different word: a letter and its heavy twin, and neighbours in the throat. And the ة,
    /// a ه when stopped on and a ت when joined to what follows.
    /// ponytail: a list by ear, not measured; replace with the model's own confusion counts
    /// once there are recordings of mistakes to take them from.
    private static let NEAR: Set<Scalars> = Set(
        ["سص", "تط", "دض", "ذظ", "ذز", "زظ", "ضظ", "ثس", "ثت", "كق", "هح", "حخ", "غخ", "اع", "هت"].map { $0.scalars }
    )

    private static func near(_ a: Unicode.Scalar, _ b: Unicode.Scalar) -> Bool { NEAR.contains([a, b]) || NEAR.contains([b, a]) }

    /// The short vowel written on the consonant at [at], or nil for a sukun.
    ///
    /// Steps over a repeat run first. The skeleton collapses gemination to a
    /// single position, so for رَببِ it points at the first ب while the kasra
    /// being graded sits on the second — reading the very next character found
    /// only another ب and reported every geminate as correctly vowelled.
    private static func vowelAfter(_ s: Scalars, _ at: Int) -> Unicode.Scalar? {
        guard let c0 = s.at(at) else { return nil }
        var i = at + 1
        while i < s.count && s[i] == c0 { i += 1 }
        while i < s.count {
            let c = s[i]
            if TasmeePhonemeMatcher.VOWELS.contains(c) { return c }
            if TasmeePhonemeMatcher.DROPPED.contains(c) { i += 1; continue }   // qalqalah sits before the vowel
            return nil
        }
        return nil
    }

    /// Length of the madd run starting at [at] — `اا` is 2, `ۦۦۦۦ` 4, `اااااا` 6,
    /// which is the harakat count the model transcribed for that elongation.
    private static func maddRun(_ s: Scalars, _ at: Int) -> Int {
        guard let c = s.at(at) else { return 0 }
        if c != "\u{0627}" && c != "\u{06E5}" && c != "\u{06E6}" { return 0 }
        var n = 0
        var i = at
        while i < s.count && s[i] == c { n += 1; i += 1 }
        return n
    }
}
