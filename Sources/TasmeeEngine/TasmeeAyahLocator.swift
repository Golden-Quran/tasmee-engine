import Foundation

/// Finds where in the Quran a reciter is from the phonemes heard so far, so a
/// Tasmee session can start without the sura and ayah being picked first.
///
/// The whole mushaf is one consonant skeleton (the same reduction
/// [TasmeePhonemeMatcher] aligns on — vowels and madd length are exactly what
/// a reciter gets wrong, so they must not decide where they are), and the
/// heard skeleton is aligned against it with free ends on the mushaf side:
/// the reciter may start anywhere and run across ayah boundaries.
///
/// A place is only reported once it is unambiguous. Quran text repeats itself
/// — فبأي آلاء ربكما تكذبان is 31 ayat, الحمد لله رب العالمين opens six — so
/// the best landing must be both close (few edits for its length) and clearly
/// better than the best landing anywhere else. Until then the caller keeps
/// listening and asks again with more phonemes; offline, over every ayah,
/// that settles after four or five words on average and never on noise.
///
/// Pure: built from the span table rows, with a convenience loader for the bundled table.
public final class TasmeeAyahLocator {

    /// One ayah's span-table row: phoneme string and word cut offsets.
    public struct Row: Sendable {
        public let sura: Int
        public let ayah: Int
        public let phonemes: String
        public let cuts: [Int]

        public init(_ sura: Int, _ ayah: Int, _ phonemes: String, _ cuts: [Int]) {
            self.sura = sura
            self.ayah = ayah
            self.phonemes = phonemes
            self.cuts = cuts
        }
    }

    /// Where the recitation started: [word] of [sura]:[ayah] (0-based), and the
    /// index (in Unicode scalars) in the whitespace-free heard string at which that
    /// recitation begins — everything before it was an opening (isti'adha, basmala) or
    /// noise and must not be graded against the ayah.
    public struct Hit: Equatable, Sendable {
        public let sura: Int
        public let ayah: Int
        public let word: Int
        public let heardStart: Int

        public init(_ sura: Int, _ ayah: Int, _ word: Int, _ heardStart: Int) {
            self.sura = sura
            self.ayah = ayah
            self.word = word
            self.heardStart = heardStart
        }
    }

    public enum Result: Equatable, Sendable {
        case found(Hit)
        /// Not enough heard yet to tell; ask again with more.
        case listening
        /// What was heard fits the mushaf closely, but in more than one place
        /// (الحمد لله رب العالمين opens six ayat); more will settle it. The
        /// reciter should be told to go on rather than wait.
        case ambiguous
        /// Heard as much as is ever searched and still ambiguous or unmatched.
        case gaveUp
    }

    private let text: Scalars
    private let rowOf: [Int32]
    private let wordOf: [Int16]
    private let keys: [Row]
    private let lock = NSLock()

    public init(_ rows: [Row]) {
        var t = Scalars()
        var r = [Int32]()
        var w = [Int16]()
        for (ri, row) in rows.enumerated() {
            let (skel, idx) = TasmeePhonemeMatcher.skeleton(row.phonemes)
            var word = 0
            for k in skel.indices {
                while word < row.cuts.count - 1 && idx[k] >= row.cuts[word] { word += 1 }
                t.append(skel[k])
                r.append(Int32(ri))
                w.append(Int16(word))
            }
        }
        text = t
        rowOf = r
        wordOf = w
        keys = rows
    }

    /// Skeleton length of the whole mushaf; for logs and tests.
    public var size: Int { text.count }

    /*
     * The last DP row of the previous search and the pattern it was for.
     * DP rows run over the pattern, and a reciter's heard text only grows,
     * so the next search usually starts from this row and pays only for the
     * letters added since — not for the whole pattern again over 300k
     * mushaf positions. Two row buffers are reused rather than allocating
     * 1.2 MB pairs per partial. Guarded by [locate]'s lock.
     */
    private var cachedPattern = Scalars()
    private var cachedRow: [Int]?
    private var spareRow: [Int]?
    private var tailRow: [Int]?
    private var tailSpare: [Int]?

    /// Search with everything heard so far ([heard], whitespace ignored).
    /// Cost is linear in the mushaf times the heard skeleton, capped at
    /// [MAX_PATTERN], plus [TAIL] once the head has not settled it — run it
    /// off the main thread.
    public func locate(_ heard: String) -> Result {
        lock.lock()
        defer { lock.unlock() }
        let flat = withoutWhitespace(heard)
        let (hSkel, hIdx) = TasmeePhonemeMatcher.skeleton(flat)
        let opening = stripOpenings(hSkel)
        if opening.start < 0 { return .listening }
        let content = hSkel.slice(from: opening.start)
        if content.count < Self.MIN_PATTERN { return .listening }

        // From the head of what was heard: the common case, and cheap — the
        // heard text only grows, so the search resumes from the last row.
        let head = Array(content.prefix(Self.MAX_PATTERN))
        let headFit = fit(head, search(head))
        if headFit.found { return found(headFit, head, opening, hIdx, 0) }

        // The head may be what the mic caught before the recitation — a
        // word to someone, a cough, a false start — which no stretch of the
        // mushaf matches, so it sinks every alignment that has to include
        // it. Search the most recent stretch on its own as well.
        var ambiguous = headFit.close
        if content.count > Self.TAIL {
            let tail = content.slice(from: content.count - Self.TAIL)
            let tailFit = fit(tail, searchOnce(tail))
            if tailFit.found {
                // The tail says where the reciter is; where they started may
                // be further back than its window. Trace the start over the
                // longest stretch searched — the noise in front of it is what
                // alignStart is built to skip.
                let offset = max(0, content.count - Self.MAX_PATTERN)
                return found(tailFit, content.slice(from: offset), opening, hIdx, offset)
            }
            ambiguous = tailFit.close
        }
        if ambiguous { return .ambiguous }
        if content.count >= Self.MAX_PATTERN { return .gaveUp }
        return .listening
    }

    /// The best landing of a pattern of length [m] and whether it is [close] and [found] (close and unique).
    private struct Fit {
        let m: Int
        let best: Int
        let close: Bool
        let found: Bool
    }

    private func fit(_ pattern: Scalars, _ last: [Int]) -> Fit {
        let m = pattern.count
        var best = 1
        for j in stride(from: 2, through: text.count, by: 1) where last[j] < last[best] { best = j }
        let d1 = last[best]
        var d2 = Int.max
        for j in stride(from: 1, through: text.count, by: 1) {
            if j > best - m && j < best + m { continue }
            if last[j] < d2 { d2 = last[j] }
        }
        let close = Double(d1) <= Double(m) * Self.MAX_EDIT_RATIO
        let unique = d2 - d1 >= max(Self.MIN_MARGIN, Int((Double(m) * Self.MARGIN_RATIO + 0.5).rounded(.down)))
        return Fit(m: m, best: best, close: close, found: close && unique)
    }

    /// The hit for the landing of [fit], traced back over [pattern] — the
    /// heard skeleton from [offset] characters after the end of the opening.
    private func found(_ fit: Fit, _ pattern: Scalars, _ opening: Opening, _ hIdx: [Int], _ offset: Int) -> Result {
        let (start, patternStart) = alignStart(pattern, fit.best)
        var row = keys[Int(rowOf[start])]
        let word = Int(wordOf[start])
        var heardStart = hIdx[opening.start + offset + patternStart]
        // Al-Fatiha's first ayah IS the basmala: having stripped it as an
        // opening, give it back when the recitation goes on into 1:2.
        if offset == 0 && opening.basmalaAt >= 0 && row.sura == 1 && row.ayah == 2 && word == 0 {
            row = keys.first { $0.sura == 1 && $0.ayah == 1 }!
            heardStart = hIdx[opening.basmalaAt]
        }
        return .found(Hit(row.sura, row.ayah, word, heardStart))
    }

    /// [search] for a pattern that is not an extension of the cached one,
    /// leaving the cache alone so the head search keeps resuming. Uses its
    /// own buffers, kept like the cache's.
    private func searchOnce(_ pattern: Scalars) -> [Int] {
        let n = text.count
        var prev = tailRow ?? [Int](repeating: 0, count: n + 1)
        var cur = tailSpare ?? [Int](repeating: 0, count: n + 1)
        tailRow = nil
        tailSpare = nil
        for j in prev.indices { prev[j] = 0 }
        for i in stride(from: 1, through: pattern.count, by: 1) {
            step(pattern[i - 1], i, prev, &cur)
            swap(&prev, &cur)
        }
        tailRow = prev
        tailSpare = cur
        return prev
    }

    /// One DP row: [cur] from [prev] for pattern char [c] at row [i].
    private func step(_ c: Unicode.Scalar, _ i: Int, _ prev: [Int], _ cur: inout [Int]) {
        text.withUnsafeBufferPointer { t in
            prev.withUnsafeBufferPointer { p in
                cur.withUnsafeMutableBufferPointer { out in
                    out[0] = i
                    var left = i
                    for j in stride(from: 1, through: t.count, by: 1) {
                        var v = p[j - 1] + (t[j - 1] == c ? 0 : 1)
                        let up = p[j] + 1
                        if up < v { v = up }
                        if left + 1 < v { v = left + 1 }
                        out[j] = v
                        left = v
                    }
                }
            }
        }
    }

    /// Semi-global edit distance: [pattern] in full against any stretch of the
    /// mushaf. Returns the last DP row — entry j is the cost of the best
    /// alignment ending just before mushaf position j.
    private func search(_ pattern: Scalars) -> [Int] {
        let n = text.count
        let cached = cachedRow
        let resume = cached != nil && pattern.starts(with: cachedPattern)
        var prev = cached ?? [Int](repeating: 0, count: n + 1)
        cachedRow = nil
        if !resume { for j in prev.indices { prev[j] = 0 } }          // row 0: free start anywhere
        let from = resume ? cachedPattern.count : 0
        var cur = spareRow ?? [Int](repeating: 0, count: n + 1)
        spareRow = nil
        for i in stride(from: from + 1, through: pattern.count, by: 1) {
            step(pattern[i - 1], i, prev, &cur)
            swap(&prev, &cur)
        }
        cachedPattern = pattern
        cachedRow = prev
        spareRow = cur
        return prev
    }

    /// Where the recitation in the best alignment ending at [end] begins, as
    /// (mushaf position, pattern index): a small traceback over a window just
    /// wide enough for [pattern].
    ///
    /// Not simply where the alignment begins. Whatever the mic caught before
    /// the reciter started — a cough, a word to someone, room noise the model
    /// turned into consonants — is at the head of the pattern, and the
    /// alignment lays it over the mushaf just before the real start as
    /// readily as it leaves it unaligned: on the emulator eight such
    /// consonants put an 18:10 start on the last word of 18:9. So the start is
    /// the first landing that opens an unbroken run of [RUN] exact matches,
    /// and the heard text before it is dropped with it — then moved to a word
    /// boundary ([toWordStart]).
    private func alignStart(_ pattern: Scalars, _ end: Int) -> (Int, Int) {
        let m = pattern.count
        let from = max(0, end - 2 * m - 4)
        let w = end - from
        var dp = [[Int]](repeating: [Int](repeating: 0, count: w + 1), count: m + 1)
        for i in stride(from: 1, through: m, by: 1) { dp[i][0] = i }
        for i in stride(from: 1, through: m, by: 1) {
            let c = pattern[i - 1]
            for j in stride(from: 1, through: w, by: 1) {
                var v = dp[i - 1][j - 1] + (text[from + j - 1] == c ? 0 : 1)
                if dp[i - 1][j] + 1 < v { v = dp[i - 1][j] + 1 }
                if dp[i][j - 1] + 1 < v { v = dp[i][j - 1] + 1 }
                dp[i][j] = v
            }
        }
        // Diagonal landings, back to front: pattern index, mushaf index, exact.
        var landings = [Landing]()
        var i = m
        var j = w
        while i > 0 && j > 0 {
            let exact = text[from + j - 1] == pattern[i - 1]
            let sub = dp[i - 1][j - 1] + (exact ? 0 : 1)
            if dp[i][j] == sub {
                landings.append(Landing(p: i - 1, x: from + j - 1, exact: exact)); i -= 1; j -= 1
            } else if dp[i][j] == dp[i - 1][j] + 1 {
                i -= 1
            } else {
                j -= 1
            }
        }
        landings.reverse()
        if landings.isEmpty { return (min(max(end - 1, 0), text.count - 1), 0) }
        let run = landings.indices.first { k in
            k + Self.RUN <= landings.count && (k..<(k + Self.RUN)).allSatisfy { t in
                let l = landings[t]
                return l.exact && (t == k || (l.p == landings[t - 1].p + 1 && l.x == landings[t - 1].x + 1))
            }
        } ?? 0
        let l = landings[toWordStart(landings, run)]
        return (l.x, l.p)
    }

    private struct Landing {
        let p: Int
        let x: Int
        let exact: Bool
    }

    /// A reciter starts on a word, so a start inside one is moved to the
    /// nearer word boundary the alignment passes through. Back, when the
    /// word's first letters were misheard and the exact run only began a
    /// letter or two in. Forward, when the run opens in the last letter or
    /// two of a word: a stray consonant that happened to equal the end of
    /// the word before — most often the previous ayah's last word.
    private func toWordStart(_ landings: [Landing], _ run: Int) -> Int {
        let x0 = landings[run].x
        if wordStart(x0) { return run }
        var ws = x0
        while !wordStart(ws) { ws -= 1 }
        var next = x0 + 1
        while next < text.count && !wordStart(next) { next += 1 }
        let back = stride(from: run - 1, through: 0, by: -1).first { landings[$0].x == ws }
        let fwd = stride(from: run + 1, to: landings.count, by: 1).first { landings[$0].x == next }
        let backBy = x0 - ws
        let fwdBy = next - x0
        // At the end of an ayah a tie goes forward: a recitation starts on
        // an ayah far more often than on its last word.
        let forwardFirst = fwdBy < backBy || (fwdBy == backBy && next < text.count && rowOf[next] != rowOf[x0])
        if let fwd, fwdBy <= Self.SNAP && (forwardFirst || back == nil) { return fwd }
        if let back, backBy <= Self.SNAP { return back }
        return run
    }

    private func wordStart(_ x: Int) -> Bool {
        x == 0 || rowOf[x] != rowOf[x - 1] || wordOf[x] != wordOf[x - 1]
    }

    /// [start] is the heard-skeleton index where the recitation proper begins,
    /// or -1 while the heard text is still inside an opening and the search
    /// would only be fed the isti'adha. [basmalaAt] is where a stripped
    /// basmala began, -1 if none was.
    private struct Opening {
        let start: Int
        let basmalaAt: Int
    }

    private lazy var openings: [Scalars] = [
        TasmeePhonemeMatcher.skeleton(Self.ISTIADHA).skel,
        keys.first { $0.sura == 1 && $0.ayah == 1 }.map { TasmeePhonemeMatcher.skeleton($0.phonemes).skel } ?? [],
    ]

    private func stripOpenings(_ h: Scalars) -> Opening {
        var pos = 0
        var basmalaAt = -1
        let all = openings
        for (k, opening) in all.enumerated() {
            if opening.isEmpty { continue }
            let rest = h.slice(from: pos)
            if rest.isEmpty { return Opening(start: -1, basmalaAt: -1) }
            let (full, end, partial) = prefixAlign(opening, rest)
            if Double(full) <= Double(opening.count) * Self.OPENING_EDIT_RATIO {
                if k == all.count - 1 { basmalaAt = pos }
                pos += end
                continue
            }
            // Still saying it: wait rather than search a half opening.
            if rest.count < opening.count && Double(partial) <= max(1.0, Double(rest.count) * Self.OPENING_EDIT_RATIO) {
                return Opening(start: -1, basmalaAt: -1)
            }
        }
        return Opening(start: pos, basmalaAt: basmalaAt)
    }

    /// [opening] aligned against the head of [h]: the cost of the whole
    /// opening and where in [h] it ends, and the cost of [h] read as the
    /// start of the opening.
    private func prefixAlign(_ opening: Scalars, _ h: Scalars) -> (Int, Int, Int) {
        let n = opening.count
        let m = h.count
        var dp = (0...n).map { i in (0...m).map { j in i == 0 ? j : (j == 0 ? i : 0) } }
        for i in stride(from: 1, through: n, by: 1) {
            for j in stride(from: 1, through: m, by: 1) {
                dp[i][j] = min(
                    dp[i - 1][j - 1] + (opening[i - 1] == h[j - 1] ? 0 : 1),
                    dp[i - 1][j] + 1,
                    dp[i][j - 1] + 1
                )
            }
        }
        var end = 0
        for j in stride(from: 1, through: m, by: 1) where dp[n][j] < dp[n][end] { end = j }
        var partial = Int.max
        for i in 0...n where dp[i][m] < partial { partial = dp[i][m] }
        return (dp[n][end], end, partial)
    }

    /// Heard consonants before the first search; fewer match half the mushaf.
    public static let MIN_PATTERN = 10

    /// Longest heard skeleton searched; past it, an ambiguity is given up on.
    public static let MAX_PATTERN = 96

    /// The most recent stretch searched on its own when the head does not
    /// fit: about eight words, which places all but repeated ayat, and
    /// short enough that a few words of chatter before the recitation
    /// have left it after a couple of seconds.
    public static let TAIL = 32

    private static let MAX_EDIT_RATIO = 0.2
    private static let MARGIN_RATIO = 0.2
    private static let MIN_MARGIN = 3
    private static let OPENING_EDIT_RATIO = 0.3

    /// A start opens this many exact landings back to back, on both sides.
    /// Noise does land a consonant or two (the حد of a stray حمدن on
    /// أحد), but with gaps between them.
    private static let RUN = 4

    /// How far a start inside a word may be moved to reach the word's boundary.
    private static let SNAP = 2

    /// أعوذ بالله من الشيطان الرجيم, in the model's phonetic script (113:1 + 16:98).
    static let ISTIADHA = "ءَعُۥۥذُبِللَااهِمِنَششَيطَاانِررَجِۦۦۦۦم"

    private static let cacheLock = NSLock()
    private static var cached: TasmeeAyahLocator?

    /// The locator over the bundled span table, built once (a few
    /// hundred ms on a mid phone, off the main thread). Nil when the
    /// table cannot be read.
    public static func get() -> TasmeeAyahLocator? {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        if let cached { return cached }
        guard let table = TasmeePhonemeSpans.load() else { return nil }
        var rows = [Row]()
        rows.reserveCapacity(table.count)
        for sura in 1...114 {
            var ayah = 1
            while let a = table["\(sura):\(ayah)"] {
                rows.append(Row(sura, ayah, a.phonemes, a.cuts))
                ayah += 1
            }
        }
        let locator = TasmeeAyahLocator(rows)
        cached = locator
        return locator
    }
}
