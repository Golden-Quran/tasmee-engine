import CTasmee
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

    /// The search itself (c/src/tsm_locator.c): the whole mushaf as one consonant skeleton,
    /// and the last search's rows, since a reciter's heard text only grows. Guarded by [lock].
    private let locator: OpaquePointer
    private let lock = NSLock()

    public init(_ rows: [Row]) {
        // One block of code points and one of cuts, so every row's pointers hold for the call.
        var phonemes = [UInt32](), cuts = [Int32]()
        var at = [(p: Int, n: Int, c: Int, nc: Int)]()
        for row in rows {
            let p = row.phonemes.codePoints
            at.append((phonemes.count, p.count, cuts.count, row.cuts.count))
            phonemes += p
            cuts += row.cuts.map { Int32(clamping: $0) }
        }
        locator = phonemes.withUnsafeBufferPointer { p in
            cuts.withUnsafeBufferPointer { c in
                let native = rows.indices.map { i in
                    tsm_locator_row(sura: Int32(rows[i].sura), ayah: Int32(rows[i].ayah),
                                    phonemes: p.baseAddress.map { $0 + at[i].p }, n: Int32(at[i].n),
                                    cuts: c.baseAddress.map { $0 + at[i].c }, n_cuts: Int32(at[i].nc))
                }
                return tsm_locator_new(native, Int32(native.count))
            }
        }
    }

    deinit { tsm_locator_free(locator) }

    /// Skeleton length of the whole mushaf.
    public var size: Int { Int(tsm_locator_size(locator)) }

    /// Search with everything heard so far ([heard], whitespace ignored).
    /// Cost is linear in the mushaf times the heard skeleton, capped at
    /// [MAX_PATTERN], plus [TAIL] once the head has not settled it — run it
    /// off the main thread.
    public func locate(_ heard: String) -> Result {
        lock.lock()
        defer { lock.unlock() }
        let h = heard.codePoints
        let r = tsm_locator_locate(locator, h, Int32(h.count))
        switch r.kind {
        case TSM_LOCATE_FOUND: return .found(Hit(Int(r.sura), Int(r.ayah), Int(r.word), Int(r.heard_start)))
        case TSM_LOCATE_AMBIGUOUS: return .ambiguous
        case TSM_LOCATE_GAVE_UP: return .gaveUp
        default: return .listening
        }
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
