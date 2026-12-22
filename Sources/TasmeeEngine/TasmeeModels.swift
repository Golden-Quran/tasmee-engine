import Foundation
import os

/// Library-wide switches.
public enum Tasmee {
    /// Log every graded segment and every dropped one (os.Logger, category "Tasmee"). Off by default;
    /// the grade lines are machine-readable ("grades <sura>:<ayah> cursor=<n> <G,G,G>").
    public static var debugLogging: Bool {
        get { lock.withLock { _debugLogging } }
        set { lock.withLock { _debugLogging = newValue } }
    }
    private static var _debugLogging = false
    private static let lock = NSLock()

    static func logger(_ category: String) -> Logger { Logger(subsystem: "org.goldenquran.tasmee", category: category) }
}

/// Where a word stands in a session.
public enum WordMatchStatus: String, Sendable {
    /// Not reached yet.
    case pending = "PENDING"
    /// The next word expected: where the cursor is.
    case current = "CURRENT"
    /// Said right.
    case correct = "CORRECT"
    /// The right word with a wrong short vowel, a madd not said at all, a muttasil or lazim
    /// madd held no longer than a natural one, or a doubled noon or meem or a hidden noon said with no ghunnah.
    /// A mistake.
    case harakat = "HARAKAT"
    /// Something else was said, or the word was left out.
    case wrong = "WRONG"

    /// Not yet given a verdict: still ahead of, or under, the cursor.
    public var isUnjudged: Bool { self == .pending || self == .current }
}

/// Why a word is [WordMatchStatus.harakat]. What was heard shows only the first of them.
public enum MistakeReason: Int, Sendable {
    /// The word is not HARAKAT.
    case none
    /// A wrong short vowel: [TrackedWord.spokenText] has it.
    case vowel
    /// A madd not said at all, or a muttasil or lazim madd held no longer than a natural one.
    case madd
    /// A doubled noon or meem, or a hidden noon (ikhfa), said with no ghunnah.
    case ghunnah
    /// A stop on ق ط ب ج د said with no qalqalah: no release after the letter.
    case qalqalah
}

public struct TrackedWord: Equatable, Sendable {
    /// The word as the app shows it (mushaf text). The grader never reads it.
    public var text: String
    /// What was heard instead, in readable Arabic, when the verdict is not CORRECT.
    public var spokenText: String
    public var status: WordMatchStatus
    /// Before where a session started, mid-ayah. Carried as CORRECT so the grader passes over
    /// it, but an app should neither draw it as recited nor count it in a score.
    public var excluded: Bool
    /// Why the word is HARAKAT; none for every other status.
    public var reason: MistakeReason

    public init(_ text: String = "", spokenText: String = "", status: WordMatchStatus = .pending, excluded: Bool = false,
                reason: MistakeReason = .none) {
        self.text = text
        self.spokenText = spokenText
        self.status = status
        self.excluded = excluded
        self.reason = reason
    }
}

public struct TrackedAyah: Equatable, Sendable {
    public var ayahNumber: Int
    public var words: [TrackedWord]
    public var isComplete: Bool

    public init(ayahNumber: Int, words: [TrackedWord], isComplete: Bool = false) {
        self.ayahNumber = ayahNumber
        self.words = words
        self.isComplete = isComplete
    }

    /// Index of the CURRENT word, or -1 when this ayah does not hold the cursor.
    public var cursorIndex: Int { words.firstIndex { $0.status == .current } ?? -1 }

    /// Index of the first word without a verdict, or -1 when every word has one.
    public var firstUnjudgedIndex: Int { words.firstIndex { $0.status.isUnjudged } ?? -1 }
}

// MARK: - Scalar strings
//
// All phoneme work is on Unicode scalars, never Characters: Swift glues a combining haraka onto
// the letter before it, so a Character compare would call every wrong vowel right. The span
// table's cut offsets are scalar offsets too (Kotlin's String indices; the text is all BMP).

typealias Scalars = [Unicode.Scalar]

extension String {
    var scalars: Scalars { Array(unicodeScalars) }
}

extension Array where Element == Unicode.Scalar {
    var string: String {
        var view = String.UnicodeScalarView()
        view.append(contentsOf: self)
        return String(view)
    }

    /// The scalars at [from, to), clamped like Kotlin's coerceAtMost callers do.
    func slice(_ from: Int, _ to: Int) -> Scalars { from < to ? Array(self[from..<to]) : [] }

    func slice(from: Int) -> Scalars { from < count ? Array(self[from...]) : [] }

    func at(_ i: Int) -> Unicode.Scalar? { i >= 0 && i < count ? self[i] : nil }
}

extension Unicode.Scalar {
    var isWhitespace: Bool { properties.isWhitespace }
}

// MARK: - Code points, as the C library takes them (c/include/tasmee.h)

extension String {
    var codePoints: [UInt32] { unicodeScalars.map(\.value) }

    init(codePoints p: UnsafePointer<UInt32>?, _ n: Int) {
        var view = String.UnicodeScalarView()
        if let p { for i in 0..<Swift.max(n, 0) { view.append(Unicode.Scalar(p[i]) ?? "\u{FFFD}") } }
        self.init(view)
    }
}

/// [s] without whitespace.
func withoutWhitespace(_ s: String) -> Scalars { s.unicodeScalars.filter { !$0.isWhitespace } }
