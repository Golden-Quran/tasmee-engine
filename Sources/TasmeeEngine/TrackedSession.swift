/// Position of a word across the ayah list of a session.
public struct WordRef: Equatable, Hashable, Sendable {
    public let ayahIdx: Int
    public let wordIdx: Int

    public init(_ ayahIdx: Int, _ wordIdx: Int) {
        self.ayahIdx = ayahIdx
        self.wordIdx = wordIdx
    }
}

/// A mutable working copy of a session's ayahs. The matchers write verdicts
/// and move the cursor through this; the app snapshots it into UI state
/// and, on finals, keeps it as the committed baseline.
public final class TrackedSession {

    private var ayahs: [TrackedAyah]

    public init(_ ayahs: [TrackedAyah]) {
        self.ayahs = ayahs
    }

    public var size: Int { ayahs.count }

    public subscript(ayahIdx: Int) -> TrackedAyah {
        get { ayahs[ayahIdx] }
        set { ayahs[ayahIdx] = newValue }
    }

    public func getOrNull(_ ayahIdx: Int) -> TrackedAyah? { ayahIdx >= 0 && ayahIdx < ayahs.count ? ayahs[ayahIdx] : nil }

    public func wordAt(_ ref: WordRef) -> TrackedWord { ayahs[ref.ayahIdx].words[ref.wordIdx] }

    /// Immutable snapshot for UI state / the committed baseline.
    public func snapshot() -> [TrackedAyah] { ayahs }

    public var allComplete: Bool { ayahs.allSatisfy { $0.isComplete } }

    /// Index of the first ayah still being recited, or -1 when all are done.
    public var firstIncompleteIndex: Int { ayahs.firstIndex { !$0.isComplete } ?? -1 }

    /// Position of the CURRENT cursor word, or nil when everything is judged.
    public func findCursor() -> WordRef? {
        for ai in ayahs.indices {
            let wi = ayahs[ai].cursorIndex
            if wi >= 0 { return WordRef(ai, wi) }
        }
        return nil
    }

    /// The ayah the reciter is on. The CURRENT word is the truth. When no ayah
    /// carries one, fall back to the first unjudged ayah — NOT to the end of
    /// the list: a lane that has just closed an ayah without seeding the next
    /// cursor would otherwise flash the counter to 7/7, fill the progress bar
    /// and jump the highlight to the last verse for one hypothesis, then snap
    /// back.
    public func currentAyahIndex() -> Int {
        if let c = findCursor() { return c.ayahIdx }
        if firstIncompleteIndex >= 0 { return firstIncompleteIndex }
        return ayahs.count - 1
    }

    /// Mark the word at [ref] in place.
    public func mark(_ ref: WordRef, spokenText: String, status: WordMatchStatus) {
        ayahs[ref.ayahIdx].words[ref.wordIdx].spokenText = spokenText
        ayahs[ref.ayahIdx].words[ref.wordIdx].status = status
        ayahs[ref.ayahIdx].words[ref.wordIdx].reason = .none
    }

    /// Pass over the word at [ref] ungraded: it was never heard. See [TrackedWord.excluded].
    public func exclude(_ ref: WordRef) {
        ayahs[ref.ayahIdx].words[ref.wordIdx].spokenText = ""
        ayahs[ref.ayahIdx].words[ref.wordIdx].status = .correct
        ayahs[ref.ayahIdx].words[ref.wordIdx].reason = .none
        ayahs[ref.ayahIdx].words[ref.wordIdx].excluded = true
    }

    /// Move the cursor to the word after [ref] within its ayah, or — when
    /// that was the ayah's last word — close the ayah and seed the cursor on
    /// the first word of the next one.
    public func advanceCursorAfter(_ ref: WordRef) {
        let nextIdx = ref.wordIdx + 1
        if nextIdx < ayahs[ref.ayahIdx].words.count {
            ayahs[ref.ayahIdx].words[nextIdx].status = .current
        } else {
            ayahs[ref.ayahIdx].isComplete = true
            seedCursor(ref.ayahIdx + 1)
        }
    }

    /// Place the cursor on the first word of [ayahIdx], if that ayah exists
    /// and its first word is still [WordMatchStatus.pending].
    ///
    /// Closing an ayah must hand the cursor to the next one: an ayah list with
    /// no CURRENT word reads downstream as "nothing is being recited", which
    /// is what made the verse counter jump to the end of the sura between
    /// verses.
    public func seedCursor(_ ayahIdx: Int) {
        guard let first = getOrNull(ayahIdx)?.words.first else { return }
        if first.status == .pending { ayahs[ayahIdx].words[0].status = .current }
    }

    /// Flag fully-judged ayahs in [fromAyah, toAyah) complete after a cross-ayah jump.
    public func completeCrossedAyahs(_ fromAyah: Int, _ toAyah: Int) {
        for a in stride(from: fromAyah, to: min(toAyah, ayahs.count), by: 1) {
            if !ayahs[a].isComplete && ayahs[a].firstUnjudgedIndex < 0 { ayahs[a].isComplete = true }
        }
    }

    /// Up to [span] judged word positions immediately before [cursor], nearest first.
    public func refsBefore(_ cursor: WordRef, _ span: Int) -> [WordRef] {
        var refs = [WordRef]()
        var ai = cursor.ayahIdx
        var wi = cursor.wordIdx - 1
        while refs.count < span && ai >= 0 {
            if wi >= 0 {
                refs.append(WordRef(ai, wi)); wi -= 1
            } else {
                ai -= 1
                if ai >= 0 { wi = ayahs[ai].words.count - 1 }
            }
        }
        return refs
    }

    /// Up to [span] word positions following [ref], crossing into subsequent
    /// ayahs. A small span only reaches the next ayah when the cursor sits on
    /// the last words of the current one — the exact verse-boundary window
    /// where recognizers drop or merge words.
    public func refsAfter(_ ref: WordRef, _ span: Int) -> [WordRef] {
        var refs = [WordRef]()
        var ai = ref.ayahIdx
        var wi = ref.wordIdx + 1
        while refs.count < span && ai < ayahs.count {
            if wi < ayahs[ai].words.count {
                refs.append(WordRef(ai, wi)); wi += 1
            } else {
                ai += 1
                wi = 0
            }
        }
        return refs
    }

    /// [ref] itself followed by up to [span] words after it.
    public func window(_ ref: WordRef, _ span: Int) -> [WordRef] { [ref] + refsAfter(ref, span) }

    /// The ayahs [fromAyah]...[toAyah] of [sura], one word per mushaf word of the span table,
    /// cursor on the very first word; empty when the table cannot be read. [text] gives a
    /// word's mushaf text (ayah number, word index) for an app that shows it; the grader
    /// never reads it.
    public static func of(
        sura: Int,
        from fromAyah: Int,
        to toAyah: Int,
        text: (_ ayah: Int, _ word: Int) -> String = { _, _ in "" }
    ) -> TrackedSession {
        guard let table = TasmeePhonemeSpans.load() else { return TrackedSession([]) }
        return TrackedSession(ayahs(sura: sura, from: fromAyah, to: toAyah, text: text) { table["\(sura):\($0)"] })
    }

    /// [of] over any span lookup (a test's table, an app's own copy).
    public static func ayahs(
        sura: Int,
        from fromAyah: Int,
        to toAyah: Int,
        text: (_ ayah: Int, _ word: Int) -> String = { _, _ in "" },
        spans: (_ ayah: Int) -> TasmeePhonemeSpans.Ayah?
    ) -> [TrackedAyah] {
        var out = [TrackedAyah]()
        for a in stride(from: fromAyah, through: toAyah, by: 1) {
            guard let words = spans(a)?.cuts.count else { continue }
            out.append(TrackedAyah(ayahNumber: a, words: (0..<words).map { TrackedWord(text(a, $0)) }))
        }
        if !out.isEmpty && !out[0].words.isEmpty { out[0].words[0].status = .current }
        return out
    }
}
