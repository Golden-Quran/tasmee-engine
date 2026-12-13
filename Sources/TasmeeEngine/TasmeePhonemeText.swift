/// Turns a phoneme string (the span table's script) back into Arabic a reciter can read.
///
/// The model's alphabet is phonetic: madd is written as a run of the long
/// vowel (`لَااهِ`), gemination as a repeated consonant (`رَببِ`), long u/i as a
/// small waw/yeh (`مِۦۦۦۦن`), and every wasl or hamza as `ء`. Shown raw in the
/// error card it read as garbage — and the small marks are not even in the
/// mushaf page font. This is a best-effort orthography, not a spelling: it
/// keeps the short vowels, because a wrong one is often the whole report.
public enum TasmeePhonemeText {
    private static let FATHA: Unicode.Scalar = "\u{064E}"
    private static let DAMMA: Unicode.Scalar = "\u{064F}"
    private static let KASRA: Unicode.Scalar = "\u{0650}"
    private static let SHADDA: Unicode.Scalar = "\u{0651}"

    /// Tajweed-only marks with no letter of their own.
    private static let DROPPED: Set<Unicode.Scalar> = ["\u{0687}", "\u{06EA}", "\u{06DC}", "\u{0640}", "\u{0619}"]

    /// Sun letters: `ءَ` + a geminated one is the assimilated article.
    private static let SUN: Set<Unicode.Scalar> = [
        "\u{062A}", "\u{062B}", "\u{062F}", "\u{0630}", "\u{0631}", "\u{0632}", "\u{0633}",
        "\u{0634}", "\u{0635}", "\u{0636}", "\u{0637}", "\u{0638}", "\u{0644}",
    ]

    private static let VOWELS: Set<Unicode.Scalar> = [FATHA, DAMMA, KASRA]

    public static func readable(_ phonemes: String) -> String {
        let s: Scalars = phonemes.unicodeScalars.filter { !DROPPED.contains($0) }.map {
            switch $0 {
            case "\u{06BA}", "\u{06FE}": return "\u{0646}"
            case "\u{0672}": return "\u{0627}"
            default: return $0
            }
        }
        if s.isEmpty { return "" }

        var out = Scalars()
        out.reserveCapacity(s.count)
        var i = 0
        // Word-initial hamza: the article, or a real hamza carried by the vowel.
        if s[0] == "\u{0621}" && s.count > 1 && VOWELS.contains(s[1]) {
            let after = s.at(2)
            let third = s.at(3)
            let geminate = after != nil && third == after
            if s[1] == FATHA && after == "\u{0644}" && !(third.map { VOWELS.contains($0) } ?? false) {
                out.append("\u{0627}"); i = 2
            } else if s[1] == FATHA && geminate && SUN.contains(after!) {
                out.append(contentsOf: ["\u{0627}", "\u{0644}"]); i = 2
            } else {
                out.append(s[1] == KASRA ? "\u{0625}" : "\u{0623}")
                out.append(s[1])
                i = 2
            }
        }
        while i < s.count {
            let c = s[i]
            var run = 1
            while i + run < s.count && s[i + run] == c { run += 1 }
            if c == "\u{0627}" || c == "\u{06E5}" || c == "\u{06E6}" {
                out.append(c == "\u{06E5}" ? "\u{0648}" : c == "\u{06E6}" ? "\u{064A}" : "\u{0627}")
            } else if run >= 2 && !VOWELS.contains(c) {
                out.append(c); out.append(SHADDA)
            } else {
                for _ in 0..<run { out.append(c) }
            }
            i += run
        }
        return out.string
    }
}
