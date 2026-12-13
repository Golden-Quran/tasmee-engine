/// The model's tokens written in the phoneme script of the span table, so the lane, locator and
/// matcher grade them as they are. The table itself (resources tasmee/word_spans.json) is our
/// phonemizer's text through the same rules: tools/build_tables.py, `convert`.
/// Keep both in step (TasmeeScriptTest checks every ayah).
///
/// Madd classes become runs of the long letter (free and muttasil 4, lazim 6): the lane reports
/// madd length as information only. Shadda doubles the consonant; ghunnah is not written.
enum TasmeeScript {
    private static let FATHA: Unicode.Scalar = "\u{064E}"
    private static let KASRA: Unicode.Scalar = "\u{0650}"
    private static let DAMMA: Unicode.Scalar = "\u{064F}"

    private static func vowel(_ v: Unicode.Scalar) -> Unicode.Scalar { v == "a" ? FATHA : v == "i" ? KASRA : DAMMA }
    private static func long(_ v: Unicode.Scalar) -> Unicode.Scalar { v == "a" ? "\u{0627}" : v == "i" ? "\u{06E6}" : "\u{06E5}" }

    /// The tokens (one character each) as one string in the span table's script.
    static func convert(_ tokens: String) -> String {
        var out = Scalars()
        for c in tokens.unicodeScalars {
            switch c {
            case "a", "i", "u":
                out.append(vowel(c))
            case "A", "I", "U":
                let v = Unicode.Scalar(c.value + 32)!   // lowercase
                out.append(vowel(v)); out.append(long(v)); out.append(long(v))
            case "1"..."9":
                let v = Array("aiu".unicodeScalars)[Int(c.value - 49) % 3]
                out.append(vowel(v))
                for _ in 0..<(c >= "7" ? 6 : 4) { out.append(long(v)) }
            case ":", "~":
                if let last = out.last { out.append(last) }
            case "N":
                out.append("\u{06BA}")
            case "M":
                out.append("\u{06FE}")
            default:
                out.append(c)
            }
        }
        return out.string
    }

    /// A letter (or a hidden nasal): where a cut between two tokens may fall.
    static func isConsonant(_ token: String) -> Bool {
        let s = token.scalars
        guard s.count == 1 else { return false }
        return ("\u{0621}"..."\u{064A}").contains(s[0]) || s[0] == "N" || s[0] == "M"
    }
}
