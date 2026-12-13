import CTasmee

/// Turns a phoneme string (the span table's script) back into Arabic a reciter can read.
///
/// The model's alphabet is phonetic: madd is written as a run of the long
/// vowel (`لَااهِ`), gemination as a repeated consonant (`رَببِ`), long u/i as a
/// small waw/yeh (`مِۦۦۦۦن`), and every wasl or hamza as `ء`. Shown raw in the
/// error card it read as garbage — and the small marks are not even in the
/// mushaf page font. This is a best-effort orthography, not a spelling: it
/// keeps the short vowels, because a wrong one is often the whole report.
public enum TasmeePhonemeText {
    /// The rules are in c/src/tsm_text.c.
    public static func readable(_ phonemes: String) -> String {
        let p = phonemes.codePoints
        var out = tsm_buf()
        defer { tsm_buf_free(&out) }
        tsm_text_readable(p, Int32(p.count), &out)
        return String(codePoints: out.p, Int(out.n))
    }
}
