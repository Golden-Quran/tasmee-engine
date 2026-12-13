import CTasmee

/// The model's tokens written in the phoneme script of the span table, so the lane, locator and
/// matcher grade them as they are. The table itself (resources tasmee/word_spans.json) is our
/// phonemizer's text through the same rules: tools/build_tables.py, `convert`.
/// Keep both in step (TasmeeScriptTest checks every ayah). The rules are in c/src/tsm_script.c.
enum TasmeeScript {
    /// The tokens (one character each) as one string in the span table's script.
    static func convert(_ tokens: String) -> String {
        let t = tokens.codePoints
        var out = tsm_buf()
        defer { tsm_buf_free(&out) }
        tsm_script_convert(t, Int32(t.count), &out)
        return String(codePoints: out.p, Int(out.n))
    }

    /// A letter (or a hidden nasal): where a cut between two tokens may fall.
    static func isConsonant(_ token: String) -> Bool {
        let t = token.codePoints
        return tsm_script_is_consonant(t, Int32(t.count))
    }
}
