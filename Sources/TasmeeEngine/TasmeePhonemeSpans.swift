import Foundation

/// The phoneme/word-span table for [TasmeePhonemeMatcher]: each ayah's expected phonemes, in the
/// script [TasmeeScript] writes the model's output in, and the offset at which each mushaf word
/// ends. Built from the phonemizer by tools/build_tables.py and shipped
/// in the package (resources tasmee/word_spans.json). One row per ayah, all 6236.
///
/// Connected speech merges words wherever idghaam or tanween bridges them, so a word owns a cut
/// point in the ayah's phoneme string rather than a slice of its own. Cuts are Unicode scalar
/// offsets:
///
///     { "1:2": { "p": "ءَلحَمدُلِللَااهِرَببِلعَاالَمِۦۦۦۦن", "cuts": [8,17,22,36] } }
public enum TasmeePhonemeSpans {

    public struct Ayah: Equatable, Sendable {
        public let phonemes: String
        public let cuts: [Int]
        /// [phonemes] as scalars, which is what every offset counts.
        let scalars: Scalars

        public init(_ phonemes: String, _ cuts: [Int]) {
            self.phonemes = phonemes
            self.cuts = cuts
            self.scalars = phonemes.scalars
        }

        public static func == (a: Ayah, b: Ayah) -> Bool { a.scalars == b.scalars && a.cuts == b.cuts }
    }

    private static let log = Tasmee.logger("TasmeeSpans")
    private static let lock = NSLock()
    private static var table: [String: Ayah]?

    /// Parse the bundled table, once. Call off the main thread: ~1.7 MB, a few hundred ms on a mid phone.
    public static func load() -> [String: Ayah]? {
        lock.lock()
        defer { lock.unlock() }
        if let table { return table }
        do {
            guard let url = Bundle.module.url(forResource: "tasmee", withExtension: nil)?
                .appendingPathComponent("word_spans.json") else { throw CocoaError(.fileNoSuchFile) }
            let parsed = try parse(Data(contentsOf: url))
            table = parsed
            log.debug("loaded \(parsed.count) ayat")
            return parsed
        } catch {
            log.error("span table unreadable: \(String(describing: error))")
            return nil
        }
    }

    private struct Row: Decodable {
        let p: String
        let cuts: [Int]
    }

    /// A table in the format above.
    public static func parse(_ json: Data) throws -> [String: Ayah] {
        try JSONDecoder().decode([String: Row].self, from: json).mapValues { Ayah($0.p, $0.cuts) }
    }

    public static func get(sura: Int, ayah: Int) -> Ayah? { load()?["\(sura):\(ayah)"] }
}
