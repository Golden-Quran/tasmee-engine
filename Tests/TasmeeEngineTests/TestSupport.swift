import Foundation

/// Kotlin's String operations, on Unicode scalars (Kotlin's indices for this BMP text).
extension String {
    var length: Int { unicodeScalars.count }

    func substring(_ from: Int, _ to: Int? = nil) -> String {
        let s = Array(unicodeScalars)
        var view = String.UnicodeScalarView()
        view.append(contentsOf: s[from..<(to ?? s.count)])
        return String(view)
    }

    func indexOf(_ needle: String) -> Int {
        let s = Array(unicodeScalars), n = Array(needle.unicodeScalars)
        guard n.count <= s.count else { return -1 }
        for i in 0...(s.count - n.count) where Array(s[i..<i + n.count]) == n { return i }
        return -1
    }

    /// Every occurrence of [old] replaced, matched scalar for scalar.
    func replace(_ old: String, _ new: String) -> String {
        let s = Array(unicodeScalars), o = Array(old.unicodeScalars), r = Array(new.unicodeScalars)
        var out = String.UnicodeScalarView()
        var i = 0
        while i < s.count {
            if i + o.count <= s.count && Array(s[i..<i + o.count]) == o {
                out.append(contentsOf: r); i += o.count
            } else {
                out.append(s[i]); i += 1
            }
        }
        return String(out)
    }
}

/// Repo paths for tests that read files.
enum Repo {
    static let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    static func file(_ path: String) -> URL { root.appendingPathComponent(path) }
}
