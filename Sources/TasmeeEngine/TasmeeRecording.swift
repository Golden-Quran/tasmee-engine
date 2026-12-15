import Foundation

/// The audio a [TasmeeEngine] hears, kept on the device: 16 kHz mono 16-bit little-endian PCM,
/// appended to [url] chunk by chunk as the decoder takes it, across every run of the engine it
/// is set on. Each partial and final carries where it was heard ([eventSample]), and every final
/// ends a take ([takeEnds]), so an app can cut the audio a word was judged from.
///
/// Nothing leaves the device from here. The file is the app's to send, keep or delete.
public final class TasmeeRecording {

    public static let rate = 16000

    public let url: URL
    private let lock = NSLock()
    private var handle: FileHandle?
    private var buffer = Data()
    private var ends: [Int64] = []
    private var written: Int64 = 0

    /// Starts an empty file at [url], replacing one already there.
    public init(url: URL) throws {
        self.url = url
        guard FileManager.default.createFile(atPath: url.path, contents: nil) else {
            throw CocoaError(.fileWriteUnknown, userInfo: [NSFilePathErrorKey: url.path])
        }
        handle = try FileHandle(forWritingTo: url)
    }

    deinit { close() }

    /// Samples written so far.
    public var samples: Int64 { lock.withLock { written } }

    /// Where the event being delivered was heard, in samples from the start of the file. Set on
    /// the main queue just before [TasmeeEngine]'s onPartial or onFinal runs, so read it there.
    public internal(set) var eventSample: Int64 = 0

    /// Decoder queue: the chunk the engine is about to hear.
    func append(_ chunk: [Float]) {
        lock.withLock {
            guard handle != nil else { return }
            buffer.reserveCapacity(buffer.count + chunk.count * 2)
            for x in chunk {
                let s = Int16(max(-1, min(1, x)) * 32767)
                buffer.append(UInt8(truncatingIfNeeded: s))
                buffer.append(UInt8(truncatingIfNeeded: s >> 8))
            }
            written += Int64(chunk.count)
            if buffer.count >= 64 * 1024 { flushLocked() }
        }
    }

    /// Decoder queue: a final was just posted, so a take ends here.
    func markTakeEnd() {
        lock.withLock {
            if ends.last != written { ends.append(written) }
        }
    }

    /// Where each take ended so far, in samples, ascending.
    public func takeEnds() -> [Int64] { lock.withLock { ends } }

    /// The audio between [from] and [to] (samples, clamped to what was written) as a 16 kHz mono
    /// 16-bit WAV file.
    public func wav(from: Int64, to: Int64) -> Data {
        lock.withLock {
            flushLocked()
            let start = max(0, min(from, written))
            let end = max(start, min(to, written))
            var data = Data()
            if end > start, let reader = try? FileHandle(forReadingFrom: url) {
                defer { try? reader.close() }
                try? reader.seek(toOffset: UInt64(start * 2))
                data = (try? reader.read(upToCount: Int(end - start) * 2)) ?? Data()
            }
            return Self.wavHeader(dataBytes: data.count) + data
        }
    }

    /// Stops recording; what was written stays readable through [wav].
    public func close() {
        lock.withLock {
            flushLocked()
            try? handle?.close()
            handle = nil
        }
    }

    /// Lock held.
    private func flushLocked() {
        guard let handle, !buffer.isEmpty else { return }
        do {
            try handle.write(contentsOf: buffer)
        } catch {
            // A full disk stops the recording, never the recitation. Samples count what was
            // heard, so what was lost reads back as nothing (wav clamps to the file).
            try? handle.close()
            self.handle = nil
        }
        buffer.removeAll(keepingCapacity: true)
    }

    /// A 44-byte RIFF header for [dataBytes] of 16 kHz mono 16-bit PCM.
    static func wavHeader(dataBytes: Int) -> Data {
        var d = Data()
        func u32(_ v: Int) { withUnsafeBytes(of: UInt32(v).littleEndian) { d.append(contentsOf: $0) } }
        func u16(_ v: Int) { withUnsafeBytes(of: UInt16(v).littleEndian) { d.append(contentsOf: $0) } }
        d.append(contentsOf: Array("RIFF".utf8)); u32(36 + dataBytes)
        d.append(contentsOf: Array("WAVE".utf8))
        d.append(contentsOf: Array("fmt ".utf8)); u32(16); u16(1); u16(1)
        u32(rate); u32(rate * 2); u16(2); u16(16)
        d.append(contentsOf: Array("data".utf8)); u32(dataBytes)
        return d
    }
}
