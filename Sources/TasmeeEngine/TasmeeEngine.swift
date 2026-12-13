import AVFoundation
import Foundation
import SherpaOnnxC

/// Tasmee's recognizer: our own phoneme model (tasmee-asr run 4: a streaming zipformer2 CTC, 47
/// one-character tokens, 16 kHz), run by sherpa-onnx's C API straight out of the package's
/// resources (tasmee/). Cumulative partials in the span table's phoneme script ([TasmeeScript])
/// go to [TasmeePhonemeLane] as they are; a final at each endpoint; and an ayah reset posts the
/// segment up to the next pause between two consonants as a final and goes on from there.
///
/// A take is one sherpa stream. It ends at [ENDPOINT_CHUNKS] of quiet after text, by the energy
/// gate and not by CTC blanks: a held madd is one token and then blanks, but it is loud. The end
/// pads [TAIL_SECONDS] of silence before input_finished, as the model was measured (per_eval.py).
/// The next take opens on the very next chunk, so it hears the reciter's onset from the quiet
/// before it; a pre-roll replaying the last chunks gave the tail of the take
/// just ended back as a stray ن.
///
/// The mic never waits for the model: chunks go onto one serial decoding queue, which owns every
/// stream and all take state. Every callback arrives on the main queue, in order. Call the
/// methods from the main thread.
public final class TasmeeEngine {

    private static let RATE = 16000
    private static let CHUNK = RATE / 10
    private static let TAIL_SECONDS: Float = 1.0

    /// Chunks the gate calls quiet after text that end a take: it needs 4 to call it, so ~1 s.
    private static let ENDPOINT_CHUNKS = 6

    /// Quiet chunks with no text after which an empty take is dropped (it only holds the room).
    private static let IDLE_CHUNKS = 30

    /// Gap between two consonant tokens that may be a pause between words, for an ayah reset.
    private static let CUT_GAP_SEC: Float = 0.2

    private static let log = Tasmee.logger("TasmeeEngine")

    /// The recognizer as tasmee-asr's per_eval.py ran it when its error rates were measured:
    /// one thread, greedy, no endpointing of its own. Nil when the model will not load.
    static func recognizer() -> OpaquePointer? {
        guard let dir = Bundle.module.url(forResource: "tasmee", withExtension: nil),
              let model = Bundle.module.url(forResource: "model.int8", withExtension: "onnx") else { return nil }
        var owned: [UnsafeMutablePointer<CChar>] = []
        defer { owned.forEach { free($0) } }
        func c(_ s: String) -> UnsafePointer<CChar> {
            let p = strdup(s)!
            owned.append(p)
            return UnsafePointer(p)
        }
        var config = SherpaOnnxOnlineRecognizerConfig()      // zeroed: sherpa fills its defaults
        config.feat_config.sample_rate = Int32(RATE)
        config.feat_config.feature_dim = 80
        config.model_config.zipformer2_ctc.model = c(model.path)
        config.model_config.tokens = c(dir.appendingPathComponent("tokens.txt").path)
        config.model_config.num_threads = 1
        config.model_config.provider = c("cpu")
        config.decoding_method = c("greedy_search")
        config.enable_endpoint = 0
        return SherpaOnnxCreateOnlineRecognizer(&config)
    }

    private let onPartial: (String) -> Void
    private let onFinal: (String) -> Void
    private let onError: (String) -> Void
    private let onListening: () -> Void

    private let decoder = DispatchQueue(label: "org.goldenquran.tasmee.decoder", qos: .userInitiated)
    private let lock = NSLock()

    // Lock-guarded.
    private var _running = false
    /// The audio source feeding the decoder now; 0 for none. A chunk from any other is dropped.
    private var source = 0
    private var lastSource = 0

    // Main-thread.
    private var audioEngine: AVAudioEngine?
    private var prepared = false

    // Decoder-owned from here down.
    private var recognizer: OpaquePointer?
    private var loadFailed = false
    private var released = false
    private var stream: OpaquePointer?
    private let levels: TasmeeLevelTracker
    private var pending: [Float] = []
    private var quiet = 0
    private var cutAt = 0
    private var tokenCount = 0
    private var resetFloor = 0
    private var resetPending = false
    private var posted = ""

    public init(
        onPartial: @escaping (String) -> Void,
        onFinal: @escaping (String) -> Void,
        onError: @escaping (String) -> Void,
        onListening: @escaping () -> Void,
        onLevel: @escaping (_ level: Float, _ speech: Bool) -> Void
    ) {
        self.onPartial = onPartial
        self.onFinal = onFinal
        self.onError = onError
        self.onListening = onListening
        self.levels = TasmeeLevelTracker(TasmeeSpeechGate(), MainThreadLevelPoster(onLevel))
    }

    deinit {
        if let stream { SherpaOnnxDestroyOnlineStream(stream) }
        if let recognizer { SherpaOnnxDestroyOnlineRecognizer(recognizer) }
    }

    private var running: Bool {
        get { lock.withLock { _running } }
        set { lock.withLock { _running = newValue } }
    }

    public var isRunning: Bool { running }

    /// Decoder queue.
    private func load() -> OpaquePointer? {
        if let recognizer { return recognizer }
        if loadFailed || released { return nil }
        let t0 = DispatchTime.now()
        guard let rec = Self.recognizer() else {
            Self.log.error("model load failed")
            loadFailed = true
            return nil
        }
        recognizer = rec
        Self.log.info("model loaded in \((DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1_000_000) ms")
        return rec
    }

    /// Load the model ahead of [start] (a few seconds on a mid-range phone).
    public func prepare() {
        if prepared { return }
        prepared = true
        decoder.async { _ = self.load() }
    }

    /// Open the mic and listen. Needs microphone permission.
    public func start() {
        if running { return }
        let id = listen()
        do {
            #if os(iOS)
            let session = AVAudioSession.sharedInstance()
            // .measurement: no voice processing. The model was trained on unprocessed recitation
            // audio, and noise suppression and AGC distort the low-energy consonant tails.
            try session.setCategory(.record, mode: .measurement, options: [.duckOthers])
            try session.setActive(true, options: .notifyOthersOnDeactivation)
            #endif
            let engine = AVAudioEngine()
            audioEngine = engine
            let input = engine.inputNode
            let format = input.outputFormat(forBus: 0)
            guard format.sampleRate > 0,
                  let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(Self.RATE), channels: 1, interleaved: false),
                  let converter = AVAudioConverter(from: format, to: target) else {
                return fail("mic-unavailable")
            }
            if Int(format.sampleRate) != Self.RATE { Self.log.debug("mic at \(format.sampleRate) Hz; resampled to \(Self.RATE)") }
            input.installTap(onBus: 0, bufferSize: 4096, format: format) { [weak self] buffer, _ in
                // Resample on the tap thread and hop with plain floats: the tap buffer
                // belongs to the audio engine and must not outlive the callback.
                guard let self, let samples = Self.convert(buffer, converter, target) else { return }
                self.send(samples, from: id, whole: false)
            }
            engine.prepare()
            try engine.start()
            DispatchQueue.main.async(execute: onListening)
        } catch {
            Self.log.error("mic open failed: \(String(describing: error))")
            fail("mic-unavailable")
        }
    }

    /// Stream a 16 kHz mono PCM16 wav through the engine instead of the mic, in real time (tests, demos).
    public func feedTestWav(_ url: URL) {
        stop()
        let id = listen()
        DispatchQueue.global(qos: .userInitiated).async {
            guard let samples = Self.readPcm16Wav(url) else {
                Self.log.error("audio source failed: no data chunk in \(url.path)")
                return self.fail("engine-crashed")
            }
            Self.log.info("feeding \(Float(samples.count) / Float(Self.RATE)) s from \(url.path)")
            DispatchQueue.main.async(execute: self.onListening)
            let t0 = DispatchTime.now().uptimeNanoseconds
            var i = 0
            while i < samples.count && self.running && self.lock.withLock({ self.source == id }) {
                let end = min(i + Self.CHUNK, samples.count)
                self.send(Array(samples[i..<end]), from: id, whole: true)
                i = end
                let due = t0 + UInt64(i) * 1_000_000_000 / UInt64(Self.RATE)
                let now = DispatchTime.now().uptimeNanoseconds
                if due > now { usleep(useconds_t((due - now) / 1000)) }
            }
            self.lock.withLock { if self.source == id { self._running = false } }
            self.endSource(id)
        }
    }

    /// One audio source into the decoder; the decoder ends the take when the source ends.
    private func listen() -> Int {
        let id: Int = lock.withLock {
            _running = true
            lastSource += 1
            source = lastSource
            return source
        }
        decoder.async {
            self.pending = []
            if self.load() == nil { self.fail("model-load-failed") }
        }
        return id
    }

    /// A source's audio onto the decoding queue, unless that source has ended. [whole] chunks
    /// are fed as they are; the mic's are cut into 100 ms chunks first.
    private func send(_ samples: [Float], from id: Int, whole: Bool) {
        lock.withLock {
            guard source == id else { return }
            decoder.async {
                guard let rec = self.recognizer else { return }
                if whole { return self.feed(rec, samples) }
                self.pending += samples
                while self.pending.count >= Self.CHUNK {
                    let chunk = Array(self.pending.prefix(Self.CHUNK))
                    self.pending.removeFirst(Self.CHUNK)
                    self.feed(rec, chunk)
                }
            }
        }
    }

    /// The source is done: after the audio it already queued, the take ends.
    private func endSource(_ id: Int? = nil) {
        lock.withLock {
            guard source != 0, id == nil || source == id else { return }
            source = 0
            decoder.async {
                if let rec = self.recognizer { self.endTake(rec) }
            }
        }
    }

    private func closeMic() {
        let work = { [weak self] in
            guard let self, let engine = self.audioEngine else { return }
            self.audioEngine = nil
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
            #if os(iOS)
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
            #endif
        }
        if Thread.isMainThread { work() } else { DispatchQueue.main.async(execute: work) }
    }

    private func fail(_ reason: String) {
        running = false
        closeMic()
        endSource()
        DispatchQueue.main.async { self.onError(reason) }
    }

    /// Close the mic. What was still being heard arrives as one last final.
    public func stop() {
        running = false
        closeMic()
        endSource()
    }

    /// Ask for an ayah reset: the take is cut at the next pause between two consonants after
    /// what has been decoded so far, and that much is posted as a final.
    public func resetStream() {
        if !running { return }
        decoder.async {
            // A take with no text yet started after the final that finished the ayah (an
            // endpoint): it already begins on the next ayah, and a cut would split its first word.
            if self.posted.isEmpty { return }
            // The text that finished the ayah is already decoded: the cut goes after it.
            if !self.resetPending { self.resetFloor = self.tokenCount }
            self.resetPending = true
        }
    }

    /// Free the native model. The engine is unusable afterwards.
    public func release() {
        stop()
        decoder.async {
            self.released = true
            if let s = self.stream { SherpaOnnxDestroyOnlineStream(s) }
            self.stream = nil
            if let r = self.recognizer { SherpaOnnxDestroyOnlineRecognizer(r) }
            self.recognizer = nil
        }
    }

    private func feed(_ rec: OpaquePointer, _ chunk: [Float]) {
        let reading = levels.track(chunk)
        if levels.takeReportDue(Self.RATE) && levels.micGaveUp(Self.RATE) && running { return fail("mic-silent") }
        let s: OpaquePointer
        if let current = stream {
            s = current
        } else {
            guard let fresh = SherpaOnnxCreateOnlineStream(rec) else { return }
            stream = fresh
            s = fresh
            cutAt = 0
            tokenCount = 0
            resetFloor = 0
            resetPending = false
            posted = ""
        }
        accept(s, chunk)
        while SherpaOnnxIsOnlineStreamReady(rec, s) != 0 { SherpaOnnxDecodeOnlineStream(rec, s) }

        let (tokens, times) = result(rec, s)
        tokenCount = tokens.count
        if resetPending { cut(tokens, times) }
        let text = text(tokens, cutAt, tokens.count)
        if !text.unicodeScalars.elementsEqual(posted.unicodeScalars) {
            posted = text
            Self.log.debug("partial: \(text)")
            DispatchQueue.main.async { self.onPartial(text) }
        }
        quiet = reading.speech ? 0 : quiet + 1
        if !text.isEmpty && quiet >= Self.ENDPOINT_CHUNKS {
            Self.log.debug("endpoint")
            endTake(rec)
        } else if tokens.isEmpty && quiet >= Self.IDLE_CHUNKS {
            SherpaOnnxDestroyOnlineStream(s)
            stream = nil
        }
    }

    /// The ayah reset: a final up to the latest pause between two consonants since it was asked.
    private func cut(_ tokens: [String], _ times: [Float]) {
        guard times.count == tokens.count else { return }
        let lower = max(cutAt + 1, resetFloor)
        guard let at = stride(from: tokens.count - 1, through: lower, by: -1).first(where: {
            times[$0] - times[$0 - 1] >= Self.CUT_GAP_SEC &&
                TasmeeScript.isConsonant(tokens[$0 - 1]) && TasmeeScript.isConsonant(tokens[$0])
        }) else { return }
        let final = text(tokens, cutAt, at)
        cutAt = at
        resetPending = false
        Self.log.info("ayah reset; final: \(final)")
        if !final.isEmpty { DispatchQueue.main.async { self.onFinal(final) } }
    }

    /// Pad, finish and post the take's final.
    private func endTake(_ rec: OpaquePointer) {
        guard let s = stream else { return }
        stream = nil
        quiet = 0
        accept(s, [Float](repeating: 0, count: Int(Float(Self.RATE) * Self.TAIL_SECONDS)))
        SherpaOnnxOnlineStreamInputFinished(s)
        while SherpaOnnxIsOnlineStreamReady(rec, s) != 0 { SherpaOnnxDecodeOnlineStream(rec, s) }
        let tokens = result(rec, s).tokens
        SherpaOnnxDestroyOnlineStream(s)
        let final = text(tokens, cutAt, tokens.count)
        if final.isEmpty { return }
        Self.log.info("final: \(final)")
        DispatchQueue.main.async { self.onFinal(final) }
    }

    private func accept(_ s: OpaquePointer, _ samples: [Float]) {
        samples.withUnsafeBufferPointer {
            SherpaOnnxOnlineStreamAcceptWaveform(s, Int32(Self.RATE), $0.baseAddress, Int32($0.count))
        }
    }

    /// The stream's tokens so far and their timestamps (seconds; empty when the model gives none).
    private func result(_ rec: OpaquePointer, _ s: OpaquePointer) -> (tokens: [String], times: [Float]) {
        guard let r = SherpaOnnxGetOnlineStreamResult(rec, s) else { return ([], []) }
        defer { SherpaOnnxDestroyOnlineRecognizerResult(r) }
        let n = Int(r.pointee.count)
        guard n > 0, let arr = r.pointee.tokens_arr else { return ([], []) }
        let tokens = (0..<n).map { arr[$0].map { String(cString: $0) } ?? "" }
        let times = r.pointee.timestamps.map { Array(UnsafeBufferPointer(start: $0, count: n)) } ?? []
        return (tokens, times)
    }

    private func text(_ tokens: [String], _ from: Int, _ to: Int) -> String {
        from < to ? TasmeeScript.convert(tokens[from..<to].joined()) : ""
    }

    private static func convert(_ buffer: AVAudioPCMBuffer, _ converter: AVAudioConverter, _ target: AVAudioFormat) -> [Float]? {
        let ratio = target.sampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64
        guard let output = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: capacity) else { return nil }
        var consumed = false
        var error: NSError?
        converter.convert(to: output, error: &error) { _, status in
            if consumed {
                status.pointee = .noDataNow
                return nil
            }
            consumed = true
            status.pointee = .haveData
            return buffer
        }
        if error != nil { return nil }
        guard let channel = output.floatChannelData?[0], output.frameLength > 0 else { return nil }
        return Array(UnsafeBufferPointer(start: channel, count: Int(output.frameLength)))
    }

    /// Minimal 16-bit PCM wav reader: finds `data`, scales to [-1, 1]. Mono 16 kHz assumed.
    static func readPcm16Wav(_ url: URL) -> [Float]? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        let bytes = [UInt8](data)
        func u32(_ at: Int) -> Int { Int(bytes[at]) | Int(bytes[at + 1]) << 8 | Int(bytes[at + 2]) << 16 | Int(bytes[at + 3]) << 24 }
        var pos = 12 // past "RIFF" size "WAVE"
        while pos + 8 <= bytes.count {
            let id = String(bytes: bytes[pos..<pos + 4], encoding: .ascii)
            let size = u32(pos + 4)
            if id == "data" {
                let off = pos + 8
                let n = min(size, bytes.count - off) / 2
                return (0..<n).map { k in
                    Float(Int16(bitPattern: UInt16(bytes[off + 2 * k]) | UInt16(bytes[off + 2 * k + 1]) << 8)) / 32768
                }
            }
            pos += 8 + size + (size & 1)
        }
        return nil
    }
}
