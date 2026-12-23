import AVFoundation
import Foundation
import CTasmee

/// Tasmee's recognizer: our own phoneme model (tasmee-asr run 4: a streaming zipformer2 CTC, 47
/// one-character tokens, 16 kHz), run by our own C engine (c/include/tasmee.h) straight out of
/// the package's resources (model.tsm). Cumulative partials in the span table's phoneme script ([TasmeeScript])
/// go to [TasmeePhonemeLane] as they are; a final at each endpoint; and an ayah reset posts the
/// segment up to the next pause between two consonants as a final and goes on from there.
///
/// A take ends after six quiet chunks following text and seven trailing blank CTC frames.
/// A held madd can be loud even during CTC blanks, so both checks matter. The end
/// pads a second of silence before the stream is finished, as the model was measured
/// (per_eval.py). These rules live in the C engine (c/src/tsm_engine.c); this class owns the
/// microphone, the queues and the callbacks.
/// The next take opens on the very next chunk, so it hears the reciter's onset from the quiet
/// before it; a pre-roll replaying the last chunks gave the tail of the take
/// just ended back as a stray ن.
///
/// The mic never waits for the model: chunks go onto one serial decoding queue, which owns the
/// C engine and with it all take state. Every callback arrives on the main queue, in order. Call the
/// methods from the main thread.
public final class TasmeeEngine {

    private static let RATE = 16000
    private static let CHUNK = RATE / 10
    private static let log = Tasmee.logger("TasmeeEngine")

    /// The bundled model (tsm_model), which any number of engines may share. Nil when it will not load.
    static func loadModel() -> OpaquePointer? {
        guard let url = Bundle.module.url(forResource: "model", withExtension: "tsm") else { return nil }
        var error: UnsafePointer<CChar>?
        let model = tsm_model_load(url.path, &error)
        if model == nil { log.error("model load failed: \(error.map { String(cString: $0) } ?? "")") }
        return model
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
    /// Set by [release]: nothing more is delivered, the screen it was for may be gone.
    private var _closed = false

    // Main-thread.
    private var audioEngine: AVAudioEngine?
    private var prepared = false

    /// Where to keep what the engine hears from the next [start] or [feedTestWav] on; nil keeps
    /// nothing. Set it from the main thread. See [TasmeeRecording].
    public var recording: TasmeeRecording?

    // Decoder-owned from here down.
    private var model: OpaquePointer?
    private var engine: OpaquePointer?
    private var loadFailed = false
    private var released = false
    private let levels: MainThreadLevelPoster
    private var pending: [Float] = []
    /// The recording of the source being decoded.
    private var hearing: TasmeeRecording?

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
        self.levels = MainThreadLevelPoster(onLevel)
    }

    deinit {
        tsm_engine_free(engine)
        tsm_model_free(model)
    }

    private var running: Bool {
        get { lock.withLock { _running } }
        set { lock.withLock { _running = newValue } }
    }

    public var isRunning: Bool { running }

    private var closed: Bool { lock.withLock { _closed } }

    /// Decoder queue.
    private func load() -> OpaquePointer? {
        if let engine { return engine }
        if loadFailed || released { return nil }
        let t0 = DispatchTime.now()
        model = Self.loadModel()
        engine = model.flatMap { tsm_engine_new($0) }
        guard let engine else {
            Self.log.error("model load failed")
            loadFailed = true
            return nil
        }
        Self.log.info("model loaded in \((DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1_000_000) ms")
        return engine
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
            // No options: .duckOthers is for the playback categories, and .record already
            // silences other audio.
            try session.setCategory(.record, mode: .measurement)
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
            DispatchQueue.main.async { if !self.closed { self.onListening() } }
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
            DispatchQueue.main.async { if !self.closed { self.onListening() } }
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
        let rec = recording
        decoder.async {
            self.pending = []
            self.hearing = rec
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
                guard let rec = self.engine else { return }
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
                if let rec = self.engine {
                    tsm_engine_end(rec)
                    self.post(rec)
                }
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
        DispatchQueue.main.async { if !self.closed { self.onError(reason) } }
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
        // The engine leaves a take with no text yet alone: it started after the final that
        // finished the ayah (an endpoint), so it already begins on the next ayah.
        decoder.async {
            if let rec = self.engine { tsm_engine_reset_ayah(rec) }
        }
    }

    /// The ayah the reciter is on, or is about to start: takes are then read against its text and
    /// its neighbours' (tsm_engine_expect in c/include/tasmee.h). Where the model's own scores
    /// make the expected letters nearly as likely as the ones it wrote, the expected ones are
    /// reported; a letter truly said for another still is. Call it before [start] and each time
    /// the current ayah changes. [sura] 0 expects nothing, which is what a recognizer that does
    /// not know the passage yet needs (auto-detection). Holds until it is called again.
    public func expect(sura: Int, ayah: Int) {
        decoder.async {
            guard let rec = self.load() else { return }
            let rows = sura <= 0 ? [] : (ayah - 1...ayah + 2).compactMap { TasmeePhonemeSpans.get(sura: sura, ayah: $0) }
            let text = rows.flatMap(\.codePoints), cuts = rows.flatMap { $0.cuts.map { Int32(clamping: $0) } }
            text.withUnsafeBufferPointer { p in
                cuts.withUnsafeBufferPointer { c in
                    var textAt = 0, cutsAt = 0
                    let spans = rows.map { row -> tsm_span in
                        defer { textAt += row.codePoints.count; cutsAt += row.cuts.count }
                        return tsm_span(phonemes: p.baseAddress.map { $0 + textAt }, n: Int32(row.codePoints.count),
                                        cuts: c.baseAddress.map { $0 + cutsAt }, n_cuts: Int32(row.cuts.count))
                    }
                    tsm_engine_expect(rec, spans, Int32(spans.count))
                }
            }
        }
    }

    /// Free the native model. The engine is unusable afterwards.
    public func release() {
        lock.withLock { _closed = true }
        stop()
        decoder.async {
            self.released = true
            tsm_engine_free(self.engine)
            self.engine = nil
            tsm_model_free(self.model)
            self.model = nil
        }
    }

    /// One 100 ms chunk into the engine, and what it led to out to the main queue.
    private func feed(_ rec: OpaquePointer, _ chunk: [Float]) {
        hearing?.append(chunk)
        tsm_engine_feed(rec, chunk, chunk.count)
        post(rec)
    }

    /// Decoder queue: everything the engine has queued, in order.
    private func post(_ rec: OpaquePointer) {
        var event = tsm_event()
        while tsm_engine_poll(rec, &event) {
            switch event.kind {
            case TSM_EVENT_PARTIAL:
                let text = String(codePoints: event.text, Int(event.n))
                Self.log.debug("partial: \(text)")
                let rec = hearing, at = rec?.samples ?? 0
                DispatchQueue.main.async {
                    if self.closed { return }
                    rec?.eventSample = at
                    self.onPartial(text)
                }
            case TSM_EVENT_FINAL:
                let text = String(codePoints: event.text, Int(event.n))
                Self.log.info("final: \(text)")
                let rec = hearing, at = rec?.samples ?? 0
                rec?.markTakeEnd()
                DispatchQueue.main.async {
                    if self.closed { return }
                    rec?.eventSample = at
                    self.onFinal(text)
                }
            case TSM_EVENT_LEVEL:
                levels.post(event.level, event.speech)
            default:
                let reason = event.reason.map { String(cString: $0) } ?? "engine-crashed"
                // A silent mic only matters while someone is listening.
                if reason != "mic-silent" || running { fail(reason) }
            }
        }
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

/// Hands a level to the UI without waiting for it. The decode path must
/// never block on the main thread: a hop per chunk while the halo is
/// animating measured 20x slower decoding on the emulator, and on a
/// phone it would let the mic buffer fill. Posts coalesce, so a
/// busy frame only ever sees the latest reading.
final class MainThreadLevelPoster {
    private let onLevel: (Float, Bool) -> Void
    private let lock = NSLock()
    private var queued = false
    private var pendingLevel: Float = 0
    private var pendingSpeech = false

    init(_ onLevel: @escaping (Float, Bool) -> Void) {
        self.onLevel = onLevel
    }

    func post(_ level: Float, _ speech: Bool) {
        lock.lock()
        pendingLevel = level
        pendingSpeech = speech
        let schedule = !queued
        queued = true
        lock.unlock()
        guard schedule else { return }
        DispatchQueue.main.async {
            self.lock.lock()
            self.queued = false
            let (level, speech) = (self.pendingLevel, self.pendingSpeech)
            self.lock.unlock()
            self.onLevel(level, speech)
        }
    }
}
