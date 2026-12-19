import 'dart:typed_data';

import 'stub.dart'
    if (dart.library.js_interop) 'web/tasmee_web.dart'
    if (dart.library.io) 'native/tasmee_native.dart' as platform;
import 'types.dart';

/// The model's sample rate: every audio argument is 16 kHz mono.
const int sampleRate = 16000;

/// The engine counts its rules in 100 ms chunks, as a microphone delivers them.
const int chunkSamples = sampleRate ~/ 10;

/// A whole recording is given this much silence first: one cut right at the first sound gives
/// the voice gate no room noise to measure (a microphone always does).
const int leadSeconds = 1;

/// The engine with its model and span table loaded. Make one and keep it: any number of
/// checkers and recognizers share it.
///
/// Everything here runs on the calling thread, and hearing audio costs about 30 ms for every
/// 640 ms of it on a desktop, more on a phone: in an app, use [LiveTasmee], which does the
/// work in an isolate.
abstract interface class Tasmee {
  /// Loads the engine from the bytes of its files (in a Flutter app, from the asset bundle).
  ///
  /// [spans] is word_spans.json and [model] is model.tsm (25 MB). Without a model the engine
  /// grades transcripts ([Checker.hear]) and locates, and cannot hear audio. [wasm] is
  /// tasmee.wasm, needed on the web only (and [wasmNoSimd] for a browser too old for
  /// WebAssembly SIMD); native platforms run the library built into the app.
  static Future<Tasmee> load({
    required Uint8List spans,
    Uint8List? model,
    Uint8List? wasm,
    Uint8List? wasmNoSimd,
  }) =>
      platform.load(spans: spans, model: model, wasm: wasm, wasmNoSimd: wasmNoSimd);

  /// Loads the engine from files on disk. Not on the web.
  static Future<Tasmee> open({required String spans, String? model}) => platform.open(spans: spans, model: model);

  /// The library's version, e.g. "0.4.6".
  String get version;

  /// The kernels the engine runs on this machine: "avx2-vnni", "avx2", "sse2", "neon-dotprod",
  /// "neon", "simd128" or "portable". All give the same results.
  String get kernels;

  /// Ayat in the span table.
  int get ayat;

  /// A checker for ayat [first]..[last] of [sura] ([last] omitted: to the end of the sura).
  /// [lastWords] may give the mushaf text of each ayah's last word: the grader reads it only
  /// to know that the word ends in a ta marbuta, which is stopped on with a ha.
  ///
  /// Throws a [TasmeeException] when the span table has none of the ayat.
  Checker checker(int sura, {int first = 1, int? last, String? Function(int ayah, int wordIndex)? lastWords});

  /// The model over a stream of audio, without grading. Needs the model.
  Recognizer recognizer();

  /// Finds where in the mushaf a recitation is.
  Locator locator();

  /// Grades a whole recording of ayat [first]..[last]. For audio as it arrives, use a [Checker].
  List<Ayah> check(Float32List audio, int sura, {int first = 1, int? last});

  /// Every take heard in a whole recording, in the phoneme script.
  List<String> transcribe(Float32List audio);

  /// Phoneme script as readable Arabic.
  String readable(String phonemes);

  /// Releases the model and the table. Everything made from this engine dies with it.
  void dispose();
}

/// A recitation of one passage, graded as it is heard.
///
/// Feed audio as it arrives and finish with [end]; [ayahs] is the session as it stands and
/// [done] is true once every ayah is complete.
abstract interface class Checker {
  int get sura;

  /// Audio as it arrives, any amount: 16 kHz mono floats in -1..1. Returns whether the
  /// session changed.
  bool feed(Float32List samples);

  /// The same from PCM16, as most microphone plugins deliver it.
  bool feedPcm16(Int16List samples);

  /// The audio is over: the open take is finished and judged. Audio fed after this is a new
  /// microphone session going on with the same passage.
  bool end();

  /// Grades a transcript in the phoneme script (a partial or a final) in place of audio.
  bool hear(String phonemes, {bool isFinal = true});

  /// The session as it stands: a new list whenever it changed.
  List<Ayah> get ayahs;

  /// Every ayah is complete: nothing fed after this is heard.
  bool get done;

  /// The index, in [ayahs], of the ayah the reciter is on.
  int get currentAyah;

  /// "", "mic-silent" (ten seconds of near-silence from the start of a microphone session)
  /// or "engine-crashed".
  String get error;

  /// The latest level 0..1 and whether the gate hears a voice: for a meter.
  ({double level, bool speech}) get level;

  void dispose();
}

/// The model and its take rules over a stream of audio. A take opens on the first audio and
/// ends after about a second of quiet once the model has stopped writing; its text then
/// arrives as a [FinalEvent]. While it is open every change arrives as a [PartialEvent].
abstract interface class Recognizer {
  List<RecognizerEvent> feed(Float32List samples);

  /// The audio is over: the open take, if any, is finished as a final.
  List<RecognizerEvent> end();

  /// The reciter moved on to the next ayah: the take is cut at its next pause.
  void resetAyah();

  void dispose();
}

/// Finds where in the mushaf a recitation is, from what has been heard of it.
abstract interface class Locator {
  /// Search with everything heard so far, in the phoneme script (whitespace ignored). It
  /// reads the whole mushaf: tens of milliseconds.
  LocateResult locate(String heard);

  void dispose();
}

/// PCM16 as the floats the engine hears.
Float32List pcm16ToFloat(Int16List samples) {
  final out = Float32List(samples.length);
  for (var i = 0; i < samples.length; i++) {
    out[i] = samples[i] / 32768;
  }
  return out;
}

/// The samples of a 16 kHz mono 16-bit WAV file. Anything else is refused: the model hears
/// 16 kHz only (ffmpeg -i in -ar 16000 -ac 1 -c:a pcm_s16le out.wav).
Float32List decodeWav(Uint8List file) {
  final view = ByteData.sublistView(file);
  String tag(int at) => String.fromCharCodes(file, at, at + 4);
  if (file.length < 12 || tag(0) != 'RIFF' || tag(8) != 'WAVE') throw const FormatException('not a WAV file');
  int? code, channels, rate, bits;
  for (var at = 12; at + 8 <= file.length;) {
    final id = tag(at), size = view.getUint32(at + 4, Endian.little);
    if (id == 'fmt ' && at + 24 <= file.length) {
      code = view.getUint16(at + 8, Endian.little);
      channels = view.getUint16(at + 10, Endian.little);
      rate = view.getUint32(at + 12, Endian.little);
      bits = view.getUint16(at + 22, Endian.little);
    } else if (id == 'data') {
      if (code == null) throw const FormatException('WAV: no format before the data');
      // 0xFFFE is the extensible format; its sample type sits further in, PCM in every file met.
      if ((code != 1 && code != 0xFFFE) || rate != sampleRate || channels != 1 || bits != 16) {
        throw FormatException('need 16 kHz mono 16-bit WAV, got $rate Hz, $channels channel(s), $bits-bit');
      }
      final left = file.length - at - 8;
      final n = (size < left ? size : left) >> 1;
      final out = Float32List(n);
      for (var i = 0; i < n; i++) {
        out[i] = view.getInt16(at + 8 + 2 * i, Endian.little) / 32768;
      }
      return out;
    }
    at += 8 + size + (size & 1);
  }
  throw const FormatException('WAV: no data chunk');
}
