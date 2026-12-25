// The engine on the web: the C library as WebAssembly (web/build.mjs builds tasmee.wasm),
// called through dart:js_interop. It reads the library's structures out of the module's memory
// at the offsets web/src/glue.c pins.
// ignore_for_file: non_constant_identifier_names
import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:typed_data';

import '../api.dart';
import '../types.dart';

@JS('WebAssembly.validate')
external bool _validate(JSUint8Array bytes);

@JS('WebAssembly.instantiate')
external JSPromise<_Instantiated> _instantiate(JSUint8Array bytes, JSObject imports);

extension type _Instantiated(JSObject _) implements JSObject {
  external _Instance get instance;
}

extension type _Instance(JSObject _) implements JSObject {
  external _Exports get exports;
}

extension type _Memory(JSObject _) implements JSObject {
  external JSArrayBuffer get buffer;
}

/// The module's exports. A C bool comes back as a number, and so do pointers.
extension type _Exports(JSObject _) implements JSObject {
  external _Memory get memory;
  external int malloc(int bytes);
  external void free(int p);
  external int tsm_version();
  external int tsm_kernels();
  external void tsm_buf_free(int buf);
  external void tsm_text_readable(int phonemes, int n, int out);
  external int tsm_model_from_memory(int data, int bytes, int copy, int error);
  external void tsm_model_free(int model);
  external int tsm_table_parse(int json, int bytes);
  external void tsm_table_free(int table);
  external int tsm_table_size(int table);
  external int tsm_engine_new(int model);
  external void tsm_engine_free(int engine);
  external void tsm_engine_feed(int engine, int samples, int n);
  external void tsm_engine_end(int engine);
  external void tsm_engine_reset_ayah(int engine);
  external int tsm_engine_poll(int engine, int out);
  external int tsm_checker_new(int model, int table, int sura, int first, int last);
  external void tsm_checker_free(int checker);
  external void tsm_checker_set_last_word(int checker, int ayahIndex, int text, int n);
  external int tsm_checker_feed(int checker, int samples, int n);
  external int tsm_checker_end(int checker);
  external int tsm_checker_hear(int checker, int phonemes, int n, int isFinal);
  external int tsm_checker_session(int checker);
  external int tsm_checker_done(int checker);
  external int tsm_checker_current_ayah(int checker);
  external int tsm_checker_error(int checker);
  external double tsm_checker_level(int checker, int speech);
  external int tsm_checker_expected(int checker, int ayahIndex, int wordIndex, int n);
  external int tsm_locator_from_table(int table);
  external void tsm_locator_free(int locator);
  external void tsm_locator_locate(int result, int locator, int heard, int n);
}

// The structures of c/include/tasmee.h as wasm32 lays them out.
const _eventBytes = 24, _ayahBytes = 16, _wordBytes = 20, _locateBytes = 20;

Future<Tasmee> load({required Uint8List spans, Uint8List? model, Uint8List? wasm, Uint8List? wasmNoSimd}) async {
  if (wasm == null) {
    throw ArgumentError('on the web Tasmee.load needs wasm: the bytes of tasmee.wasm (web/build.mjs builds it)');
  }
  // A browser from before WebAssembly SIMD cannot compile the first; the second is the same
  // code without it, and gives the same results.
  var module = wasm;
  if (!_validate(module.toJS)) {
    if (wasmNoSimd == null) {
      throw const TasmeeException('this browser has no WebAssembly SIMD: pass wasmNoSimd (tasmee-nosimd.wasm)');
    }
    module = wasmNoSimd;
  }
  final imports = JSObject()
    ..['env'] = (JSObject()..['emscripten_notify_memory_growth'] = ((JSAny? _) {}).toJS);
  final exports = (await _instantiate(module.toJS, imports).toDart).instance.exports;
  if (exports.has('_initialize')) exports.callMethod<JSAny?>('_initialize'.toJS);
  final n = _Module(exports);

  final json = n.bytes(spans);
  final table = exports.tsm_table_parse(json, spans.length);
  exports.free(json);
  if (table == 0) throw const TasmeeException('word_spans.json is damaged');
  var handle = 0, data = 0;
  if (model != null) {
    data = n.bytes(model);
    n.u32[n.out >> 2] = 0;
    handle = exports.tsm_model_from_memory(data, model.length, 0, n.out); // 0: it reads our copy in place
    if (handle == 0) {
      final message = n.cstr(n.u32[n.out >> 2]);
      throw TasmeeException('model.tsm: ${message.isEmpty ? 'cannot load the model' : message}');
    }
  }
  return _WebTasmee(n, table, handle, data);
}

Future<Tasmee> open({required String spans, String? model}) =>
    throw UnsupportedError('there are no files on the web: use Tasmee.load with the bytes');

/// The module's memory and the conversions everything below shares.
final class _Module {
  final _Exports x;

  /// Where a call writes what it returns by pointer.
  late final int out = alloc(64);

  _Module(this.x);

  // Memory can grow in any call, and a view from before does not see it: always ask again.
  ByteBuffer get _buffer => x.memory.buffer.toDart;
  Uint8List get u8 => _buffer.asUint8List();
  Int32List get i32 => _buffer.asInt32List();
  Uint32List get u32 => _buffer.asUint32List();
  Float32List get f32 => _buffer.asFloat32List();

  int alloc(int bytes) {
    final p = x.malloc(bytes < 1 ? 1 : bytes);
    if (p == 0) throw const TasmeeException('out of memory');
    return p;
  }

  int bytes(Uint8List data) {
    final p = alloc(data.length);
    u8.setRange(p, p + data.length, data);
    return p;
  }

  /// A string as code points in the module's memory. Free the pointer.
  (int, int) cps(String text) {
    final runes = text.runes.toList(growable: false);
    final p = alloc(4 * runes.length);
    u32.setRange(p >> 2, (p >> 2) + runes.length, runes);
    return (p, runes.length);
  }

  String str(int p, int n) => p == 0 || n <= 0 ? '' : String.fromCharCodes(u32.sublist(p >> 2, (p >> 2) + n));

  /// A NUL-terminated ASCII string of the library's own (an error, a name).
  String cstr(int p) {
    if (p == 0) return '';
    final memory = u8;
    var end = p;
    while (memory[end] != 0) {
      end++;
    }
    return String.fromCharCodes(memory.sublist(p, end));
  }

  int floats(Float32List samples, [int at = 0, int? count]) {
    final n = count ?? samples.length;
    final p = alloc(4 * n);
    f32.setRange(p >> 2, (p >> 2) + n, samples, at);
    return p;
  }
}

final class _WebTasmee implements Tasmee {
  final _Module _n;
  final int _table, _model, _modelData;
  bool _closed = false;

  _WebTasmee(this._n, this._table, this._model, this._modelData);

  _Module _live() {
    if (_closed) throw StateError('tasmee: used after dispose()');
    return _n;
  }

  @override
  String get version => _n.cstr(_n.x.tsm_version());

  @override
  String get kernels => _n.cstr(_n.x.tsm_kernels());

  @override
  int get ayat => _live().x.tsm_table_size(_table);

  @override
  Checker checker(int sura, {int first = 1, int? last, String? Function(int ayah, int wordIndex)? lastWords}) {
    _live();
    return _WebChecker(this, sura, first, last ?? 0, lastWords);
  }

  @override
  Recognizer recognizer() {
    _live();
    if (_model == 0) throw StateError('tasmee: loaded without the model');
    return _WebRecognizer(this);
  }

  @override
  Locator locator() {
    _live();
    return _WebLocator(this);
  }

  @override
  List<Ayah> check(Float32List audio, int sura, {int first = 1, int? last}) {
    final checker = this.checker(sura, first: first, last: last);
    try {
      checker
        ..feed(Float32List(sampleRate * leadSeconds))
        ..feed(audio)
        ..end();
      return checker.ayahs;
    } finally {
      checker.dispose();
    }
  }

  @override
  List<String> transcribe(Float32List audio) {
    final recognizer = this.recognizer();
    try {
      final events = [
        ...recognizer.feed(Float32List(sampleRate * leadSeconds)),
        ...recognizer.feed(audio),
        ...recognizer.end(),
      ];
      // A final that began in quiet starts with the engine's sign of it (TSM_HEAD_HEARD): word to the grader, not text.
      return [for (final e in events.whereType<FinalEvent>()) e.text.startsWith('\u06DF') ? e.text.substring(1) : e.text];
    } finally {
      recognizer.dispose();
    }
  }

  @override
  String readable(String phonemes) {
    final n = _live();
    final (text, count) = n.cps(phonemes);
    final buf = n.alloc(12);
    n.u32.fillRange(buf >> 2, (buf >> 2) + 3, 0);
    n.x.tsm_text_readable(text, count, buf);
    final out = n.str(n.u32[buf >> 2], n.i32[(buf + 4) >> 2]);
    n.x
      ..tsm_buf_free(buf)
      ..free(buf)
      ..free(text);
    return out;
  }

  @override
  void dispose() {
    if (_closed) return;
    _closed = true;
    _n.x.tsm_table_free(_table);
    if (_model != 0) _n.x.tsm_model_free(_model);
    if (_modelData != 0) _n.x.free(_modelData);
  }
}

abstract base class _Owned {
  final _WebTasmee _owner;
  int _p;

  _Owned(this._owner, this._p);

  _Module get _n => _owner._n;

  int _live() {
    if (_p == 0 || _owner._closed) throw StateError('tasmee: used after dispose()');
    return _p;
  }

  /// The pointer to free now, or 0 when there is nothing left to free (the engine is gone,
  /// and its memory with it, or this was disposed before).
  int _release() {
    final p = _owner._closed ? 0 : _p;
    _p = 0;
    return p;
  }
}

final class _WebChecker extends _Owned implements Checker {
  @override
  final int sura;
  late final List<List<String>> _expected;
  List<Ayah>? _ayahs;

  _WebChecker(_WebTasmee owner, this.sura, int first, int last, String? Function(int, int)? lastWords)
      : super(owner, owner._n.x.tsm_checker_new(owner._model, owner._table, sura, first, last)) {
    if (_p == 0) throw TasmeeException('no ayat $sura:$first${last > 0 ? '-$last' : '...'} in the span table');
    final n = _n;
    final shape = _session((a, w, _) => n.str(n.x.tsm_checker_expected(_p, a, w, n.out), n.i32[n.out >> 2]));
    _expected = [for (final (_, _, words) in shape) words];
    if (lastWords != null) {
      for (var a = 0; a < shape.length; a++) {
        final (text, count) = n.cps(lastWords(shape[a].$1, shape[a].$3.length - 1) ?? '');
        n.x
          ..tsm_checker_set_last_word(_p, a, text, count)
          ..free(text);
      }
    }
  }

  /// The session's ayahs as (number, complete, words), each word made by [word] from its
  /// ayah index, its own index and its address.
  List<(int, bool, List<T>)> _session<T>(T Function(int a, int w, int address) word) {
    final n = _n, s = n.x.tsm_checker_session(_p);
    final ayahs = n.u32[s >> 2], count = n.i32[(s + 4) >> 2];
    final out = <(int, bool, List<T>)>[];
    for (var a = 0; a < count; a++) {
      final at = ayahs + _ayahBytes * a;
      final number = n.i32[at >> 2], complete = n.u8[at + 4] != 0;
      final words = n.u32[(at + 8) >> 2], nWords = n.i32[(at + 12) >> 2];
      out.add((number, complete, [for (var w = 0; w < nWords; w++) word(a, w, words + _wordBytes * w)]));
    }
    return out;
  }

  bool _changed(int changed) {
    if (changed != 0) _ayahs = null;
    return changed != 0;
  }

  @override
  bool feed(Float32List samples) {
    final p = _live();
    if (samples.isEmpty) return false;
    final audio = _n.floats(samples);
    try {
      return _changed(_n.x.tsm_checker_feed(p, audio, samples.length));
    } finally {
      _n.x.free(audio);
    }
  }

  @override
  bool feedPcm16(Int16List samples) => feed(pcm16ToFloat(samples));

  @override
  bool end() => _changed(_n.x.tsm_checker_end(_live()));

  @override
  bool hear(String phonemes, {bool isFinal = true}) {
    final p = _live();
    final (text, count) = _n.cps(phonemes);
    try {
      return _changed(_n.x.tsm_checker_hear(p, text, count, isFinal ? 1 : 0));
    } finally {
      _n.x.free(text);
    }
  }

  @override
  List<Ayah> get ayahs {
    final cached = _ayahs;
    if (cached != null) return cached;
    _live();
    final n = _n;
    final session = _session((a, w, at) {
      final status = WordStatus.values[n.i32[at >> 2]], reason = n.i32[(at + 4) >> 2];
      return Word(
        index: w,
        expected: _expected[a][w],
        status: status,
        reason: status == WordStatus.harakat ? MistakeReason.of(reason) : null,
        heard: n.str(n.u32[(at + 12) >> 2], n.i32[(at + 16) >> 2]),
        excluded: n.u8[at + 8] != 0,
      );
    });
    return _ayahs = List.unmodifiable([
      for (final (number, complete, words) in session)
        Ayah(number: number, complete: complete, words: List.unmodifiable(words)),
    ]);
  }

  @override
  bool get done => _n.x.tsm_checker_done(_live()) != 0;

  @override
  int get currentAyah => _n.x.tsm_checker_current_ayah(_live());

  @override
  String get error => _n.cstr(_n.x.tsm_checker_error(_live()));

  @override
  ({double level, bool speech}) get level {
    final level = _n.x.tsm_checker_level(_live(), _n.out);
    return (level: level, speech: _n.u8[_n.out] != 0);
  }

  @override
  void dispose() {
    final p = _release();
    if (p != 0) _n.x.tsm_checker_free(p);
  }
}

final class _WebRecognizer extends _Owned implements Recognizer {
  Float32List _left = Float32List(0);

  _WebRecognizer(_WebTasmee owner) : super(owner, owner._n.x.tsm_engine_new(owner._model)) {
    if (_p == 0) throw const TasmeeException('out of memory');
  }

  @override
  List<RecognizerEvent> feed(Float32List samples) {
    final p = _live();
    final events = <RecognizerEvent>[];
    var all = samples;
    if (_left.isNotEmpty) {
      all = Float32List(_left.length + samples.length)
        ..setAll(0, _left)
        ..setAll(_left.length, samples);
    }
    var at = 0;
    for (; all.length - at >= chunkSamples; at += chunkSamples) {
      final chunk = _n.floats(all, at, chunkSamples);
      _n.x
        ..tsm_engine_feed(p, chunk, chunkSamples)
        ..free(chunk);
      _poll(p, events);
    }
    _left = all.sublist(at);
    return events;
  }

  @override
  List<RecognizerEvent> end() {
    final p = _live();
    final events = <RecognizerEvent>[];
    if (_left.isNotEmpty) {
      final rest = _n.floats(_left);
      _n.x
        ..tsm_engine_feed(p, rest, _left.length)
        ..free(rest);
      _left = Float32List(0);
      _poll(p, events);
    }
    _n.x.tsm_engine_end(p);
    _poll(p, events);
    return events;
  }

  @override
  void resetAyah() => _n.x.tsm_engine_reset_ayah(_live());

  void _poll(int p, List<RecognizerEvent> events) {
    final n = _n, e = n.alloc(_eventBytes);
    while (n.x.tsm_engine_poll(p, e) != 0) {
      final text = n.u32[(e + 4) >> 2], count = n.i32[(e + 8) >> 2];
      events.add(switch (n.i32[e >> 2]) {
        0 => PartialEvent(n.str(text, count)),
        1 => FinalEvent(n.str(text, count)),
        2 => LevelEvent(n.f32[(e + 12) >> 2], n.u8[e + 16] != 0),
        _ => ErrorEvent(n.cstr(n.u32[(e + 20) >> 2])),
      });
    }
    n.x.free(e);
  }

  @override
  void dispose() {
    final p = _release();
    if (p != 0) _n.x.tsm_engine_free(p);
  }
}

final class _WebLocator extends _Owned implements Locator {
  _WebLocator(_WebTasmee owner) : super(owner, owner._n.x.tsm_locator_from_table(owner._table)) {
    if (_p == 0) throw const TasmeeException('out of memory');
  }

  @override
  LocateResult locate(String heard) {
    final p = _live(), n = _n;
    final (text, count) = n.cps(heard);
    final r = n.alloc(_locateBytes);
    n.x.tsm_locator_locate(r, p, text, count);
    final at = r >> 2, i32 = n.i32;
    final kind = LocateKind.values[i32[at]];
    final out = kind == LocateKind.found
        ? LocateResult(kind, sura: i32[at + 1], ayah: i32[at + 2], word: i32[at + 3], heardStart: i32[at + 4])
        : LocateResult(kind);
    n.x
      ..free(r)
      ..free(text);
    return out;
  }

  @override
  void dispose() {
    final p = _release();
    if (p != 0) _n.x.tsm_locator_free(p);
  }
}
