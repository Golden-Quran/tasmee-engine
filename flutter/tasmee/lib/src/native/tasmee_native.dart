// The engine through dart:ffi: Android, iOS, macOS, Linux and Windows.
import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import '../api.dart';
import '../types.dart';
import 'bindings.dart' as c;

Future<Tasmee> load({required Uint8List spans, Uint8List? model, Uint8List? wasm, Uint8List? wasmNoSimd}) async =>
    NativeTasmee._load(spans, model, null);

Future<Tasmee> open({required String spans, String? model}) async =>
    NativeTasmee._load(await File(spans).readAsBytes(), null, model);

/// A string as code points in native memory. Free the pointer.
(c.Cps, int) _cps(String text) {
  final runes = text.runes.toList(growable: false);
  final p = malloc<Uint32>(runes.isEmpty ? 1 : runes.length);
  p.asTypedList(runes.length).setAll(0, runes);
  return (p, runes.length);
}

String _str(c.Cps p, int n) => p == nullptr || n <= 0 ? '' : String.fromCharCodes(p.asTypedList(n));

final class NativeTasmee implements Tasmee, Finalizable {
  // Frees what a dropped object still holds. dispose() is the way; these are the net.
  static final _freeModel = NativeFinalizer(Native.addressOf<c.FreeFunction>(c.tsm_model_free));
  static final _freeTable = NativeFinalizer(Native.addressOf<c.FreeFunction>(c.tsm_table_free));
  static final _freeData = NativeFinalizer(malloc.nativeFree);

  final c.Handle _table, _model;
  final Pointer<Uint8> _modelData; // the model's bytes, which it reads in place
  bool _closed = false;

  NativeTasmee._(this._table, this._model, this._modelData) {
    _freeTable.attach(this, _table, detach: this);
    if (_model != nullptr) _freeModel.attach(this, _model, detach: this);
    if (_modelData != nullptr) _freeData.attach(this, _modelData.cast(), detach: this);
  }

  static NativeTasmee _load(Uint8List spans, Uint8List? modelBytes, String? modelPath) {
    final json = malloc<Uint8>(spans.isEmpty ? 1 : spans.length);
    json.asTypedList(spans.length).setAll(0, spans);
    final table = c.tsm_table_parse(json.cast(), spans.length);
    malloc.free(json);
    if (table == nullptr) throw const TasmeeException('word_spans.json is damaged');

    c.Handle model = nullptr;
    Pointer<Uint8> data = nullptr;
    if (modelBytes != null || modelPath != null) {
      final error = calloc<Pointer<Utf8>>();
      if (modelPath != null) {
        final path = modelPath.toNativeUtf8(); // UTF-8 on every platform (tasmee.h)
        model = c.tsm_model_load(path, error);
        malloc.free(path);
      } else {
        data = malloc<Uint8>(modelBytes!.isEmpty ? 1 : modelBytes.length);
        data.asTypedList(modelBytes.length).setAll(0, modelBytes);
        model = c.tsm_model_from_memory(data.cast(), modelBytes.length, 0, error);
      }
      final message = error.value == nullptr ? 'cannot load the model' : error.value.toDartString();
      calloc.free(error);
      if (model == nullptr) {
        if (data != nullptr) malloc.free(data);
        c.tsm_table_free(table);
        throw TasmeeException('model.tsm: $message');
      }
    }
    return NativeTasmee._(table, model, data);
  }

  void _live() {
    if (_closed) throw StateError('tasmee: used after dispose()');
  }

  @override
  String get version => c.tsm_version().toDartString();

  @override
  String get kernels => c.tsm_kernels().toDartString();

  @override
  int get ayat {
    _live();
    return c.tsm_table_size(_table);
  }

  @override
  Checker checker(int sura, {int first = 1, int? last, String? Function(int ayah, int wordIndex)? lastWords}) {
    _live();
    return _NativeChecker(this, sura, first, last ?? 0, lastWords);
  }

  @override
  Recognizer recognizer() {
    _live();
    if (_model == nullptr) throw StateError('tasmee: loaded without the model');
    return _NativeRecognizer(this);
  }

  @override
  Locator locator() {
    _live();
    return _NativeLocator(this);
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
    final (text, n) = _cps(phonemes);
    final buf = calloc<c.TsmBuf>();
    try {
      c.tsm_text_readable(text, n, buf);
      return _str(buf.ref.p, buf.ref.n);
    } finally {
      c.tsm_buf_free(buf);
      calloc.free(buf);
      malloc.free(text);
    }
  }

  @override
  void dispose() {
    if (_closed) return;
    _closed = true;
    _freeTable.detach(this);
    _freeModel.detach(this);
    _freeData.detach(this);
    c.tsm_table_free(_table);
    if (_model != nullptr) c.tsm_model_free(_model);
    if (_modelData != nullptr) malloc.free(_modelData);
  }
}

/// A native object made from an engine: it keeps the engine alive, and is dead once either
/// is disposed.
abstract base class _Owned implements Finalizable {
  final NativeTasmee _owner;
  c.Handle _p;

  _Owned(this._owner, this._p);

  NativeFinalizer get _free;

  void _attach() => _free.attach(this, _p, detach: this);

  c.Handle _live() {
    if (_p == nullptr || _owner._closed) throw StateError('tasmee: used after dispose()');
    return _p;
  }

  /// Returns the pointer to free now, or nullptr when there is nothing left to free.
  c.Handle _release() {
    final p = _p;
    if (p == nullptr) return nullptr;
    _p = nullptr;
    _free.detach(this);
    // The engine's dispose() leaves its checkers behind unfreed rather than free them under
    // the caller: they hold only their own memory, and are freed here.
    return p;
  }
}

final class _NativeChecker extends _Owned implements Checker {
  static final _freeChecker = NativeFinalizer(Native.addressOf<c.FreeFunction>(c.tsm_checker_free));

  @override
  final int sura;
  late final List<List<String>> _expected;
  List<Ayah>? _ayahs;

  _NativeChecker(NativeTasmee owner, this.sura, int first, int last, String? Function(int, int)? lastWords)
      : super(owner, c.tsm_checker_new(owner._model, owner._table, sura, first, last)) {
    if (_p == nullptr) {
      throw TasmeeException('no ayat $sura:$first${last > 0 ? '-$last' : '...'} in the span table');
    }
    _attach();
    final n = calloc<Int>();
    final session = c.tsm_checker_session(_p).ref;
    _expected = [
      for (var a = 0; a < session.n; a++)
        [
          for (var w = 0; w < session.ayahs[a].nWords; w++) _str(c.tsm_checker_expected(_p, a, w, n), n.value),
        ],
    ];
    calloc.free(n);
    if (lastWords != null) {
      for (var a = 0; a < session.n; a++) {
        final (text, count) = _cps(lastWords(session.ayahs[a].number, session.ayahs[a].nWords - 1) ?? '');
        c.tsm_checker_set_last_word(_p, a, text, count);
        malloc.free(text);
      }
    }
  }

  @override
  NativeFinalizer get _free => _freeChecker;

  bool _changed(bool changed) {
    if (changed) _ayahs = null;
    return changed;
  }

  @override
  bool feed(Float32List samples) {
    final p = _live();
    if (samples.isEmpty) return false;
    final audio = malloc<Float>(samples.length);
    try {
      audio.asTypedList(samples.length).setAll(0, samples);
      return _changed(c.tsm_checker_feed(p, audio, samples.length));
    } finally {
      malloc.free(audio);
    }
  }

  @override
  bool feedPcm16(Int16List samples) {
    final p = _live();
    if (samples.isEmpty) return false;
    final audio = malloc<Int16>(samples.length);
    try {
      audio.asTypedList(samples.length).setAll(0, samples);
      return _changed(c.tsm_checker_feed_pcm16(p, audio, samples.length));
    } finally {
      malloc.free(audio);
    }
  }

  @override
  bool end() => _changed(c.tsm_checker_end(_live()));

  @override
  bool hear(String phonemes, {bool isFinal = true}) {
    final p = _live();
    final (text, n) = _cps(phonemes);
    try {
      return _changed(c.tsm_checker_hear(p, text, n, isFinal));
    } finally {
      malloc.free(text);
    }
  }

  @override
  List<Ayah> get ayahs {
    final cached = _ayahs;
    if (cached != null) return cached;
    final session = c.tsm_checker_session(_live()).ref;
    final out = <Ayah>[];
    for (var a = 0; a < session.n; a++) {
      final ayah = session.ayahs[a];
      final words = <Word>[];
      for (var w = 0; w < ayah.nWords; w++) {
        final word = ayah.words[w];
        final status = WordStatus.values[word.status];
        words.add(Word(
          index: w,
          expected: _expected[a][w],
          status: status,
          reason: status == WordStatus.harakat ? MistakeReason.of(word.reason) : null,
          heard: _str(word.spoken, word.spokenLen),
          excluded: word.excluded,
        ));
      }
      out.add(Ayah(number: ayah.number, complete: ayah.complete, words: List.unmodifiable(words)));
    }
    return _ayahs = List.unmodifiable(out);
  }

  @override
  bool get done => c.tsm_checker_done(_live());

  @override
  int get currentAyah => c.tsm_checker_current_ayah(_live());

  @override
  String get error {
    final reason = c.tsm_checker_error(_live());
    return reason == nullptr ? '' : reason.toDartString();
  }

  @override
  ({double level, bool speech}) get level {
    final speech = calloc<Bool>();
    try {
      final level = c.tsm_checker_level(_live(), speech);
      return (level: level, speech: speech.value);
    } finally {
      calloc.free(speech);
    }
  }

  @override
  void dispose() {
    final p = _release();
    if (p != nullptr) c.tsm_checker_free(p);
  }
}

final class _NativeRecognizer extends _Owned implements Recognizer {
  static final _freeEngine = NativeFinalizer(Native.addressOf<c.FreeFunction>(c.tsm_engine_free));

  Float32List _left = Float32List(0);

  _NativeRecognizer(NativeTasmee owner) : super(owner, c.tsm_engine_new(owner._model)) {
    if (_p == nullptr) throw const TasmeeException('out of memory');
    _attach();
  }

  @override
  NativeFinalizer get _free => _freeEngine;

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
    final chunk = malloc<Float>(chunkSamples);
    try {
      var at = 0;
      for (; all.length - at >= chunkSamples; at += chunkSamples) {
        chunk.asTypedList(chunkSamples).setRange(0, chunkSamples, all, at);
        c.tsm_engine_feed(p, chunk, chunkSamples);
        _poll(p, events);
      }
      _left = Float32List.sublistView(all, at).sublist(0);
    } finally {
      malloc.free(chunk);
    }
    return events;
  }

  @override
  List<RecognizerEvent> end() {
    final p = _live();
    final events = <RecognizerEvent>[];
    if (_left.isNotEmpty) {
      final rest = malloc<Float>(_left.length);
      rest.asTypedList(_left.length).setAll(0, _left);
      c.tsm_engine_feed(p, rest, _left.length);
      malloc.free(rest);
      _left = Float32List(0);
      _poll(p, events);
    }
    c.tsm_engine_end(p);
    _poll(p, events);
    return events;
  }

  @override
  void resetAyah() => c.tsm_engine_reset_ayah(_live());

  void _poll(c.Handle p, List<RecognizerEvent> events) {
    final event = calloc<c.TsmEvent>();
    try {
      while (c.tsm_engine_poll(p, event)) {
        final e = event.ref;
        events.add(switch (e.kind) {
          0 => PartialEvent(_str(e.text, e.n)),
          1 => FinalEvent(_str(e.text, e.n)),
          2 => LevelEvent(e.level, e.speech),
          _ => ErrorEvent(e.reason == nullptr ? 'engine-crashed' : e.reason.toDartString()),
        });
      }
    } finally {
      calloc.free(event);
    }
  }

  @override
  void dispose() {
    final p = _release();
    if (p != nullptr) c.tsm_engine_free(p);
  }
}

final class _NativeLocator extends _Owned implements Locator {
  static final _freeLocator = NativeFinalizer(Native.addressOf<c.FreeFunction>(c.tsm_locator_free));

  _NativeLocator(NativeTasmee owner) : super(owner, c.tsm_locator_from_table(owner._table)) {
    if (_p == nullptr) throw const TasmeeException('out of memory');
    _attach();
  }

  @override
  NativeFinalizer get _free => _freeLocator;

  @override
  LocateResult locate(String heard) {
    final p = _live();
    final (text, n) = _cps(heard);
    try {
      final r = c.tsm_locator_locate(p, text, n);
      final kind = LocateKind.values[r.kind];
      return kind == LocateKind.found
          ? LocateResult(kind, sura: r.sura, ayah: r.ayah, word: r.word, heardStart: r.heardStart)
          : LocateResult(kind);
    } finally {
      malloc.free(text);
    }
  }

  @override
  void dispose() {
    final p = _release();
    if (p != nullptr) c.tsm_locator_free(p);
  }
}
