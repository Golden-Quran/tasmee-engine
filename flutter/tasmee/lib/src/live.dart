import 'dart:async';
import 'dart:typed_data';

import 'live_host.dart';
import 'live_inline.dart' if (dart.library.io) 'live_isolate.dart' as transport;
import 'types.dart';

/// A [LiveChecker]'s session as it stands.
final class LiveState {
  /// The passage. The same list as the state before when nothing in it changed, so a widget
  /// can skip its rebuild with `identical`.
  final List<Ayah> ayahs;

  /// The index, in [ayahs], of the ayah the reciter is on.
  final int currentAyah;

  /// Every ayah is complete: nothing fed after this is heard.
  final bool done;

  /// "", "mic-silent" (ten seconds of near-silence from the start of a microphone session:
  /// a capture problem) or "engine-crashed".
  final String error;

  /// For a meter: 0..1, and whether the gate hears a voice.
  final double level;
  final bool speech;

  const LiveState({
    required this.ayahs,
    this.currentAyah = 0,
    this.done = false,
    this.error = '',
    this.level = 0,
    this.speech = false,
  });
}

/// The engine for an app: loaded once, working off the UI thread (an isolate; on the web,
/// where there are none, between frames).
///
/// ```dart
/// final tasmee = await LiveTasmee.start(model: modelBytes, spans: spansBytes);
/// final checker = await tasmee.checker(1, first: 1, last: 7);
/// checker.states.listen((state) => setState(() => _state = state));
/// microphone.listen(checker.feedPcm16);     // 16 kHz mono PCM16 from any recorder plugin
/// ...
/// await checker.end();                      // the last take is finished and graded
/// await tasmee.close();
/// ```
final class LiveTasmee {
  final Transport _transport;

  /// The library's version, e.g. "0.4.7".
  final String version;

  /// The kernels the engine runs here: "neon-dotprod", "avx2", "simd128", ...
  final String kernels;

  int _lastChecker = 0;

  LiveTasmee._(this._transport, this.version, this.kernels);

  /// Loads the engine from the bytes of its files (see [Tasmee.load]): [spans] is
  /// word_spans.json, [model] is model.tsm, and on the web [wasm] is tasmee.wasm.
  static Future<LiveTasmee> start({
    required Uint8List spans,
    Uint8List? model,
    Uint8List? wasm,
    Uint8List? wasmNoSimd,
  }) async {
    final link = await transport.connect();
    try {
      final (version, kernels) = await link.call('load', [spans, model, wasm, wasmNoSimd]) as (String, String);
      return LiveTasmee._(link, version, kernels);
    } catch (_) {
      await link.close();
      rethrow;
    }
  }

  /// A checker for ayat [first]..[last] of [sura] ([last] omitted: to the end of the sura).
  /// [lastWords] may give, by ayah number, the mushaf text of each ayah's last word.
  Future<LiveChecker> checker(int sura, {int first = 1, int? last, Map<int, String>? lastWords}) async {
    final id = ++_lastChecker;
    final state = await _transport.call('open', [id, sura, first, last, lastWords]) as HostState;
    return LiveChecker._(_transport, id, sura, state);
  }

  /// Stops the engine and frees it. Every checker made from it is dead afterwards.
  Future<void> close() => _transport.close();
}

/// One passage being checked as it is recited.
final class LiveChecker {
  final Transport _transport;
  final int _id;
  final int sura;
  final _states = StreamController<LiveState>.broadcast();
  LiveState _state;
  bool _closed = false;

  LiveChecker._(this._transport, this._id, this.sura, HostState first) : _state = const LiveState(ayahs: []) {
    _state = _next(first);
  }

  /// The session as it stands.
  LiveState get state => _state;

  /// Every state after the first: one for each piece of audio fed (for the meter), with
  /// [LiveState.ayahs] a new list only when the grading changed.
  Stream<LiveState> get states => _states.stream;

  /// Audio as it arrives, any amount: 16 kHz mono floats in -1..1.
  void feed(Float32List samples) => _send('feed', [_id, samples]);

  /// The same from PCM16, as most microphone plugins deliver it.
  void feedPcm16(Int16List samples) => _send('feed', [_id, samples]);

  /// The microphone closed: the open take is finished and judged. Audio fed after this is a
  /// new microphone session going on with the same passage.
  Future<LiveState> end() => _send('end', [_id]);

  /// Grades a transcript in the phoneme script in place of audio.
  Future<LiveState> hear(String phonemes, {bool isFinal = true}) => _send('hear', [_id, phonemes, isFinal]);

  /// Frees the checker. Nothing is reported afterwards.
  Future<void> close() async {
    if (_closed) return;
    _closed = true;
    await _transport.call('close', [_id]).catchError((Object _) => null);
    await _states.close();
  }

  LiveState _next(HostState h) => LiveState(
        ayahs: h.ayahs ?? _state.ayahs,
        currentAyah: h.currentAyah,
        done: h.done,
        error: h.error,
        level: h.level,
        speech: h.speech,
      );

  Future<LiveState> _send(String op, List<Object?> args) async {
    if (_closed) return _state;
    try {
      final reply = await _transport.call(op, args) as HostState;
      if (_closed) return _state;
      _state = _next(reply);
      _states.add(_state);
    } catch (e, stack) {
      if (!_closed) _states.addError(e, stack);
    }
    return _state;
  }
}
