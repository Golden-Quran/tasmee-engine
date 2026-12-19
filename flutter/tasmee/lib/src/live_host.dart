// The far end of LiveTasmee: an engine and its checkers, driven by messages. On native
// platforms it runs in an isolate (live_isolate.dart); on the web, where there are none, in
// the page's own thread (live_inline.dart).
import 'dart:typed_data';

import 'api.dart';
import 'types.dart';

/// A checker's state as it crosses to the app: null [ayahs] means unchanged since the last.
typedef HostState = ({List<Ayah>? ayahs, int currentAyah, bool done, String error, double level, bool speech});

final class EngineHost {
  Tasmee? _tasmee;
  final _checkers = <int, Checker>{};

  /// One request: its name and arguments in, its result out. Errors are thrown.
  Future<Object?> handle(String op, List<Object?> args) async {
    switch (op) {
      case 'load':
        final tasmee = _tasmee = await Tasmee.load(
          spans: args[0] as Uint8List,
          model: args[1] as Uint8List?,
          wasm: args[2] as Uint8List?,
          wasmNoSimd: args[3] as Uint8List?,
        );
        return (tasmee.version, tasmee.kernels);
      case 'open':
        final lastWords = args[4] as Map<int, String>?;
        final checker = _tasmee!.checker(
          args[1] as int,
          first: args[2] as int,
          last: args[3] as int?,
          lastWords: lastWords == null ? null : (ayah, _) => lastWords[ayah],
        );
        _checkers[args[0] as int] = checker;
        return _state(checker, true);
      case 'feed':
        final checker = _checkers[args[0] as int]!;
        final audio = args[1];
        return _state(checker, audio is Int16List ? checker.feedPcm16(audio) : checker.feed(audio as Float32List));
      case 'end':
        final checker = _checkers[args[0] as int]!;
        return _state(checker, checker.end());
      case 'hear':
        final checker = _checkers[args[0] as int]!;
        return _state(checker, checker.hear(args[1] as String, isFinal: args[2] as bool));
      case 'close':
        _checkers.remove(args[0] as int)?.dispose();
        return null;
      case 'shutdown':
        for (final checker in _checkers.values) {
          checker.dispose();
        }
        _checkers.clear();
        _tasmee?.dispose();
        _tasmee = null;
        return null;
    }
    throw ArgumentError('unknown request $op');
  }

  HostState _state(Checker checker, bool changed) {
    final level = checker.level;
    return (
      ayahs: changed ? checker.ayahs : null,
      currentAyah: checker.currentAyah,
      done: checker.done,
      error: checker.error,
      level: level.level,
      speech: level.speech,
    );
  }
}

/// How requests reach an [EngineHost].
abstract interface class Transport {
  /// Requests are answered in the order they were made.
  Future<Object?> call(String op, List<Object?> args);

  Future<void> close();
}
