// The web: no isolates, so the engine runs in the page's own thread, one request per event
// loop turn so the page can draw between them.
import 'dart:async';

import 'live_host.dart';

Future<Transport> connect() async => _Inline();

final class _Inline implements Transport {
  final _host = EngineHost();
  Future<void> _last = Future.value();

  @override
  Future<Object?> call(String op, List<Object?> args) {
    final done = Completer<Object?>();
    _last = _last.then((_) => Future(() async {
          try {
            done.complete(await _host.handle(op, args));
          } catch (e, stack) {
            done.completeError(e, stack);
          }
        }));
    return done.future;
  }

  @override
  Future<void> close() => call('shutdown', const []);
}
