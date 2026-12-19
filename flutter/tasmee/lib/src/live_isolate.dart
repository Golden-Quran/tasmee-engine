// Native platforms: the engine in an isolate of its own, so hearing never holds up a frame.
import 'dart:async';
import 'dart:isolate';
import 'dart:typed_data';

import 'live_host.dart';

Future<Transport> connect() async {
  final port = ReceivePort();
  final isolate = await Isolate.spawn(_serve, port.sendPort, debugName: 'tasmee', errorsAreFatal: false);
  final messages = StreamIterator<Object?>(port);
  await messages.moveNext();
  return _Remote(isolate, port, messages, messages.current as SendPort);
}

/// The isolate: requests in order, one answer each.
Future<void> _serve(SendPort app) async {
  final requests = ReceivePort();
  app.send(requests.sendPort);
  final host = EngineHost();
  await for (final message in requests) {
    final (int id, String op, List<Object?> args) = message as (int, String, List<Object?>);
    try {
      // Large buffers arrive without a copy; the engine wants them as lists.
      final plain = [for (final a in args) a is TransferableTypedData ? a.materialize().asUint8List() : a];
      app.send((id, await host.handle(op, plain), null));
    } catch (e) {
      app.send((id, null, e.toString()));
    }
    if (op == 'shutdown') break;
  }
  requests.close();
}

final class _Remote implements Transport {
  final Isolate _isolate;
  final ReceivePort _port;
  final StreamIterator<Object?> _messages;
  final SendPort _requests;
  final _waiting = <int, Completer<Object?>>{};
  int _lastId = 0;
  bool _closed = false;

  _Remote(this._isolate, this._port, this._messages, this._requests) {
    _listen();
  }

  Future<void> _listen() async {
    while (await _messages.moveNext()) {
      final (int id, Object? result, String? error) = _messages.current as (int, Object?, String?);
      final waiting = _waiting.remove(id);
      if (error != null) {
        waiting?.completeError(StateError(error));
      } else {
        waiting?.complete(result);
      }
    }
  }

  @override
  Future<Object?> call(String op, List<Object?> args) {
    if (_closed) return Future.error(StateError('tasmee: used after close()'));
    final id = ++_lastId;
    final done = _waiting[id] = Completer<Object?>();
    // The model is 25 MB: handed over, not copied.
    final sent = [for (final a in args) a is Uint8List && a.length > 65536 ? TransferableTypedData.fromList([a]) : a];
    _requests.send((id, op, sent));
    return done.future;
  }

  @override
  Future<void> close() async {
    if (_closed) return;
    final done = call('shutdown', const []);
    _closed = true;
    await done.timeout(const Duration(seconds: 5), onTimeout: () => null);
    _isolate.kill();
    _port.close();
    for (final waiting in _waiting.values) {
      waiting.completeError(StateError('tasmee: closed'));
    }
    _waiting.clear();
  }
}
