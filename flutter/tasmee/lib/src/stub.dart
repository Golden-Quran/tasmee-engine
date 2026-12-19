import 'dart:typed_data';

import 'api.dart';

Never _unsupported() => throw UnsupportedError('package:tasmee runs where dart:ffi or dart:js_interop is');

Future<Tasmee> load({required Uint8List spans, Uint8List? model, Uint8List? wasm, Uint8List? wasmNoSimd}) =>
    _unsupported();

Future<Tasmee> open({required String spans, String? model}) => _unsupported();
