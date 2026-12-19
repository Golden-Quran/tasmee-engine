// The engine as WebAssembly through dart:js_interop, in a browser:
//
//     node ../../web/build.mjs && dart run tool/web_test_data.dart
//     dart test -p chrome            (and again with --compiler dart2wasm)
@TestOn('browser')
library;

import 'dart:js_interop';
import 'dart:typed_data';

import 'package:test/test.dart';

import 'shared.dart';

@JS('fetch')
external JSPromise<_Response> _fetch(JSString url);

extension type _Response(JSObject _) implements JSObject {
  external bool get ok;
  external JSPromise<JSArrayBuffer> arrayBuffer();
}

/// A file tool/web_test_data.dart put in test/data, which the test runner serves.
Future<Uint8List> _file(String name) async {
  final response = await _fetch('data/$name'.toJS).toDart;
  if (!response.ok) fail('test/data/$name is missing: run `dart run tool/web_test_data.dart` first');
  return (await response.arrayBuffer().toDart).toDart.asUint8List();
}

void main() {
  sharedTests(
    () async => (
      spans: await _file('word_spans.json'),
      model: await _file('model.tsm'),
      wasm: await _file('tasmee.wasm'),
      wasmNoSimd: await _file('tasmee-nosimd.wasm'),
    ),
    kernels: {'simd128', 'portable'},
  );
}
