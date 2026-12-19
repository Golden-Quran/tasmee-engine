// The engine through dart:ffi, built by hook/build.dart: `dart test` in this directory.
@TestOn('vm')
library;

import 'dart:io';
import 'dart:typed_data';

import 'package:tasmee/tasmee.dart';
import 'package:test/test.dart';

import 'shared.dart';

const _repo = '../..';
const _spans = '$_repo/Sources/TasmeeEngine/Resources/tasmee/word_spans.json';
const _model = '$_repo/Sources/TasmeeEngine/Model/tasmee/model.tsm';

void main() {
  sharedTests(
    () async => (spans: await File(_spans).readAsBytes(), model: await File(_model).readAsBytes(), wasm: null, wasmNoSimd: null),
    kernels: {'portable', 'sse2', 'avx2', 'avx2-vnni', 'neon', 'neon-dotprod'},
  );

  test('opens from files, and has the version the repository builds', () async {
    final tasmee = await Tasmee.open(spans: _spans, model: _model);
    final gradle = File('$_repo/android/tasmee/build.gradle.kts').readAsStringSync();
    expect(tasmee.version, RegExp(r'"VERSION"\)\.orElse\("([^"]*)"\)').firstMatch(gradle)![1]);
    expect(File('pubspec.yaml').readAsStringSync(), contains('version: ${tasmee.version}\n'));
    expect(tasmee.transcribe(Float32List(16000)), isEmpty);
    tasmee.dispose();
    await expectLater(Tasmee.open(spans: _spans, model: 'no such file'), throwsA(isA<TasmeeException>()));
    await expectLater(Tasmee.open(spans: 'no such file'), throwsA(isA<FileSystemException>()));
  });
}
