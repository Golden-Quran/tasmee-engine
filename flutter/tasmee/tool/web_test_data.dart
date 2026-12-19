// Puts what the browser tests fetch into test/data (not in git): the WebAssembly modules
// web/build.mjs built, the model and the span table. Run from this package's directory.
import 'dart:io';

void main() {
  const files = {
    'tasmee.wasm': '../../web/dist/tasmee.wasm',
    'tasmee-nosimd.wasm': '../../web/dist/tasmee-nosimd.wasm',
    'model.tsm': '../../Sources/TasmeeEngine/Model/tasmee/model.tsm',
    'word_spans.json': '../../Sources/TasmeeEngine/Resources/tasmee/word_spans.json',
  };
  Directory('test/data').createSync(recursive: true);
  for (final MapEntry(key: name, value: source) in files.entries) {
    if (!File(source).existsSync()) {
      stderr.writeln('$source is missing${name.endsWith('.wasm') ? ': run `node web/build.mjs` in the repository first' : ''}');
      exit(1);
    }
    File(source).copySync('test/data/$name');
  }
  stdout.writeln('test/data is ready');
}
