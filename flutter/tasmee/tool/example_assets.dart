// Puts the engine's files into example/assets/tasmee (not in git): the model and the span
// table for every platform, and the WebAssembly modules web/build.mjs built, which only the
// web build loads. Run from this package's directory before building the example.
import 'dart:io';

void main() {
  const data = {
    'model.tsm': '../../Sources/TasmeeEngine/Model/tasmee/model.tsm',
    'word_spans.json': '../../Sources/TasmeeEngine/Resources/tasmee/word_spans.json',
  };
  const modules = {
    'tasmee.wasm': '../../web/dist/tasmee.wasm',
    'tasmee-nosimd.wasm': '../../web/dist/tasmee-nosimd.wasm',
  };
  const to = 'example/assets/tasmee';
  Directory(to).createSync(recursive: true);
  for (final MapEntry(key: name, value: source) in data.entries) {
    if (!File(source).existsSync()) {
      stderr.writeln('$source is missing');
      exit(1);
    }
    File(source).copySync('$to/$name');
  }
  var web = true;
  for (final MapEntry(key: name, value: source) in modules.entries) {
    if (File(source).existsSync()) {
      File(source).copySync('$to/$name');
    } else {
      web = false;
    }
  }
  stdout.writeln('$to is ready${web ? '' : ' for native builds; for the web, run `node web/build.mjs` in the repository and this again'}');
}
