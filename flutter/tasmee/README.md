# Tasmee for Dart and Flutter

The Tasmee engine in a Dart package: a reciter reads the Quran aloud and every word is marked
as they go, on the device, with no server. One API on Android, iOS, macOS, Linux, Windows
and the web. On native platforms it calls the C engine through `dart:ffi` (the package's
build hook compiles `c/src` for the target; there is no plugin code to register); on the web
it runs the same code as WebAssembly. All of them give the same verdicts as the Android and
iOS libraries.

```yaml
# pubspec.yaml
dependencies:
  tasmee:
    git:
      url: https://github.com/Golden-Quran/tasmee-engine
      path: flutter/tasmee
      ref: main            # or a release tag
```

It is not on pub.dev: the package builds the C sources of the repository it sits in. Dart
3.10 / Flutter 3.38 or later (build hooks), and the platform's C compiler, which a Flutter
toolchain already has (Xcode, the NDK, Visual Studio, clang on Linux).

## The files

The package carries no data. An app bundles the engine's files as assets and hands their
bytes over:

| File | From | Size |
|---|---|---|
| `model.tsm` | `Sources/TasmeeEngine/Model/tasmee/` | 24.6 MB ([CC BY-SA 4.0](../../MODEL_LICENSE.md): credit it in the app) |
| `word_spans.json` | `Sources/TasmeeEngine/Resources/tasmee/` | 1.7 MB |
| `tasmee.wasm`, `tasmee-nosimd.wasm` | `web/dist/`, built by `node web/build.mjs` | 0.2 MB; the web only |

## Use

```dart
import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/services.dart' show rootBundle;
import 'package:tasmee/tasmee.dart';

Future<Uint8List> asset(String name) async =>
    (await rootBundle.load('assets/tasmee/$name')).buffer.asUint8List();

// Once: the engine in its own isolate, so the UI never waits for it.
final tasmee = await LiveTasmee.start(
  spans: await asset('word_spans.json'),
  model: await asset('model.tsm'),
  wasm: kIsWeb ? await asset('tasmee.wasm') : null,
  wasmNoSimd: kIsWeb ? await asset('tasmee-nosimd.wasm') : null,
);

// A passage: Al-Fatiha. `first:` and `last:` narrow it.
final checker = await tasmee.checker(1);
checker.states.listen((state) {
  // state.ayahs[i].words[j]: expected, status (pending, current, correct, harakat, wrong),
  // reason (vowel, madd, ghunnah, qalqalah) and heard; state.currentAyah, state.done,
  // state.level and state.speech for a meter, state.error ("mic-silent", ...).
});

checker.feedPcm16(samples);      // 16 kHz mono, as the microphone delivers it
await checker.end();             // the microphone closed: the last take is graded
await checker.close();
```

The package opens no microphone: any recorder that gives 16 kHz mono PCM will do. With
[`record`](https://pub.dev/packages/record):

```dart
final recorder = AudioRecorder();
if (await recorder.hasPermission()) {
  final audio = await recorder.startStream(const RecordConfig(
    encoder: AudioEncoder.pcm16bits, sampleRate: 16000, numChannels: 1,
    autoGain: false, echoCancel: false, noiseSuppress: false));   // the model wants the voice as it is
  audio.listen((bytes) => checker.feedPcm16(bytes.buffer.asInt16List(bytes.offsetInBytes, bytes.length ~/ 2)));
}
```

(`example/lib/main.dart` also carries the odd byte a buffer may end on.) The app declares the
microphone itself: `RECORD_AUDIO` on Android, `NSMicrophoneUsageDescription` on iOS and
macOS, the `com.apple.security.device.audio-input` entitlement in a sandboxed macOS app.

`Tasmee.load(...)` is the same engine on the calling thread, for a command-line tool, a
server or an isolate of your own: `check(audio, sura)` grades a whole recording,
`checker(sura)` one as it arrives, `transcribe`, `recognizer()`, `locator()` (which ayah is
being read), `readable(phonemes)`; `decodeWav(bytes)` reads a 16 kHz mono 16-bit WAV file.
`Tasmee.open(spans: path, model: path)` loads from files (not on the web).

## Example

`example/` is a small app for all six platforms: pick a passage, press Start, recite.

```bash
cd flutter/tasmee
dart run tool/example_assets.dart     # the model and the table into example/assets/tasmee (not in git)
cd example
flutter run -d linux                  # or windows, macos, an Android or iOS device
flutter run -d chrome                 # after `node web/build.mjs` and example_assets.dart again
```

## Tests

```bash
dart test                             # native: the hook builds the engine for this machine
node ../../web/build.mjs && dart run tool/web_test_data.dart
dart test -p chrome                   # the same tests in a browser, over the WebAssembly module
dart test -p chrome --compiler dart2wasm
(cd example && flutter test)
```
