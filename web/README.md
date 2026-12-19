# Tasmee for the web

The Tasmee engine as WebAssembly: a reciter reads the Quran aloud into the browser's
microphone and every word is marked as they go. Nothing leaves the page: the model runs in a
worker on the visitor's own machine. It is the same C code, model and grader as the Android,
iOS and Python packages, and gives the same verdicts.

```js
import { LiveChecker } from "tasmee/live";

const checker = await LiveChecker.create({
  sura: 1,                                          // Al-Fatiha, all of it
  onProgress(ayahs, currentAyah) { render(ayahs, currentAyah); },
  onComplete(ayahs) { showResult(ayahs); },
  onError(reason) { showError(reason); },           // "mic-unavailable", "mic-silent", "engine-crashed"
});
startButton.onclick = () => checker.start();        // the microphone opens on a click
stopButton.onclick = () => checker.stop();
```

`ayahs[i].words[j]` has `expected` (the word, readable Arabic), `status` (`"pending"`,
`"current"`, `"correct"`, `"harakat"`, `"wrong"`), `reason` (`"vowel"`, `"madd"`, `"ghunnah"`,
`"qalqalah"` for a harakat word) and `heard` (what was said instead).

## Build

`dist/` is not in git and the package is not on npm yet: build it from this repository with
the [Emscripten SDK](https://emscripten.org/docs/getting_started/downloads.html) on the PATH.

```bash
cd web
node build.mjs          # dist/tasmee.wasm, tasmee-nosimd.wasm, model.tsm, word_spans.json
node demo/serve.mjs     # the demo page, at the address it prints
npm pack                # tasmee-<version>.tgz, to install in an app: npm install path/to/tasmee-<version>.tgz
```

The CI run of every commit keeps the packed package as the `tasmee-web` artifact.

| File | Size | |
|---|---|---|
| `dist/tasmee.wasm` | 0.11 MB | the engine, with WebAssembly SIMD |
| `dist/tasmee-nosimd.wasm` | 0.10 MB | the same for a browser without SIMD; picked automatically |
| `dist/model.tsm` | 24.6 MB | the model ([CC BY-SA 4.0](../MODEL_LICENSE.md)); cache it long |
| `dist/word_spans.json` | 1.7 MB | the expected phonemes of all 6,236 ayat; 0.4 MB compressed |

Serve `.wasm` as `application/wasm`. No special headers are needed: there are no threads and
no `SharedArrayBuffer`. By default each file is fetched from `dist/` next to the module; pass
`files: { wasm, wasmNoSimd, model, spans }` (URLs, `Response`s or bytes) when a bundler or a
CDN puts them elsewhere, and `worker` / `worklet` when it moves `worker.js` or
`mic-worklet.js`. The microphone needs a secure page (HTTPS or localhost).

## The parts

| Import | What |
|---|---|
| `tasmee/live` | `LiveChecker`: microphone, worker and checker together. `start()`, `stop()`, `release()`; `feed(samples)` and `end()` for audio from elsewhere; `hear(phonemes)` for a transcript. |
| `tasmee` | `Tasmee.load()` on the calling thread (a worker of your own, or Node): `checker(sura, first, last)`, `check(audio, sura)` for a whole recording, `transcribe(audio)`, `recognizer()`, `locator()` (which ayah is being read), `readable(phonemes)`; `decodeWav(file)`. |
| `tasmee/mic` | `openMicrophone(onSamples)`: 16 kHz mono floats, with echo cancellation, noise suppression and automatic gain off (the model was trained on unprocessed recitation). |
| `tasmee/resample` | `Resampler(from, to = 16000)`: a streaming windowed-sinc resampler, for a browser that will not open the microphone at 16 kHz. |

Everything takes 16 kHz mono audio: `Float32Array` in -1..1 or `Int16Array`. A whole
recording in Node:

```js
import { readFileSync } from "node:fs";
import { Tasmee, decodeWav } from "tasmee";

const tasmee = await Tasmee.load();
for (const ayah of tasmee.check(decodeWav(readFileSync("recitation.wav")), 1))
  for (const word of ayah.words) console.log(ayah.number, word.expected, word.status, word.reason ?? "");
tasmee.free();
```

Objects hold memory inside the module: call `free()` (or `release()`) when done with one. A
forgotten one is freed when it is garbage-collected, which may be late.

One decoding step (0.64 s of audio) takes 37 ms in Node 22 on a 2.1 GHz Xeon core (22 ms for
the native build on the same core), and 209 ms in the module without SIMD: still three times
faster than the reciter. Not measured on a phone's browser.

## Tests

```bash
npm test                # the package in Node, and in headless Chromium when Playwright is installed
npm run test:c          # c/tests compiled to WebAssembly: the pinned hashes, SIMD and plain
```

The arithmetic is pinned like every other build's: both modules give the bits of the plain C
build (`c/tests/test_engine.c`), so a recitation is graded the same in the browser as on the
server.
