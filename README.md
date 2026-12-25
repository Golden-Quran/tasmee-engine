<div align="center">

# Tasmee Engine

### محرّك التسميع

**Offline Quran recitation checking for Android, iOS, the web, Flutter, Python and C:<br>phones, browsers, and Linux, Windows and macOS.**<br>
The reciter reads aloud; every word is marked as they go. On the device: no server, no account, no network.

[![CI](https://github.com/Golden-Quran/tasmee-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Golden-Quran/tasmee-engine/actions/workflows/ci.yml)
[![Maven Central](https://img.shields.io/maven-central/v/org.goldenquran/tasmee-engine?label=Maven%20Central)](https://central.sonatype.com/artifact/org.goldenquran/tasmee-engine)
[![PyPI](https://img.shields.io/pypi/v/tasmee?label=PyPI)](https://pypi.org/project/tasmee/)
[![Swift Package](https://img.shields.io/badge/Swift%20Package-iOS%2015%2B-F05138)](#ios)
[![Code: Unlicense](https://img.shields.io/badge/code-Unlicense-blue)](LICENSE)
[![Model: CC BY-SA 4.0](https://img.shields.io/badge/model-CC%20BY--SA%204.0-lightgrey)](MODEL_LICENSE.md)

[Website](https://goldenquran.org/open-source/) · [Quick start](#quick-start) · [How good is it](#how-good-is-it) · [Benchmark](#benchmark) · [Golden Quran app](https://play.google.com/store/apps/details?id=org.goldenquran.freesoft)

</div>

---

## What it checks

| | |
|---|---|
| ✅ **Correct** | the word as the mushaf has it |
| ❌ **Wrong** | another word, a word left out, or a slip into a similar ayah |
| 🟠 **Harakat** | the right word with a wrong short vowel, a madd not said at all, a muttasil or lazim madd cut to the length of a natural one, a نّ, a مّ or a hidden noon (ikhfa) said with no ghunnah, or a stop on ق ط ب ج د said with no qalqalah; the reason comes with it (`VOWEL`, `MADD`, `GHUNNAH`, `QALQALAH`) |

Repeating a word or going back over an ayah is not a mistake. The reciter may run one ayah
into the next, pause, breathe, or start anywhere in the passage. It is the engine behind
Tasmee (التسميع) in the [Golden Quran](https://play.google.com/store/apps/details?id=org.goldenquran.freesoft) app.

<table>
<tr>
<td align="center"><h3>3.47%</h3>sounds misheard<br>for ordinary people<br>reading on their phones</td>
<td align="center"><h3>0.83%</h3>three ayat read<br>straight through,<br>with background noise</td>
<td align="center"><h3>3.6%</h3>next ayah's opening lost<br>when read on<br>without a breath</td>
</tr>
<tr>
<td align="center"><h3>86 ms</h3>to hear 0.64 s<br>of audio on a<br>budget phone</td>
<td align="center"><h3>30 ms</h3>to load the model<br>on the same phone</td>
<td align="center"><h3>0.1 MB</h3>of engine code,<br>plus a 25 MB model</td>
</tr>
</table>

## Quick start

| Platform | Add it | Guide |
|---|---|---|
| Android | `implementation("org.goldenquran:tasmee-engine:0.6.0")` | [Android](#android) |
| iOS / macOS | `.package(url: "https://github.com/Golden-Quran/tasmee-engine", from: "0.6.0")` | [iOS](#ios) |
| Web (JavaScript, WebAssembly) | `cd web && node build.mjs && npm pack` | [Web](#web) |
| Flutter / Dart (Android, iOS, macOS, Linux, Windows, web) | git dependency, `path: flutter/tasmee` | [Flutter](#flutter) |
| Python (Linux, macOS, Windows) | `pip install tasmee` | [Python](#python) |
| C (Linux, Windows, macOS, anything with a C11 compiler) | `cmake -S c -B build && cmake --build build` | [C](#c) |

```python
import tasmee

for ayah in tasmee.check("recitation.wav", sura=1):               # 16 kHz mono 16-bit WAV
    for word in ayah.words:
        print(ayah.number, word.index + 1, word.expected, word.status, word.reason)
```

## How it works

- **Model**: a streaming zipformer2 CTC that writes 47 tajweed phoneme tokens (Hafs 'an 'Asim),
  25 MB int8. 16 kHz mono. Trained on studio reciters and ordinary
  people's recordings ([NOTICE](NOTICE)).
- **Engine**: one small C library (`c/`, C11, nothing but libc and libm) that runs the model
  and grades; about 0.1 MB of code on a phone. Kotlin and Swift are thin wrappers over it,
  and it can be used [from Python](#python), [in a browser](#web) as WebAssembly,
  [from Dart and Flutter](#flutter), or [from C](#c) directly.
- **Grader**: aligns what was heard with each ayah's expected phonemes and grades every mushaf
  word; follows the reciter across ayat, through breaths, repeats, and skipped words.
- **Data**: the expected phonemes and word boundaries of all 6,236 ayat, built from the Tanzil
  Uthmani text by an open phonemizer (`tools/`).

Code: public domain (Unlicense). Model weights: CC BY-SA 4.0. See [Licences](#licences).

## How good is it

Measured on recordings the model never saw in training (model `wasl-e31`, engine 0.4.4):

| Test | Result |
|---|---|
| Studio reciters, single ayat (phoneme error rate) | 0.92% |
| Three ayat read straight through, with background noise | 0.83% |
| Ordinary app users reading (Tarteel user recordings) | 3.47% |
| An ayah read on into the next with no breath: the next one's first consonants lost (through the engine) | 3.6% (47.6% before `wasl-e31`) |
| A pause of 0.2-1.5 s in the middle of an ayah: consonants after it heard differently | 1.2-1.5% (4.8-6.2%) |
| Words wrongly marked **wrong** for adults reading correctly (qdat, 11,664 words, through the grader; previous model) | 1.3% |
| Swapped-word probes (تؤمنون / يؤمنون, رزقناكم / رزقناهم, ...) caught (previous model) | 8 / 8 |

On a low-end phone (MediaTek MT6769: two Cortex-A75, six Cortex-A55) one 0.64 s step of audio
decodes in about 86 ms on one big core (127 ms in the 32-bit build), and the model loads in
about 30 ms. On an Apple M-series Mac a step takes about 12 ms, on a 2.1 GHz Xeon core 22 ms
(AVX2 with VNNI; 24 ms with AVX2 alone, 39 ms on a CPU with neither).

Known limits: heavy/light ر and ل, the hidden meem (ikhfa shafawi, iqlab), idgham, the
qalqalah inside a word and the exact length of a madd are not graded (a madd not said at all
is, and so is a muttasil or lazim madd held no longer than a natural one); a ghunnah left out
on a نّ is caught about three times in five and a noon not hidden about once in two, measured
on one ayah, and a qalqalah left out at a stop about one in three on the two ayat it was fitted
on and hardly ever on another (3% on an ayah left out of the fit);
children's voices are noticeably harder than adults'; only the
Hafs riwayah.

### Benchmark

`c/tools/tsm_score.c` asks two things of the engine: does it leave a correct recitation alone,
and does it point to the word when there is a mistake? Its recitations are single ayat by five
EveryAyah reciters the model was not trained on (1,075 files, 110 minutes). Each is graded
against its own ayah, and against every twin ayah: one with the same number of words of which
exactly one differs (1:2 and 37:182, 26:105 and 26:160; 167 such pairs). To the grader the
reciter then slipped into the similar ayah, so that one word is a known mistake in a real voice.

| wasl-e31, engine after 0.6.0 (unreleased) | Result |
|---|---|
| Sound error on correct recitation (symbols of the phoneme script) | 0.65% |
| Correct recitations with any word marked | 1.9% (0.4% of words) |
| Mistakes pointed to (that word marked, no other) | 94.3% of 1,670 |
| the mistake is the ayah's first / a middle / its last word | 85.6% / 96.5% / 96.4% |
| Agreement between words marked and words mistaken (0 to 100) | 95.8 |

Most misses are the grader's: a و or ف left out of the first word of a take that begins on
the voice is forgiven (the model loses the first sound of such a take; in one that begins in
quiet it is marked), and a last word two letters longer than the right one is not told from a
stray sound. (0.3.5 pointed to 69.0%: it never marked a wrong last word of a session; 0.3.6
to 78.3%: it forgave a و or ف added, left out or swapped at the head of a word; 0.6.0 to
87.4%: it passed a word with a syllable added, and left open a wrong last word that begins
like the right one. `c/NOTES.md` has each step.) It says nothing about
slips that are not Quranic words, madd length, ghunnah or qalqalah.

```bash
tools/fetch_bench.sh build/tsm_score      # the audio, once; needs curl and ffmpeg
build/tsm_score Sources/TasmeeEngine/Model/tasmee/model.tsm \
    Sources/TasmeeEngine/Resources/tasmee/word_spans.json tools/data/bench/*/*.wav
```

Every failing case is printed, then the scores.

### Tajweed score

`c/tools/tsm_tajweed.c` asks a third thing: when an ordinary reader breaks a rule of tajweed,
does the engine hear it? Its clips are 1,505 people, children among them, reading the end of
5:109 (قالوا لا علم لنا إنك أنت علام الغيوب), with what a hafiz heard marked by hand: on all of
them whether the ghunnah of إنّك and the ikhfa of أنت were said, and on 159 also the length of
every madd and the qalqalah of الغيوب ([obadx/qdat](https://huggingface.co/datasets/obadx/qdat),
MIT, and [obadx/qdat_bench](https://huggingface.co/datasets/obadx/qdat_bench), Apache-2.0).
"Heard" means the engine wrote the mistake itself at that spot. The table is the 159
(`--bench`): the other 1,346 are what the ghunnah and ikhfa rows were fitted on.

| wasl-e31 (0.4.9 in brackets) | Said wrong | Heard | Heard where it was said right | Score (0 to 100) |
|---|---|---|---|---|
| Natural madd cut short | 13 | 0.0% | 0.3% of 623 | -0.8 |
| Long madd read short (the munfasil of لنآ إنك) | 39 | 61.5% | 0.0% of 103 | 73.3 |
| Ghunnah left out | 41 | 63.4% (19.5%) | 0.8% of 118 (0.8%) | 72.9 (35.3) |
| Ikhfa left out | 94 | 52.1% (0.0%) | 0.0% of 64 | 55.3 (0.0) |
| Qalqalah left out (the ب of الغيوب at the stop; these readers are in the fit) | 58 | 37.9% | 0.0% of 101 | 52.9 |
| **Tajweed score** (the mean) | | | | **50.7** (30.5) |

The model writes the ghunnah, the ikhfa and the class of a madd as the mushaf has them,
whatever was said, so its tokens never show a ghunnah left out. What its encoder held around
the token does: for every noon, meem and hidden noon the recognizer sums a weight over the
encoder's values of five frames (`tsm_recognizer_nasal`, `c/src/tsm_nasal.h`), and below
zero the final carries the sign of no ghunnah after the letter. The weights are fitted
(`tools/fit_nasal.py`) on seventeen EveryAyah reciters at seven speeds from 0.6x to 2x, who
keep the rule, and on the 1,346 readers of obadx/qdat with a hafiz's mark; the cut is where
1% of the readers' ghunnahs that were said would be marked. Reciters left out of a fit have
0.0% to 0.2% of their ghunnahs marked from 0.6x to 1.25x, 0.6% at 1.5x, 1.6% at 1.75x and 2.6%
at 2x (five reciters, 505 ghunnahs; 0.5% at 2x on 1,312 of 36 others), and none of their
hidden noons at any speed. All the marked mistakes are in one ayah: on other ayat the ghunnah
marks of ordinary readers follow how briefly the noon was held (three of the four held for
less than one short syllable, one in two hundred of those held for more than two and a half),
and the hidden noon before letters other than ت is checked by nothing. The qalqalah has no
sign of the model's at all; the encoder is read the same way for the letter a take's final ends
on (`c/src/tsm_qalqalah.h`, `tools/fit_qalqalah.py`): fitted on 773 stops of nine of the
reciters (all five letters, 0.6x to 2x, said), on these 159 readers and on the 384 of the Al-Ikhlas error
set (Maghraby et al., Mendeley Data 2024, CC BY 4.0: an expert's mark on the د that ends each
ayah). The row above is of weights that saw these readers; fitted without the reader it is
32.8% and 0.0%, no better at catching than the loudness rule it replaces. What it changes is
the false marks: on Al-Ikhlas, readers left out of the fit, the last word is marked for 2.6% of
the stops the expert called right (29.0% before) and 30.2% of those he called wrong (29.3%
before), and for no stop of the reciters left out (777, 0.6x to 2x; 69 before). It knows those
two ayat: fitted on one set it catches nothing on the other, and an ayah of Al-Ikhlas left out
of the fit has 3% of its marked stops caught. With a model the weights do not belong to, no
stop is judged. The loudness after the letter (`tsm_qalqalah_missing`) is what the engine used
before; it marked one studio ق in five. Each clip here is followed by a second of quiet, as an open
mic gives: the clips were cut where the voice ends, often at the ب itself. The length of a long
madd and of a نّ or مّ the engine measures itself, from the times of the tokens against the
reader's own short syllables (`tsm_script_hold`), in a take's final only. The munfasil is off
by 0.35 counts (0.72 by the model's token alone) and the madd at the stop by 0.83 (0.97). The
ayah has no muttasil or lazim madd, the two the grader marks when cut short, so the second
row is the measure itself, on a madd of the same four counts; on five studio reciters no
muttasil or lazim madd is measured short. By its time alone a ghunnah is caught only when it
is plainly missing (one in five here): a token's time is a step of 40 ms, and that cut is set
where a ghunnah that was said is nearly never marked. `tsm_score --expect` marks 18 of 1,075 correct
recitations (29 in 0.5.0). The grader marks 9.2% of the 159
readers' words (4.4% before it heard a ghunnah left out this way): about one reader in six is
marked on الغيوب. The marks are one person's ear: on the
159 clips marked twice, the two disagree on the ghunnah of 9% and the ikhfa of 17%, and most of
what the engine misses is there: where both marked the ghunnah as left out it hears 24 of 29,
and 49 of the 73 hidden noons both marked as said plain; of the 12 and 21 only one of them
marked so, it hears 2 and none. A wider window, the length the noon was held, the audio's own
features and a classifier that is not linear were each tried and give nothing more than
chance does on 159 clips. One ayah, and nothing on heavy and light letters.

```bash
tools/fetch_tajweed.sh                    # the clips, once (870 MB); needs curl, duckdb and ffmpeg
build/tsm_tajweed Sources/TasmeeEngine/Model/tasmee/model.tsm \
    Sources/TasmeeEngine/Resources/tasmee/word_spans.json tools/data/tajweed --bench
```

## In our apps

The Golden Quran apps keep a copy of the engine in their own repositories:

- Android: the built library, `app/libs/tasmee-engine-<version>.aar`
- iOS: the Swift package as source, `GoldenQuranSwift/Packages/TasmeeEngine`

After a change here, refresh both copies and commit them in each app:

```bash
tools/ship_to_apps.sh path/to/android-app path/to/ios-app
```

## Android

The library is on Maven Central:

```kotlin
// app/build.gradle.kts
dependencies {
    implementation("org.goldenquran:tasmee-engine:0.6.0")   // code, data and model
}
android {
    // Keep the model stored, so it is read straight out of the APK.
    androidResources { noCompress += "tsm" }
}
```

minSdk 24. One artifact: the engine as `libtasmee.so` (about 0.1 MB) for arm64-v8a,
armeabi-v7a and x86_64, the token list and span table, and the model,
`assets/tasmee/model.tsm` (24.6 MB). It declares `RECORD_AUDIO`; ask for it before starting.

Check one passage:

```kotlin
val ayahs = TrackedSession.of(context, sura = 1, fromAyah = 1, toAyah = 7).snapshot()
val checker = TasmeeChecker(context, sura = 1, ayahs, object : TasmeeChecker.Listener {
    override fun onProgress(ayahs: List<TrackedAyah>, currentAyah: Int) {
        // ayahs[i].words[j].status: PENDING, CURRENT, CORRECT, HARAKAT or WRONG;
        // spokenText says what was heard instead, in readable Arabic.
        // reason says why a word is HARAKAT: VOWEL, MADD or GHUNNAH.
        render(ayahs, currentAyah)
    }
    override fun onComplete(ayahs: List<TrackedAyah>) = showResult(ayahs)
    override fun onError(message: String) = showError(message)
})
checker.prepare()   // optional: load the model ahead of time
checker.start()     // opens the mic
// ...
checker.stop()
checker.release()
```

`TrackedSession.of` builds the words from the span table; pass `text = { ayah, word -> ... }`
to carry your own mushaf text for display. The parts can also be used on their own:
`TasmeeEngine` (mic → phoneme text, partials and finals; call `expect(sura, ayah)` before
`start` and at each new ayah, which `TasmeeChecker` does by itself; set `recording` to a
`TasmeeRecording` to keep the audio it hears, with where each event was heard), `TasmeePhonemeLane` (grades text
against a session), `TasmeePhonemeMatcher` (one ayah), `TasmeeAyahLocator` /
`TasmeeAutoDetector` (which ayah is being read, for starting anywhere).

JVM unit tests: these classes call the C engine, so a test on the build machine (not on a
device) needs `libtasmee` built for that machine. Build it from this repository, at the tag
you depend on, and put it in your module's `src/test/jniLibs`, which Gradle adds to the
tests' library path:

```bash
cmake -S android/tasmee/src/main/cpp -B build-jni -DCMAKE_BUILD_TYPE=Release \
    "-DCMAKE_OSX_ARCHITECTURES=arm64;x86_64"     # macOS; leave this line out on Linux
cmake --build build-jni
cp build-jni/libtasmee.* path/to/app/src/test/jniLibs/
```

## iOS

Swift Package Manager, iOS 15+ (and macOS 12+):

```swift
.package(url: "https://github.com/Golden-Quran/tasmee-engine", from: "0.6.0")
// target: .product(name: "TasmeeEngine", package: "tasmee-engine")
```

or in Xcode: File > Add Package Dependencies, with the URL above. The model and data are
package resources. Add `NSMicrophoneUsageDescription` to the app's Info.plist and ask for the
microphone before starting.

```swift
import TasmeeEngine

final class Reciting: TasmeeCheckerDelegate {
    let checker = TasmeeChecker(sura: 1, ayahs: TrackedSession.of(sura: 1, from: 1, to: 7).snapshot())

    func begin() {
        checker.delegate = self
        checker.prepare()   // optional: load the model ahead of time
        checker.start()     // main thread; opens the mic
    }

    func checker(_ checker: TasmeeChecker, didProgress ayahs: [TrackedAyah], currentAyah: Int) {
        // ayahs[i].words[j].status: .pending, .current, .correct, .harakat or .wrong
    }

    func checker(_ checker: TasmeeChecker, didComplete ayahs: [TrackedAyah]) {}
}
```

The Swift API mirrors the Android one type for type (`TasmeeEngine`, `TasmeePhonemeLane`,
`TasmeePhonemeMatcher`, `TasmeeAyahLocator`, `TasmeeRecording`, ...); both call the same C code.
On iOS the engine sets the audio session to `.record` while listening and releases it on stop.

## Python

```bash
pip install tasmee      # wheels for Linux (x86-64, arm64) and macOS; elsewhere (Windows too) a C compiler builds it
```

```python
import tasmee

for ayah in tasmee.check("recitation.wav", sura=1):               # 16 kHz mono 16-bit WAV
    for word in ayah.words:
        print(ayah.number, word.index + 1, word.expected, word.status, word.reason, word.heard)
```

`status` is `"correct"`, `"harakat"`, `"wrong"`, or `"pending"` / `"current"` for words not
reached; `reason` says why a word is `"harakat"` (`"vowel"`, `"madd"`, `"ghunnah"`,
`"qalqalah"`); `heard`
is what was said instead, in readable Arabic, when the letters differ. `expected` is the word
as the span table writes it: as it is said, not as the mushaf spells it.

- `tasmee.check(audio, sura, first=1, last=None)` grades a whole recording of ayat
  first..last (to the end of the sura by default). Audio is a WAV path, PCM16 bytes, or float
  samples in -1..1 (a list, an `array.array`, a NumPy array), always 16 kHz mono.
- `tasmee.Checker(sura, first, last)` is the same for audio as it arrives, a microphone say:
  `feed(samples)` any number of times, then `end()`; `ayahs` is the session as it stands and
  `done` turns true once every ayah is complete. `hear(phonemes)` grades a transcript in the
  phoneme script instead of audio.
- `tasmee.transcribe(audio)` gives every take the model heard, in the phoneme script;
  `tasmee.readable(text)` turns it into Arabic. `tasmee.Recognizer` is the model alone, for
  streaming.
- `python -m tasmee check 1 1 7 recitation.wav` prints a line per word (exit code 1 when a
  word is marked); `python -m tasmee listen recitation.wav` prints what was heard.

The package is the C engine built as a shared library and called through `ctypes`, with the
model and the span table inside: no other dependency, Python 3.9+, Linux, macOS and Windows. It
follows a recitation as the apps' `TasmeeChecker` does, and gives the same verdicts as the C
session tool (`c/tools/tsm_session.c`) on all 1,075 clips of the benchmark. One difference
from the apps: when a partial completes the session, the take is finished and its final
judged before the session is done, so a madd or ghunnah in the last word is still measured.
A WAV recording is given a second of silence before it, as a microphone would have. The
grader reads a word's mushaf text only to stop on a ta marbuta with a ha; pass
`text=lambda ayah, word: ...` to `check` or `Checker` to give it.

From a checkout: `pip install -e .`, then `python -m unittest discover -s python/tests`.

## Web

The engine as WebAssembly with a JavaScript package over it (`web/`, ES modules, no
dependencies): the model runs in a worker in the visitor's own browser, and nothing is
uploaded.

```js
import { LiveChecker } from "tasmee/live";

const checker = await LiveChecker.create({
  sura: 1,
  onProgress(ayahs, currentAyah) { render(ayahs, currentAyah); },   // words[j].status, .reason, .heard
  onComplete(ayahs) { showResult(ayahs); },
});
startButton.onclick = () => checker.start();        // opens the microphone
```

`Tasmee.load()` from `"tasmee"` is the engine without the microphone, for a worker of your
own or for Node: `check(audio, sura)` for a whole recording, `checker`, `recognizer`,
`locator`. It is built from this repository with the Emscripten SDK (`node web/build.mjs`):
a 0.11 MB module, one more without SIMD for old browsers, and the model and span table next
to them. Both modules give the same bits as the plain C build. [web/README.md](web/README.md)
has the files to serve, the parts and a demo page (`node web/demo/serve.mjs`).

## Flutter

One Dart package, `flutter/tasmee`, for Android, iOS, macOS, Linux, Windows and the web:
`dart:ffi` over the C engine on native platforms (a build hook compiles it; there is no
plugin to register), the WebAssembly module in a browser.

```yaml
dependencies:
  tasmee:
    git: { url: https://github.com/Golden-Quran/tasmee-engine, path: flutter/tasmee }
```

```dart
final tasmee = await LiveTasmee.start(spans: spansBytes, model: modelBytes);   // in an isolate
final checker = await tasmee.checker(1);                                       // Al-Fatiha
checker.states.listen((state) => render(state.ayahs, state.currentAyah));
checker.feedPcm16(samples);                                                    // 16 kHz mono
```

The app bundles `model.tsm` and `word_spans.json` as assets and brings its own recorder;
[flutter/tasmee/README.md](flutter/tasmee/README.md) shows both, and `flutter/tasmee/example`
is an app for all six platforms.

## C

Everything the wrappers do is in [`c/include/tasmee.h`](c/include/tasmee.h): load a model,
feed it PCM, poll what was heard, grade it against a passage.

```c
#include "tasmee.h"

tsm_model *model = tsm_model_load("model.tsm", NULL);
tsm_engine *engine = tsm_engine_new(model);
tsm_table *table = tsm_table_parse(json, json_bytes);             // word_spans.json
tsm_session *session = tsm_session_of(tsm_table_spans, table, 1, 1, 7);   // Al-Fatiha 1-7
tsm_lane *lane = tsm_lane_new(tsm_table_spans, table);

while (read_100_ms(pcm)) {                                        // 1600 samples, 16 kHz, -1..1
    tsm_engine_feed(engine, pcm, 1600);
    tsm_event ev;
    while (tsm_engine_poll(engine, &ev))
        if (ev.kind == TSM_EVENT_FINAL)
            tsm_lane_judge(lane, session, 1, ev.text, ev.n, true, false);
}
// session->ayahs[i].words[j].status is now TSM_WORD_CORRECT, _HARAKAT, _WRONG, ...
// and .reason why a HARAKAT one is: TSM_REASON_VOWEL, _MADD or _GHUNNAH.
```

The engine is passive: it starts no thread, opens no microphone and keeps no global state.
A loaded model and a parsed table are read-only and can be shared between threads; every
other object belongs to one thread at a time. Strings are Unicode code points, pointer and
length. The header says the rest.

Build and test it alone (CMake 3.18+, any C11 compiler):

```bash
cmake -S c -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure
build/tsm_listen Sources/TasmeeEngine/Model/tasmee/model.tsm recitation.wav   # 16 kHz mono PCM16
build/tsm_bench Sources/TasmeeEngine/Model/tasmee/model.tsm                   # speed on this machine
build/tsm_time Sources/TasmeeEngine/Model/tasmee/model.tsm Tests/fixtures/phonemes.txt 36 yasin.wav  # ayah end times of a whole surah
```

or add `c/src/*.c` to any build with `c/include` on the include path; there is nothing to
configure. The Android library builds the same sources with the NDK
(`android/tasmee/src/main/cpp`), the Swift package as its `CTasmee` target.

It builds on Linux, macOS and Windows with GCC, clang, MSVC and MinGW, for x86-64, arm64
and 32-bit ARM; the fastest kernels the CPU has (NEON and its dot product, SSE2, AVX2, VNNI)
are picked when the engine starts and all give the same bits. On Windows:

```bat
cmake -S c -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

As a shared library, or installed for another CMake project:

```bash
cmake -S c -B build -DCMAKE_BUILD_TYPE=Release -DTASMEE_BUILD_SHARED=ON   # libtasmee.so, tasmee.dll, libtasmee.dylib
cmake --install build --prefix /usr/local                               # the header, the library, a CMake package
```

```cmake
find_package(tasmee REQUIRED)
target_link_libraries(app PRIVATE tasmee::tasmee)
```

The install carries the model and the span table too (`share/tasmee`;
`-DTASMEE_INSTALL_DATA=OFF` leaves them out), and `-DTASMEE_BUILD_TESTS=OFF` skips the tests
and tools. For one
passage, `tsm_checker` does the loop above with the settle timer the apps use: `tsm_checker_new`,
`tsm_checker_feed`, `tsm_checker_end`, `tsm_checker_session`.

The arithmetic is pinned down: a given input gives the same bits on every arm64 CPU, and the
same bits on every other CPU (the two families differ in the last places, because arm64 uses
fused multiply-add; x86-64 at every SIMD level and WebAssembly are in the second family, and
so is 32-bit ARM, except where a value falls below 1.2e-38). `c/tests/test_engine.c` holds
the hashes.

### The model file

`model.tsm` is made from `model/model.int8.onnx` by `tools/convert_model.py` (needs `onnx`
and `numpy`). Same weights, in a format this engine reads directly. Rerun it after training a
new model.

```bash
python3 tools/convert_model.py model/model.int8.onnx Sources/TasmeeEngine/Resources/tasmee/tokens.txt out.tsm
```

`tools/verify_model.py` with `c/tools/tsm_verify.c` checks the C runtime against onnxruntime
step by step; `tools/compare_engines.py` compares whole recitations with sherpa-onnx, which
ran the model in 0.1.

## Word boundaries in your own Quran text

The grader counts words as the Madinah mushaf does (77,429 words). If your app shows its own
text, word *j* of an ayah must be the table's word *j*. Tanzil's Uthmani text matches in
6,232 of 6,236 ayat once pause marks (ۖ ۗ ۚ ۛ ۞ ...) and the basmala before ayah 1 are left
out; the other four join two Tanzil words into one: بعد ما (2:181, 8:6, 13:37) and إل ياسين
(37:130). Where a row and the session disagree on the word count, that ayah is not graded
rather than graded against the wrong words.

## Rebuilding the data

```bash
cd tools
./get_text.sh                          # Tanzil Uthmani text into tools/data/
python3 build_tables.py data/uthmani.txt           # compare with the tables in the repo
python3 build_tables.py data/uthmani.txt --write   # replace them
python3 test_quran_phonemizer.py data/uthmani.txt
```

`quran_phonemizer.py` turns Uthmani text into the model's tokens (rules and token set are
documented at its top). `build_tables.py` writes `Tests/fixtures/phonemes.txt` and the
grader's `word_spans.json`; the `TasmeeScript` tests check that the engine converts tokens
exactly as the table does.

## Layout

```
c/include/tasmee.h                    the C API
c/src/                                the engine: model runtime, features, recognizer, grader
c/tests/, c/tools/                    C tests; command-line tools (listen, bench, verify)
Package.swift                         Swift package (iOS 15+, macOS 12+)
Sources/TasmeeEngine/                 Swift wrapper
Sources/TasmeeEngine/Resources/tasmee tokens.txt, word_spans.json (both platforms)
Sources/TasmeeEngine/Model/tasmee     model.tsm (both platforms)
Tests/                                Swift tests, shared fixtures
android/tasmee/                       Android library: Kotlin wrapper, JNI, NDK build, the data
model/                                the model as ONNX, the converter's input
python/tasmee/, setup.py              Python package over the C engine (ctypes), its tests
web/                                  the engine as WebAssembly, the JavaScript package, a demo page
flutter/tasmee/                       Dart package (dart:ffi natively, WebAssembly on the web), example app
tools/                                phonemizer and table builder (Python 3, no dependencies);
                                      model converter and checks (onnx, numpy, onnxruntime)
training/                             how the model was trained (icefall recipe, Apache-2.0);
                                      fp32 weights on the model-wasl-e31 release
```

## Licences

- Code: public domain, [Unlicense](LICENSE): use, change and redistribute it with no conditions.
  The training recipe in `training/` is Apache-2.0 ([training/LICENSE](training/LICENSE)).
- Model weights: [CC BY-SA 4.0](MODEL_LICENSE.md). Credit the model; a changed or retrained
  model must stay CC BY-SA 4.0.
- Quran text: derived from the [Tanzil Project](https://tanzil.net) text (CC BY 3.0).
- Third-party components and training data: [NOTICE](NOTICE).
