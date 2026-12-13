# Tasmee Engine

Offline Quran recitation checking for Android and iOS. The reciter reads aloud; the engine
follows them word by word and marks each word **correct**, **wrong**, or **harakat** (the right
word with a wrong short vowel, or a madd not said at all). Repeating a word or going back over
an ayah is not a mistake. Everything runs on the phone: no server, no account, no network.

It is the engine behind Tasmee (التسميع) in the [Golden Quran](https://play.google.com/store/apps/details?id=org.goldenquran.freesoft) app.

- **Model**: a streaming zipformer2 CTC that writes 47 tajweed phoneme tokens (Hafs 'an 'Asim),
  26 MB int8, run by [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). 16 kHz mono.
- **Grader**: aligns what was heard with each ayah's expected phonemes and grades every mushaf
  word; follows the reciter across ayat, through breaths, repeats, and skipped words.
- **Data**: the expected phonemes and word boundaries of all 6,236 ayat, built from the Tanzil
  Uthmani text by an open phonemizer (`tools/`).

Code: Apache-2.0. Model weights: CC BY-SA 4.0. See [Licences](#licences).

## How good is it

Measured on recordings the model never saw in training:

| Test | Result |
|---|---|
| Studio reciters, single ayat (phoneme error rate) | 0.84% |
| Three ayat read straight through, with background noise | 1.20% |
| Ordinary app users reading (Tarteel user recordings) | 3.77% |
| Words wrongly marked **wrong** for adults reading correctly (qdat, 11,664 words, through the grader) | 1.3% |
| Swapped-word probes (تؤمنون / يؤمنون, رزقناكم / رزقناهم, ...) caught | 8 / 8 |

On a mid-range phone (MediaTek Helio G99) one 0.64 s step of audio decodes in about 46 ms on one
thread, and the model loads in about 3 s.

Known limits: heavy/light ر and ل, qalqalah, and the exact length of a madd are not graded
(a madd not said at all is); children's voices are noticeably harder than adults'; only the
Hafs riwayah.

## Android

Add JitPack and the library:

```kotlin
// settings.gradle.kts
dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
        maven("https://jitpack.io")
    }
}

// app/build.gradle.kts
dependencies {
    implementation("com.github.Golden-Quran.tasmee-engine:tasmee:0.1.0")        // code and data
    implementation("com.github.Golden-Quran.tasmee-engine:tasmee-model:0.1.0")  // the model, 26 MB
}
android {
    // Keep the model stored, so it is read straight out of the APK.
    androidResources { noCompress += "onnx" }
}
```

minSdk 24. `tasmee` carries sherpa-onnx's native library for arm64-v8a, armeabi-v7a and
x86_64; with an App Bundle each phone downloads only its own ABI. It declares `RECORD_AUDIO`;
ask for it before starting.

The model is its own artifact because it is only an asset, `assets/tasmee/model.int8.onnx`.
An app near Play's 200 MB base limit can leave `tasmee-model` out and put that file at the
same asset path in an install-time asset pack instead.

Check one passage:

```kotlin
val ayahs = TrackedSession.of(context, sura = 1, fromAyah = 1, toAyah = 7).snapshot()
val checker = TasmeeChecker(context, sura = 1, ayahs, object : TasmeeChecker.Listener {
    override fun onProgress(ayahs: List<TrackedAyah>, currentAyah: Int) {
        // ayahs[i].words[j].status: PENDING, CURRENT, CORRECT, HARAKAT or WRONG;
        // spokenText says what was heard instead, in readable Arabic.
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
`TasmeeEngine` (mic → phoneme text, partials and finals), `TasmeePhonemeLane` (grades text
against a session), `TasmeePhonemeMatcher` (one ayah), `TasmeeAyahLocator` /
`TasmeeAutoDetector` (which ayah is being read, for starting anywhere).

## iOS

Swift Package Manager, iOS 15+ (and macOS 12+):

```swift
.package(url: "https://github.com/Golden-Quran/tasmee-engine", from: "0.1.0")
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
`TasmeePhonemeMatcher`, `TasmeeAyahLocator`, ...); it is a line-for-line port of the grader.
On iOS the engine sets the audio session to `.record` while listening and releases it on stop.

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
grader's `word_spans.json`; the Android and Swift `TasmeeScript` tests check that both
platforms convert tokens exactly as the table does.

## Layout

```
Package.swift                         Swift package (iOS 15+, macOS 12+)
Sources/TasmeeEngine/                 Swift sources
Sources/TasmeeEngine/Resources/tasmee tokens.txt, word_spans.json (both platforms)
Sources/TasmeeEngine/Model/tasmee     model.int8.onnx (both platforms)
Tests/                                Swift tests, shared fixtures
android/tasmee/                       Android library (Kotlin)
android/tasmee-model/                 the model as its own Android artifact
tools/                                phonemizer and table builder (Python 3, no dependencies)
```

## Licences

- Code: [Apache License 2.0](LICENSE).
- Model weights: [CC BY-SA 4.0](MODEL_LICENSE.md). Credit the model; a changed or retrained
  model must stay CC BY-SA 4.0.
- Quran text: derived from the [Tanzil Project](https://tanzil.net) text (CC BY 3.0).
- Third-party components and training data: [NOTICE](NOTICE).
