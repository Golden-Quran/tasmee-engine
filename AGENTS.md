# Working in this repository

One engine in C (`c/`), and thin wrappers over it: Kotlin in `android/tasmee` (through
`src/main/cpp/tasmee_jni.c`), Swift in `Sources/TasmeeEngine` (over the `CTasmee` target),
Python in `python/tasmee` (ctypes), JavaScript in `web/` (the engine as WebAssembly) and Dart
in `flutter/tasmee` (`dart:ffi` natively, the WebAssembly module on the web).
Recognition and grading live in C only. A change to the grader goes into `c/src`, with its
test in `c/tests`; the wrappers change only when the C API does.

## Check before you commit

```
cmake -S c -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j8 && ctest --test-dir build --output-on-failure
./gradlew :tasmee:testDebugUnitTest :tasmee:assembleRelease
swift test
pip install . && python3 -m unittest discover -s python/tests
python3 tools/test_quran_phonemizer.py
(cd web && node build.mjs && npm test && npm run test:c)                    # needs emcc
(cd flutter/tasmee && dart pub get && dart analyze && dart test)            # builds c/src through the hook;
                                                                             # without Flutter: dart pub get --no-example
(cd flutter/tasmee && dart run tool/web_test_data.dart && dart test -p chrome)   # after the web build
```

The Gradle unit tests build the C code for the build machine (`cmake` and a C compiler on the
PATH) and run through the real JNI layer. The two whole-mushaf locator tests only run when
`TASMEE_SPANS` points at `Sources/TasmeeEngine/Resources/tasmee/word_spans.json`.

`c/NOTES.md` holds the design decisions and what was measured; read it before touching the
kernels. A new public C function needs `TSM_API` in `c/include/tasmee.h`; one the web package
calls is also listed in `web/build.mjs`, and one the Dart package calls in
`flutter/tasmee/lib/src/native/bindings.dart` (struct layouts there and in `web/src/glue.c`
must follow the header).

## Rules

- Strings in the grader are code points (`tsm_cp` in C, `Unicode.Scalar` in Swift, never
  `Character`): a letter and its harakat are one `Character`, and the grader compares them
  apart. Cut offsets are code-point offsets.
- The C code depends on libc and libm only, keeps no global state, and gives the same bits
  for the same input on every CPU of a family (arm64; everything else, WebAssembly included),
  at every kernel level, with every compiler (GCC, clang, MSVC). `c/tests/test_engine.c`
  holds the expected hashes: a change that moves them is a change of arithmetic, and has to be
  checked again against onnxruntime (`tools/verify_model.py`, `c/tools/tsm_verify.c`) and
  against 0.1 (`tools/compare_engines.py`).
- `model.tsm` is written by `tools/convert_model.py` from `model/model.int8.onnx`. Do not
  edit it; a new model means running the converter and the checks above.
- `c/src/tsm_nasal.h` (whether a ghunnah was said) is written by `tools/fit_nasal.py --write`
  for one `model.tsm`, whose hash it carries: with any other model the engine judges no
  ghunnah that way, and `test_engine` fails. A new model means fitting again. Do not edit it.
- `c/src/tsm_qalqalah.h` (whether a stop on ق ط ب ج د had its qalqalah) is written the same way by
  `tools/fit_qalqalah.py --write`, for the same `model.tsm`. Do not edit it.
- The data files exist once, under `Sources/TasmeeEngine`, and Android reads them from there.
  Do not copy them. The web build and the Flutter example copy them into directories git
  ignores (`web/dist`, `flutter/tasmee/example/assets/tasmee`); no built `.wasm` is committed.
- `word_spans.json` and `Tests/fixtures/phonemes.txt` are built by `tools/build_tables.py`.
  Without `--write` it only compares. Do not edit the tables by hand.
- The mic is never blocked: audio is queued to one decoding worker, and callbacks reach the
  app on the main thread, in order. The C engine itself is passive: one thread feeds it and
  polls its events.
- The model is CC BY-SA 4.0, the code public domain under the Unlicense (see `MODEL_LICENSE.md`, `NOTICE`). Test data
  must be our own: no text or audio produced by someone else's model.
- Public API changes go in `CHANGELOG.md`.
