# C engine: design notes and what was measured

Written with 0.2.0 (2026-12-13). The public description is in the README and in
`include/tasmee.h`; this file is for whoever changes the engine.

## Parts

| Part | Files |
|---|---|
| Model converter (ONNX to `model.tsm`) | `tools/convert_model.py`, `tools/onnx_numpy.py` |
| Model runtime | `src/tsm_model.*`, `src/tsm_kernels.*`, `src/tsm_math.h` |
| Features, chunking, greedy CTC | `src/tsm_fbank.*`, `src/tsm_recognizer.*` |
| Take rules (gate, endpoint, ayah reset, events) | `src/tsm_engine.c` |
| Grader | `src/tsm_str.c`, `tsm_script.c`, `tsm_text.c`, `tsm_spans.c`, `tsm_align.c`, `tsm_matcher.c`, `tsm_lane.c`, `tsm_session.c`, `tsm_locator.c` |
| Public API | `include/tasmee.h` (`src/tsm_grader.h` and the other `src/*.h` are internal) |
| Wrappers | `android/tasmee/src/main/cpp/tasmee_jni.c` + Kotlin; `Package.swift` target `CTasmee` + Swift |

## Decisions

- **Model file** `model.tsm` (format v1, documented at the top of `tools/convert_model.py`):
  constants and all shape arithmetic folded for batch 1; 8,005 ONNX nodes become 1,535 ops of
  22 kinds; the arena is planned by lifetime (2.9 MB) plus 1.4 MB of streaming state; 24.6 MB.
  The converter is deterministic (the same input gives the same file).
- Masks that depend on `processed_lens` are a table of 5 rows; C picks row min(chunk, 4). No
  int or bool tensors at run time.
- Fusions: DynamicQuantizeLinear + MatMulInteger + Cast + Mul + Add = DQL then QMATMUL; both
  spellings of Swoosh.
- **Every tensor and op record is validated at load**: a damaged file fails to load or runs
  inside its own memory (`test_engine` changes 400 single bytes; run it under
  `-DTASMEE_SANITIZE=ON`).
- **Streaming rules** read from sherpa-onnx 1.13.8: ready when `processed + 77 < frames`,
  shift 64, zero initial state, greedy CTC, time = `(float)(10/1000.*4) * frame`.
- **The engine is passive and single-threaded**: feed one 100 ms chunk, poll events. The mic,
  the decode thread, main-thread callbacks and the checker's 350 ms settle timer stay in
  Kotlin/Swift. A take with text ends after 6 quiet chunks and at least 7 trailing blank
  CTC frames. Other rules include an idle drop after 30 quiet chunks with no tokens,
  1 s zero tail, ayah reset at a gap of 0.2 s or more between two
  consonant tokens, mic-silent error when the 5 s report is due, the session peak is below
  0.005 and 10 s were fed.
- **Wrappers keep the value types**: `TrackedSession`, `TrackedAyah`, `TrackedWord`, `WordRef`
  stay Kotlin/Swift types (they carry the app's `extra`). A lane call marshals the session to
  C and back; `spoken_len = -1` means "not written by the lane". The Kotlin lane keeps only
  its carry string between calls and makes a C lane per judge.
- Grader strings are code points. The grader aborts when out of memory (`tsm_xalloc`), and
  so does the engine for its own small buffers; loading a model and creating an engine
  return NULL, and the recognizer running out mid-take is an "engine-crashed" event.
- **One checker in C** (`tsm_checker.c`): the engine, the lane and the settle timer for one
  passage, counted in 100 ms chunks of audio instead of a clock. The Python, JavaScript and
  Dart packages are thin over it. Kotlin and Swift keep their own `TasmeeChecker` (they own
  the microphone, the main thread and the app's value types).
- **Public functions are marked `TSM_API`**: nothing without `TSM_SHARED`, so a static build
  and the wrappers that compile the sources in are as before; with it, `dllexport` /
  `dllimport` on Windows and default visibility elsewhere (the shared library is built with
  `-fvisibility=hidden`).

- **A take read against the expected text** (`tsm_expect.*`, `tsm_engine_expect`). Greedy CTC
  keeps one token a frame and throws the rest of the row away; where the take differs from
  the text the reciter is on, the row often had the expected letter nearly as high. The
  engine, told the text, scores each differing stretch both ways over the stretch's own
  frames (between the tokens on either side that both agree on) and writes the expected tokens
  when they are within `TSM_EXPECT_MARGIN` (2 nats, best path; at 4 it cleared more of the
  false marks but also 5 of 15 real words spliced one letter off, at 2 none). It is done in the engine, on
  the tokens, so the grader and the wrappers still see text only; partials too, all but the
  take's last stretch, whose right-hand side is still to come. Best path, not the forward sum:
  the two gave the same marks (users, margin 3: 314 and 312 words WRONG) and the best path is
  sums and comparisons only, so it has the recognizer's bits on every machine. The ratio a
  token was tried and thrown out: it forgives a word left out. What it cannot fix: a letter
  the model wrote with nothing else in the row (most of what is left), and a word the model
  wrote nothing for at the start of a take. A rewritten noon or meem counts as said with its
  ghunnah (nasal 0).
- **Ghunnah from the encoder** (`tsm_nasal.h`, `tsm_recognizer_nasal`, 0.5.0). The model
  writes `ن~` and the hidden noon `N` wherever the mushaf has them, said or not, so its tokens
  cannot show a ghunnah left out; the 256 values a frame that its output layer reads still can.
  The recognizer keeps the encoder's rows of the last two chunks (32 KB) and, for each noon,
  meem and hidden noon, sums a weight over five rows around the token: the frame before, its
  own, three after. Below 0 is "no ghunnah", and `tsm_script_convert_heard` writes
  `TSM_NO_GHUNNAH` there in a final. Nothing in the model file changed: the rows are the
  tensor three ops before the output, still whole in the arena after a run (`find_encoder`
  checks that nothing later writes over it). Log-probabilities in place of the rows lose
  about five points of the ghunnahs caught; the rows at 50 Hz add nothing. The weights are
  one model's (hash of the output layer); a sum in a fixed order, so the same bits wherever
  the encoder's are the same. A token three frames from the end of the decoded audio waits
  for the next chunk; `tsm_recognizer_finish` judges what is left.
  Not done: the hidden meem (ikhfa shafawi, iqlab) and idgham with ghunnah, which have no
  marked readers.
- **Qalqalah at a stop from the encoder** (`tsm_qalqalah.h`, `tools/fit_qalqalah.py`). The same
  five rows and the same sum, for ق ط ب ج د; `mark_stop` reads it for the letter a final ends
  on, in place of the loudness rule (`tsm_qalqalah_missing`, no longer called; with a model
  the weights were not fitted on no stop is judged). Why: through the engine, the loudness rule marked 69 of 777 correct studio
  stops (4 of 111 as recorded, 22 of 111 at 2x; one ق in five) and, on Al-Ikhlas read by 384
  ordinary people with an expert's mark on each last د, the same share of the stops said right
  as of those marked wrong (29.0% and 29.3%). With the encoder's verdict, readers and
  reciters scored by a build whose weights never saw them (five folds, the cut taken from the
  other four): 2.6% and 30.2% on Al-Ikhlas, 0 of 777 studio stops, and on the 159 of
  obadx/qdat_bench 19 of 58 heard with 0 of 101 (21 and 3 before). So the gain is in false
  marks; the catch is where it was, and moves with the split (five seeds: 19 to 23 of 52).
  What it is not: a fit on one of the two marked sets catches nothing on the other (0 of 609,
  0 of 52), and each mark can be half read from an unrelated letter of the same clip (AUC 0.70
  to 0.78), so the weights know two ayat and their readers, not the release. On a third ayah
  expect silence, not a verdict. Not done: the qalqalah inside a word (one marked word, يلد).

## Arithmetic (read before touching a kernel)

The model amplifies last-bit float differences through dynamic quantization: onnxruntime
against itself with every input feature moved one ULP gives log-probs that differ by up to
0.46, the top token's probability by up to 0.03, and no argmax change on the chunks tried. So
an end-to-end log-prob tolerance means little; the tight check is each op on onnxruntime's
inputs (`tsm_verify`), and the engine has to be exactly repeatable or its own tests mean
nothing.

So the bits are pinned:

- own `exp`, `log`, `tanh` (`tsm_math.h`), not libm's;
- the order of every float sum is fixed; vectors run across independent elements only;
- the compiler may not fuse a multiply and an add on its own (`#pragma STDC FP_CONTRACT OFF`,
  plus `-ffp-contract=off` in CMake; SwiftPM gets the pragma alone, which is enough for clang);
- fusing happens exactly where the code says `tsm_madd`: on arm64 that is one fused
  operation, elsewhere a multiply then an add. **Two families of bits**:
  every arm64 build agrees with every other (macOS and Android checked), and every other
  build agrees with every other (x86-64 and 32-bit ARM checked). `tests/test_engine.c`
  holds both sets of hashes. The events of the take test are the same in both;
- 32-bit ARM: compilers leave float loops scalar there because NEON flushes subnormal numbers
  to zero, so the convolution block, `axpy` (matrix product, depthwise convolution) and
  Swoosh have NEON copies (`TSM_NEON32` in `tsm_kernels.c`) doing the same multiply, then
  add, in the same order. They give the plain family's bits unless a value falls below
  1.2e-38; on the test inputs the hashes are those of x86-64. Swoosh only adds such a small
  exponential to 1, where it vanishes either way;
- the FFT and mel tables are in the model file;
- the integer product is exact, so every kernel for it (dot product and NEON alone on ARM;
  SSE2, AVX2 and VNNI on x86-64; SIMD128 in WebAssembly; plain C) gives the same bits;
- x86-64 and WebAssembly: the float loops that matter (the convolution block, `axpy`, Swoosh)
  are written by hand as well (`tsm_kernels_vf.h`, one template for SSE2, AVX2 and SIMD128),
  one multiply then one add per step in the plain loop's order, never FMA. GCC and MSVC
  leave the Swoosh loops scalar, and no compiler uses AVX2 unless asked;
- which kernels run is a level (`tsm_kernels.h`): 0 plain C, 1 what every CPU of the family
  has, 2 and 3 what `cpuid` finds (AVX2 only when the operating system saves the registers).
  `test_engine` runs every level the machine has and expects the hashes of level 0.

Why fused on arm64: without it the float convolutions run at about half speed on a phone's
cores (measured on a Cortex-A75: 3.5 against 6.3 billion multiply-adds a second), which made
the engine slower than 0.1 there. x86-64 has no fused multiply-add in its baseline, so it
keeps the plain form rather than a slow emulation.

A change that moves the hashes is a change of arithmetic: run `tsm_verify` (both modes) and
`tools/compare_engines.py` again, and say so in the changelog.

## Measured (2026-12-13)

**Against onnxruntime 1.26** (`tsm_verify`, 6 chunks, Mac arm64; the same with `--no-simd`):
integer and data ops (DQL, QMATMUL, ADD, SUB, MUL, SLICE, CONCAT, TRANSPOSE, GATHER, EXPAND,
MASKFILL) 0 differing values; float ops: largest relative difference CONV 8.0e-6, REDUCE_MEAN
7.1e-7, all others below 5e-7. End to end with the engine's own caches: log-prob max
difference 0.17 to 0.50 per chunk (inside the noise described above), top token's log-prob
within 0.01, 0 of 96 frames with another top token.

The same check as a 32-bit ARM build on the phone (plain arithmetic, NEON copies): integer
and data ops 0 differing values; CONV 7.8e-6, all other float ops below 8e-7; log-prob max
difference 0.17 to 0.75 per chunk, 0 of 96 frames with another top token.

**Against 0.1** (`tools/compare_engines.py`, sherpa-onnx 1.13.8, 374 EveryAyah files,
83.0 minutes, 23,362 expected tokens, Mac arm64, one thread):

| | 0.1 (sherpa-onnx 1.13.8) | C engine |
|---|---|---|
| Phoneme error rate against the expected text | 0.869% | 0.869% |
| Decode time for the 83 minutes | 102.4 s (real-time factor 0.0206) | 101.0 s (0.0203) |

Features of the first file: max |difference| 0.0019 (0.0002 where the energy is above e^-10).
The token strings of the two differ in 5 of 374 files, 6 token edits of 23,408 (0.0256%):
55:56 (Hudhaify), 2:259, 2:260 and 2:264 (Ayyoub), 50:34 (Shuraym).

Noise baseline: sherpa-onnx 1.13.8 against itself with the audio one float step quieter
differs in 4 of 374 files, 7 token edits (0.0299%). The token strings of the two engines are
**not identical**, and nothing was loosened to say they agree: that is the stated difference.

**Speed**, one thread, `tsm_bench` (60 s of signal; sherpa-onnx 1.13.8 measured the same way
through its C API, configured as 0.1 configured it):

| Core | 0.1 (sherpa-onnx) step | C step | 0.1 load | C load |
|---|---|---|---|---|
| Phone (MediaTek MT6769), Cortex-A75 | 91.0 ms | 86 ms | 2,963 ms | 30 ms |
| Same phone, Cortex-A55 | 172 ms | 166 ms | 6,467 ms | 50 ms |
| Mac, Apple M-series (from the 83 minutes above) | 13.2 ms | 13.0 ms | not measured | 4 ms |

A step is 0.64 s of audio, so the phone's big core runs at a real-time factor of 0.13 and a
small one at 0.26. Where the time goes on the phone: integer matmul 31%, convolution 28%,
Swoosh 24%, the rest 17%.

CPUs without the dot-product instructions (Cortex-A53, A72, A73; `tsm_bench --neon` runs
that path on any arm64): 104 ms a step on the A75, 240 ms on the A55 (real-time factor 0.37).
**Not compared with 0.1**: onnxruntime picks its kernels from the CPU and the test phone has
the instructions, so what 0.1 does on such a CPU was not measured. Plain C (`--no-simd`): 127 ms
and 274 ms.

**32-bit ARM** (armeabi-v7a, for phones running a 32-bit Android; measured as 32-bit
executables on the same phone, which runs them, against sherpa-onnx 1.13.8's armeabi-v7a
build):

| Core | 0.1 step | C step | 0.1 load | C load |
|---|---|---|---|---|
| Cortex-A75 | 171 ms | 127 ms | 3,727 ms | 32 ms |
| Cortex-A55 | 360 ms | 342 ms | 7,468 ms | 52 ms |

Before the NEON copies the 32-bit build ran at 456 and 1,207 ms a step (the A55 slower than
real time); the integer product's NEON kernel now builds there too (no dot product in 32-bit
builds).

**Size**: `libtasmee.so` arm64-v8a 100 KB, armeabi-v7a 66 KB, x86_64 105 KB
(`libsherpa-onnx-jni.so` in 0.1: 24.2 MB, 16.4 MB, 27.4 MB).

**Tests**: `test_grader` replays 28,310 fixture lines written by the 0.1 Kotlin grader, 0
mismatches; `test_engine` 85 checks, also under ASan + UBSan, as x86-64 and as 32-bit ARM on
the phone; the Kotlin tests (28) run through JNI on the build machine, the Swift tests (28)
through the C target.

The Swift package builds for iOS devices and the simulator, and its 28 tests pass on an iOS
simulator (Xcode 27.2).

Not measured: a live microphone on a device through the AAR, the package on an iOS device, a
JitPack build, a phone running a 32-bit Android (the 32-bit numbers above come from 32-bit
executables on a 64-bit one), a CPU without the dot-product instructions against 0.1.

## Measured (2026-12-19): x86-64, WebAssembly, more compilers

**Speed on x86-64**, one thread, `tsm_bench --simd LEVEL` (60 s of signal, GCC 13, a 2.1 GHz
Xeon core with AVX-512 VNNI):

| Kernels | Step | Real-time factor |
|---|---|---|
| plain C (what every x86-64 build ran before) | 70.4 ms | 0.109 |
| SSE2 | 38.6 ms | 0.060 |
| AVX2 | 24.4 ms | 0.038 |
| AVX2 + VNNI | 21.9 ms | 0.034 |

**WebAssembly** (`tsm_bench` built with Emscripten 7.0.5, run in Node 22 on the same core):
36.9 ms a step with SIMD128 (real-time factor 0.057), 209 ms without (0.32). Each module is
0.1 MB.

**The same bits**: `test_engine`'s hashes are the plain family's at every x86-64 level, in
both WebAssembly modules (SIMD128 and without), and on 32-bit ARM under QEMU; the arm64
family's for GCC and clang arm64 builds under QEMU (dot product and NEON alone). GCC arm64
builds now get the dot-product kernel through a `target` attribute, as clang builds always
did.

**Compilers**: GCC 13 and clang 18 on x86-64, GCC for aarch64 and armhf, MinGW-w64 GCC
(built with no warnings; not run here), Emscripten 7. The CI adds MSVC and Apple clang.

**Tests**: `test_engine` 528 checks (every kernel level; a model used in place at a
4-aligned address; a damaged file at every one of 400 bytes), `test_checker` 62,
`test_grader` 20,730, all also under ASan + UBSan (GCC) and compiled to WebAssembly.

**The lane on a take that does not anchor** (55:13 said over and over in a session on 2:282,
one `tsm_lane_judge` of a partial): 7 times 24.5 ms before, 9.0 ms now; 13 times 79 ms, 45
ms; 19 times 355 ms, 198 ms. It still grows with the square of the take (cubically when the
take repeats itself); a take that anchors costs 2 to 9 ms at 250 to 1000 code points.

Not measured: a Windows machine (MSVC and MinGW builds are compiled and tested by the CI
only), a phone's browser, an x86-64 CPU with AVX2 and no VNNI as its own machine (level 2 is
run on the Xeon above).

## Build and check

```
cmake -S c -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j8
ctest --test-dir build --output-on-failure                  # from the repository root
python3 tools/convert_model.py model/model.int8.onnx \
    Sources/TasmeeEngine/Resources/tasmee/tokens.txt out/model.tsm
python3 tools/verify_model.py model/model.int8.onnx out/model.tsm audio.wav reference.bin
build/tsm_verify out/model.tsm reference.bin [--no-simd]
tools/fetch_everyayah.sh                                    # test audio into tools/data (ignored)
python3 tools/compare_engines.py model/model.int8.onnx \
    Sources/TasmeeEngine/Resources/tasmee/tokens.txt \
    Sources/TasmeeEngine/Model/tasmee/model.tsm build/tsm_decode
```

The Python tools need onnx, onnxruntime, numpy, kaldi-native-fbank, and sherpa-onnx 1.13.8 for
the comparison. Test data must be our own (AGENTS.md).

## Open

- On Android the model is read into a buffer and then copied into the model's own memory;
  `tsm_model` could adopt the buffer.
- Swoosh is a quarter of the time and is plain `exp` + `log`; a direct polynomial for
  log(1 + e^x) would be faster and would move the hashes.
- The lane's cost on a take that never anchors grows with the square of its length: the
  tandem scan could be done once per heard text per judge, and each candidate priced from one
  forward and one backward pass.
- A final is written with its holds measured and can be a code point or two shorter than the
  partial before it; a detector that found its hit on the partial hands off from an index
  into the final (`tsm_heard_handoff`). It should search again when a final arrives first.
- Swift `TasmeeEngine` does not handle an audio-session interruption or a route change: the
  engine stops delivering audio and the app is not told.
