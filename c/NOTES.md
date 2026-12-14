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
- Grader strings are code points. The grader aborts when out of memory (`tsm_xalloc`); the
  model and the engine return NULL / false.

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
- the integer product is exact, so the three kernels (dot product, NEON alone, plain C) give
  the same bits; `test_engine` runs all three.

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
