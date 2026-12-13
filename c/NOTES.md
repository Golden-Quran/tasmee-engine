# C engine (v0.2) — running notes

State on 2026-12-13. Nothing is committed: every file below is untracked on `main`, because
branch `c-engine` could not be created from the session that wrote this (create it with
`git switch -c c-engine`, then commit in the step order below). sherpa-onnx is still the
shipping path; no tracked file has been changed.

## Steps

| Step | State |
|---|---|
| 1 Converter (`tools/convert_model.py`, `tools/onnx_numpy.py`) | done, verified |
| 2 C model runtime (`c/src/tsm_model.*`, `tsm_kernels.*`, `tsm_math.h`) | done, verified op by op against onnxruntime |
| 3 Front end (`tsm_fbank.*`, `tsm_recognizer.*`) | fbank + chunking + greedy CTC done and compared; take logic of `TasmeeEngine.kt` (speech gate, endpoint, ayah reset, events) NOT written |
| 4 Grader (`tsm_grader.h`, `tsm_str/script/text/spans/align/matcher/lane/session/locator.c`) | done; `test_grader` passes through CMake (0 mismatches on 28,310 fixture lines) |
| 5 C API header, JNI, Swift target, wrappers | not started |
| 6 Speed | NEON + dotprod integer matmul written; nothing else; no phone measurement |
| 7 README, CHANGELOG, CI | not started |

## Decisions

- Model file `model.tsm` (format v1, documented in `tools/convert_model.py`): constants and all
  shape arithmetic folded for N=1; 8,005 ONNX nodes become 1,535 ops of 22 kinds; arena planned
  by lifetime (2.9 MB) plus 1.4 MB of streaming state; file 24.6 MB (the ONNX is 25 MB).
- `processed_lens`-dependent masks are a table of 5 rows; C picks row min(chunk, 4). No int or
  bool tensors at run time.
- Fusions: DynamicQuantizeLinear + MatMulInteger + Cast + Mul + Add = DQL then QMATMUL; both
  Swoosh spellings.
- Determinism: own exp/log/tanh, no FMA (`-ffp-contract=off`), fixed summation order, FFT and
  mel tables stored in the model file, integer dot product exact (NEON = scalar bits).
- Load-time validation of every tensor and op record: a damaged file fails to load.
- Streaming rules read from sherpa-onnx 1.13.8: ready when `processed + 77 < frames`, shift 64,
  zero initial state, greedy CTC, time = `(float)(10/1000.*4) * frame`.
- Grader strings are code points; see the header. Out of memory aborts.
- Planned for step 5: the C engine is passive and single-threaded (feed PCM, poll events);
  threads, mic, main-thread callbacks and the checker's 350 ms settle timer stay in
  Kotlin/Swift. `TrackedSession`/`TrackedWord`/`TrackedAyah` stay value types in the wrapper
  language (they carry the app's `extra`); the lane call marshals the session to C and back.
  JVM unit tests need a host-built JNI library.

## Sensitivity (read before judging any log-prob difference)

The model amplifies last-bit float differences through dynamic quantization. onnxruntime
against itself with every input feature moved one ULP: log_probs differ by up to 0.46, the
top token's probability by up to 0.03, no argmax change on the chunks tried. So an end-to-end
log-prob tolerance means nothing by itself; the tight check is each op on onnxruntime's inputs.

## Measured

- `tsm_verify` vs onnxruntime 1.26, 6 chunks, SIMD on, Mac arm64: integer and data ops
  (DQL, QMATMUL, ADD, SUB, MUL, SLICE, CONCAT, TRANSPOSE, ...) 0 differing values; float ops
  max relative difference CONV 7.8e-6, others below 8e-7. End to end with own caches: log-prob
  max difference 0.17 to 0.75 per chunk (inside the noise above), 0 of 96 frames with another
  top token. `--no-simd` not run yet.
- `tools/compare_engines.py`, 374 EveryAyah files, 83.0 min, 23,362 expected tokens, against
  sherpa-onnx **2.0.4** (not v0.1's 1.13.8): features max |diff| 0.0019 (1.96e-4 where energy
  is above e^-10); phoneme error v0.1 path 0.869%, C 0.860%; token strings differ in 4 files,
  4 token edits of 23,408 (0.017%). Decode: sherpa 101.0 s (RTF 0.020), C 154.7 s (RTF 0.031)
  at -O2, one thread, before speed work. **C is about 1.5x slower than sherpa on the Mac.**
- Same run against sherpa-onnx **1.13.8** (v0.1's runtime): identical figures (0.869% vs
  0.860%; 4 files, 4 token edits, 0.0171%; sherpa 101.8 s, C 154.5 s). Noise baseline:
  sherpa-onnx 1.13.8 against itself with the audio one float step quieter differs in 4 of 374
  files, 7 token edits (0.0299%). So the C engine differs from v0.1 by less than v0.1 differs
  from itself under a last-bit change of the input. Token strings are NOT identical; this is
  the stated difference, not a loosened tolerance.

## Build and check

```
cmake -S c -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j8
ctest --test-dir build --output-on-failure        # from the repo root
python tools/convert_model.py Sources/TasmeeEngine/Model/tasmee/model.int8.onnx \
    Sources/TasmeeEngine/Resources/tasmee/tokens.txt out/model.tsm
tools/fetch_everyayah.sh                           # audio into tools/data (ignored)
```

Python tools need onnx, onnxruntime, numpy, kaldi-native-fbank, and sherpa-onnx 1.13.8 for the
comparison. Never compare against anything from Quran Lab (AGENTS.md).

## Left to do, in order

1. Run `tsm_verify --no-simd`.
2. `tsm_engine`: 100 ms chunks, speech gate, level tracker, streaming policy, take state
   machine (endpoint after 6 quiet chunks with text, idle drop after 30, 1 s zero tail, ayah
   reset at a gap of 0.2 s or more between two consonant tokens), event queue; port
   `TasmeeStreamingPolicyTest`; C tests for model, fbank and recognizer.
3. `c/include/tasmee.h`, JNI + NDK build, host JNI library for JVM tests, Kotlin wrappers;
   Swift C target and wrappers; `TasmeeGraderVectorsTest` through the wrappers; only then
   remove the sherpa jar, `.so` files and SPM dependency.
4. Speed (C must not be slower than v0.1 without saying so), phone measurement, load time.
5. README, CHANGELOG 0.2.0, CI, PR.
