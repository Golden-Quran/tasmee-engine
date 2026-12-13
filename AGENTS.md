# Working in this repository

One engine, two ports that must stay the same: Kotlin in `android/tasmee`, Swift in
`Sources/TasmeeEngine`. A change to the grader goes into both, with the same test in both.

## Check before you commit

```
./gradlew :tasmee:testDebugUnitTest :tasmee:assembleRelease :tasmee-model:assembleRelease
swift test
python3 tools/test_quran_phonemizer.py
```

The two whole-mushaf locator tests only run when `TASMEE_SPANS` points at
`Sources/TasmeeEngine/Resources/tasmee/word_spans.json` (minutes in a debug build).

## Rules

- Swift string work is on `Unicode.Scalar` arrays, never `Character`: a letter and its harakat
  are one `Character`, and the grader compares them apart. Cut offsets are scalar offsets.
- The data files exist once, under `Sources/TasmeeEngine`, and Android reads them from there.
  Do not copy them.
- `word_spans.json` and `Tests/fixtures/phonemes.txt` are built by `tools/build_tables.py`.
  Without `--write` it only compares. Do not edit the tables by hand.
- The mic is never blocked: audio is queued to one decoding worker, and callbacks reach the
  app on the main thread, in order.
- The model is CC BY-SA 4.0, the code Apache-2.0 (see `MODEL_LICENSE.md`, `NOTICE`). Test data
  must be our own: no text or audio produced by someone else's model.
- Public API changes go in `CHANGELOG.md`.
