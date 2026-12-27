# Changelog

## 0.8.1

- Auto-detect keeps the first word of an ayah that opens on a meem (71:13) when the basmala or
  the isti'adha is recited before it. Both end in a meem, the two were read as one letter, and
  detection started at the second word: 154 ayat.
- Android: the last millisecond of audio at stop is no longer dropped when the mic runs at 44.1
  or 48 kHz.

## 0.8.0

- Faster inference with the same bits (`c/src/tsm_kernels*.{c,h}`, `c/src/tsm_fbank.c`):
  - Quantized matrix multiply (`tsm_kernels_vq.h`): `4×2` row/column tiling on SSE2, AVX2 and
    WebAssembly SIMD128, and `3×4` tiling on AVX-512 VNNI / AVX-VNNI.
  - Float kernels (`tsm_kernels_vf.h`, `tsm_kernels.c`): 2× interleaved `exp`/`log` in Swoosh,
    vectorized `sigmoid`, `tanh`, `softmax`, `dql` and elementwise binary ops, register-tiled
    depthwise convolution and 4-row `matmul`, fused `im2col` packing with direct-to-output
    stores in `CONV`, and a `memcpy` fast path in `tsm_k_transpose`.
  - Front end (`tsm_fbank.c`): specialized FFT stage 1 and unmirrored frame copy fast path.
  - Measured on a 2.3 GHz Xeon core (`tsm_bench`, 60 s audio, single thread): AVX2 47.9 ms →
    27.8–31.3 ms/step (1.53×–1.72× faster), SSE2 70.7 ms → 43.7–45.9 ms/step (1.54×–1.62×
    faster), with every `test_engine` hash unchanged.
- Audio utilities in C (`c/src/tsm_audio.c`, `c/include/tasmee.h`):
  - Streaming Blackman-windowed sinc resampler (`tsm_resampler_new`, `tsm_resampler_free`,
    `tsm_resampler_reset`, `tsm_resampler_out_max`, `tsm_resampler_flush_max`,
    `tsm_resampler_process`, `tsm_resampler_flush`).
  - PCM16 encoders (`tsm_float_to_pcm16`, `tsm_float_to_pcm16_le`) and RIFF/WAVE header/parser
    (`tsm_wav_header`, `tsm_wav_parse`).
  - Android (`TasmeeMicPcm`, `TasmeeRecording`, `TasmeeMic`) and Swift (`TasmeeRecording`,
    `TasmeeAutoDetector`) now delegate resampling, PCM16/WAV encoding, WAV parsing, and
    auto-detector heard-text buffering (`tsm_heard`) to the C library.
- Zero-copy model buffer adoption: new `tsm_model_adopt` takes ownership of a `malloc`'d
  `model.tsm` buffer without copying it. Android's `modelLoadFd` now uses it, cutting peak
  APK model-load memory in half (25 MB instead of 50 MB).

## 0.7.0

- The grader points to more mistakes: 94.3% of the benchmark's 1,670 (87.4% in 0.6.0), with
  fewer correct recitations marked (20 of 1,075 for 21; with `tsm_score --expect` 18 for 19).
  Three rules, each measured on its own (`c/NOTES.md`):
  - A wrong last word of a session that shares its first letters with the right one is marked
    (تَجَلَّىٰ for جَلَّىٰهَا, ٱلۡمَسَاقُ for ٱلۡمُسۡتَقَرُّ). It was left open, as a word the final ended inside
    is, and stayed open for good. A word of which only its own beginning was heard still waits.
    And a short ayah read right up to another last word is no longer dropped whole (three words,
    one wrong: nothing was marked, the two read right neither).
  - A syllable the ayah does not have marks the word it was said in (صَلَوَٰتِهِمۡ for صَلَاتِهِمۡ,
    مَاذَا for مَا) or added to (عَلَيۡهِمَا for عَلَيۡهِ, وَأَبۡصِرۡهُمۡ for وَأَبۡصِرۡ). The grader counted only
    the letters a word has, and passed these. Finals only; letters of the two words said again
    are the reciter starting over, and a lone letter with no vowel is the model's.
  - A وَ or فَ left out of the first word of a take is marked when the take began in quiet. It
    was always forgiven there, since a take that begins on the voice loses its first sound; now
    the engine says which takes those are. New: `TSM_HEAD_HEARD` (U+06DF), the first code point
    of a final whose stream began with 0.2 s as far under the take's loudest as a pause is. No
    letter and no vowel to the grader, and `tsm_text_readable` drops it. **A final's text may
    now begin with it**: `transcribe` (Python, JS, Dart) takes it off; code that compares an
    engine final with the span table itself must too. Text with no sign is graded as before.
  - `tsm_word_result` has a new last field, `replaced`. 173 lines of the grader vectors changed
    (the same inputs): words with a syllable added by the generator, which now mark.
- The voice gate knows the room (`c/src/tsm_gate.c`). It asked two things of the loudness
  alone: a voice is three times the quietest chunk of 30 s, and the voice has gone at a
  quarter of the loudest. In a room louder than a quarter of the voice no take ended by
  itself, and in one louder than a third of it the empty take was dropped every three seconds,
  inside the first word: nothing was heard at all. Now the chunks the model heard nothing in
  are the room's, and "the voice has gone" is asked of the voice's power over it. The room
  has to be heard alone for about three seconds first (before the reciter starts, or in a
  pause after a take has ended); until then, and in a quiet room, the verdicts are as they were.
  On the benchmark's studio recordings it changes nothing (`tsm_score` is the same to the
  word); what it does in a loud room is measured on the test voice only (`c/NOTES.md`).
- A microphone's offset and rumble under the voice are taken out before the level is measured
  (a high-pass near 76 Hz): an offset larger than a quiet reader's voice made the gate deaf to it.
  A source stuck at a constant value is now a silent microphone (`mic-silent`).
- Digital silence (a microphone waking up, the second of zeros fed before a recording) is no
  longer the room's floor: for the 30 s it stayed in the window, a room louder than -44 dBFS
  was a voice throughout and no take ended.
- An empty take dropped while something stirred hands its last 1.5 s to the next one: what
  the model had not decoded yet is not lost.
- A sample that is not a number (NaN, an infinity) is heard as 0. One stayed in the model's
  state and in the level for the rest of the take.
- Bounds. A model file whose header claims more output rows than input frames is refused: with
  `tsm_engine_expect` on, the rows kept were written past their buffer (two header fields
  changed together; no single damaged byte did it). A span table whose `cuts` do not lie in
  its row, in order, is refused: `tsm_checker_new` read a word's letters from outside the row.
  Also: `tsm_checker_new` with an ayah number near `INT_MAX`, a lane given cuts near `INT_MIN`
  by its span callback, NaN rows in `tsm_expect_read`, an infinity in a quantized tensor, one
  feed of 2^29 samples on a 32-bit build, and the JNI layer's `laneJudge` and `locatorNew`
  given arrays shorter than they say (the Kotlin above them never does). Python: an ayah with
  no words and a `text` callback wrote before its array.
- Android: JitPack no longer builds this repository (`jitpack.yml` is gone). The library is on Maven Central,
  `org.goldenquran:tasmee-engine`; a `com.github.Golden-Quran:tasmee-engine` line moves to it.
- Training: `INIT_FROM` loads a checkpoint in PyTorch's safe mode (`weights_only=True`), which runs no code from the file.

## 0.6.0

- A take is read against the text the reciter is on (`tsm_engine_expect`, `c/src/tsm_expect.c`).
  The recognizer writes each frame's likeliest token and the grader took that as what was
  said. Now each stretch where a take differs from the expected text is scored twice over its
  own frames, the best CTC path that writes what was heard and the best that writes the
  expected tokens; when the expected ones cost less than 2 nats more (`TSM_EXPECT_MARGIN`) the
  partials and finals have them. A difference of tajweed alone (a madd's length, a shadda for
  a ghunnah, a plain noon for a hidden one) is never rewritten. The checkers of every wrapper
  do it by themselves (`tsm_checker`; `TasmeeChecker` in Kotlin and Swift). An app that drives
  `TasmeeEngine` itself calls `expect(sura, ayah)` before it starts and whenever the current
  ayah changes, and `expect(0, 0)` when it does not know the passage. `tsm_score`,
  `tsm_session` and `tsm_tajweed` take `--expect`.
- A madd the model writes twice in a row is one madd. It was read as a madd and a wrong vowel,
  on correct recitation: a long madd at the end of an ayah, mostly.
- An ayah's last long vowel heard as its short one, the rest of the word heard whole, is not a
  mistake: at a stop it is the voice dying away, and read on it is the tanween the madd stands
  for. A last madd not said at all, or said with another vowel, is marked as before.
- A stop on ق ط ب ج د is judged by what the encoder held around the letter (`c/src/tsm_qalqalah.h`,
  fitted by `tools/fit_qalqalah.py`), not by the loudness after it, which marked correct stops
  as often as wrong ones. Readers left out of the fit: on Al-Ikhlas read by 384 ordinary people
  2.6% of the stops an expert called right are marked (29.0% before) and 30.2% of those he
  called wrong (29.3%); of 777 studio stops none (69); on obadx/qdat_bench 19 of the 58 left
  out and none of the 101 said (21 and 3). It is fewer false marks, not more mistakes caught,
  and it knows two ayat (5:109, 112): on others a missing qalqalah mostly passes unmarked.
  `tsm_qalqalah_missing` stays in the library; the engine no longer calls it.
- A slow or fast reader is followed further. A segment that would not anchor because the rest of
  a long ayah pulled its last words forward is read once more as one stretch
  (`tsm_align_stretch`); a final that opens on the next ayah with only its first word misheard
  moves the session on; and a take is cut where the voice came back after a pause and the model
  wrote nothing for it. 117 ten-ayah sessions of EveryAyah reciters (`tsm_session --expect`),
  with the fixes above alone and with these: at 0.6x 302 to 184 words WRONG and 37 to 1 never
  placed; at 2x 108 to 76 WRONG; as recorded 51 to 50. At 2x a word shown right is taken back in
  22 places (9); at 0.6x in 23 (94).
- Together, 0.5.0 before: on 1,497 recitations by ordinary people the engine was not trained on
  (`tsm_score --expect`, 15,449 words) 657 words are marked (766), 331 of them WRONG (384), and
  a twin ayah's word is caught as often (103 of 117, 103). Five studio reciters, before the
  session fixes: 20 words of 4,970 marked (30), twins 1,479 of 1,670 (1,479). Real pairs of
  near-identical ayat, one read for the other: 72.7% of the cases caught (72.4%). One word of
  the middle ayah of three changed or left out: 639 of 643 caught (637), and 211 of the 19,872
  other words marked (252).
- `tsm_script_tokens`: a span-table row back in the model's tokens.
- `model.tsm` is the same, and what it decodes: an engine that is not told what to expect and not
  asked for a new ayah gives the same tokens, times and bits.

## 0.5.0

- A ghunnah left out is heard, not only timed. The model writes a doubled noon or meem with
  its ghunnah, and a hidden noon (ikhfa), wherever the mushaf has one, said or not; what its
  encoder held around the token still tells the two apart (`c/src/tsm_nasal.h`, a weight per
  value, fitted by `tools/fit_nasal.py`). A final now has `TSM_NO_GHUNNAH` after such a
  doubled noon or meem however long it was held, and after a hidden noon said as a plain
  one, and the grader marks the word HARAKAT with the reason `GHUNNAH`. Ikhfa was not graded
  before. On the 159 readers of obadx/qdat_bench, none of them fitted on (`tsm_tajweed
  --bench`): a ghunnah left out is heard 63.4% of the time (19.5% before) and one that was
  said is marked 0.8% of the time (0.8%); a hidden noon said plain 52.1% (0%), one that was
  hidden 0% (0%); tajweed score 49.1 (30.5). Where two labellers agree that it was left out:
  24 of 29 ghunnahs, 49 of 73 hidden noons.
  Correct recitation is marked as before: `tsm_score` on the five EveryAyah reciters, 29 of
  1,075 recitations and 30 of 4,970 words, the same; 117 ten-ayah sessions at 1x and 2x, the
  same; six mujawwad reciters, the same. Reciters a fit did not hear have 0.0% to 0.2% of their
  ghunnahs marked from 0.6x to 1.25x, 0.6% at 1.5x and 0.5% to 2.6% at 2x; no hidden noon.
  Measured on one ayah (5:109). On other ayat the ghunnah marks follow how briefly the noon
  was held; the hidden noon before letters other than ت is not checked by anything.
- `tsm_script_convert_heard`: `tsm_script_convert_held` with the recognizer's verdict on each
  noon and meem. `TSM_REASON_GHUNNAH` (`GHUNNAH`, `.ghunnah`, `"ghunnah"`) now also names a
  hidden noon said with no ghunnah.
- `model.tsm` is the same file and gives the same tokens, times and bits. A recognizer keeps
  32 KB more.

## 0.4.9

- Hadr with no breath is followed to the end. A take that runs through several ayat, each
  heard with its first word wrong (the model hears the head of a joined ayah badly), was
  dropped from the second such ayah, and the session stopped following the reciter: in 117
  ten-ayah EveryAyah sessions at 1.5x with no gap, 43 words were never placed; now none. The
  first word of an ayah no longer keeps the next one from starting a word late. At 1x and 2x
  nothing changes.
- ARM64: the dot-product kernel reuses each weight vector across four input rows, with the
  same bits; one 0.64 s step on an Apple M-series core 11.6 ms before, 10.6 ms now.
- The web: `web/` builds the engine as WebAssembly (`node web/build.mjs`, Emscripten) with a
  JavaScript package over it: `LiveChecker` (microphone, worker and checker), `Tasmee`
  (checker, whole recordings, recognizer, locator) for a worker or Node, a 16 kHz microphone
  and a resampler. Two modules, with and without wasm SIMD; both give the bits of the plain C
  build. A demo page is in `web/demo`.
- Dart and Flutter: `flutter/tasmee`, one package for Android, iOS, macOS, Linux, Windows
  (through `dart:ffi`; a build hook compiles `c/src`) and the web (the WebAssembly module).
  `LiveTasmee` runs the engine in an isolate; `example/` is an app for all six platforms.
- Linux and Windows: the C library builds with MSVC and MinGW as well as GCC and clang, as a
  shared library too (`-DTASMEE_BUILD_SHARED=ON`, every public function marked `TSM_API`),
  and installs with a CMake package (`find_package(tasmee)`, `tasmee::tasmee`). Paths given
  to `tsm_model_load` are UTF-8 on Windows. The Python package builds on Windows.
- x86-64 is no longer the slow path: SSE2, AVX2 and AVX2+VNNI kernels, picked at run time,
  with the same bits as the plain loops. One 0.64 s step on a 2.1 GHz Xeon core: 70 ms before,
  39 ms with SSE2, 24 ms with AVX2, 22 ms with VNNI. WebAssembly has simd128 kernels, and GCC
  builds for arm64 now use the dot-product kernels that only clang builds had.
  `tsm_kernels()` names the ones in use, `tsm_version()` the library.
- `tsm_checker` (C): a passage, the engine, the lane and the settle timer in one passive
  object, which is what the Python, JavaScript and Dart checkers were each doing by hand.
- The silent-microphone report counts from the start of each microphone session
  (`tsm_engine_end` starts a new one), not from the engine's first audio: a second `start()`
  on the same engine with a dead microphone was never reported.
- Kotlin `TasmeeEngine`: a source cancelled before it ran left its decoder waiting for ever;
  a failure of an earlier run could stop a later one; callbacks could arrive after
  `release()`; an engine never released kept its native memory. Swift `TasmeeEngine`: no
  callbacks after `release()`, and other apps' audio is no longer ducked while listening.
- Python: audio left over from one `Checker.feed` was fed twice when the next call raised;
  `feed` after `done` is ignored; `__version__` read the wrong line of the Gradle file from a
  checkout; the CLI writes UTF-8 whatever the console's code page.
- A model used in place (`copy = 0`) at an address that is a multiple of 4 but not of 8
  loaded, and then no engine could be made from it. The loader's size checks could wrap on a
  32-bit `size_t` (WebAssembly, armeabi-v7a) for a damaged file.
- `tsm_engine_feed` with no samples counted as 100 ms of silence, and passed NULL to
  `memcpy`. `tsm_session_of` looks up ayah numbers 1..286 only: a `to` of `INT_MAX` hung.
- A long take that does not anchor (reading from another place, or one phrase drilled over
  and over with no pause) costs the lane about 40% less per partial (55:13 said 13 times
  in a session on 2:282: 79 ms before, 45 ms now, on an x86-64 core): the run-up costs of a
  repeat come from one pass instead of one each, and a first link already refused is not
  graded twice. It still grows with the square of the take. Verdicts are unchanged on the
  grader vectors.

## 0.4.8

- Qalqalah at a stop, when the letter is not heard at all. With no release the closure is
  quiet, and the model often writes the word without its last letter: أَحَدٌ heard as ءَحَ.
  When a segment is complete and ends there, the ayah's last word heard whole up to a last
  ق ط ب ج or د that was not heard is marked HARAKAT with reason `QALQALAH`. It was left
  unjudged (أحد: two letters of three) or passed (ٱلۡفَلَقِ: four of five). Not when anything
  was heard after it, nor while the reciter may still be saying it. Measured with
  `tsm_tajweed --bench` (the ب of الغيوب, 159 people): 25 of the 58 left out are marked (21
  before), and 7 of the 101 said (5). On 162 recordings of ayat that end on such a letter,
  copied with the release cut off after the closure: 54 marked (40); Al-Ikhlas, 5 of 9 (0).
  `tsm_score`: no change on 1,075 studio recitations; on 1,497 Tarteel users' recordings 5
  more words marked (755), unlabelled. The grader vectors change where a segment ends before
  that letter (11 lines).

## 0.4.7

- Qalqalah at a stop. A take's final that ends where the reciter stopped, on ق ط ب ج or د,
  carries the sign `TSM_NO_QALQALAH` (U+06E0) after the letter when the audio shows no release
  after it (`tsm_qalqalah_missing`: the voice falls into the closure and does not rise again),
  and the grader marks that word HARAKAT with the new reason `QALQALAH` (C
  `TSM_REASON_QALQALAH`, Kotlin `MistakeReason.QALQALAH`, Swift `.qalqalah`, Python
  `"qalqalah"`). Apps that switch over every reason must handle the new one. Measured on
  obadx/qdat_bench, the ب of الغيوب read by 159 people with a second of quiet after each clip:
  21 of the 58 qalqalahs a hafiz marked as left out are caught, 3 of the 101 said are marked
  (`tsm_tajweed`, qalqalah row 0.0 → 44.7, tajweed score 21.6 → 30.5 on those clips).
  `tsm_score`: one more of 1,075 studio recitations marked (29). Audio that ends within a
  quarter second of the letter is not judged: the file was cut there, release and all.
  Not measured: a stop in the middle of an ayah, other letters, the qalqalah inside a word.

## 0.4.6

- Python: on PyPI as `tasmee` (`pip install tasmee`). The library is built against the stable
  ABI, so one wheel per platform (Linux x86-64 and arm64, macOS universal2) serves Python 3.9+.
- Android: on Maven Central as `org.goldenquran:tasmee-engine`, so no extra repository is
  needed. JitPack still serves `com.github.Golden-Quran:tasmee-engine`.
- A reciter who left an ayah unfinished, skipped one, or whose next ayah's first words were not
  heard, saw nothing more until they paused for about a second: only a final could move past
  that ayah, so every ayah after it stayed blank and then appeared at once. A partial now moves
  on as a final does, on the same evidence (the next ayah from its first word, 10 matched
  consonants over 2 words), and places what it holds past an ayah it finished. Ten ayat in a
  row with the fourth cut or left out (12 reciters, 48 runs): the longest wait for an ayah to
  show after it was read falls from 34 s on average (132 s at worst) to 2.8 s (6.3 s); 7
  words of the left-out ayah that were counted as read are now marked. In the session sweep
  its one stalled run (Al-Kahf 3 to 7 shown 42 s late) shows them as they are read, and no
  ayah of any run shows more than 1.5 s late.
- `TasmeeChecker` (Kotlin, Swift, Python) asks for the ayah reset only for an ayah the reciter
  is about to begin. Inside an ayah there is no pause to cut at, and the cut fell in a word.
  Apps that call `resetStream` themselves should do the same.
- The ayah reset starts the recognizer again only at a pause of 0.3 s or more
  (`RESTART_STEPS`). A shorter one cannot be told from the closure of a stop or a soft
  fricative inside a word (the س of لِبَاسًا), and the recognizer started again there heard the
  rest of the word as nothing: the word was marked, or, as the last of a session, never
  judged. At a shorter pause the text is still parted and the stream goes on. Session sweep:
  102 of 117 runs clean (99), 58 words wrongly marked (69), no word left unjudged (1); the 48
  runs with an ayah cut or left out: no word left unjudged (2), no final dropped (1).
- `tsm_session` reports how long after its last sound each ayah stood whole on the page
  (`LATE` lines over 1.5 s, `worst_late` in the result). 92 expected lines of the grader
  vectors changed, all partials that were left unplaced.

## 0.4.5

- `TasmeeChecker` (Kotlin and Swift): when a partial completes the session, the mic is closed
  and the session completes on the take's final, judged from the committed session (or as the
  partial left it if the final grades nothing new, or after 1.5 s with no final). A madd or
  ghunnah is measured in finals only, so before this a mistake in the session's last word was
  never marked: on 1,497 user recordings 27 words are now marked that were not, and 6 words
  wrongly marked are cleared.
- Python: `pip install` builds the C engine and packs the model and the span table
  (`python/tasmee`, `setup.py`). `tasmee.check(audio, sura, first, last)` grades a recording
  word by word with the reason of each HARAKAT word; `Checker` does it for streaming audio,
  `transcribe` and `readable` give what was heard; `python -m tasmee check|listen`. Same
  verdicts as `tsm_session` on all 1,075 benchmark clips. When a partial completes the session,
  the take's final is still judged (the apps stop there, so a madd or ghunnah in the last word
  is not measured in them).

## 0.4.4

- Model `wasl-e31`, the next epoch of the same run, in place of `wasl-e30` (owner's choice,
  for the ghunnah). Against `users-e29` (0.4.2) and `wasl-e30` (0.4.3):
  - next ayah's first consonants lost when read on with no breath 3.6% (47.6%, 4.8%); after
    a pause inside an ayah 1.2-1.5% of the consonants that follow change (4.8-6.2%, 1.4-2.4%)
  - session sweep 99 of 117 runs clean (93, 103), 69 words wrongly marked (89, 64), one right
    word turned wrong by a final (0, 0)
  - single ayat (`tsm_score`): 28 of 1,075 correct recitations marked (20, 22), sound error
    0.73% (0.55%, 0.56%), mistakes pointed to 87.0% (87.6%, 87.0%); Tarteel user PER 3.47%
    (3.31%, 3.47%)
  - tajweed score 23.2 (30.4, 21.3): a missing ghunnah heard 27.2% (27.9%, 13.8%) but a
    ghunnah said right marked 0.9% of the time (0.1%, 0.2%); a long madd read short 61.5%
    (76.9%, 64.1%)
- `model.tsm` against onnxruntime: 166 of 5.1 million Mul results one bit off, top token the
  same on every frame of two clips and on all but one frame in about 190 of two others.
- Tests: golden hashes for `wasl-e31`; both arithmetics give the same events again.

## 0.4.3

- New model `wasl-e30`: `users-e29` trained one more epoch with two things a reader does that
  one-ayah clips never show: an ayah run on into the next with no breath (each clip's quiet
  edges cut, 0-90 ms between; 30% of pairs) and a pause of 0.2-1.5 s inside an ayah (25% of
  clips). On EveryAyah through this engine the next ayah's first consonants, read on with no
  breath, are lost 4.8% of the time (47.6%); after a pause inside an ayah 1.4-2.4% of the
  consonants that follow come out differently (4.8-6.2%). Session sweep: 103 of 117 runs clean
  (93), 64 words wrongly marked (89), no final dropped (1).
- What it costs: on single ayat `tsm_score` marks 22 of 1,075 correct recitations (20) and
  points to 87.0% of mistakes (87.6%); held-out Tarteel user clips PER 3.47% (3.31%); and the
  tajweed score falls to 21.3 (30.4): a missing ghunnah is heard 13.8% of the time (27.9%), a
  long madd read short 64.1% (76.9%), a natural madd cut short in none of 13 (2). Shipped for
  continuous reading, on the owner's decision. Same tokens, size and speed.
- `model.tsm` matches onnxruntime op for op; end to end, as with `users-e29`, one frame in
  about a hundred can take another top token (int8 rounding near a tie).
- Tests: the take tests repeat 500 ms of the opening (300 ms put the pause across a model step
  for `users-e29`); on the synthetic buzz the two arithmetics now end in different takes, so
  the expected events are per arithmetic, like the log-probs; a final at the end of a stream
  may carry text the model gave only on the flush. `tools/session_sweep.sh` takes `M=` a model.

## 0.4.2

- Grading: a partial takes no word back. While a take is still arriving the matcher guesses
  whether the reciter has gone back to say something again, and a few consonants that also
  fit a place further back (حِفظُهُمَا وَهُ after السَّمَاوَاتِ, with a word misheard in between)
  passed for that: twenty consonants were set aside and words already shown as read were
  shown wrong until the next partial. A partial that marks a word the one before it showed
  as read is now UNCHANGED, for up to four partials in a row (about two seconds); after that,
  and in the final, the word is marked. On the session sweep 12 such flips are left of 109,
  and 93 of 117 runs are clean (86). Two stored grader vector lines changed, both a partial
  held back.

## 0.4.1

- Grading: an ayah read right no longer turns wrong when the reciter runs on into the next
  one. The model is trained on single ayat, and of an ayah joined to the one before it it
  hears the head badly or not at all. The lane counted that unrecognized tail against the
  whole segment and dropped it: the session stayed on an ayah the partials had shown as
  read, and the next final, finding the reciter an ayah ahead, wrote it off as left unsaid.
  Now, when no other reading places a segment, an ayah read whole keeps its verdict whatever
  came after it, and the ayah after it may start at its second word (its first is then
  marked). What a final leaves past the last ayah it finished, when too long to carry, is
  judged as a segment of its own, so the session no longer falls an ayah behind for good.
- Engine: a take is no longer ended inside a held note. The gate's noise floor was the
  quietest 100 ms of the last 4 s; a reciter who went that long without a pause left it
  holding nothing but voice, and a madd held at an even level passed for the room. The
  floor now looks back 30 s, and once a take has text, quiet also needs the level to have
  dropped under a quarter of the loudest it has heard.
- Engine: the ayah reset starts the recognizer afresh at a pause. When the audio between two
  tokens holds 100 ms under a quarter of the take's loudest, the take's final is posted and
  the audio from that pause on (the last 10 s are kept) is decoded again as an opening, which
  is what the model was trained on. Read on with its old context it lost up to a second of
  the next ayah. It is the first such pause after the reset was asked; without one the reset
  cuts between two consonants as before.
- `tsm_score`: 20 of 1,075 correct recitations marked (29), 87.6% of mistakes pointed to
  (86.2%), sound error 0.55% (1.01%): takes of long ayat are no longer cut in two.
- `c/tools/tsm_session.c` and `tools/session_sweep.sh`: whole sessions instead of single
  ayat, the engine, the lane and the ayah reset joined as an app joins them. On 117 runs of
  ten ayat in a row by twelve reciters (10,947 words, all read right): 89 words marked (279)
  and none left unplaced (441), 1 final dropped (89), and no word that was right turned
  wrong by a final (27). 86 runs are clean (38).
- 571 stored grader vector lines changed, in 23 of 242 sessions: in 21 a segment that was
  dropped is graded, in 2 the ayah after one read whole is placed from its second word.

## 0.4.0

- `tools/tsm_tajweed` and `tools/fetch_tajweed.sh`: a score of the tajweed mistakes heard, on
  1,505 hand-marked clips of ordinary readers (README, "Tajweed score"). Nothing in the engine
  changes; it scores 6.8 of 100, the starting point for grading tajweed.
- Grading: madd length, by time. The engine measures how long each token was held against the
  take's own short syllables (new `tsm_script_hold`, `tsm_script_convert_held`; a take needs
  four such syllables), and its text writes a munfasil, stop, muttasil or lazim madd held for
  less than 1.5 of them, a natural madd being 1.3, as a run of three. A muttasil or lazim madd
  heard so (after a plain letter; after a doubled one it is not measured) is HARAKAT: no reading of Hafs holds one for less than four counts. A munfasil or a
  madd at a stop read short stays MADD (not a mistake), and so does a long madd the model
  itself wrote as natural. A natural madd is not measured.
- The phoneme script and `word_spans.json` now write a muttasil madd as a run of five (it was
  four, the same as a munfasil); 1,486 ayat of the table change. An app must take the table
  and the library together.
- Grading: ghunnah, by time. A doubled noon or meem after a short vowel held, from that vowel
  to the token after the letter, for less than 1.3 short syllables is followed in the
  engine's text by the new sign `TSM_NO_GHUNNAH` (U+06E1, no letter and no vowel to the
  grader), and the word is HARAKAT. It catches the plain cases only (83 of 298 on
  `tsm_tajweed`); ikhfa and idgham are not measured.
- Both are measured in a take's final only, and never from the first four tokens of a take.
  A partial's pace is the take's so far, and a mark made on it was gone by the final for one
  in six; a take's first tokens come late and together, which read as a ghunnah left out on
  one clip in eight of those that open on one. So a word can go from CORRECT in a partial to
  HARAKAT in the final.
- `tsm_tajweed`: new row, long madd read short: 30 of 39 heard, none of 103 held long;
  ghunnah left out 2 -> 83 of 298 heard, 1 of 1,206 said right; the score 6.8 -> 30.4.
  `tsm_score`: 29 of 1,075 correct recitations marked (28; the one more is a ghunnah),
  86.2% of mistakes pointed to as before, sound error 0.89% -> 1.01% (a munfasil read short
  is now written short). On 1,497 held-out user clips 146 more words are marked (620 -> 766
  of 15,449): 69 with a muttasil madd held about as long as that reader's short syllable
  (about one such madd in four of these readers'), 81 with a نّ or مّ (4 with both). Ten
  stored grader vector lines changed, all a muttasil heard short.
- API: why a word is HARAKAT. A word marked for its madd or ghunnah has the same letters as
  the ayah, so its spoken text says nothing. New `tsm_reason` (NONE, VOWEL, MADD, GHUNNAH) on
  `tsm_word_result` and `tsm_word`; `MistakeReason` and `TrackedWord.reason` in Kotlin and
  Swift (last in the constructor, NONE by default, so existing calls compile). The first that
  holds is given: a wrong vowel, then a madd, then a ghunnah. Marking a word by hand clears
  it. `tsm_align_compare` takes one more argument.

## 0.3.7

- Grading: a و or ف with a fatha at the head of a word (وَ "and", فَ "so") is now part of the
  word. Said where the ayah has none, left out, or one said for the other, the word is WRONG;
  before, any word of four consonants passed with one missing, and an added letter was never
  looked at. Not marked: one left out of the first word of a take (a take that starts late
  loses it the same way), and a letter the model was not sure of. `tsm_score`: mistakes
  pointed to 78.3% -> 86.2% (first word 41.8% -> 74.4%, middle 80.9% -> 86.0%); correct
  recitations with a word marked 22 -> 28 of 1,075. On 1,446 held-out user clips 17 more
  words are WRONG (589 -> 603 marked), 14 of them a first word heard with another و or ف than
  the ayah's. Three stored grader vectors changed (25 lines): an added ف, a و left out
  mid-take, and a و before a word of a repeated phrase.

## 0.3.6

- Grading: a wrong last word of a session is now marked WRONG. When a final matched every
  word before the last one and then went on with something else (three consonants or more),
  the word stayed pending for good, since nothing follows it; it is now WRONG with what was
  heard, and the session completes. Elsewhere such a word still waits for the reciter to go
  on or go back. No stored grader vector changes; on 1,446 held-out user clips no word is
  marked that was not before.
- `tools/tsm_score` and `tools/fetch_bench.sh`: a benchmark of false alarms and of mistakes
  pointed to (README, "Benchmark"). Mistakes pointed to: 69.0% -> 78.3% with the change above.

## 0.3.5

- iOS/macOS: `TasmeeEngine.recording` and `TasmeeRecording`, as on Android since 0.3.3: the
  engine keeps what it hears in a file of the app's choosing (16 kHz mono 16-bit PCM, across
  runs), `eventSample` says where the partial or final being delivered was heard (read it inside
  the callback), every final ends a take (`takeEnds()`), and `wav(from:to:)` cuts a WAV. Off
  unless set; nothing is sent anywhere. No change on Android.

## 0.3.4

- New model `users-e29`: `users-e27` trained two more epochs (28-29) on Tarteel user clips
  checked by listening (learner slips, cut and restarted clips and duplicate audio taken out;
  15,530 clips, 40.1 h). Phoneme error rate on 1,497 held-out user clips 3.76% -> 3.31%,
  continuous studio recitation with noise 1.21% -> 1.04%, single studio clips 0.83% -> 0.92%.
  Same tokens, size and speed; no API change.
- `tools/tsm_time`: where each ayah ends in a recording of a whole surah, for a reciter's audio
  timings (CTC forced alignment of the ayah text, the next ayah as context). On reciter 351, all
  6,236 ayat: 99.3% within 1 s of the published Whisper timings, and of the 43 ends more than
  1 s apart the published one was wrong in 42 (it cut the ayah's last words), this one in 2.

## 0.3.3

- Android: `TasmeeEngine.recording` keeps what the engine hears in a `TasmeeRecording` (16 kHz
  mono 16-bit PCM in a file of the app's choosing, across runs). Each partial and final says
  where it was heard (`eventSample`, read inside the callback), every final ends a take
  (`takeEnds()`), and `wav(from, to)` cuts a WAV. Off unless set; nothing is sent anywhere.

## 0.3.2

- Keep a quiet recitation together while the model is still emitting phonemes. Automatic
  endpoints now require seven trailing blank frames (280 ms) as well as a quiet energy gate.
- Android tries all microphone sources at 16 kHz first. It filters and resamples 44.1 and
  48 kHz fallback audio to 16 kHz and combines short reads into 100 ms chunks.

## 0.3.1

- Fix: an opening letter followed by more words in the same ayah (نٓ ۚ وَٱلۡقَلَمِ, قٓ, صٓ, طسٓ, الٓر,
  الٓمٓر: 10:1, 11:1, 12:1, 13:1, 14:1, 15:1, 27:1, 38:1, 50:1, 68:1) ended after its first
  letter in `word_spans.json`, so the rest of the letter's name was graded as the start of the
  next word: a correct reading could mark the next word WRONG and show it with a و, ا or ي in
  front. The word now covers the whole name. Grading changes for those ten ayat only; the
  vectors of 12:1 and 27:1 were rewritten. `tools/build_tables.py` aligns opening letters by
  their names.
- Fix: a clear noon directly before a waw (نٓ ۚ وَٱلۡقَلَمِ; also قِنۡوَان 6:99 and صِنۡوَان 13:4) that
  the model did not hear no longer counts against its word. Read quickly, the model drops it
  (11 EveryAyah reciters at normal speed: heard; 4 of 10 sped up 1.5x to 2x: dropped), and نٓ
  was marked WRONG.

## 0.3.0

- Android: one artifact. `tasmee` now carries the model (`assets/tasmee/model.tsm`) as the
  Swift package always has; `tasmee-model` is gone. An app that used both drops the
  `tasmee-model` line. With one module, JitPack names the artifact after the repository:
  `com.github.Golden-Quran:tasmee-engine:0.3.0` (was `com.github.Golden-Quran.tasmee-engine:tasmee`).
  Nothing else changes: same engine, same model, same API.

## 0.2.0

The engine is now one portable C library (`c/`, C11, libc and libm only): recognition and
grading both. Kotlin and Swift are thin wrappers over it. sherpa-onnx and ONNX Runtime are no
longer used at run time. Same model (`users-e27`), same grading, same public API with the
exceptions below.

- New: a C API, `c/include/tasmee.h` (load a model, feed PCM, poll events, grade, free).
- The model ships as `model.tsm` (24.6 MB), written from the ONNX file by
  `tools/convert_model.py`. The ONNX file stays in `model/` as the source.
- Android: one native library, `libtasmee.so` (about 0.1 MB per ABI, was 24 MB), built with
  the NDK from `c/`. The sherpa-onnx jar and libraries are gone.
- Swift: a C target (`CTasmee`) in the package; the sherpa-onnx package dependency is gone.
- The model loads in about 30 ms on a phone where 0.1 took about 3 s; a step of audio decodes
  a little faster than in 0.1 (86 ms against 91 ms on a Cortex-A75 core; 127 ms against
  171 ms in the 32-bit build).

Changes an app has to make:

- **Android, model asset**: `assets/tasmee/model.int8.onnx` is now `assets/tasmee/model.tsm`.
  With `tasmee-model` nothing changes but `noCompress += "tsm"`; an app that delivers the
  model itself (an asset pack) must ship the new file.
- **Removed**: `TasmeeEngine.recognizer()` (Kotlin). It returned a sherpa-onnx object.
- **Android, JVM unit tests**: the lane, matcher, locator and detector call the C engine, so
  tests on the build machine need `libtasmee` built for it in `src/test/jniLibs` (README,
  "Android").
- `TasmeePhonemeSpans.parse` on malformed JSON throws `IllegalArgumentException` (Kotlin) /
  `CocoaError(.fileReadCorruptFile)` (Swift) instead of the JSON library's error, and skips
  keys that are not `sura:ayah`.

Recognition is not bit-for-bit the same as 0.1 (no two runtimes are): on 83 minutes of
recitation the phoneme strings of the two differ in 6 tokens of 23,408 (0.1 against itself
with the audio one float step quieter: 7), and the phoneme error rate is the same, 0.869%.
`c/NOTES.md` has the figures.

## 0.1.0

First public release.

- Android library (`com.github.Golden-Quran.tasmee-engine:tasmee`, with the model as `:tasmee-model`) and Swift package (`TasmeeEngine`).
- Streaming phoneme recognition with sherpa-onnx; model `users-e27` (zipformer2 CTC, 47 tokens).
- Word-by-word grader: correct / wrong / harakat, repeats, ayah-to-ayah chaining, carry-over
  between takes, ayah locator for starting anywhere.
- `TasmeeChecker`: mic, recognizer and grader behind one class.
- Phonemizer and table builder in `tools/`.
