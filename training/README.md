# Training the Tasmee model

An open speech model for checking Quran recitation, small enough to run on a phone with
no server.

It listens to a reciter and writes down what was actually said, sound by sound, with the
tajweed in it: which letters, which vowels, how long each madd was held, where a noon was
hidden or merged, where there was ghunnah. An app compares that with what the ayah should
sound like and shows the reciter where they differ.

**Status: trained.** The first full model (run 4, December 2026) gets about 1 sound in
110 wrong on held-out clips of the training reciters, streaming on one phone CPU thread at 1% of real
time. It is a 26 MB int8 ONNX file. The model that ships in Tasmee is `wasl-e31`
([below](#run-wasl29-joined-ayat-and-pauses-shipped-as-wasl-e31)).

| Held-out test (1,000 clips, 333 streams) | Phoneme error rate |
|---|---|
| One ayah per stream | 0.94% |
| Three ayat read in a row, silent pauses | 0.73% |
| Three ayat in a row, pauses with -50 dBFS noise | 0.83% |

Scored with `per_eval.py` (`--seed 1`), exactly as a phone runs it: sherpa-onnx, int8,
one thread, 100 ms of audio at a time, 0.64 s steps. Madd lengths count: merging them
changes the numbers by 0.01 points, so nearly all errors are letters and vowels.

## How it works

1. **Phonemizer** (`quran_phonemizer.py`). Turns the Uthmani text of an ayah into the
   sounds of a correct recitation (Hafs 'an 'Asim), applying the tajweed rules: hamzat
   wasl, the lam of the article, noon sakinah and tanween (izhar, idgham, iqlab, ikhfa),
   meem sakinah, the kinds of madd, the opening letters, and stopping at the end of the
   ayah. It runs over all 6,236 ayat; 19 are checked by hand in the test.
2. **Labels** (`prepare_data.py`). Every clip of the training set is matched to its ayah
   and labelled with those sounds.
3. **Model** (`train.sh`). A streaming Zipformer with a CTC head, trained with
   [icefall](https://github.com/k2-fsa/icefall). CTC scores each moment of audio on its
   own, so the model reports the letter it heard and not the letter the text expects.
4. **On the phone**. One int8 ONNX file, run by
   [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) as a streaming zipformer2 CTC
   model.

## Tokens

47 tokens, one character each in the model's output:

| Tokens | Written as | Meaning |
|---|---|---|
| the 28 letters | themselves | consonants, hamza included |
| `a i u` | `a i u` | short vowels |
| `a2 i2 u2` | `A I U` | natural long vowel, 2 counts |
| `aM iM uM` | `1 2 3` | madd before a hamza in the same word (muttasil) |
| `aF iF uF` | `4 5 6` | madd of free length (munfasil, or before a stop) |
| `a6 i6 u6` | `7 8 9` | madd before a sukun or shadda (lazim), 6 counts |
| `:` | `:` | the letter before it is doubled |
| `~` | `~` | doubled with ghunnah |
| `N` | `N` | hidden noon (ikhfa) |
| `M` | `M` | hidden meem (iqlab, and meem before ب) |

```
$ python3 quran_phonemizer.py data/uthmani.txt 1:7
1:7  ص i ر a2 ط a ل : a ذ i2 ن a ء a ن ع a م ت a ع a ل a ي ه i م غ a ي ر i ل م a غ ض u2 ب i ع a ل a ي ه i م و a ل a ض : a6 ل : iF ن
```

## Data

[tarteel-ai/everyayah](https://huggingface.co/datasets/tarteel-ai/everyayah), CC BY 4.0:
234,732 clips of single ayat by 36 reciters. After labelling, 185,426 training clips
(778 hours) are kept; 118 clips match no single ayah. Training uses clips up to 30
seconds: 76% of the hours, 1,762 h with the speed copies.

## Run it

This folder is the recipe; the phonemizer and its test live in `../tools` and are linked
here. Labels and tests, on any machine with Python 3, from this folder:

```bash
./get_text.sh
python3 ../tools/test_quran_phonemizer.py data/uthmani.txt
```

Training, on one rented GPU (an RTX 4090 with a 300GB disk is enough):

```bash
./setup_box.sh                                  # k2, lhotse, icefall, sherpa-onnx
cd /root/icefall/egs/librispeech/ASR
git clone https://github.com/Golden-Quran/tasmee-engine /root/tasmee-engine
cp -rL /root/tasmee-engine/training quran && (cd quran && ./get_text.sh)   # -L: copy the linked phonemizer
PY=/venv/main/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=quran

$PY quran/make_lang.py quran/data/uthmani.txt data/lang_phone
./quran/get_audio.sh /root/parquet                      # ~117GB, 12 connections at once
$PY quran/prepare_data.py --parquet-dir /root/parquet --out-dir data/quran   # --limit 2000 for a first try
$PY quran/compute_fbank.py --data-dir data/quran --fbank-dir data/fbank
./quran/train.sh                                        # in tmux
EPOCH=20 AVG=3 ./quran/export.sh                       # -> quran-phone-v1/
$PY quran/per_eval.py --model-dir quran-phone-v1                     # one ayah per stream
$PY quran/per_eval.py --model-dir quran-phone-v1 --concat 3          # three ayat in a row
$PY quran/per_eval.py --model-dir quran-phone-v1 --concat 3 --noise 0.003
```

Run 4 took 20 epochs of about 50 minutes on an RTX 4090 (48 GB) with
`MAX_DURATION=1100`: about 17 hours and $16 on vast.ai. Watch the median of the
`grad-norm quartiles` in the training log, not the loss: a diverging run keeps a flat
loss for an hour while the gradients grow to 1e18.

Do a first try with `--limit 2000` and `EPOCHS=2` before the full run: it costs about an
hour and proves every step.

## Fine-tune the shipped model

The fp32 weights of `wasl-e31` are attached to the GitHub release
[`model-wasl-e31`](https://github.com/Golden-Quran/tasmee-engine/releases/tag/model-wasl-e31):

- `epoch-31.pt` (366 MB): the icefall training checkpoint as it was saved, with the
  optimizer, scheduler and averaged model. Continue training from this one: on these
  weights a fresh optimizer made the gradient norms grow to 1e18 within 1,000 batches.
- `tasmee-wasl-e31-fp32.pt` (92 MB): the weights alone (`{"model": state_dict}`, 22.8 M
  parameters, transducer and CTC heads), for inspection or another training setup.

The shipped `model/model.int8.onnx` was exported from `epoch-31.pt` with
`EPOCH=31 AVG=1 ./quran/export.sh --use-averaged-model 0`. The tokens are
`Sources/TasmeeEngine/Resources/tasmee/tokens.txt`, the same file `make_lang.py` writes.

`users_run.sh` is the whole fine-tune in one script (setup, data, training, export,
scoring), the way `users-e27..e29` and `wasl-e31` were made. To continue from `wasl-e31`
on your own clips, put `epoch-31.pt` in `/root/up/`, `model/model.int8.onnx` and
`tokens.txt` in `/root/up/model/`, point `prepare_users.py` at your data (it reads the
layout of `ashraf-ali/quran-data`), and run `START=31 EPOCHS=33 bash /root/quran/users_run.sh`.
A model trained from these weights is an adaptation: it is CC BY-SA 4.0 too
([MODEL_LICENSE.md](../MODEL_LICENSE.md)).

## What is different from the first model

`zipformer-quran-v1`, the model this grew from, wrote bare letters (4.4% word error
rate, 27MB). This one:

- writes sounds with tajweed, so a short madd or a missing ghunnah is visible;
- ships the CTC head, which does not "auto-correct" a mistake into the expected word;
- trains on clips up to 30 seconds. The stock recipe drops every clip over 20 seconds
  without saying so, which for the Quran is half of the hours. 60 seconds kept everything
  but diverged twice (fp16 and bf16): gradient norms grew from 1e2 to 1e18 within 1,000
  batches.

## Lessons from run 4

- **Batch padding taught the model to wait for the end.** icefall pads each clip with
  LOG_EPS (-23) frames. The causal model learned those frames as "the ayah is over" and
  only then said the last sounds (the madd and final letter of the stop). A phone never
  sends that marker. Scored as a phone runs it, about 70% of errors were dropped endings,
  and three ayat read in a row scored 18% while single ayat scored 2.6%. The same
  checkpoint in PyTorch scored 1.5%, so the model was fine and only the end was missing.
- **The fix is in `quran_concat.py`.** From epoch 14 it wrapped the training data:
  - half the batches join two clips into one row, with a pause of 0.1-0.8 s between them;
  - half the rows get extra quiet at the end;
  - every row is padded with silence instead of the marker.
  - Pause loudness varies, and one pause in five is digital silence.
  - From epoch 17, half the rows also get steady background noise at -80..-40 dBFS.
- **What each step did:**

  | After epoch | Single ayah | Three ayat in a row | Three ayat, -50 dBFS noise |
  |---|---|---|---|
  | 12 (no fix) | 2.57% | 18.0% | |
  | 14 (pairs) | 2.15% | 2.48% | |
  | 15 (silence padding) | 1.03% | 2.63% | |
  | 16 (varied pauses) | 0.96% | 0.71% | 2.55% |
  | 18 (noise) | 0.78% | 0.56% | 0.72% |

  These are 400 clips / 133 streams with seed 0.
- **An app must feed the stream the way `per_eval.py` does.** The last sounds of the
  final ayah need about 1 s of audio after the reader stops; silence or room noise both
  work. Even then, some clip endings are lost: in this dataset many clips are cut while
  the last letter is still sounding.

## Run wasl29: joined ayat and pauses (shipped as `wasl-e31`)

`users-e29` (run 4 fine-tuned on Tarteel user clips) lost the first consonants of the next
ayah 47.6% of the time when a reader ran on into it with no breath: training pairs always
had a pause between ayat. `quran_concat.py` now also:

- `WASL_P` 0.3: joins a pair with each clip's quiet edges cut and 0-90 ms between them;
- `PAUSE_P` 0.25: puts a 0.2-1.5 s pause inside a clip, at its quietest 10 frames in the
  middle 20-80%.

Two epochs from `users-e29` (`START=29 EPOCHS=31`, ~95 min each on a 4090, about $1.60).
Judged through the app's engine (`tasmee-engine`: `tsm_score`, `tools/session_sweep.sh`,
`tsm_tajweed`), not by `per_eval` alone:

| | e29 | e30 | e31 (shipped) | e31 avg of 2 |
|---|---|---|---|---|
| Next ayah's opening lost, no breath | 47.6% | 4.8% | 3.6% | 16.7% |
| Consonants changed after a pause inside an ayah | 4.8-6.2% | 1.4-2.4% | 1.2-1.5% | 0.2-0.4% |
| Correct single ayat marked (of 1,075) | 20 | 22 | 28 | 37 |
| 10-ayah sessions clean (of 117) | 93 | 103 | 99 | 99 |
| Tarteel users, PER | 3.31% | 3.47% | 3.47% | 2.88% |
| Tajweed score (qdat, 0-100) | 30.4 | 21.3 | 23.2 | 25.2 |
| Missing ghunnah heard | 27.9% | 13.8% | 27.2% | 22.1% |

- `per_eval` ranked the checkpoint average best on everything; through the engine it was
  the worst on single ayat. Pick by the engine.
- Every checkpoint lost tajweed (madd length, ghunnah): the joins and pauses teach the model
  that timing varies. The next run should gate on `tsm_tajweed` too, or train fewer joined
  rows.

## Limits

- Labels assume the reciter reads each ayah in one breath. Reciters do pause inside long
  ayat, and the sounds at a pause differ (the last vowel is dropped). This puts a small
  amount of noise in the labels. The fix is to find the pauses with a first model and
  label them again. (wasl29 adds pauses as audio only; the labels still read through.)
- Not labelled yet: heavy and light ر and ل, qalqalah, sakt, imalah (11:41), tashil
  (41:44), ishmam (12:11).
- One riwayah: Hafs.
- Background noise was simulated as steady noise (white to darker). Speech, music or a TV
  in the background were not part of training.
- The reciters are trained adults recording in studios. How well a model trained on them
  hears children and beginners has to be measured on real users.

## Credits and licences

- The code in this folder: Apache-2.0 ([LICENSE](LICENSE)). The model weights: CC BY-SA 4.0
  ([MODEL_LICENSE.md](../MODEL_LICENSE.md)).
- Quran text: [Tanzil](https://tanzil.net), CC BY 3.0. `get_text.sh` downloads it
  unchanged; it is not stored here.
- Audio: tarteel-ai/everyayah, CC BY 4.0, from the recordings on everyayah.com; Tarteel
  user clips from ashraf-ali/quran-data (see [NOTICE](../NOTICE)).
- Training recipe: icefall. Runtime: sherpa-onnx. Both Apache-2.0.
