#!/usr/bin/env python3
"""Phoneme error rate on held-out clips, decoded the way a phone will: sherpa-onnx,
int8, one CPU thread, 100ms of audio at a time.

Two numbers: PER over all tokens, and PER with the madd lengths merged (a2/aM/aF/a6
all count as one long a), which shows how much of the error is letters and how much
is tajweed length.

Random sample, not the head of the split: the dataset is ordered by reciter and sura.
Run from icefall/egs/librispeech/ASR.
"""

import argparse
import glob
import gzip
import json
import random
import sys
import time

import numpy as np
import sherpa_onnx
import soundfile as sf

MERGE = str.maketrans("123456789", "AIUAIUAIU")


def distance(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", type=int, default=5)
    # A causal model needs frames after the last sound to emit its last tokens.
    # The app must pad the same way before it finishes a stream.
    ap.add_argument("--tail-pad", type=float, default=0.5)
    # Continuous recitation: join this many clips with a pause between them into one stream.
    # Scores whether each ayah's ending comes out before the next ayah starts.
    ap.add_argument("--concat", type=int, default=1)
    ap.add_argument("--pause", type=float, default=0.4)
    # Pauses and tail as white noise of this amplitude instead of digital silence (0).
    ap.add_argument("--noise", type=float, default=0.0)
    args = ap.parse_args()

    refs = {}
    with gzip.open(f"data/quran/manifests/quran_supervisions_{args.split}.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            refs[row["id"]] = row["text"]
    files = sorted(glob.glob(f"data/quran/audio/{args.split}/*.flac"))
    if not files:
        sys.exit(f"no audio under data/quran/audio/{args.split}")
    random.Random(args.seed).shuffle(files)

    rec = sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(
        tokens=f"{args.model_dir}/tokens.txt", model=f"{args.model_dir}/model.int8.onnx",
        num_threads=1, sample_rate=16000, feature_dim=80,
    )

    noise = np.random.RandomState(args.seed)

    def silence(n):
        return (noise.randn(n) * args.noise).astype("float32")

    err = err_merged = total = ends = 0
    audio_s = wall = 0.0
    files = files[: args.n * args.concat]
    for n in range(len(files) // args.concat):
        ref, parts = "", []
        for path in files[n * args.concat : (n + 1) * args.concat]:
            ref += refs[path.rsplit("/", 1)[-1][: -len(".flac")]]
            audio, sr = sf.read(path, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            parts += [audio, silence(int(sr * args.pause))]
        audio = np.concatenate(parts[:-1] + [silence(int(sr * args.tail_pad))])
        s = rec.create_stream()
        t0 = time.time()
        for i in range(0, len(audio), sr // 10):
            s.accept_waveform(sr, audio[i : i + sr // 10])
            while rec.is_ready(s):
                rec.decode_stream(s)
        s.input_finished()
        while rec.is_ready(s):
            rec.decode_stream(s)
        wall += time.time() - t0
        audio_s += len(audio) / sr
        hyp = rec.get_result(s).replace(" ", "")
        d = distance(ref, hyp)
        err += d
        # errors that go away when the last k reference tokens are ignored: a dropped ending
        ends += d - min(distance(ref[: len(ref) - k], hyp) for k in range(9))
        err_merged += distance(ref.translate(MERGE), hyp.translate(MERGE))
        total += len(ref)
        if n < args.show:
            print(f"ref: {ref}\nhyp: {hyp or '(empty)'}\n")

    print(f"=== {len(files) // args.concat} streams of {args.concat} clips | PER {100 * err / total:.2f}% | "
          f"madd lengths merged {100 * err_merged / total:.2f}% | dropped endings {ends} of {err} errors | {total} tokens | rtf {wall / audio_s:.3f} ===")


if __name__ == "__main__":
    main()
