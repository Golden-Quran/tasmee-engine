#!/usr/bin/env python3
"""Score a model on ordinary reciters it was not trained on: the held-out Tarteel user clips
(users_test.tsv from prepare_users.py), decoded as a phone does it.

    python3 users_eval.py --model-dir M [--list data/quran/users_test.tsv] [--root DIR]

The clips are labelled with the text of their ayah, so the readers' own slips and recordings
cut short count as errors too: clips more than half wrong are taken as not this ayah and
left out, and the rest is an upper bound on what the model gets wrong. Compare models on the
same list, not against the studio numbers.
"""

import argparse
import collections
import os

import numpy as np
import sherpa_onnx
import soundfile as sf

from prepare_users import align
from quran_phonemizer import encode, load, phonemize


def consonants(s):
    return [c for c in s if "ء" <= c <= "ي" or c in "NM"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--list", default="data/quran/users_test.tsv")
    ap.add_argument("--root", default="", help="replaces the folder of each wav in the list")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dump", help="write key, file, what the model wrote")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    uthmani = load(os.path.join(here, "data", "uthmani.txt"))
    rec = sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(
        tokens=f"{args.model_dir}/tokens.txt", model=f"{args.model_dir}/model.int8.onnx",
        num_threads=args.threads, sample_rate=16000, feature_dim=80)
    rows = [line.split("\t") for line in open(args.list, encoding="utf-8").read().split("\n") if line]
    if args.n:
        rows = rows[: args.n]
    dump = open(args.dump, "w", encoding="utf-8") if args.dump else None
    err = tot = cerr = ctot = clips = left_out = perfect = 0
    pairs, said = collections.Counter(), collections.Counter()
    for key, path in rows:
        if args.root:
            path = os.path.join(args.root, os.path.basename(path))
        if not os.path.exists(path):
            continue
        s_, a_ = key.split(":")
        ref = encode(phonemize(uthmani[(int(s_), int(a_))]))
        audio, sr = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = audio[:, 0]
        audio = np.concatenate([audio, np.zeros(sr, "float32")])
        s = rec.create_stream()
        for i in range(0, len(audio), sr // 10):
            s.accept_waveform(sr, audio[i : i + sr // 10])
            while rec.is_ready(s):
                rec.decode_stream(s)
        s.input_finished()
        while rec.is_ready(s):
            rec.decode_stream(s)
        hyp = rec.get_result(s).replace(" ", "")
        if dump:
            dump.write(f"{key}\t{os.path.basename(path)}\t{hyp}\n")
        e = sum(a != b for a, b in align(ref, hyp))
        clips += 1
        if e > len(ref) / 2:
            left_out += 1
            continue
        perfect += e == 0
        err += e
        tot += len(ref)
        for a, b in align(consonants(ref), consonants(hyp)):
            if a is not None:
                said[a] += 1
                ctot += 1
                if a != b:
                    cerr += 1
                    pairs[(a, b or "-")] += 1
    used = clips - left_out
    print(f"{args.model_dir}: {clips} clips, {left_out} left out (over half wrong) | PER {100 * err / tot:.2f}% | "
          f"consonants wrong or dropped {100 * cerr / ctot:.2f}% | clips read with no error {100 * perfect / used:.1f}%")
    print("  most common: " + "  ".join(f"{a}>{b} {c}" for (a, b), c in pairs.most_common(14)))


if __name__ == "__main__":
    main()
