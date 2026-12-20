#!/usr/bin/env python3
"""Score the model on ordinary reciters: obadx/qdat_bench (Apache-2.0), 159 men, women and
children reading the end of 5:109, each with the tajweed they really did marked by hand.

Three questions:
  1. PER against the text (what a perfect reciter says), by gender and age.
  2. PER against what was really said (the text, changed where a mistake is marked).
  3. At each marked spot: does the model write what was said, or what the text says?

Rows come from the parquet through duckdb, wav as base64:

    duckdb -c "COPY (SELECT * EXCLUDE (audio, sifat), base64(audio.bytes) AS wav
               FROM 'data/real/qdat_bench/train.parquet') TO 'data/real/qdat_bench/rows.jsonl' (FORMAT json)"
    python3 real_eval.py --model-dir data/models/quran-phone-run4 data/real/qdat_bench/rows.jsonl --tail-pad 1.5

obadx/qdat (MIT, 1,505 clips, the same ayah whatever its card says) marks only ikhfa and ghunnah:
export `concealment * 2 AS noon_mokhfah_len`, `the_tight_noon AS noon_moshaddadah_len` and 2 for
the other lengths. Its gender numbers disagree with the benchmark's, so trust neither split.
"""

import argparse
import base64
import collections
import io
import json

import numpy as np
import sherpa_onnx
import soundfile as sf

from per_eval import distance
from quran_phonemizer import encode

# The clip, in tokens, with the marked spots named. (dataset column, token said when right,
# test for "said wrong", token said when wrong)
SPOTS = {
    "qalo_alif": ("qalo_alif_len", "a2", lambda v: v < 2, "a"),
    "qalo_waw": ("qalo_waw_len", "u2", lambda v: v < 2, "u"),
    "laa_alif": ("laa_alif_len", "a2", lambda v: v < 2, "a"),
    "ikhfa": ("noon_mokhfah_len", "N", lambda v: v == 0, "ن"),
    "ghunnah": ("noon_moshaddadah_len", "~", lambda v: v == 0, ":"),
    "allam_alif": ("allam_alif_len", "a2", lambda v: v < 2, "a"),
    "aared": ("madd_aared_len", "uF", lambda v: v < 2, "u"),
}
CLIP = ("ق qalo_alif ل qalo_waw ل laa_alif ع i ل م a ل a ن aF ء i ن ghunnah a ك a ء a ikhfa ت a "
        "ع a ل : allam_alif م u ل غ u ي aared ب").split()


def align(ref, hyp):
    """For each ref position, the hyp character matched to it ('' when the model skipped it)."""
    d = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        d[i][0] = i
    for j in range(len(hyp) + 1):
        d[0][j] = j
    for i, r in enumerate(ref, 1):
        for j, h in enumerate(hyp, 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (r != h))
    out, i, j = [""] * len(ref), len(ref), len(hyp)
    while i and j:
        if d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            out[i - 1] = hyp[j - 1]
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tail-pad", type=float, default=0.5)
    ap.add_argument("--show", type=int, default=5)
    ap.add_argument("--dump", help="write one json line per clip: what the model wrote at each spot")
    args = ap.parse_args()

    rec = sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(
        tokens=f"{args.model_dir}/tokens.txt", model=f"{args.model_dir}/model.int8.onnx",
        num_threads=1, sample_rate=16000, feature_dim=80,
    )
    text = encode([SPOTS[t][1] if t in SPOTS else t for t in CLIP])

    per = collections.defaultdict(lambda: [0, 0, 0, 0])  # group -> errors vs text, vs said, tokens, clips
    spots = collections.defaultdict(collections.Counter)  # (spot, right/wrong) -> what the model wrote
    dump = open(args.dump, "w", encoding="utf-8") if args.dump else None
    for n, line in enumerate(open(args.rows, encoding="utf-8")):
        row = json.loads(line)
        audio, sr = sf.read(io.BytesIO(base64.b64decode(row["wav"])), dtype="float32")
        if audio.ndim > 1:
            audio = audio[:, 0]  # never downmix: some recordings have one channel inverted
        audio = np.concatenate([audio, np.zeros(int(sr * args.tail_pad), "float32")])
        s = rec.create_stream()
        for i in range(0, len(audio), sr // 10):
            s.accept_waveform(sr, audio[i : i + sr // 10])
            while rec.is_ready(s):
                rec.decode_stream(s)
        s.input_finished()
        while rec.is_ready(s):
            rec.decode_stream(s)
        hyp = rec.get_result(s).replace(" ", "")

        wrong = {name: bad(row[col]) for name, (col, _, bad, _) in SPOTS.items()}
        said = encode([SPOTS[t][3 if wrong[t] else 1] if t in SPOTS else t for t in CLIP])
        e_text, e_said = distance(text, hyp), distance(said, hyp)
        age = "child <13" if row["age"] < 13 else "teen 13-17" if row["age"] < 18 else "adult"
        for group in ("all", row["gender"], age):
            g = per[group]
            g[0] += e_text; g[1] += e_said; g[2] += len(text); g[3] += 1
        got = align(text, hyp)
        for pos, t in enumerate(CLIP):
            if t in SPOTS:
                spots[(t, "wrong" if wrong[t] else "right")][got[pos] or "(nothing)"] += 1
        if dump:
            dump.write(json.dumps({"n": n, "got": {t: got[pos] for pos, t in enumerate(CLIP) if t in SPOTS}}, ensure_ascii=False) + "\n")
        if n < args.show:
            print(f"{row['gender']} {row['age']}\ntext: {text}\nsaid: {said}\nhyp:  {hyp or '(empty)'}\n")

    print("PER by group (vs text = what the mushaf says, vs said = what the reciter really did)")
    for group, (e_text, e_said, total, clips) in per.items():
        print(f"  {group:11} {clips:4} clips | vs text {100 * e_text / total:5.2f}% | vs said {100 * e_said / total:5.2f}%")
    print("\nMarked spots: reciter said it right/wrong -> model wrote the text form / the mistake / something else")
    for (name, state), c in sorted(spots.items()):
        right, bad = encode([SPOTS[name][1]]), encode([SPOTS[name][3]])
        other = collections.Counter({k: v for k, v in c.items() if k not in (right, bad)})
        print(f"  {name:11} said {state:5} {sum(c.values()):4} clips | text {c[right]:4} | mistake {c[bad]:4} | "
              f"other {sum(other.values()):4} {dict(other.most_common(4))}")


if __name__ == "__main__":
    main()
