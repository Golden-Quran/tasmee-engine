#!/usr/bin/env python3
"""Fits c/src/tsm_qalqalah.h: whether a stop on ق ط ب ج د was said with its qalqalah, read from the encoder.

The model has no sign for a qalqalah: it writes the letter, released or not. The rows of the encoder around the
letter's token still differ, so a weight per value, summed, tells: below 0, no qalqalah (tsm_recognizer_nasal,
then TSM_NO_QALQALAH in a final that ends on the letter). The same five rows as the ghunnah's (tools/fit_nasal.py).

Fitted on what the C engine itself computes (build/tsm_decode --windows), at the last letter of a clip only:

  tools/data/everyayah   the reciters' ayat that end on a qalqalah letter (nine reciters have one), as recorded and at 0.6 to 2
  tools/data/bench       times the speed (the copies tools/fit_nasal.py makes): all five letters, said
  tools/data/tajweed     obadx/qdat_bench: 159 ordinary readers, a hafiz's mark on the ب that ends 5:109
  tools/data/ikhlas      Maghraby et al., Surah Al-Ikhlas error detection dataset (Mendeley Data 2024, CC BY 4.0):
                         384 ordinary readers, an expert's mark on the د that ends each of its four ayat;
                         labels.tsv there: file, ayah, reader, qalqalah (1 said, 0 marked wrong)

A fit on one of the two marked sets catches nothing on the other (measured: 0 of 609, 0 of 52), so both are in, and
every figure printed is of readers and reciters a fit did not see: five folds by reader, the reciters folded too.
--fold K writes the header of the fit that left fold K out, to score those readers through the engine itself.

    python3 tools/fit_qalqalah.py            # reports only
    python3 tools/fit_qalqalah.py --write    # and writes c/src/tsm_qalqalah.h

Needs numpy and scikit-learn, and the speed copies of tools/fit_nasal.py. The weights belong to one model.tsm.
"""
import argparse
import os
import subprocess
import sys
import warnings

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore", category=FutureWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from fit_nasal import DIM, ROWS, SPEEDS, TAJWEED_TEXT, classifier, folded, match, wavs, windows  # noqa: E402
from quran_phonemizer import encode, load, phonemize  # noqa: E402

LETTERS = "قطبجد"
FALSE_RATE = 0.01          # of the readers' stops that were said, how many may be marked
FOLDS = 5


def last_rows(clips, found, text_of):
    """(clip path, letter, rows) where the model wrote the clip's last letter, a qalqalah letter, as its last token."""
    for c, (path, tokens) in enumerate(clips):
        text = text_of(path)
        if not text or text[-1] not in LETTERS or not tokens:
            continue
        landed = match(text, tokens)
        at = landed.get(len(text) - 1)
        if at is not None and len(landed) >= 0.8 * len(text) and (c, at) in found:
            yield path, text[-1], found[(c, at)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=os.path.join(ROOT, "Sources/TasmeeEngine/Model/tasmee/model.tsm"))
    ap.add_argument("--decode", default=os.path.join(ROOT, "build/tsm_decode"))
    ap.add_argument("--data", default=os.path.join(HERE, "data"), help="everyayah, bench, tajweed, ikhlas, uthmani.txt")
    ap.add_argument("--speed", default=None, help="the speed copies (default DATA/nasal/speed)")
    ap.add_argument("--ikhlas", default=None, help="the Al-Ikhlas clips (default DATA/ikhlas)")
    ap.add_argument("--ikhlas-labels", default=None, help="default IKHLAS/labels.tsv")
    ap.add_argument("--work", default=None, help="scratch, and windows.npz kept between runs (default DATA/qalqalah)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--fold", type=int, default=-1, help="write the fit that left this fold of readers and reciters out")
    ap.add_argument("--out", default=os.path.join(ROOT, "c/src/tsm_qalqalah.h"))
    ap.add_argument("--write", action="store_true", help="write c/src/tsm_qalqalah.h")
    args = ap.parse_args()
    speed = args.speed or os.path.join(args.data, "nasal", "speed")
    ikhlas = args.ikhlas or os.path.join(args.data, "ikhlas")
    work = args.work or os.path.join(args.data, "qalqalah")
    os.makedirs(work, exist_ok=True)

    quran = load(os.path.join(args.data, "uthmani.txt"))

    def ayah_text(path):
        name = os.path.basename(path)
        return encode(phonemize(quran[(int(name[:3]), int(name[3:6]))]))

    marks = {}          # clip -> (reader, 1 said / 0 not)
    for line in open(os.path.join(args.data, "tajweed", "labels.tsv"), encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if p[1] == "bench" and int(p[11]) >= 0:
            marks[os.path.join(args.data, "tajweed", p[0] + ".wav")] = ("qdat " + p[0], int(p[11] != "0"), TAJWEED_TEXT)
    for line in open(args.ikhlas_labels or os.path.join(ikhlas, "labels.tsv"), encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if p[0] != "file" and int(p[3]) >= 0:
            marks[os.path.join(ikhlas, p[0])] = ("ikhlas " + p[2], int(p[3]), encode(phonemize(quran[(112, int(p[1]))])))

    cache = os.path.join(work, "windows.npz")
    if not os.path.exists(cache):
        get = lambda name, paths: windows(args.decode, args.model, work, name, paths, args.jobs)  # noqa: E731
        ends = lambda folder: [p for p in wavs(folder) if ayah_text(p)[-1] in LETTERS]  # noqa: E731
        studio = [p for folder in ("everyayah", "bench") for p in ends(os.path.join(args.data, folder))]
        studio += [p for s in SPEEDS for p in ends(os.path.join(speed, s))]
        said = list(last_rows(*get("studio", studio), ayah_text))
        readers = list(last_rows(*get("readers", sorted(marks)), lambda path: marks[path][2]))
        np.savez(cache, xs=np.array([r for _, _, r in said]), who_s=np.array([os.path.basename(os.path.dirname(p)) for p, _, _ in said]),
                 letter_s=np.array([c for _, c, _ in said]), pace_s=np.array([p.split(os.sep)[-3] if os.sep + "speed" + os.sep in p else "1.0" for p, _, _ in said]),
                 xr=np.array([r for _, _, r in readers]), yr=np.array([marks[p][1] for p, _, _ in readers]), who_r=np.array([marks[p][0] for p, _, _ in readers]),
                 clip_r=np.array([os.path.basename(p) for p, _, _ in readers]))
    d = np.load(cache)
    xs, who_s, letter_s, pace_s, xr, yr, who_r = d["xs"], d["who_s"], d["letter_s"], d["pace_s"], d["xr"], d["yr"], d["who_r"]
    assert xs.shape[1] == ROWS * DIM
    qdat = np.array([w.startswith("qdat") for w in who_r])
    reciters = sorted(set(who_s))
    fold_s = np.array([reciters.index(w) % FOLDS for w in who_s])
    fold_r = np.zeros(len(yr), dtype=int)
    for k, (_, b) in enumerate(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=0).split(xr, yr * 2 + qdat, who_r)):
        fold_r[b] = k

    def fit(k):
        """Without fold k of the readers and of the reciters; k = -1: on everything."""
        a, b = fold_s != k, fold_r != k
        return classifier().fit(np.concatenate([xs[a], xr[b]]), np.concatenate([np.ones(a.sum(), dtype=int), yr[b]]))

    held_r, held_s = np.zeros(len(yr)), np.zeros(len(xs))
    fits = [fit(k) for k in range(FOLDS)]
    for k in range(FOLDS):
        held_r[fold_r == k] = fits[k].decision_function(xr[fold_r == k])
        held_s[fold_s == k] = fits[k].decision_function(xs[fold_s == k])
    threshold = float(np.quantile(held_r[yr == 1], FALSE_RATE))
    print(f"fitted on {len(xs)} stops of {len(reciters)} reciters (" + ", ".join(f"{c} {int((letter_s == c).sum())}" for c in LETTERS) + f"), "
          f"{int((yr == 1).sum())} said and {int((yr == 0).sum())} not from {len(set(who_r))} readers")
    for name, m in (("qdat_bench, the ب of 5:109", qdat), ("Al-Ikhlas, the د of 112", ~qdat)):
        print(f"  {name}, readers held out of each fit: no qalqalah caught {int((held_r[m & (yr == 0)] < threshold).sum())} of {int((m & (yr == 0)).sum())}, "
              f"said marked {int((held_r[m & (yr == 1)] < threshold).sum())} of {int((m & (yr == 1)).sum())}, AUC {roc_auc_score(yr[m], held_r[m]):.3f}")
    print("  reciters held out of each fit, stops marked: " + ", ".join(
        f"{p}x {int((held_s[pace_s == p] < threshold).sum())} of {int((pace_s == p).sum())}" for p in sorted(set(pace_s), key=float)))
    np.savez(os.path.join(work, "folds.npz"), clip_r=d["clip_r"], fold_r=fold_r, reciters=np.array(reciters), held_r=held_r, yr=yr, threshold=threshold)

    if args.write or args.fold >= 0:
        w = folded(fits[args.fold] if args.fold >= 0 else fit(-1), threshold)
        head = subprocess.run([args.decode, args.model, "--head-hash"], check=True, capture_output=True, text=True).stdout.strip()
        lines = [", ".join(f"{v:.9g}f" for v in w[i:i + 8]) for i in range(0, len(w), 8)]
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("/*\n * Whether a stop on a qalqalah letter was said with its qalqalah, from the encoder's rows around the\n"
                    " * letter: a constant, then a weight for each value of the five rows of tsm_nasal.h. Below 0: no qalqalah.\n"
                    " * Written by tools/fit_qalqalah.py, which says what they were fitted and checked on. Do not edit.\n */\n"
                    "#ifndef TSM_QALQALAH_H\n#define TSM_QALQALAH_H\n\n#include \"tsm_nasal.h\"\n\n"
                    f"/* tsm_model_head_hash of the model these belong to. */\n#define TSM_QALQALAH_MODEL {head}u\n\n"
                    f"static const float tsm_qalqalah_stop[1 + {ROWS} * TSM_NASAL_DIM] = {{\n    " + ",\n    ".join(lines) + ",\n};\n\n#endif\n")
        print("wrote " + args.out + (f" (the fit without fold {args.fold})" if args.fold >= 0 else ""))


if __name__ == "__main__":
    main()
