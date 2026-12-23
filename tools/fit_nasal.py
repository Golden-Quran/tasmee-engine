#!/usr/bin/env python3
"""Fits c/src/tsm_nasal.h: whether a ghunnah was said, read from the encoder.

The model writes a doubled noon or meem with its ghunnah, and a hidden noon (ikhfa), wherever
the mushaf has one, said or not. The rows of the encoder around the token still tell the two
apart, so a weight per value, summed, does: below 0, the ghunnah was left out
(tsm_recognizer_nasal). One set of weights for a doubled noon or meem, one for a hidden noon.

Fitted on what the C engine itself computes (build/tsm_decode --windows), from:

  tools/data/everyayah   seventeen reciters (tools/fetch_everyayah.sh, tools/fetch_bench.sh),
  tools/data/bench       as recorded and at 0.6, 0.8, 1.25, 1.5, 1.75 and 2 times the speed
                         (ffmpeg atempo): a rule that is due against a plain noon or meem,
                         read by people who keep the rules, slow and fast
  tools/data/tajweed     obadx/qdat (tools/fetch_tajweed.sh): 1,346 ordinary readers with a
                         hafiz's mark on the نّ of إنّك and the hidden noon of أنت; their plain
                         noons and meems too

and checked on what a fit never saw: the 159 readers of obadx/qdat_bench (also tsm_tajweed
--bench), and the five reciters of tools/data/bench against a second fit made without them.

    cmake --build build && tools/get_text.sh && tools/fetch_everyayah.sh && tools/fetch_bench.sh && tools/fetch_tajweed.sh
    python3 tools/fit_nasal.py            # reports only
    python3 tools/fit_nasal.py --write    # and writes c/src/tsm_nasal.h

Needs ffmpeg, numpy and scikit-learn. The weights belong to one model.tsm (its output layer's
hash is written with them, and the engine judges nothing with another model): after
tools/convert_model.py, fit again.
"""
import argparse
import os
import struct
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)     # scikit-learn 1.10 on the name of C

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from quran_phonemizer import CONSONANTS, encode, load, phonemize  # noqa: E402

SPEEDS = ("0.6", "0.8", "1.25", "1.5", "1.75", "2.0")
# The end of 5:109 in the model's tokens, and its two marked spots (c/tools/tsm_tajweed.c).
TAJWEED_TEXT = "قAلUلAعiلمaلaن4ءiن~aكaءaNتaعaل:Aمuلغuي6ب"
GHUNNAH_AT, IKHFA_AT = 17, 24
FALSE_RATE = 0.01          # of the readers' ghunnahs that were said, how many may be marked
ROWS, DIM = 5, 256
LETTERS, VOWELS = set(CONSONANTS), set("aiuAIU123456789")


def speed_copies(work, source):
    """A folder of reciters at every speed, under work/speed/<speed>/<reciter>/."""
    jobs = []
    for speed in SPEEDS:
        for reciter in sorted(os.listdir(source)):
            os.makedirs(os.path.join(work, "speed", speed, reciter), exist_ok=True)
            for name in sorted(os.listdir(os.path.join(source, reciter))):
                to = os.path.join(work, "speed", speed, reciter, name)
                if name.endswith(".wav") and not os.path.exists(to):
                    jobs.append(["ffmpeg", "-loglevel", "error", "-y", "-i", os.path.join(source, reciter, name),
                                 "-af", "atempo=" + speed, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", to])
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(lambda j: subprocess.run(j, check=True), jobs))


def wavs(folder):
    return sorted(os.path.join(d, f) for d, _, fs in os.walk(folder) for f in fs if f.endswith(".wav"))


def windows(decode, model, work, name, paths, jobs=None):
    """What the engine wrote for each clip, and {(clip, token index): its encoder rows}."""
    jobs = jobs or os.cpu_count()
    shards = [paths[k::jobs] for k in range(jobs)]

    def run(k):
        out = os.path.join(work, f"{name}.{k}.bin")
        if not shards[k]:
            return [], {}
        text = subprocess.run([decode, model, "--windows", out] + shards[k], check=True, capture_output=True, text=True).stdout
        tokens = [line.split("\t")[1] for line in text.splitlines()]
        raw = np.fromfile(out, dtype=np.uint8).reshape(-1, 16 + 4 * ROWS * DIM)
        os.remove(out)
        head, rows = raw[:, :16].copy().view(np.int32), raw[:, 16:].copy().view(np.float32)
        return tokens, {(int(h[0]), int(h[1])): x for h, x in zip(head, rows)}

    clips, found = [], {}
    with ThreadPoolExecutor(jobs) as pool:
        for k, (tokens, w) in enumerate(pool.map(run, range(len(shards)))):
            at = {i: len(clips) + i for i in range(len(tokens))}
            clips += [(shards[k][i], t) for i, t in enumerate(tokens)]
            found.update({(at[c], i): x for (c, i), x in w.items()})
    return clips, found


def match(a, b):
    """For the cheapest alignment of b onto a: index in a -> index in b, where they agree."""
    n, m = len(a), len(b)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0], d[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    out, i, j = {}, n, m
    while i and j:
        if d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] == b[j - 1]:
                out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return out


def spots(text):
    """(rule, whether a ghunnah is due, index) for every noon and meem of a clip's text."""
    for i, c in enumerate(text):
        after = text[i + 1] if i + 1 < len(text) else ""
        if c == "N":
            yield "ikhfa", 1, i
        elif c == "ن" and after in LETTERS:
            yield "ikhfa", 0, i
        if c in "نم" and after == "~":
            yield "ghunnah", 1, i
        elif c in "نم" and after in VOWELS:
            yield "ghunnah", 0, i


def rows_of(clips, found, text_of):
    """(rule, due, clip path, index in the text, rows) for every spot the model wrote as it is."""
    for c, (path, tokens) in enumerate(clips):
        text = text_of(path)
        landed = match(text, tokens)
        if len(landed) < 0.8 * len(text):
            continue                    # another ayah, or a clip the model lost
        for rule, due, i in spots(text):
            if i in landed and (c, landed[i]) in found:
                yield rule, due, path, i, found[(c, landed[i])]


def classifier():
    return make_pipeline(StandardScaler(), PCA(64, random_state=0), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))


def folded(fit, threshold):
    """The pipeline as one weight per value and a constant, 0 at the threshold."""
    scale, pca, lr = fit.steps[0][1], fit.steps[1][1], fit.steps[2][1]
    direction = pca.components_.T @ lr.coef_[0]
    constant = lr.intercept_[0] - (scale.mean_ / scale.scale_ + pca.mean_) @ direction - threshold
    return np.concatenate([[constant], direction / scale.scale_]).astype(np.float32)


def c_array(name, values):
    lines = [", ".join(f"{v:.9g}f" for v in values[i:i + 8]) for i in range(0, len(values), 8)]
    return f"static const float {name}[1 + {ROWS} * TSM_NASAL_DIM] = {{\n    " + ",\n    ".join(lines) + ",\n};\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=os.path.join(ROOT, "Sources/TasmeeEngine/Model/tasmee/model.tsm"))
    ap.add_argument("--decode", default=os.path.join(ROOT, "build/tsm_decode"))
    ap.add_argument("--work", default=os.path.join(HERE, "data", "nasal"), help="speed copies are kept here")
    ap.add_argument("--write", action="store_true", help="write c/src/tsm_nasal.h")
    args = ap.parse_args()

    quran = load(os.path.join(HERE, "data", "uthmani.txt"))

    def ayah_text(path):
        name = os.path.basename(path)
        return encode(phonemize(quran[(int(name[:3]), int(name[3:6]))]))

    marks = {}
    for line in open(os.path.join(HERE, "data", "tajweed", "labels.tsv"), encoding="utf-8"):
        p = line.split("\t")
        if p[0] != "id":
            marks[p[0]] = (p[1], int(p[7]), int(p[8]))

    os.makedirs(args.work, exist_ok=True)
    get = lambda name, folder: windows(args.decode, args.model, args.work, name, wavs(folder))  # noqa: E731
    studio = []
    for folder in ("everyayah", "bench"):
        speed_copies(args.work, os.path.join(HERE, "data", folder))
        studio += rows_of(*get(folder, os.path.join(HERE, "data", folder)), ayah_text)
    for speed in SPEEDS:
        studio += rows_of(*get("speed" + speed, os.path.join(args.work, "speed", speed)), ayah_text)
    readers = list(rows_of(*get("tajweed", os.path.join(HERE, "data", "tajweed")), lambda path: TAJWEED_TEXT))
    five = set(os.listdir(os.path.join(HERE, "data", "bench")))

    def marked(rule, source):
        """A source's rows of a rule: x, whether the ghunnah was said, whether a hafiz said so."""
        x, y, by_ear = [], [], []
        for r, due, path, i, rows in readers:
            who, ghunnah, ikhfa = marks[os.path.basename(path)[:-4]]
            if r != rule or who != source:
                continue
            if i == (GHUNNAH_AT if rule == "ghunnah" else IKHFA_AT):
                mark = ghunnah if rule == "ghunnah" else ikhfa
                # ikhfa on the benchmark: 0 not said, 1 half (left out here), 2 said
                if mark < 0 or (rule == "ikhfa" and mark == 1):
                    continue
                x.append(rows), y.append(int(mark != 0)), by_ear.append(True)
            elif not due:
                x.append(rows), y.append(0), by_ear.append(False)
        return np.array(x), np.array(y), np.array(by_ear)

    out = {}
    for rule in ("ghunnah", "ikhfa"):
        xs = np.array([rows for r, _, _, _, rows in studio if r == rule])
        ys = np.array([due for r, due, _, _, _ in studio if r == rule])
        apart = np.array([os.path.basename(os.path.dirname(path)) in five for r, _, path, _, _ in studio if r == rule])
        pace = np.array([path.split(os.sep)[-3] if os.sep + "speed" + os.sep in path else "1.0" for r, _, path, _, _ in studio if r == rule])
        xr, yr, ear = marked(rule, "qdat")
        xb, yb, ear_b = marked(rule, "bench")
        # Where to cut: on readers each fit has not seen.
        held = np.zeros(len(yr))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(xr, yr * 2 + ear):
            held[b] = classifier().fit(np.concatenate([xs, xr[a]]), np.concatenate([ys, yr[a]])).decision_function(xr[b])
        threshold = float(np.quantile(held[ear & (yr == 1)], FALSE_RATE))
        fit = classifier().fit(np.concatenate([xs, xr]), np.concatenate([ys, yr]))
        w = out[rule] = folded(fit, threshold)
        score = lambda x: x @ w[1:] + w[0]  # noqa: E731
        assert np.allclose(score(xb), fit.decision_function(xb) - threshold, atol=1e-2)
        said, left_out = ear & (yr == 1), ear & (yr == 0)
        sb = score(xb[ear_b])
        print(f"{rule}: fitted on {int((ys == 1).sum())} due and {int((ys == 0).sum())} plain from the reciters, "
              f"{int(said.sum())} said and {int(left_out.sum())} left out from the readers")
        print(f"  readers held out of each fit: left out caught {100 * (held[left_out] < threshold).mean():.1f}%, "
              f"said marked {100 * (held[said] < threshold).mean():.1f}%, AUC {roc_auc_score(yr[ear], held[ear]):.3f}")
        print(f"  the 159 never seen: left out caught {100 * (sb[yb[ear_b] == 0] < 0).mean():.1f}% of {int((yb[ear_b] == 0).sum())}, "
              f"said marked {100 * (sb[yb[ear_b] == 1] < 0).mean():.1f}% of {int((yb[ear_b] == 1).sum())}, AUC {roc_auc_score(yb[ear_b], sb):.3f}")
        # The same fit without the five: what it makes of a reciter it has not heard, at each speed.
        without = classifier().fit(np.concatenate([xs[~apart], xr]), np.concatenate([ys[~apart], yr]))
        due = apart & (ys == 1)
        print("  five reciters left out of a second fit, due marked: " + ", ".join(
            f"{p}x {100 * (without.decision_function(xs[due & (pace == p)]) < threshold).mean():.1f}% of {int((due & (pace == p)).sum())}"
            for p in sorted(set(pace), key=float)))

    if args.write:
        head = subprocess.run([args.decode, args.model, "--head-hash"], check=True, capture_output=True, text=True).stdout.strip()
        with open(os.path.join(ROOT, "c/src/tsm_nasal.h"), "w", encoding="utf-8") as f:
            f.write("/*\n * Whether a ghunnah was said, from the encoder's rows around a noon or meem: a constant, then a\n"
                    " * weight for each value of the five rows (the one before the token's frame, its own, three\n"
                    " * after). Below 0: left out. Written by tools/fit_nasal.py, which says what they were fitted and\n"
                    " * checked on. Do not edit.\n */\n#ifndef TSM_NASAL_H\n#define TSM_NASAL_H\n\n"
                    f"/* tsm_model_head_hash of the model these belong to. */\n#define TSM_NASAL_MODEL {head}u\n#define TSM_NASAL_DIM {DIM}\n\n"
                    "/* A doubled noon or meem. */\n" + c_array("tsm_nasal_ghunnah", out["ghunnah"]) +
                    "\n/* A hidden noon (ikhfa). */\n" + c_array("tsm_nasal_ikhfa", out["ikhfa"]) + "\n#endif\n")
        print("wrote c/src/tsm_nasal.h")


if __name__ == "__main__":
    main()
