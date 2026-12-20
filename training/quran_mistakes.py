#!/usr/bin/env python3
"""Wrong recitation made from right recitation, with a label that says what is heard.

The training audio is 36 trained reciters who make no mistakes, so the model learned the
text instead of listening: cut a two-second madd down to a quarter of a second and it still
writes the madd. On ordinary reciters (real_eval.py) it wrote the ikhfa of أنت for 68% of
the people who said a plain noon, and named the mistake for 0.7%.

The mistakes a learner makes most are one act: a sound that must be held is not held. So one
edit makes them all. Play a short window around the held sound about twice as fast, leave
the rest of the clip alone, and relabel:

    long vowel (any madd)   -> short vowel       مَالِكِ read as مَلِكِ
    ن with ghunnah  (ن ~)   -> doubled ن (ن :)   no nasal hold
    hidden noon (N)         -> plain ن           no ikhfa
    hidden meem (M)         -> plain م

Length is heard against the sounds around it, so a madd that lasts as long as its
neighbours' short vowels is a short vowel, whatever happened to the consonants beside it.

Where a sound is comes from the model itself: `align` decodes every clip and keeps the frame
at which each token came out, for clips it read with no error. Those frames are loose (a
token comes out anywhere from the middle of its sound to 100 ms after it), which is why the
edit is a window played faster and not a cut: the window only has to contain the sound.
A window is used only when the tokens on both sides are plain, so nothing else held is
shortened without a label.

    python3 quran_mistakes.py align --model-dir M --split train --jobs 16   # data/quran/align_train.jsonl.gz
    python3 quran_mistakes.py demo --model-dir M --out DIR                  # before/after wavs to listen to
"""

import gzip
import json
import random
import sys

import torch

from quran_phonemizer import CODE

BEFORE, AFTER = 12, 2  # frames (10 ms) of margin around the tokens' frames, so the sound is inside
VOWEL = {CODE[q + c]: CODE[q] for q in "aiu" for c in "2MF6"}
SHORT = set(CODE[q] for q in "aiu")
NASAL = {CODE["N"]: "ن", CODE["M"]: "م"}
GHUNNAH, SHADDA = CODE["~"], CODE[":"]
HELD = set(VOWEL) | set(NASAL) | {GHUNNAH, SHADDA}


def spans(text):
    """[(first token of the held sound, its last token k, new text for k)], neighbours plain."""
    out = []
    for k in range(1, len(text) - 1):
        c = text[k]
        first = k - 1 if c == GHUNNAH else k
        if (c in VOWEL or c in NASAL or c == GHUNNAH) and first >= 1 \
                and not HELD & set(text[max(0, first - 2) : first] + text[k + 1 : k + 3]):
            out.append((first, k, VOWEL.get(c) or NASAL.get(c) or SHADDA))
    return out


def typical(text, times, short):
    """This reciter's usual length in frames of a short vowel, or of a plain consonant."""
    v = sorted(times[k] - times[k - 1] for k in range(1, len(text))
               if (text[k] in SHORT) == short and text[k] not in HELD and text[k - 1] not in HELD)
    return v[len(v) // 2] if len(v) >= 3 else None


def plan(text, times, n_frames, rng, p, keep=0.0):
    """Which windows to play faster: ([(start, end, new length)], new text).

    With probability p a held sound is cut well below its usual length and relabelled. With
    probability keep a madd is only trimmed (to 65-85%) and keeps its label: ordinary readers
    hold a natural madd shorter than the studio reciters, and the first run, which only had the
    cut, learned to call those madds short (false alarms 279 -> 330 of 7,525 on qdat).
    """
    text, edits = list(text), []
    s_len, c_len = typical(text, times, True), typical(text, times, False)
    if not s_len or not c_len:
        return edits, "".join(text)
    for first, k, new in spans(text):
        r = rng.random()
        trim = p <= r < p + keep and new in SHORT
        if r >= p and not trim:
            continue
        a, b = max(0, times[first - 1] - BEFORE), min(n_frames, times[k + 1] + AFTER)
        if (edits and a < edits[-1][1]) or b - a < 16:
            continue
        if trim:
            rate = rng.uniform(0.65, 0.85)
        elif new == SHADDA:
            rate = rng.uniform(0.35, 0.5)  # a ghunnah held a third to half as long: a plain doubled noon
        else:  # the window should come out no longer than one short sound between two consonants
            want = (s_len if new in SHORT else c_len) + c_len + BEFORE + AFTER
            rate = min(0.45, want / (b - a)) * rng.uniform(0.6, 0.9)
        edits.append((a, b, max(6, round((b - a) * rate))))
        if not trim:
            text[k] = new
    return edits, "".join(text)


def squeeze(feats, edits):
    """Play each window (start, end, new length) faster: frames interpolated along time."""
    parts, at = [], 0
    for a, b, n in edits:
        w = torch.nn.functional.interpolate(feats[a:b].float().T[None], size=n, mode="linear", align_corners=True)
        parts += [feats[at:a], w[0].T.to(feats.dtype)]
        at = b
    return torch.cat(parts + [feats[at:]])


def mistakes(feats, text, times, rng, p=0.15, keep=0.15):
    """Some held sounds of one clip not held. feats: (T, bins) log-mel; times: frame of each
    token; each sound that can be shortened is, with probability p, and each madd is trimmed
    but kept long with probability keep. Returns (feats, text)."""
    edits, text = plan(text, times, len(feats), rng, p, keep)
    return (squeeze(feats, edits) if edits else feats), text


def load_times(path):
    """{clip id: [frame of each token]} written by `align`."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return {k: v for k, v in (json.loads(line) for line in f)}


def cut_times(times, cut_id):
    """Token frames for a cut. lhotse names a speed-changed copy <id>_sp0.9: its frames stretch."""
    base, _, speed = cut_id.partition("_sp")
    t = times.get(base)
    return t and [round(x / float(speed)) for x in t] if speed else t


# --- command line: align, check -------------------------------------------------------


def _recognizer(model_dir):
    import sherpa_onnx

    return sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(
        tokens=f"{model_dir}/tokens.txt", model=f"{model_dir}/model.int8.onnx",
        num_threads=1, sample_rate=16000, feature_dim=80)


def _decode(rec, audio, sr=16000):
    import numpy as np

    s = rec.create_stream()
    s.accept_waveform(sr, np.concatenate([audio, np.zeros(sr, "float32")]))
    s.input_finished()
    while rec.is_ready(s):
        rec.decode_stream(s)
    r = rec.get_result_all(s)
    return "".join(r.tokens), [round(t * 100) for t in r.timestamps]


def _read(path):
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32")
    assert sr == 16000, path
    return audio[:, 0] if audio.ndim > 1 else audio


def _refs(split):
    with gzip.open(f"data/quran/manifests/quran_supervisions_{split}.jsonl.gz", "rt", encoding="utf-8") as f:
        return {r["id"]: r["text"] for r in map(json.loads, f)}


_REC = _REFS = None


def _align_one(path):
    cid = path.rsplit("/", 1)[-1][: -len(".flac")]
    hyp, times = _decode(_REC, _read(path))
    return (cid, times) if hyp == _REFS.get(cid) else None


def _align_init(model_dir, split):
    global _REC, _REFS
    _REC, _REFS = _recognizer(model_dir), _refs(split)


def align(args):
    import glob
    import multiprocessing

    files = sorted(glob.glob(f"data/quran/audio/{args.split}/*.flac"))
    if args.limit:  # a random sample: the files are ordered by reciter and sura
        random.Random(0).shuffle(files)
        files = files[: args.limit]
    out, kept = f"data/quran/align_{args.split}.jsonl.gz", 0
    with multiprocessing.Pool(args.jobs, _align_init, (args.model_dir, args.split)) as pool, \
            gzip.open(out, "wt", encoding="utf-8") as f:
        for n, row in enumerate(pool.imap_unordered(_align_one, files, chunksize=32), 1):
            if row:
                kept += 1
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if n % 5000 == 0:
                print(f"{n} of {len(files)}, kept {kept}", flush=True)
    print(f"{out}: {kept} of {len(files)} clips read with no error")


def demo(args):
    """Before/after wavs of single mistakes, for a person who knows tajweed to listen to, and
    what the model (the one that made the timings) reads in each."""
    import glob
    import os
    import subprocess

    import numpy as np
    import soundfile as sf

    rec, refs = _recognizer(args.model_dir), _refs(args.split)
    files = sorted(glob.glob(f"data/quran/audio/{args.split}/*.flac"))
    random.Random(args.seed).shuffle(files)
    os.makedirs(args.out, exist_ok=True)
    made, tally = 0, {"heard": 0, "kept the text": 0, "other": 0}
    for path in files:
        audio = _read(path)
        ref = refs[path.rsplit("/", 1)[-1][: -len(".flac")]]
        hyp, times = _decode(rec, audio)
        if hyp != ref or len(audio) > 12 * 16000:
            continue
        for first, k, new in spans(ref):
            only = _Only([s[1] for s in spans(ref)].index(k))
            edits, text = plan(ref, times, len(audio) // 160, only, p=0.5)
            if not edits:
                continue
            (a, b, n), fade = edits[0], 80
            a, b = a * 160, b * 160
            fast = subprocess.run(  # the same window played faster, pitch kept
                ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", "16000", "-ac", "1", "-i", "-",
                 "-af", f"atempo={(b - a) / (n * 160):.3f}", "-f", "f32le", "-"],
                input=audio[a:b].tobytes(), capture_output=True, check=True).stdout
            fast = np.frombuffer(fast, "float32").copy()
            ramp = np.linspace(0, 1, fade, dtype="float32")
            fast[:fade] = fast[:fade] * ramp + audio[a - fade : a] * (1 - ramp) if a >= fade else fast[:fade]
            out = np.concatenate([audio[: max(a - fade, 0)] if a >= fade else audio[:a], fast, audio[b:]])
            got, _ = _decode(rec, out)
            verdict = "heard" if got == text else "kept the text" if got == ref else "other"
            tally[verdict] += 1
            if made < args.n and (made % 3 == {"a": 0, "i": 0, "u": 0, SHADDA: 1}.get(new, 2)):
                made += 1
                sf.write(f"{args.out}/{made:02d}_before.wav", audio, 16000)
                sf.write(f"{args.out}/{made:02d}_after.wav", out, 16000)
                print(f"{made:02d}  token {k}: {ref[k]} -> {new}, {(b - a) / 16:.0f} ms played in {n * 10} ms\n"
                      f"    text  {ref}\n    label {text}\n    model {got}  ({verdict})\n")
        if sum(tally.values()) >= args.count:
            break
    print(f"model on {sum(tally.values())} single mistakes: {tally}")


class _Only:
    """A stand-in for random.Random that makes exactly one chosen mistake, at the middle rate."""

    def __init__(self, at):
        self.calls, self.at = 0, at

    def random(self):
        self.calls += 1
        return 0.0 if self.calls - 1 == self.at else 1.0

    def uniform(self, a, b):
        return (a + b) / 2


def selfcheck():
    # ك a ت a2 ب a ت a ن ~ a ك a ب a ء a N ت a ك a ب a    plain tokens 16 frames apart, held ones 40
    text = "كaتAبaتaن~aكaبaءaNتaكaبa"
    times, t = [], 20
    for c in text:
        t += 40 if c in "A~N" else 16
        times.append(t)
    feats = torch.arange(times[-1] + 40, dtype=torch.float32)[:, None].repeat(1, 80)
    out, new = mistakes(feats, text, times, random.Random(0), p=1.0)
    assert new == "كaتaبaتaن:aكaبaءaنتaكaبa", new
    edits, _ = plan(text, times, len(feats), random.Random(0), 1.0)
    assert len(edits) == 3 and len(out) == len(feats) - sum(b - a - n for a, b, n in edits)
    assert all(0.2 < n / (b - a) < 0.5 for a, b, n in edits), edits
    trimmed, label = mistakes(feats, text, times, random.Random(0), p=0.0, keep=1.0)
    assert label == text and len(feats) - 50 < len(trimmed) < len(feats) - 10  # one madd trimmed, still long
    assert (out[1:, 0] > out[:-1, 0]).all()  # time still runs forward, nothing dropped or doubled
    same, kept = mistakes(feats, text, times, random.Random(0), p=0.0, keep=0.0)
    assert same is feats and kept == text
    assert plan("كaتAب:aتa", [20, 36, 52, 92, 108, 124, 140, 156, 172], 200, random.Random(0), 1.0)[0] == []  # held neighbour
    assert cut_times({"x": [90, 180]}, "x_sp0.9") == [100, 200] and cut_times({"x": [9]}, "x") == [9]
    assert cut_times({}, "y_sp1.1") is None
    print("ok", new, edits)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["align", "demo", "selfcheck"])
    ap.add_argument("--model-dir")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="align: clips, a random sample (0 = all)")
    ap.add_argument("--out", default="data/mistake_demo")
    ap.add_argument("--n", type=int, default=6, help="demo: pairs of wavs to write")
    ap.add_argument("--count", type=int, default=300, help="demo: mistakes the model is asked to read")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"align": align, "demo": demo, "selfcheck": lambda _: selfcheck()}[a.cmd](a)
