#!/usr/bin/env python3
"""Ordinary reciters for training: Tarteel.io's user recordings -> lhotse manifests.

The studio set is 36 trained reciters. On ordinary people the model gets about one sound in
eleven wrong (users_eval.py), nine times its studio rate, and an app marks a correct word
wrong for it. These are 18,419 clips (47 h) of app users reading single ayat of all 114
suras into their phones, each named with its sura and ayah:

    git clone https://huggingface.co/datasets/ashraf-ali/quran-data   (GIT_LFS_SKIP_SMUDGE=1,
    git lfs pull --include "data/audio/User/**")                       then the User folder only

Each clip is labelled with its ayah's sounds as written, which is wrong wherever the reader
slipped or the recording starts late or stops early, and a model trained on that learns to
write words nobody said. So the current model reads every clip first and a clip is dropped
when it disagrees with the text by more than MAX_PER, or misses EDGE tokens or more at either
end (a cut recording). What stays are clips read nearly right, by voices the model has not
learned.

One clip in twelve, by the hash of its name, is held out and never trained on: users_test.tsv.
The same audio is sometimes uploaded twice under different names, so a training clip whose
bytes match a held-out clip, or an earlier training clip, is dropped too. --exclude names clips
never to train on (duplicates and bad takes found by listening); --keep names clips a person
heard read correctly, kept even when the model reading them disagrees. Both take one file name
per line (the first tab column; folders and extensions are ignored).

Output (--out-dir data/quran):
    manifests/quran_recordings_users.jsonl.gz, quran_supervisions_users.jsonl.gz
    users_test.tsv      sura:ayah <tab> wav path, the held-out clips (unfiltered)
    users_dropped.tsv   why each dropped clip was dropped
"""

import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing
from pathlib import Path

from quran_phonemizer import encode, load, phonemize

MIN_DUR, MAX_DUR = 1.0, 30.0
MAX_PER, EDGE = 0.30, 4


def held_out(name):
    return int(hashlib.md5(name.encode()).hexdigest()[:8], 16) % 12 == 0


def align(ref, hyp):
    """Edit operations [(ref token or None, hyp token or None)], in order."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, ops = n, m, []
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append((ref[i - 1], hyp[j - 1])); i -= 1; j -= 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops.append((ref[i - 1], None)); i -= 1
        else:
            ops.append((None, hyp[j - 1])); j -= 1
    return ops[::-1]


def verdict(ref, hyp):
    """None to keep the clip, or why not."""
    ops = align(ref, hyp)
    per = sum(a != b for a, b in ops) / len(ref)
    if per > MAX_PER:
        return f"per {per:.2f}"
    lead = next((k for k, (a, b) in enumerate(ops) if b is not None), len(ops))
    tail = next((k for k, (a, b) in enumerate(reversed(ops)) if b is not None), len(ops))
    if lead >= EDGE:
        return f"start cut {lead}"
    if tail >= EDGE:
        return f"end cut {tail}"
    return None


_REC = None


def _init(model_dir):
    global _REC
    import quran_mistakes

    _REC = quran_mistakes._recognizer(model_dir) if model_dir else None


def names(path):
    """The clip names in a list file: first tab column, without folder or extension."""
    if not path:
        return set()
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {Path(line.split("\t")[0]).stem for line in lines if line.strip() and not line.startswith("file\t")}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _one(job):
    import soundfile as sf

    rid, path, text, keep = job
    try:
        audio, sr = sf.read(path, dtype="float32")
    except Exception as e:  # a pointer file, or not audio
        return rid, path, text, 0, 0, f"unreadable {type(e).__name__}"
    if audio.ndim > 1:
        audio = audio[:, 0]
    dur = len(audio) / sr
    if sr != 16000 or not MIN_DUR <= dur <= MAX_DUR:
        return rid, path, text, len(audio), sr, f"duration {dur:.1f}s at {sr}"
    why = None
    if _REC is not None and not keep:
        import quran_mistakes

        why = verdict(text, quran_mistakes._decode(_REC, audio)[0])
    return rid, path, text, len(audio), sr, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="the clone of ashraf-ali/quran-data")
    ap.add_argument("--out-dir", type=Path, default=Path("data/quran"))
    ap.add_argument("--text-dir", type=Path, default=Path(__file__).parent / "data")
    ap.add_argument("--model-dir", help="the model that reads each clip first; none = keep all")
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--exclude", help="list of clips never to train on")
    ap.add_argument("--keep", help="list of clips heard read correctly: skip the model check")
    args = ap.parse_args()
    exclude, keep = names(args.exclude), names(args.keep)

    uthmani = load(args.text_dir / "uthmani.txt")
    jobs, test, seen = [], [], set()
    for row in csv.DictReader(open(args.src / "users_ayahs.csv", encoding="utf-8")):
        q = int(row["quran_id"])
        key = (q // 1000, q % 1000)
        path = args.src / row["file_name"]
        if key not in uthmani or path.stem in seen or not path.exists():
            continue
        seen.add(path.stem)
        if held_out(path.stem):
            test.append(f"{key[0]}:{key[1]}\t{path}")
        else:
            jobs.append((f"users-{path.stem}", str(path), encode(phonemize(uthmani[key])), path.stem in keep))

    # Held-out audio uploaded again under another name would leak the test set into training.
    hashes = {digest(line.split("\t")[1]) for line in test}
    unique, dropped = [], []
    for job in jobs:
        stem = job[0].removeprefix("users-")
        h = digest(job[1])
        if stem in exclude:
            dropped.append(f"{job[0]}\texcluded")
        elif h in hashes:
            dropped.append(f"{job[0]}\tduplicate audio")
        else:
            hashes.add(h)
            unique.append(job)
    jobs = unique

    out = args.out_dir
    (out / "manifests").mkdir(parents=True, exist_ok=True)
    (out / "users_test.tsv").write_text("\n".join(test) + "\n", encoding="utf-8")
    recordings, supervisions = [], []
    with multiprocessing.Pool(args.jobs, _init, (args.model_dir,)) as pool:
        for rid, path, text, n, sr, why in pool.imap_unordered(_one, jobs, chunksize=16):
            if why:
                dropped.append(f"{rid}\t{why}")
                continue
            recordings.append({
                "id": rid, "sampling_rate": sr, "num_samples": n, "duration": n / sr,
                "sources": [{"type": "file", "channels": [0], "source": path}],
            })
            supervisions.append({
                "id": rid, "recording_id": rid, "start": 0.0, "duration": n / sr, "channel": 0,
                "text": text, "language": "Arabic", "speaker": "user",
            })
    for name, rows in (("recordings", recordings), ("supervisions", supervisions)):
        with gzip.open(out / "manifests" / f"quran_{name}_users.jsonl.gz", "wt", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "users_dropped.tsv").write_text("\n".join(sorted(dropped)) + "\n", encoding="utf-8")
    hours = sum(r["duration"] for r in recordings) / 3600
    why = {}
    for line in dropped:
        k = line.split("\t")[1].split()[0]
        why[k] = why.get(k, 0) + 1
    print(f"users: kept {len(recordings)} clips ({hours:.1f} h), dropped {len(dropped)} {why}, held out {len(test)}")


if __name__ == "__main__":
    assert verdict("abcdefghij", "abcdefghij") is None
    assert verdict("abcdefghij", "abcxefghij") is None            # one slip stays
    assert verdict("abcdefghijklmnopqrst", "efghijklmnopqrst").startswith("start cut")
    assert verdict("abcdefghijklmnopqrst", "abcdefghijklmnop").startswith("end cut")
    assert verdict("abcdefghij", "zzzzzzghij").startswith("per")
    assert held_out("a") in (True, False)
    main()
