#!/usr/bin/env python3
"""tarteel-ai/everyayah (CC BY 4.0) -> flac + lhotse manifests with phoneme labels.

The dataset gives each clip its text in plain spelling, not its sura and ayah. Each
clip is matched to its ayah by bare letters, then labelled with that ayah's phonemes
from the Uthmani text, written as one character per token (quran_phonemizer.CODE).
Clips that match no single ayah (a basmala recorded with the ayah, 118 of 234,732)
are dropped.

Reads the parquet files get_audio.sh downloaded, one process per file.

Output (--out-dir data/quran):
    audio/<split>/<id>.flac
    manifests/quran_recordings_<split>.jsonl.gz
    manifests/quran_supervisions_<split>.jsonl.gz

--wait converts each file as soon as get_audio.sh finishes it, so the two overlap.

Try --limit 2000 first: it reads only the first file of each split.
"""

import argparse
import gzip
import itertools
import io
import json
import re
import time
from pathlib import Path

from quran_phonemizer import encode, load, phonemize

MIN_DUR, MAX_DUR = 1.0, 60.0
SPLITS = {"train": "train", "validation": "dev", "test": "test"}
MARKS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")


def rasm(text):
    return " ".join(re.sub("[أإآٱ]", "ا", MARKS_RE.sub("", text)).split())


def label_index(text_dir):
    """{bare letters of an ayah: its phoneme code}. Ayat spelled alike are read alike."""
    uthmani, index = load(text_dir / "uthmani.txt"), {}
    for key, text in load(text_dir / "simple.txt").items():
        code = encode(phonemize(uthmani[key]))
        assert index.setdefault(rasm(text), code) == code, key
    return index


def dump_jsonl_gz(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


LABELS = {}


def init_worker(text_dir):
    LABELS.update(label_index(text_dir))


def convert(job):
    """One parquet file -> (recordings, supervisions, dropped)."""
    import pyarrow.parquet as pq
    import soundfile as sf

    path, name, out, limit = job
    stem = path.name.split("-of-")[0]  # train-00042
    audio_dir = out / "audio" / name
    recordings, supervisions, dropped = [], [], 0
    pf = pq.ParquetFile(path)
    i = -1
    for batch in pf.iter_batches(batch_size=32, columns=["audio", "duration", "text", "reciter"]):
        for row in batch.to_pylist():
            i += 1
            if limit and len(recordings) >= limit:
                return recordings, supervisions, dropped
            text = LABELS.get(rasm(row["text"]))
            if not text or not MIN_DUR <= float(row["duration"]) <= MAX_DUR:
                dropped += 1
                continue
            rid = f"quran-{stem}-{i:05d}"
            wav, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            dst = audio_dir / f"{rid}.flac"
            sf.write(dst, wav, sr)
            dur = len(wav) / sr
            recordings.append({
                "id": rid, "sampling_rate": sr, "num_samples": len(wav), "duration": dur,
                "sources": [{"type": "file", "channels": [0], "source": str(dst)}],
            })
            supervisions.append({
                "id": rid, "recording_id": rid, "start": 0.0, "duration": dur, "channel": 0,
                "text": text, "language": "Arabic", "speaker": str(row.get("reciter") or "unk"),
            })
    return recordings, supervisions, dropped


def when_complete(parquet_dir, hf_split):
    """Paths of one split, each yielded once get_audio.sh has finished downloading it."""
    for line in (parquet_dir / "files.txt").read_text().split("\n"):
        if line.startswith(hf_split + "-"):
            name, size = line.split()
            path = parquet_dir / name
            while not (path.exists() and path.stat().st_size == int(size)):
                time.sleep(20)
            yield path


def main():
    from multiprocessing import Pool

    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet-dir", type=Path, required=True, help="where get_audio.sh downloaded")
    ap.add_argument("--out-dir", type=Path, default=Path("data/quran"))
    ap.add_argument("--text-dir", type=Path, default=Path(__file__).parent / "data")
    ap.add_argument("--limit", type=int, default=0, help="clips per split, from its first file only")
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--wait", action="store_true", help="convert files as get_audio.sh finishes them")
    args = ap.parse_args()

    out = args.out_dir
    (out / "manifests").mkdir(parents=True, exist_ok=True)
    with Pool(args.jobs, init_worker, (args.text_dir,)) as pool:
        for hf_split, name in SPLITS.items():
            (out / "audio" / name).mkdir(parents=True, exist_ok=True)
            if args.wait:
                files = when_complete(args.parquet_dir, hf_split)
                if args.limit:
                    files = itertools.islice(files, 1)
            else:
                files = sorted(args.parquet_dir.glob(f"{hf_split}-*.parquet"))
            if not args.wait and not files:
                raise SystemExit(f"no {hf_split}-*.parquet under {args.parquet_dir}")
            if args.limit and not args.wait:
                files = files[:1]
            recordings, supervisions, dropped = [], [], 0
            # A generator, not a list: with --wait each file starts as soon as it lands.
            for r, s, d in pool.imap(convert, ((f, name, out, args.limit) for f in files)):
                recordings += r
                supervisions += s
                dropped += d
            dump_jsonl_gz(out / "manifests" / f"quran_recordings_{name}.jsonl.gz", recordings)
            dump_jsonl_gz(out / "manifests" / f"quran_supervisions_{name}.jsonl.gz", supervisions)
            print(f"{name}: kept {len(recordings)}, dropped {dropped}", flush=True)


if __name__ == "__main__":
    main()
