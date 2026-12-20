#!/usr/bin/env python3
"""Fbank features for the quran manifests, written where icefall looks.

Run after prepare_data.py, before train.sh:
    python compute_fbank.py --data-dir data/quran --fbank-dir data/fbank

NAMING, deliberately: the output cut files are given the LibriSpeech names
that icefall's stock zipformer recipe loads
(`librispeech_cuts_train-clean-100.jsonl.gz` and friends). The recipe is
dataset-agnostic once the cuts are in place, so borrowing its filenames
means the recipe runs on Quran data with ZERO edits to icefall source —
no datamodule patch, no train.py patch, nothing to get wrong at 2am on a
rented box. Only the file NAMES are LibriSpeech; the contents are ours.

The dev and test splits are each halved into the recipe's -clean/-other
pair, because train.py validates on dev-clean + dev-other. Halving keeps
validation the same cost as one split rather than doubling it.
"""

import argparse
import os
import random
from pathlib import Path

# One thread per worker, set before torch loads. torch.set_num_threads below covers only this
# process: lhotse's workers are spawned fresh, and on a 256-core host each started 191 threads,
# so 14 workers on a 32-core share made no progress in 40 minutes. They inherit this variable.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch

from lhotse import (
    CutSet,
    Fbank,
    FbankConfig,
    LilcomChunkyWriter,
    RecordingSet,
    SupervisionSet,
)

# our split -> icefall's expected cut filenames
OUT_NAMES = {
    "train": ["librispeech_cuts_train-clean-100.jsonl.gz"],
    "dev": ["librispeech_cuts_dev-clean.jsonl.gz", "librispeech_cuts_dev-other.jsonl.gz"],
    "test": ["librispeech_cuts_test-clean.jsonl.gz", "librispeech_cuts_test-other.jsonl.gz"],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/quran"))
    ap.add_argument("--fbank-dir", type=Path, default=Path("data/fbank"))
    ap.add_argument("--num-jobs", type=int, default=8)
    args = ap.parse_args()

    # Each of the num_jobs workers otherwise inherits torch's default thread
    # pool (one thread per core), so on a 32-core box 8 jobs oversubscribe it
    # ~8x: load average hit 184 and the progress bar never left 0/8. lhotse
    # warns about exactly this and the fix is one intra-op thread per worker.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    src = args.data_dir / "manifests"
    dst = args.fbank_dir
    dst.mkdir(parents=True, exist_ok=True)
    extractor = Fbank(FbankConfig(num_mel_bins=80))

    for split, out_names in OUT_NAMES.items():
        if all((dst / n).exists() for n in out_names):
            print(f"{split}: cuts exist, skip")
            continue
        recs = RecordingSet.from_file(src / f"quran_recordings_{split}.jsonl.gz")
        sups = SupervisionSet.from_file(src / f"quran_supervisions_{split}.jsonl.gz")
        cuts = CutSet.from_manifests(recordings=recs, supervisions=sups)
        if split == "train":
            cuts = cuts + cuts.perturb_speed(0.9) + cuts.perturb_speed(1.1)
        cuts = cuts.compute_and_store_features(
            extractor=extractor,
            storage_path=str(dst / f"quran_feats_{split}"),
            num_jobs=args.num_jobs,
            storage_type=LilcomChunkyWriter,
        )
        if split == "train" and (src / "quran_recordings_users.jsonl.gz").exists():
            # Ordinary reciters (prepare_users.py): 40 h beside 1,760 h of studio, so each clip
            # is listed USERS_REPEAT times or a batch would hold one of them among twenty.
            users = CutSet.from_manifests(
                recordings=RecordingSet.from_file(src / "quran_recordings_users.jsonl.gz"),
                supervisions=SupervisionSet.from_file(src / "quran_supervisions_users.jsonl.gz"),
            )
            users = (users + users.perturb_speed(0.9) + users.perturb_speed(1.1)).compute_and_store_features(
                extractor=extractor,
                storage_path=str(dst / "quran_feats_users"),
                num_jobs=args.num_jobs,
                storage_type=LilcomChunkyWriter,
            )
            repeat = int(os.environ.get("USERS_REPEAT", "5"))
            copies = [c.with_id(f"{c.id}_r{r}") for r in range(repeat) for c in users]
            print(f"users: {len(users)} cuts x {repeat}")
            # Shuffled here: the sampler only shuffles inside a window, so clips appended at the
            # end would all land in the last third of every epoch.
            mixed = list(cuts) + copies
            random.Random(0).shuffle(mixed)
            cuts = CutSet.from_cuts(mixed)
        if len(out_names) == 1:
            cuts.to_file(dst / out_names[0])
            print(f"wrote {out_names[0]}: {len(cuts)} cuts")
        else:
            ids = list(cuts.ids)
            half = len(ids) // 2
            for name, subset_ids in zip(out_names, (ids[:half], ids[half:])):
                part = cuts.subset(cut_ids=subset_ids)
                part.to_file(dst / name)
                print(f"wrote {name}: {len(part)} cuts")


if __name__ == "__main__":
    main()
