"""Join training clips in pairs so the model learns to finish an ayah without seeing the end.

Every batch is padded with LOG_EPS (-23) frames after each clip. A causal model learned to
treat those frames as "the ayah is over" and only then emitted its last tokens (the waqf
madd and final letter). A phone never sends that marker, and in continuous recitation the
next ayah follows instead, so ~70% of phone-path errors were dropped endings
(2.6% PER streaming vs 1.5% for the same model in PyTorch).

Here, half the batches are rebuilt as pairs: clip A, a short stretch of A's own noise
floor (0.1-0.8 s), clip B, one label A+B. The model must emit A's ending before B starts,
with no marker in between. Pairs are capped at MAX_FRAMES (30 s), since longer clips
made training diverge. Half the clips also get 0.1-0.6 s of quiet at the end, and every
row is padded with its own noise floor instead of LOG_EPS, so no frame says "clip over":
the last ayah's ending has to come out during silence, as on a phone when the reader
stops. CONCAT_P=0 turns all of this off.

Before joining, each clip may also be changed so it is not a studio reciter reading the text
as written (on ordinary reciters the model was 5x worse, 15x on children, and wrote the
text where they made a mistake):
  QURAN_TIMES=data/quran/align_train.jsonl.gz  held sounds not held, relabelled (quran_mistakes.py),
                                               each with probability MISTAKE_P; madds trimmed
                                               but kept long with probability KEEP_P
  TEMPO_P   the whole clip 0.55-1.25x as long: hadr, and slower
  VOICE_P   formants and pitch moved 0.9-1.35x: smaller speakers, children

Two things a reader does that one-ayah clips never show (measured 12-15 on users-e29 with
EveryAyah through the app's engine):
  WASL_P    a pair joined with no breath: each clip's own quiet edges cut off, then 0-90 ms.
            With a 0.1 s pause the next ayah's first consonants were lost 1% of the time,
            with none 48%: the model had only seen 0.1-0.8 s between two ayat.
  PAUSE_P   a pause of 0.2-1.5 s inside one ayah, at its quietest stretch. After one, 5-6%
            of the consonants that followed came out differently from the same ayah unbroken.
"""

import math
import os
import random

import torch

LOG_EPS = -23.0259
MAX_FRAMES = 3000  # 30 s at 100 frames/s
P = float(os.environ.get("CONCAT_P", "0.5"))
NOISE_P = float(os.environ.get("NOISE_P", "0.5"))


MISTAKE_P = float(os.environ.get("MISTAKE_P", "0.15"))
KEEP_P = float(os.environ.get("KEEP_P", "0.15"))  # madds trimmed but labelled long
TEMPO_P = float(os.environ.get("TEMPO_P", "0.3"))
VOICE_P = float(os.environ.get("VOICE_P", "0.3"))
WASL_P = float(os.environ.get("WASL_P", "0.3"))
PAUSE_P = float(os.environ.get("PAUSE_P", "0.25"))
_TIMES = None


def tempo(feats, factor):
    """The clip `factor` times as long, pitch kept: frames interpolated along time."""
    n = max(8, round(len(feats) * factor))
    return torch.nn.functional.interpolate(
        feats.float().T[None], size=n, mode="linear", align_corners=True)[0].T.to(feats.dtype)


def voice(feats, alpha):
    """Formants and pitch moved up by alpha (down if < 1): each mel bin takes the energy that
    was at its frequency / alpha. 1.2-1.35 is a child against the adult men of the data."""
    bins = feats.shape[1]
    mel = torch.linspace(1127 * math.log1p(20 / 700), 1127 * math.log1p(7600 / 700), bins + 2)[1:-1]
    src = 1127 * torch.log1p((torch.exp(mel / 1127) - 1) / alpha)  # 700 cancels
    pos = ((src - mel[0]) / (mel[1] - mel[0])).clamp(0, bins - 1)
    lo = pos.floor().long()
    w = (pos - lo).to(feats.dtype)
    return feats[:, lo] * (1 - w) + feats[:, (lo + 1).clamp(max=bins - 1)] * w


def change(feats, text, cut, rng):
    """One clip made less like a studio reciter reading the text as written."""
    global _TIMES
    if _TIMES is None:
        path = os.environ.get("QURAN_TIMES")
        _TIMES = __import__("quran_mistakes").load_times(path) if path else {}
    if _TIMES and cut is not None:
        import quran_mistakes

        # cut ids are the recording's plus "-0"; a speed-changed copy's recording ends in _sp0.9
        times = quran_mistakes.cut_times(_TIMES, getattr(cut, "recording_id", cut.id))
        if times and len(times) == len(text):
            feats, text = quran_mistakes.mistakes(feats, text, times, rng, p=MISTAKE_P, keep=KEEP_P)
    if rng.random() < TEMPO_P:
        factor = rng.uniform(0.55, 1.25)
        if len(feats) * factor <= MAX_FRAMES:
            feats = tempo(feats, factor)
    if rng.random() < VOICE_P:
        feats = voice(feats, rng.uniform(0.9, 1.35))
    return feats, text


DIGITAL_SILENCE = -15.9424  # log(float32 eps): what an all-zero stretch of audio gives


def gap_frames(feats, n, rng):
    """n frames of silence. Usually the clip's own floor (per-bin 5th percentile) moved by a
    random -13..+6 dB, so pause loudness varies the way phone rooms do; one time in five,
    digital silence (a gated or zero-padded stream)."""
    if torch.rand(1, generator=rng).item() < 0.2:
        return torch.full((n, feats.shape[1]), DIGITAL_SILENCE, dtype=feats.dtype)
    floor = torch.quantile(feats.float(), 0.05, dim=0) + (torch.rand(1, generator=rng) * 4.5 - 3.0)
    return (floor + 0.5 * torch.randn(n, feats.shape[1], generator=rng)).to(feats.dtype)


_WHITE = None


def loudness(feats):
    """Each frame's energy in natural-log power: the log of the sum over mel bins."""
    return torch.logsumexp(feats.float(), dim=1)


def trim_quiet(feats, keep=3):
    """The clip without its quiet head and tail (frames under a quarter of the way from its
    quietest to its loudest), keeping `keep` frames of each."""
    e = loudness(feats)
    loud = torch.nonzero(e > e.min() + 0.25 * (e.max() - e.min())).flatten()
    if len(loud) == 0:
        return feats
    return feats[max(0, int(loud[0]) - keep) : int(loud[-1]) + 1 + keep]


def pause_inside(feats, n, g):
    """n frames of the clip's own quiet put in at its quietest 10 frames between 20% and 80%
    of the way through: a breath between two words, the reader going on after it."""
    T = len(feats)
    lo, hi = int(T * 0.2), int(T * 0.8) - 10
    if hi <= lo:
        return feats
    e = loudness(feats)[lo : hi + 10].unfold(0, 10, 1).mean(1)
    at = lo + int(e.argmin()) + 5
    return torch.cat([feats[:at], gap_frames(feats, n, g), feats[at:]])


def white_floor():
    """Log-mel of white noise at amplitude 1 (0 dBFS), from the extractor training used."""
    global _WHITE
    if _WHITE is None:
        import numpy as np
        from lhotse.features.kaldi.extractors import Fbank, FbankConfig

        x = np.random.RandomState(0).randn(16000 * 4).astype("float32")
        _WHITE = torch.from_numpy(Fbank(FbankConfig(num_mel_bins=80)).extract(x, 16000)).mean(0)
    return _WHITE


def add_noise(feats, rng):
    """Mix in steady background noise at -80..-40 dBFS, white to darker (more low end),
    over speech and pauses alike. The studio clips are clean; phone rooms are not, and a
    noisy pause made the model lose the first word of the next ayah."""
    db = -80.0 + 40.0 * torch.rand(1, generator=rng).item()
    level = white_floor() + db / 10.0 * 2.302585  # power ratio in natural log
    tilt = torch.linspace(0.0, 1.0, feats.shape[1]) * (-3.0 * torch.rand(1, generator=rng).item())
    noise = level + tilt + 0.5 * torch.randn(feats.shape, generator=rng)
    return torch.logaddexp(feats.float(), noise).to(feats.dtype)


def join(batch, p=P, rng=None):
    """Rebuild a lhotse K2SpeechRecognitionDataset batch: some clips joined in pairs, some
    given a quiet tail, and every row padded with its own noise floor instead of LOG_EPS."""
    rng = rng or random.Random()
    if p <= 0:
        return batch
    sup = batch["supervisions"]
    inputs = batch["inputs"]
    items = []
    for k in range(len(sup["text"])):
        i, s, n = int(sup["sequence_idx"][k]), int(sup["start_frame"][k]), int(sup["num_frames"][k])
        cut = sup["cut"][k] if "cut" in sup else None
        items.append((*change(inputs[i, s : s + n], sup["text"][k], cut, rng), cut))
    rng.shuffle(items)
    g = torch.Generator().manual_seed(rng.randrange(1 << 31))
    pair = rng.random() < p
    out = []
    while items:
        a = items.pop()
        if rng.random() < PAUSE_P:
            n = rng.randint(20, 150)
            if len(a[0]) + n <= MAX_FRAMES:
                a = (pause_inside(a[0], n, g), a[1], a[2])
        if pair and items:
            b = items[-1]
            wasl = rng.random() < WASL_P
            fa, fb = (trim_quiet(a[0]), trim_quiet(b[0])) if wasl else (a[0], b[0])
            gap = rng.randint(0, 9) if wasl else rng.randint(10, 80)
            if len(fa) + gap + len(fb) <= MAX_FRAMES:
                items.pop()
                a = (torch.cat([fa, gap_frames(fa, gap, g), fb]), a[1] + b[1], a[2])
        if rng.random() < 0.5:  # room to finish the last word before the clip ends
            a = (torch.cat([a[0], gap_frames(a[0], rng.randint(10, 60), g)]), a[1], a[2])
        if rng.random() < NOISE_P:
            a = (add_noise(a[0], g), a[1], a[2])
        out.append(a)
    out.sort(key=lambda x: -len(x[0]))
    T = len(out[0][0])
    x = torch.empty((len(out), T, inputs.shape[2]), dtype=inputs.dtype)
    for r, (f, _, _) in enumerate(out):
        x[r, : len(f)] = f
        x[r, len(f) :] = gap_frames(f, T - len(f), g)  # silence, not an end-of-clip marker
    new = {
        "text": [t for _, t, _ in out],
        "sequence_idx": torch.arange(len(out), dtype=sup["sequence_idx"].dtype),
        "start_frame": torch.zeros(len(out), dtype=sup["start_frame"].dtype),
        "num_frames": torch.tensor([len(f) for f, _, _ in out], dtype=sup["num_frames"].dtype),
    }
    if "cut" in sup:
        new["cut"] = [c for _, _, c in out]
    return {**batch, "inputs": x, "supervisions": new}


class ConcatJoin(torch.utils.data.Dataset):
    """Wraps the training dataset; validation stays as it is."""

    def __init__(self, inner):
        self.inner = inner

    def __getitem__(self, cuts):
        return join(self.inner[cuts])


if __name__ == "__main__":  # self-check
    f = torch.randn(200, 80).cumsum(1)
    assert torch.allclose(voice(f, 1.0), f, atol=1e-4) and len(tempo(f, 0.5)) == 100
    up = voice(f, 1.25)  # what was in a low bin is now in a higher one
    assert (up[:, 40] - f[:, 40]).abs().mean() > (up[:, 40] - f[:, 34]).abs().mean()

    class Cut:
        id, recording_id = "c-0_sp0.9", "c_sp0.9"

    _TIMES = {"c": [18 + 18 * j for j in range(9)]}
    MISTAKE_P, TEMPO_P, VOICE_P = 1.0, 0.0, 0.0
    g, t = change(torch.randn(400, 80), "كaتAبaتaك", Cut, random.Random(0))
    assert t == "كaتaبaتaك" and len(g) < 400, (t, len(g))
    _TIMES, TEMPO_P, WASL_P, PAUSE_P = {}, 0.0, 0.0, 0.0  # the checks below count frames
    try:
        white_floor()
    except ImportError:  # no lhotse here: a flat stand-in is enough for the checks
        _WHITE = torch.zeros(80)
    f = torch.full((50, 80), -10.0)
    quiet, loud = (add_noise(f, torch.Generator().manual_seed(k)) for k in (0, 1))
    assert (quiet >= -10.0).all() and torch.isfinite(loud).all()
    lens = [500, 400, 300, 2900, 200]
    T = max(lens)
    inputs = torch.full((len(lens), T, 80), LOG_EPS)
    for i, n in enumerate(lens):
        inputs[i, :n] = torch.randn(n, 80)
    batch = {"inputs": inputs, "supervisions": {
        "text": [f"t{i}" for i in range(len(lens))],
        "sequence_idx": torch.arange(len(lens)), "start_frame": torch.zeros(len(lens), dtype=torch.long),
        "num_frames": torch.tensor(lens), "cut": list(range(len(lens)))}}
    assert join(batch, p=0) is batch
    out = join(batch, p=1, rng=random.Random(1))
    s = out["supervisions"]
    assert not (out["inputs"] == LOG_EPS).any()
    assert sorted("".join(s["text"])) == sorted("".join(f"t{i}" for i in range(len(lens))))
    assert len(s["text"]) < len(lens)
    assert all(n <= MAX_FRAMES or n == 2900 for n in s["num_frames"].tolist())
    # a quiet edge comes off, a pause goes in at the quiet middle
    f = torch.cat([torch.full((20, 80), -12.0), torch.randn(40, 80), torch.full((5, 80), -12.0),
                   torch.randn(40, 80), torch.full((30, 80), -12.0)])
    t = trim_quiet(f)
    assert len(t) == 40 + 5 + 40 + 6, len(t)
    pa = pause_inside(t, 50, torch.Generator().manual_seed(0))
    assert len(pa) == len(t) + 50 and (loudness(pa[45:85]) < loudness(t).max() - 5).all()
    assert out["inputs"].shape[1] == int(s["num_frames"].max())
    for t, n in zip(s["text"], s["num_frames"].tolist()):  # frame counts add up
        parts = [int(x) for x in t.split("t")[1:]]
        gap = n - sum(lens[i] for i in parts)
        assert 0 <= gap <= 60 if len(parts) == 1 else 10 <= gap <= 140, (t, n)
    single = join(batch, p=1e-9, rng=random.Random(3))  # no pairs: every clip stays alone
    assert len(single["supervisions"]["text"]) == len(lens)
    print("ok", s["text"], s["num_frames"].tolist())
