#!/usr/bin/env bash
# Train the streaming zipformer with a CTC head on phoneme labels.
#
# Run from icefall/egs/librispeech/ASR, with this repo copied to ./quran and:
#   data/fbank/librispeech_cuts_*.jsonl.gz   (compute_fbank.py: our data under the
#                                             filenames the stock recipe loads)
#   data/lang_phone/bpe.model                (make_lang.py)
#
# CTC is the head that ships. A transducer's decoder learns the text of the Quran and
# "reads" what should have been said; CTC scores each frame on its own, so a wrong
# letter stays visible. The transducer head is trained beside it because that makes
# the CTC head better, and is thrown away at export.
#
# RTX 4090 24GB: MAX_DURATION=700 (1000 runs out of memory on 60s clips).
# fp16 overflowed (grad_scale ~0.002, then "grad_scale is too small" at batch 3900); bf16 has
# fp32 range and needs no scaler.
# icefall loads data with 2 workers by default, which kept the GPU ~57% busy; 8 here.
# Resume after a crash: same command plus --start-epoch N.

set -euo pipefail

MAX_DURATION="${MAX_DURATION:-600}"
PYTHON="${PYTHON:-/venv/main/bin/python}"   # the box's venv, not the system python
export PYTHONPATH="${ICEFALL_ROOT:-/root/icefall}:${PYTHONPATH:-}"

# The stock recipe silently drops every clip over 20s: for the Quran, half the audio hours.
# 60s kept everything but diverged (grad norms 1e2 -> 1e18 from batch ~1000, 2 runs);
# 30s keeps 76% of the hours and trains stably.
MAX_CUT_SEC="${MAX_CUT_SEC:-30}"
sed -i -E "s/c\.duration > [0-9.]+:/c.duration > ${MAX_CUT_SEC}.0:/" zipformer/train.py
grep -q "c.duration > ${MAX_CUT_SEC}.0:" zipformer/train.py || { echo "duration filter not found in train.py" >&2; exit 1; }

# Join training clips in pairs (quran_concat.py) so the model finishes an ayah without the
# padding that marks the end of a clip. CONCAT_P=0 turns it off.
export PYTHONPATH="$(cd "$(dirname "$0")" && pwd):$PYTHONPATH"
"$PYTHON" - <<'PY'
p = "zipformer/asr_datamodule.py"
s = open(p).read()
mark = "        if self.args.on_the_fly_feats:\n            # NOTE: the PerturbSpeed"
if "quran_concat" not in s:
    assert s.count(mark) == 1, "train dataset hook point not found in asr_datamodule.py"
    s = s.replace(mark, '        train = __import__("quran_concat").ConcatJoin(train)  # quran\n' + mark)
    open(p, "w").write(s)
PY

# Optional: start the encoder from an earlier model of the same shape (INIT_FROM=path).
# Off by default: warm-starting from zipformer-quran-v1's epoch-30.pt made grad norms grow
# from ~1e3 to 1e18 within 1000 batches (fresh optimizer and schedules on trained weights),
# and a cold start reached the same loss by batch 700 with steady norms.
INIT_FROM="${INIT_FROM:-}"
if [ -n "$INIT_FROM" ] && [ -e "$INIT_FROM" ]; then
  export INIT_FROM
  "$PYTHON" - <<'PY'
p = "zipformer/train.py"
s = open(p).read()
mark = "    model = get_model(params)\n"
hook = """    if os.environ.get("INIT_FROM"):  # quran: encoder from an earlier model
        import pathlib  # an icefall checkpoint keeps exp_dir as a path: the one class the safe loader lets in
        with torch.serialization.safe_globals([pathlib.PosixPath]):
            sd = torch.load(os.environ["INIT_FROM"], map_location="cpu", weights_only=True)["model"]
        sd = {k: v for k, v in sd.items() if k.startswith(("encoder.", "encoder_embed."))}
        bad = model.load_state_dict(sd, strict=False).unexpected_keys
        assert sd and not bad, bad
        logging.info(f"encoder initialised from {os.environ['INIT_FROM']}: {len(sd)} tensors")
"""
if "INIT_FROM" not in s:
    assert s.count(mark) == 1, "model = get_model(params) not found"
    s = s.replace(mark, mark + hook).replace("import logging\n", "import logging\nimport os\n", 1)
    open(p, "w").write(s)
PY
else
  unset INIT_FROM
fi

"$PYTHON" ./zipformer/train.py \
  --world-size 1 \
  --num-epochs "${EPOCHS:-30}" \
  --start-epoch 1 \
  --full-libri 0 \
  --exp-dir "${EXP:-zipformer/exp-quran-phone}" \
  --bpe-model data/lang_phone/bpe.model \
  --use-transducer 1 \
  --use-ctc 1 \
  --ctc-loss-scale 0.2 \
  --causal 1 \
  --chunk-size "16,32,64,-1" \
  --left-context-frames "64,128,256,-1" \
  --num-encoder-layers "2,2,2,2,2,2" \
  --feedforward-dim "512,768,768,768,768,768" \
  --encoder-dim "192,256,256,256,256,256" \
  --encoder-unmasked-dim "192,192,192,192,192,192" \
  --max-duration "$MAX_DURATION" \
  --num-workers "${NUM_WORKERS:-8}" \
  --enable-musan 0 \
  --use-fp16 0 --use-bf16 1 \
  --base-lr "${BASE_LR:-0.04}" \
  "$@"
