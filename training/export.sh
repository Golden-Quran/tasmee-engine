#!/usr/bin/env bash
# Export the CTC head to one int8 ONNX file that sherpa-onnx loads as a streaming
# zipformer2 CTC model, then stream one clip through it as a check.
#
#   ./quran/export.sh                    # epoch 30, average of 8
#   EPOCH=2 AVG=1 ./quran/export.sh      # an early checkpoint
#   EPOCH=1 AVG=1 ./quran/export.sh --use-averaged-model 0   # epoch 1 has nothing to average with
#
# Output: $OUT/model.int8.onnx + $OUT/tokens.txt. Nothing is uploaded.

set -euo pipefail

EXP="${EXP:-zipformer/exp-quran-phone}"
EPOCH="${EPOCH:-30}"
AVG="${AVG:-8}"
CHUNK="${CHUNK:-32}"     # 32 frames = 0.64s of audio per step; 16 answers faster, a little less accurate
LEFT="${LEFT:-128}"
OUT="${OUT:-quran-phone-v1}"
PYTHON="${PYTHON:-/venv/main/bin/python}"
export PYTHONPATH="${ICEFALL_ROOT:-/root/icefall}:${PYTHONPATH:-}"

"$PYTHON" ./zipformer/export-onnx-streaming-ctc.py \
  --exp-dir "$EXP" \
  --tokens data/lang_phone/tokens.txt \
  --epoch "$EPOCH" --avg "$AVG" \
  --use-transducer 1 --use-ctc 1 \
  --causal 1 \
  --chunk-size "$CHUNK" \
  --left-context-frames "$LEFT" \
  --num-encoder-layers "2,2,2,2,2,2" \
  --feedforward-dim "512,768,768,768,768,768" \
  --encoder-dim "192,256,256,256,256,256" \
  --encoder-unmasked-dim "192,192,192,192,192,192" \
  "$@"

mkdir -p "$OUT"
cp "$EXP/ctc-epoch-$EPOCH-avg-$AVG-chunk-$CHUNK-left-$LEFT.int8.onnx" "$OUT/model.int8.onnx"
cp data/lang_phone/tokens.txt "$OUT/tokens.txt"

"$PYTHON" "$(dirname "$0")/per_eval.py" --model-dir "$OUT" --n 1 --show 1
echo "Exported to $OUT/"
