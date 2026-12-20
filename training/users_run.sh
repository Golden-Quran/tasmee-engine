#!/usr/bin/env bash
# The whole fine-tune on ordinary reciters, on a fresh vast.ai PyTorch box, in one go.
#
# Before: this repo at /root/quran (with data/uthmani.txt and data/simple.txt), and in /root/up
# the model to start from: epoch-N.pt, and its export model.int8.onnx + tokens.txt in /root/up/model.
#
#   START=26 EPOCHS=29 setsid nohup bash /root/quran/users_run.sh > /root/run.log 2>&1 &
#
# Stages print "== name" lines; each is skipped when its output is there, so the script can be
# run again after a failure. Models come out in /root/out/e<epoch> and e<last>a<n>.
set -euo pipefail
START="${START:-26}"          # the checkpoint in /root/up to continue from
EPOCHS="${EPOCHS:-29}"        # last epoch to train
JOBS="${JOBS:-16}"
PY=/venv/main/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ASR=/root/icefall/egs/librispeech/ASR

echo "== setup $(date -u +%H:%M)"
[ -d /root/icefall ] && $PY -c "import k2, lhotse, sherpa_onnx" 2>/dev/null || bash /root/quran/setup_box.sh > /root/setup.log 2>&1
command -v git-lfs >/dev/null || { apt-get install -y -qq git-lfs >/dev/null; git lfs install --skip-repo >/dev/null; }
cd "$ASR"
rm -rf quran && cp -r /root/quran quran
export PYTHONPATH=quran
[ -e data/lang_phone/tokens.txt ] || $PY quran/make_lang.py quran/data/uthmani.txt data/lang_phone
cmp data/lang_phone/tokens.txt /root/up/model/tokens.txt   # the same tokens as the model we continue

echo "== download $(date -u +%H:%M)"
if [ ! -e /root/users-src/.done ]; then
  (
    cd /root
    [ -d users-src ] || GIT_LFS_SKIP_SMUDGE=1 git clone -q https://huggingface.co/datasets/ashraf-ali/quran-data users-src
    cd users-src
    for attempt in 1 2 3 4 5; do git lfs pull --include "data/audio/User/**" && break || sleep 30; done
    touch .done
  ) > /root/users_dl.log 2>&1 &
fi
if [ ! -e data/quran/.studio_done ]; then
  ./quran/get_audio.sh /root/parquet > /root/audio_dl.log 2>&1 &
  # prepare_data --wait reads the list of files once: it must be there first, or every split
  # comes out empty with no error.
  until [ -s /root/parquet/files.txt ]; do sleep 2; done
  sleep 3
  $PY quran/prepare_data.py --parquet-dir /root/parquet --out-dir data/quran --wait --jobs "$JOBS"
  [ "$(zcat data/quran/manifests/quran_supervisions_train.jsonl.gz | wc -l)" -gt 100000 ]
  touch data/quran/.studio_done
fi
wait
[ -e /root/users-src/.done ]
rm -rf /root/parquet

echo "== users $(date -u +%H:%M)"
[ -e data/quran/manifests/quran_supervisions_users.jsonl.gz ] || \
  $PY quran/prepare_users.py --src /root/users-src --out-dir data/quran --model-dir /root/up/model --jobs "$JOBS"

echo "== fbank + align $(date -u +%H:%M)"
[ -e data/quran/align_train.jsonl.gz ] || \
  $PY quran/quran_mistakes.py align --model-dir /root/up/model --split train --jobs 12 --limit 50000 > /root/align.log 2>&1 &
$PY quran/compute_fbank.py --data-dir data/quran --fbank-dir data/fbank --num-jobs "$JOBS"
wait

echo "== train $(date -u +%H:%M)"
EXP=zipformer/exp-quran-phone
mkdir -p $EXP
[ -e $EXP/epoch-$START.pt ] || cp /root/up/epoch-$START.pt $EXP/
last=$(ls $EXP/epoch-*.pt | sed -E 's/.*epoch-([0-9]+)\.pt/\1/' | sort -n | tail -1)
if [ "$last" -lt "$EPOCHS" ]; then
  QURAN_TIMES=data/quran/align_train.jsonl.gz MAX_DURATION="${MAX_DURATION:-700}" EPOCHS="$EPOCHS" EXP=$EXP \
    ./quran/train.sh --start-epoch $((last + 1))
fi

echo "== export + score $(date -u +%H:%M)"
mkdir -p /root/out
score() {  # name
  {
    $PY quran/users_eval.py --model-dir "/root/out/$1" --threads 8
    $PY quran/per_eval.py --model-dir "/root/out/$1" --n 400 --seed 1 --tail-pad 1.0 | tail -1
    $PY quran/per_eval.py --model-dir "/root/out/$1" --n 400 --seed 1 --concat 3 --noise 0.003 | tail -1
    $PY quran/per_eval.py --model-dir "/root/out/$1" --n 400 --seed 1 --concat 3 --pause 0 | tail -1
  } > "/root/out/$1/scores.txt" 2>&1
  cat "/root/out/$1/scores.txt"
}
mkdir -p /root/out/start && cp /root/up/model/* /root/out/start/ && score start
for e in $(seq $((START + 1)) "$EPOCHS"); do
  EPOCH=$e AVG=1 OUT=/root/out/e$e EXP=$EXP ./quran/export.sh --use-averaged-model 0 > /root/out/export-$e.log 2>&1
  score e$e
done
n=$((EPOCHS - START))
EPOCH=$EPOCHS AVG=$n OUT=/root/out/e${EPOCHS}a$n EXP=$EXP ./quran/export.sh > /root/out/export-avg.log 2>&1
score e${EPOCHS}a$n
echo "== ALL DONE $(date -u +%H:%M)"
