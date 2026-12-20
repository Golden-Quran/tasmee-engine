#!/usr/bin/env bash
# One-shot setup for a Vast PyTorch box to run the icefall zipformer recipe.
# Resolves the k2 wheel from the box's own torch/cuda/python so it works on
# any image variant (cu126, cu130, ...), pinning torch back when k2 lags behind it.
set -e
PY=/venv/main/bin/python
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git tmux ffmpeg sox libsox-dev build-essential cmake >/dev/null

cat > /root/find_k2.py <<'PYEOS'
# Prints "<torch version> <k2 wheel url>": the image's torch if k2 has a wheel for it,
# else the newest older torch that k2 does build for on the same CUDA.
import re, sys, urllib.request, torch
tv = torch.__version__.split("+")[0]
cu = torch.version.cuda
cp = "cp%d%d" % (sys.version_info.major, sys.version_info.minor)
html = urllib.request.urlopen("https://k2-fsa.github.io/k2/cuda.html").read().decode()
pat = re.compile(r'https://[^"]*k2-[^"]*\+cuda' + re.escape(cu) + r'\.torch([0-9.]+)-' + cp + r'-[^"]*\.whl')
key = lambda v: tuple(int(x) for x in v.split("."))
hits = {}
for m in pat.finditer(html):
    hits.setdefault(m.group(1), []).append(m.group(0))
ok = [v for v in hits if key(v) <= key(tv)]
if ok:
    v = max(ok, key=key)
    print(v, sorted(hits[v])[-1])
PYEOS

read -r TORCH_V WHEEL <<< "$($PY /root/find_k2.py)"
echo "k2 wheel resolved: $WHEEL (torch $TORCH_V)"
if [ -z "$WHEEL" ]; then echo "NO MATCHING K2 WHEEL"; exit 1; fi
HAVE_V=$($PY -c "import torch; print(torch.__version__.split('+')[0])")
if [ "$TORCH_V" != "$HAVE_V" ]; then
  CU=$($PY -c "import torch; print('cu' + torch.version.cuda.replace('.', ''))")
  echo "pinning torch $HAVE_V -> $TORCH_V ($CU) to match k2"
  $PY -m pip install -q "torch==$TORCH_V" "torchaudio==$TORCH_V" --index-url "https://download.pytorch.org/whl/$CU" \
    || $PY -m pip install -q "torch==$TORCH_V" --index-url "https://download.pytorch.org/whl/$CU"
fi

$PY -m pip install -q --upgrade pip
$PY -m pip install -q "$WHEEL"
# lhotse 2.x refuses to checkpoint the sampler of an eager CutSet, which icefall
# train.py does at every epoch end. 1.33.0 is the last version known to work.
$PY -m pip install -q "lhotse==1.33.0" urllib3 datasets soundfile sentencepiece tensorboard graphviz lilcom
$PY -m pip install -q pypinyin==0.50.0 num2words typeguard dill packaging kaldialign \
    onnx onnxruntime onnxoptimizer onnxsim onnxconverter_common sherpa-onnx

cd /root
if [ ! -d icefall ]; then git clone -q https://github.com/k2-fsa/icefall; fi
# icefall 884f5fb1 (2026-12-14) turned the GradScaler off for bf16. Its halving is what skips
# the occasional batch whose loss is inf (a clip squeezed shorter than its text); without it
# one such batch makes every weight NaN by batch 50. 8f442c69 is the last commit before.
git -C icefall checkout -q 8f442c69

echo "=== VERIFY ==="
cat > /root/verify.py <<'PYEOS'
import k2, torch, lhotse, datasets, pypinyin, sherpa_onnx, lilcom
print("k2", k2.__dev_version__)
print("torch", torch.__version__, "cuda_avail", torch.cuda.is_available())
fsa = k2.Fsa.from_str("0 1 1 0.1\n1 2 -1 0.2\n2")
print("k2 gpu arcs:", fsa.to("cuda").num_arcs)
print("lhotse", lhotse.__version__, "datasets", datasets.__version__)
print("all deps OK")
PYEOS
$PY /root/verify.py
echo "=== SETUP DONE ==="
