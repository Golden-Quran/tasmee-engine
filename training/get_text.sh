#!/usr/bin/env bash
# The Quran text from the Tanzil project (tanzil.net, CC BY 3.0: verbatim, with its notice).
# uthmani.txt feeds the phonemizer; simple.txt is only used to find which ayah a clip is.
set -euo pipefail
mkdir -p data
curl -fsSL -o data/uthmani.txt "https://tanzil.net/pub/download/index.php?marks=true&sajdah=false&rub=false&tatweel=false&quranType=uthmani&outType=txt-2&agree=true"
curl -fsSL -o data/simple.txt "https://tanzil.net/pub/download/index.php?marks=true&quranType=simple&outType=txt-2&agree=true"
wc -l data/uthmani.txt data/simple.txt
