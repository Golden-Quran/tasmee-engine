#!/usr/bin/env bash
# The Quran text from the Tanzil project (tanzil.net, CC BY 3.0: use it verbatim and keep its
# notice). Not redistributed here; this fetches it into tools/data/.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
curl -fsSL -o data/uthmani.txt "https://tanzil.net/pub/download/index.php?marks=true&sajdah=false&rub=false&tatweel=false&quranType=uthmani&outType=txt-2&agree=true"
wc -l data/uthmani.txt
