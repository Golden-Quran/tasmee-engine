#!/bin/sh
# Test audio for the C engine: verse-by-verse recitations from EveryAyah (everyayah.com),
# twelve reciters, about 83 minutes in all, as 16 kHz mono PCM16 wav in
# tools/data/everyayah/<reciter>/SSSAAA.wav. Nothing is committed: run this, then
# tools/compare_engines.py. Needs curl and ffmpeg.
set -eu
cd "$(dirname "$0")"
out=data/everyayah

# reciter folder, sura, first ayah, last ayah
passages="
Husary_64kbps 2 1 20
Alafasy_64kbps 36 1 40
Minshawy_Murattal_128kbps 12 1 20
Abdul_Basit_Murattal_64kbps 19 1 30
Hudhaify_64kbps 55 1 78
Ghamadi_40kbps 67 1 30
Abdurrahmaan_As-Sudais_64kbps 18 1 20
Muhammad_Ayyoub_64kbps 2 255 265
MaherAlMuaiqly128kbps 78 1 40
Hani_Rifai_64kbps 31 1 20
Mohammad_al_Tablaway_64kbps 3 1 20
Saood_ash-Shuraym_64kbps 50 1 45
"

echo "$passages" | while read -r reciter sura from to; do
    [ -n "$reciter" ] || continue
    mkdir -p "$out/$reciter"
    a=$from
    while [ "$a" -le "$to" ]; do
        name=$(printf '%03d%03d' "$sura" "$a")
        wav="$out/$reciter/$name.wav"
        if [ ! -s "$wav" ]; then
            curl -sfL --retry 3 -o "$out/$reciter/$name.mp3" "https://everyayah.com/data/$reciter/$name.mp3"
            ffmpeg -loglevel error -y -i "$out/$reciter/$name.mp3" -ac 1 -ar 16000 -c:a pcm_s16le "$wav"
            rm "$out/$reciter/$name.mp3"
        fi
        a=$((a + 1))
    done
    echo "$reciter $sura:$from-$to"
done
