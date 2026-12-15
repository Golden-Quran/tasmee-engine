#!/bin/sh
# Audio for the benchmark (c/tools/tsm_score.c): every ayah that has a twin, read by five
# EveryAyah (everyayah.com) reciters who are not among the 36 the model was trained on, as
# 16 kHz mono PCM16 wav in tools/data/bench/<reciter>/SSSAAA.wav. About 1,075 files. Nothing
# is committed. Needs curl, ffmpeg and a built tsm_score:
#
#     tools/fetch_bench.sh build/tsm_score
#     build/tsm_score Sources/TasmeeEngine/Model/tasmee/model.tsm \
#         Sources/TasmeeEngine/Resources/tasmee/word_spans.json tools/data/bench/*/*.wav
set -eu
score=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
cd "$(dirname "$0")"
out=data/bench
reciters="Ali_Jaber_64kbps Hudhaify_128kbps Abdullaah_3awwaad_Al-Juhaynee_128kbps Salah_Al_Budair_128kbps Ayman_Sowaid_64kbps"
ayat=$("$score" ../Sources/TasmeeEngine/Model/tasmee/model.tsm ../Sources/TasmeeEngine/Resources/tasmee/word_spans.json --list)

for reciter in $reciters; do
    mkdir -p "$out/$reciter"
    # The left channel only: Al-Juhaynee's files carry one channel inverted, and a downmix
    # cancels the voice.
    echo "$ayat" | xargs -P 8 -n 1 sh -c '
        wav="$1/$2/$3.wav"
        [ -s "$wav" ] && exit 0
        curl -sfL --retry 3 -o "$wav.mp3" "https://everyayah.com/data/$2/$3.mp3" || { echo "missing: $2/$3" >&2; exit 0; }
        ffmpeg -loglevel error -y -i "$wav.mp3" -af "pan=mono|c0=c0" -ar 16000 -c:a pcm_s16le "$wav"
        rm "$wav.mp3"' sh "$out" "$reciter"
    echo "$reciter $(ls "$out/$reciter" | wc -l | tr -d ' ') files"
done
