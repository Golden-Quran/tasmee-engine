#!/bin/sh
# Audio and labels for the tajweed score (c/tools/tsm_tajweed.c): ordinary people, children
# among them, reading the end of 5:109 with the tajweed they really did marked by hand.
#
#   obadx/qdat_bench  Apache-2.0   159 clips: madd lengths, ghunnah, ikhfa, qalqalah
#   obadx/qdat        MIT        1,505 clips: ghunnah and ikhfa only (the 159 are among them;
#                                the benchmark's marks are used for those)
#
# Writes tools/data/tajweed/<id>.wav (16 kHz mono PCM16) and labels.tsv. Nothing is committed.
# About 870 MB to download. Needs curl, duckdb and ffmpeg:
#
#     tools/fetch_tajweed.sh
#     build/tsm_tajweed Sources/TasmeeEngine/Model/tasmee/model.tsm \
#         Sources/TasmeeEngine/Resources/tasmee/word_spans.json tools/data/tajweed
set -eu
cd "$(dirname "$0")"
out=data/tajweed
hf=https://huggingface.co/datasets/obadx
mkdir -p "$out/raw"
for f in qdat_bench/resolve/main/data/train-00000-of-00001.parquet \
         qdat/resolve/main/data/train-00000-of-00002.parquet qdat/resolve/main/data/train-00001-of-00002.parquet; do
    to="$out/$(echo "$f" | sed 's|/resolve/main/data/|-|')"
    [ -s "$to" ] || curl -fL --retry 3 -o "$to" "$hf/$f"
done

# A length of -1 is "not marked". qdat marks ghunnah and ikhfa as right (1) or wrong (0); the
# benchmark counts ikhfa in two steps (0, 1 partial, 2 full).
duckdb -noheader -csv -separator '	' -c "
    COPY (
        SELECT id, 'bench' AS source, age, qalo_alif_len, qalo_waw_len, laa_alif_len, separate_madd, noon_moshaddadah_len,
               noon_mokhfah_len, allam_alif_len, madd_aared_len, qalqalah
        FROM '$out/qdat_bench-*.parquet'
        UNION ALL
        SELECT id, 'qdat', age, -1, -1, -1, -1, coalesce(the_tight_noon, -1)::INT, concealment * 2, -1, -1, -1
        FROM '$out/qdat-*.parquet' WHERE id NOT IN (SELECT id FROM '$out/qdat_bench-*.parquet')
        ORDER BY 1
    ) TO '$out/labels.tsv' (HEADER, DELIMITER '	');
    COPY (SELECT id, base64(audio.bytes) AS wav FROM '$out/qdat-*.parquet') TO '$out/raw/wavs.csv' (HEADER false, DELIMITER '	');"

# The left channel only: a downmix cancels the voice where one channel is inverted.
while IFS='	' read -r id wav; do
    [ -s "$out/$id.wav" ] && continue
    echo "$wav" | base64 -d > "$out/raw/$id.wav"
    ffmpeg -loglevel error -y -i "$out/raw/$id.wav" -af "pan=mono|c0=c0" -ar 16000 -c:a pcm_s16le "$out/$id.wav"
done < "$out/raw/wavs.csv"
rm -r "$out/raw"
echo "$(ls "$out" | grep -c '\.wav$') clips, $(($(wc -l < "$out/labels.tsv") - 1)) labelled"
