#!/usr/bin/env bash
# Download tarteel-ai/everyayah (CC BY 4.0, ~117GB of parquet) with many connections.
# Hugging Face throttles each anonymous connection; 12 at once ran ~75 MB/s against
# ~2 MB/s for the datasets library's single stream. Resumes, and checks every size.
#
#   ./get_audio.sh /root/parquet
set -euo pipefail
DIR="${1:-data/parquet}"
API=https://huggingface.co/api/datasets/tarteel-ai/everyayah/tree/main/data
URL=https://huggingface.co/datasets/tarteel-ai/everyayah/resolve/main/data
mkdir -p "$DIR"
curl -fsSL "$API" | python3 -c 'import json,sys; [print(x["path"].split("/")[-1], x["size"]) for x in json.load(sys.stdin)]' > "$DIR/files.txt"
for attempt in 1 2 3; do
  cut -d" " -f1 "$DIR/files.txt" | xargs -P "${JOBS:-12}" -I{} \
    curl -sfL --retry 10 --retry-all-errors -C - -o "$DIR/{}" "$URL/{}" || true
  bad=0
  while read -r f size; do
    [ "$(stat -c %s "$DIR/$f" 2>/dev/null || echo 0)" = "$size" ] || { bad=$((bad + 1)); }
  done < "$DIR/files.txt"
  echo "attempt $attempt: $bad of $(wc -l < "$DIR/files.txt") files incomplete"
  [ "$bad" = 0 ] && exit 0
done
exit 1
