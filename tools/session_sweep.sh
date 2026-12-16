#!/bin/zsh
# Whole sessions, not single ayat: every reciter under tools/data/everyayah (fetch_everyayah.sh),
# ten ayat in a row a session, joined three ways (no gap, 0.15 s, 0.4 s), through
# build/tsm_session. Every recitation is correct, so a word marked, a word left unplaced, a
# final dropped or a word that was right turned wrong is the engine's own mistake.
#     tools/session_sweep.sh [build/tsm_session]
cd "$(dirname "$0")/.."
BIN=${1:-build/tsm_session}
M=${M:-Sources/TasmeeEngine/Model/tasmee/model.tsm}; S=Sources/TasmeeEngine/Resources/tasmee/word_spans.json
OUT=$(mktemp -d)
run() {
    local d=$1 files=($1/*.wav) i=1
    while (( i <= ${#files} )); do
        local w=(${files[i,i+9]})
        local f=$(basename $w[1] .wav) l=$(basename $w[-1] .wav)
        local sura=$((10#${f[1,3]})) from=$((10#${f[4,6]})) to=$((10#${l[4,6]}))
        for cfg in "--gap 0.0" "--gap 0.15 --trim" "--gap 0.4 --trim"; do
            echo "$(basename $d) $sura:$from-$to [$cfg] $($BIN $M $S $sura $from $to ${=cfg} $w | tr '\n' '|')"
        done
        i=$((i+10))
    done
}
for d in tools/data/everyayah/*; do run $d > $OUT/$(basename $d) & done
wait
cat $OUT/* | grep -v 'regressions=0 dropped_finals=0 wrong=0 pending=0'
echo "clean runs: $(cat $OUT/* | grep -c 'regressions=0 dropped_finals=0 wrong=0 pending=0') of $(cat $OUT/* | wc -l | tr -d ' ')"
cat $OUT/* | awk '{for(i=1;i<=NF;i++) if($i ~ /^(regressions|dropped_finals|wrong|pending|words)=/){split($i,a,"=");s[a[1]]+=a[2]}} END{for(k in s) print "  " k, s[k]}' | sort
echo "  right turned wrong by a final: $(cat $OUT/* | grep -o '(final)' | wc -l | tr -d ' ')"
rm -r $OUT
