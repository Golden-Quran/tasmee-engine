#!/usr/bin/env python3
"""Rebuild the library's data tables from the Quran text.

    ./get_text.sh                       # Tanzil Uthmani text -> data/uthmani.txt
    python3 build_tables.py data/uthmani.txt           # compare with the tables in the repo
    python3 build_tables.py data/uthmani.txt --write   # replace them

writes
  ../Tests/fixtures/phonemes.txt   one row per ayah: "sura:ayah<TAB>model tokens" (one char each)
  ../Sources/TasmeeEngine/Resources/tasmee/word_spans.json
                                   the grader's table: each ayah's phonemes in the grader's
                                   script, and the phoneme offset at which each word ends

Words are Tanzil's (letters only: pause marks and the basmala Tanzil puts before ayah 1 are
dropped), with four pairs written as one word as the Madinah mushaf writes them: بعد ما in
2:181, 8:6 and 13:37, and إل ياسين in 37:130. That gives the 77,429 words of the mushaf.

Connected speech merges words wherever idghaam or tanween bridges them, so a word cannot own a
slice of the phoneme string; it owns a cut point, found by aligning the ayah's phoneme
skeleton with the concatenated skeletons of its words. Both sides are reduced to consonants
before aligning (long vowels fold back to their letters, runs collapse, tajweed-only marks
and short vowels drop, assimilated noon folds back to ن).

The table in the repo was aligned against a mushaf word list and differs from this script's
output at 10 word boundaries, all next to a ـٰٓ (2:177, 3:18, 5:18, 10:26, 11:17, 27:59, 37:104,
43:19, 43:60, 58:2); where a run of one letter spans two words the alignment has to pick a
side, and neither version is right in all ten.
"""

import json
import os
import sys
import unicodedata
from collections import Counter

from quran_phonemizer import MADDAH, OPENINGS, _letters, encode, load, phonemize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PHONEMES = os.path.join(ROOT, "Tests/fixtures/phonemes.txt")
SPANS = os.path.join(ROOT, "Sources/TasmeeEngine/Resources/tasmee/word_spans.json")

VOWEL = {"a": "َ", "i": "ِ", "u": "ُ"}
LONG = {"a": "ا", "i": "ۦ", "u": "ۥ"}  # one letter per count
JOINED = {(2, 181), (8, 6), (13, 37), (37, 130)}


def convert(tokens: str) -> str:
    """Model tokens -> the grader's script. Keep in step with TasmeeScript (Kotlin and Swift)."""
    out = []
    for c in tokens:
        if c in VOWEL:
            out.append(VOWEL[c])
        elif c in "AIU":
            v = c.lower()
            out.append(VOWEL[v] + LONG[v] * 2)
        elif c.isdigit():
            d = int(c)
            v = "aiu"[(d - 1) % 3]
            out.append(VOWEL[v] + LONG[v] * (6 if d >= 7 else 4 if d >= 4 else 5))  # lazim, free, muttasil
        elif c in ":~":
            out.append(out[-1][-1])
        elif c == "N":
            out.append("ں")  # hidden noon (ikhfa)
        elif c == "M":
            out.append("۾")  # the meem of iqlab
        else:
            out.append(c)
    return "".join(out)


def words(sura: int, ayah: int, text: str) -> list:
    ws = [w for w in text.split() if any(unicodedata.category(c) == "Lo" for c in w)]
    if (sura, ayah) in JOINED:
        i = next(i for i in range(len(ws) - 1)
                 if ws[i].startswith("بَعْدِ" if sura != 37 else "إِلْ") or ws[i].startswith("بَعْدَ"))
        ws[i:i + 2] = [ws[i] + ws[i + 1]]
    return ws

# Phonetic-script marks that carry tajweed, not identity.
DROP_PHON = set("ڇ۪ۜـ")
# Short vowels: not part of the skeleton (they are what we want to GRADE, so
# they must not drive the alignment that decides which word we are on).
VOWELS = set("َُِ")  # fatha, damma, kasra

FOLD_PHON = {
    "ۥ": "و",  # ۥ  small waw   -> long u
    "ۦ": "ي",  # ۦ  small ya    -> long i
    "ں": "ن",  # ں  ikhfaa noon -> noon
    "ھ": "ن",  # ۾  iqlab noon  -> noon
    "ٲ": "ا",  # ٲ  alif variant
}

FOLD_RASM = {
    "ٱ": "ا",  # wasla alif
    "ى": "ا",  # alif maqsura -- a long a, like the alif it folds to
    "ة": "ه",  # ta marbuta
    # Hamza carriers become the HAMZA, not the seat. The phonetic script writes
    # ء and never the chair it sits on, so folding أ to ا loses the only
    # consonant the model actually emits (أولئك -> ءُلَااااءِكَ).
    "آ": "ء",
    "أ": "ء",
    "إ": "ء",
    "ؤ": "ء",
    "ئ": "ء",
}

# Pairs the alignment must not be charged for. The phonetic script and the rasm
# disagree systematically, not randomly: a wasl alif is written and then elided
# in speech, and a hamza is spoken where the rasm shows only its carrier.
EQUIV = [set("اء"), set("وۥ"), set("يۦ"), set("نں۾")]


def sub_cost(x: str, y: str) -> float:
    if x == y:
        return 0.0
    for cls in EQUIV:
        if x in cls and y in cls:
            return 0.0
    return 1.0


# Rasm letters speech routinely drops: the elided wasl alif, and the lam of a
# definite article assimilating into a sun letter (ٱلشمس -> ششَمس).
CHEAP_DEL = set("اءل")


def collapse(s: str) -> str:
    """Runs of one letter -> one letter (gemination, madd length)."""
    out = []
    for ch in s:
        if not out or out[-1] != ch:
            out.append(ch)
    return "".join(out)


def phon_skeleton(s: str):
    """Skeleton of a phoneme string, plus the source index of each kept char."""
    keep, idx = [], []
    for i, ch in enumerate(s):
        if ch in DROP_PHON or ch in VOWELS or ch.isspace():
            continue
        ch = FOLD_PHON.get(ch, ch)
        if keep and keep[-1] == ch:
            continue  # collapse, but keep the FIRST index of the run
        keep.append(ch)
        idx.append(i)
    return "".join(keep), idx


def rasm_skeleton(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    out = []
    for ch in s:
        if ch in VOWELS or not ch.strip():
            continue
        o = ord(ch)
        # strip every combining mark: sukun, shadda, tanween, quranic signs
        if 0x064B <= o <= 0x065F or 0x06D6 <= o <= 0x06ED or o == 0x0640:
            continue
        out.append(FOLD_RASM.get(ch, ch))
    return collapse("".join(out))


def word_skeleton(w: str) -> str:
    wl = _letters(w)
    if "".join(ch for ch, _ in wl) in OPENINGS and not any(m - {MADDAH} for _, m in wl):
        # Opening letters are read by their names (نٓ is نون): align the name, or the word
        # ends after its first letter and the rest of the name falls into the next word.
        return phon_skeleton(convert(encode(phonemize(w))))[0]
    # Tanzil writes a long alif as آ (alif + madd sign) or a dagger alif; the hamza is its own ء.
    return rasm_skeleton(unicodedata.normalize("NFC", w).replace("آ", "ا").replace("ٰ", "ا"))


def align(a: str, b: str):
    """Monotone edit alignment a->b; returns for each index of a the index in b
    it lands on (the standard DP, traceback keeping the last b consumed)."""
    n, m = len(a), len(b)
    # dp over full matrix: ayat are short (max ~1000 skeleton chars), fine.
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + (0.3 if a[i - 1] in CHEAP_DEL else 1.0)
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ai = a[i - 1]
        dele = 0.3 if ai in CHEAP_DEL else 1.0
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            row[j] = min(
                prev[j] + dele,
                row[j - 1] + 1,
                prev[j - 1] + sub_cost(ai, b[j - 1]),
            )
    # traceback
    i, j = n, m
    land = [0] * n
    while i > 0 and j > 0:
        if abs(dp[i][j] - (dp[i - 1][j - 1] + sub_cost(a[i - 1], b[j - 1]))) < 1e-9:
            land[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif abs(dp[i][j] - (dp[i - 1][j] + (0.3 if a[i - 1] in CHEAP_DEL else 1.0))) < 1e-9:
            land[i - 1] = j - 1  # a-char with no b-char: attach to the last one
            i -= 1
        else:
            j -= 1
    while i > 0:
        land[i - 1] = 0
        i -= 1
    return land, dp[n][m]


def main():
    ayat = load(sys.argv[1])
    stats, rows, table = Counter(), [], {}
    for (s, a), text in sorted(ayat.items()):
        tokens = encode(phonemize(text))
        rows.append(f"{s}:{a}\t{tokens}")
        aya = convert(tokens)
        pskel, pidx = phon_skeleton(aya)
        # Tanzil writes a long alif as آ (alif + madd sign) or a dagger alif; the hamza is its own ء.
        rskels = [word_skeleton(w) for w in words(s, a, text)]
        land, dist = align("".join(rskels), pskel)
        cuts, pos = [], 0
        for r in rskels:
            pos += len(r)
            if pos == 0:
                cuts.append(cuts[-1] if cuts else 0)
                continue
            last_p = land[pos - 1]
            cuts.append(pidx[last_p + 1] if last_p + 1 < len(pidx) else len(aya))
        for k in range(1, len(cuts)):
            cuts[k] = max(cuts[k], cuts[k - 1])
        cuts[-1] = len(aya)
        stats["exact" if dist == 0 else "close" if dist <= 0.1 * len(pskel) else "poor"] += 1
        table[f"{s}:{a}"] = {"p": aya, "cuts": cuts}
    if os.path.exists(SPANS) and "--write" not in sys.argv:
        old = json.load(open(SPANS, encoding="utf-8"))
        diff = [k for k in table if old.get(k) != table[k]]
        print(f"{len(diff)} ayat differ from the table in the repo: {' '.join(diff[:20])}")
        print("nothing written; pass --write to replace the tables")
        return
    with open(PHONEMES, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    with open(SPANS, "w", encoding="utf-8") as f:
        json.dump(table, f, ensure_ascii=False)
    print(f"{len(table)} ayat, {sum(len(v['cuts']) for v in table.values())} words; skeleton match {dict(stats)}")


if __name__ == "__main__":
    main()
