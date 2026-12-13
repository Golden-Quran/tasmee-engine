#!/usr/bin/env python3
"""Quranic phonemizer: Uthmani text (Tanzil encoding) -> phoneme tokens.

Riwayah: Hafs 'an 'Asim. One utterance = one ayah recited in one breath:
words are joined (wasl) inside the ayah and the reciter stops (waqf) at its end.

Token set (47 + blank), designed for a streaming CTC model:

  consonants   the 28 Arabic letters, hamza included (taa marbuta is `ت`, or `ه` at a stop)
  a i u        short vowels
  a2 i2 u2     natural long vowel (2 counts)
  aM iM uM     obligatory madd before a hamza in the same word (muttasil, 4-5 counts)
  aF iF uF     madd whose length the reciter may choose (munfasil, or before a stop)
  a6 i6 u6     necessary madd before a sukun or shadda (lazim, 6 counts)
  :            the consonant before it is doubled (shadda / assimilation)
  ~            the same, with ghunnah (nasal hold): noon and meem, idgham into ي و م ن
  N            hidden noon (ikhfa): nasal sound, the tongue does not touch
  M            hidden meem: iqlab of noon before ب, and meem before ب

A free-length madd gets its own class instead of a fixed count, so a model trained on
many reciters is never told that a 2-count munfasil is "wrong".

Not modelled yet: heavy/light ر and ل, qalqalah, the pause of sakt, imalah (11:41), tashil (41:44),
ishmam (12:11), leen madd at a stop, pauses inside an ayah.

Usage:
    python3 quran_phonemizer.py data/uthmani.txt 1:1 112:4
    python3 quran_phonemizer.py data/uthmani.txt --all > data/phonemes.tsv
"""

import sys
from dataclasses import dataclass

FATHA, DAMMA, KASRA = "\u064E", "\u064F", "\u0650"
FATHATAN, DAMMATAN, KASRATAN = "\u064B", "\u064C", "\u064D"
SHADDA, SUKUN, MADDAH, HAMZA_ABOVE = "\u0651", "\u0652", "\u0653", "\u0654"
DAGGER, WASLA, TATWEEL = "\u0670", "\u0671", "\u0640"
ZERO_ROUND, ZERO_RECT = "\u06DF", "\u06E0"  # never read / read only at a stop
SMALL_WAW, SMALL_YEH, HIGH_YEH, HIGH_NOON = "\u06E5", "\u06E6", "\u06E7", "\u06E8"
IMALAH, HIGH_SEEN = "\u06EA", "\u06DC"

# ponytail: imalah (11:41) is labelled as a plain long a; give it its own token if a model needs it
QUALITY = {FATHA: "a", DAMMA: "u", KASRA: "i", FATHATAN: "a", DAMMATAN: "u", KASRATAN: "i", IMALAH: "a"}
TANWEEN = {FATHATAN, DAMMATAN, KASRATAN}
MARKS = set(QUALITY) | {SHADDA, SUKUN, MADDAH, HAMZA_ABOVE, ZERO_ROUND, ZERO_RECT, "\u06E2", "\u06ED"}
# Pause signs, rub el hizb, sajdah, and the one-off signs listed as "not modelled".
IGNORE = {chr(c) for c in range(0x06D6, 0x06DD)} | set("\u06DE\u06E3\u06E9\u06EB\u06EC")
HAMZAS = set("ءأإؤئ")
SUN = set("تثدذرزسشصضطظلن")
THROAT = set("ءهعحغخ")

CONSONANTS = list("ءبتثجحخدذرزسشصضطظعغفقكلمنهوي")
TOKENS = (CONSONANTS + ["a", "i", "u"]
          + [q + c for c in "2MF6" for q in "aiu"] + [":", "~", "N", "M"])

# One character per token: what the model is trained on and what it emits.
CODE = dict(zip(TOKENS, CONSONANTS + list("aiuAIU123456789:~NM")))
DECODE = {v: k for k, v in CODE.items()}


def encode(tokens):
    return "".join(CODE[t] for t in tokens)


# Nouns that open with a kasra, and verbs whose third-letter damma is not original.
WASL_KASRA = ("ٱبن", "ٱمرؤ", "ٱمرأ", "ٱسم", "ٱثن", "ٱمشو", "ٱقضو", "ٱئتو")

# The opening letters, read by their names. `+` marks a final noon/meem that
# assimilates into what follows; يس and ن keep theirs clear (izhar) in Hafs.
LETTER_NAMES = {
    "ا": "ء a ل i ف", "ل": "ل a6 م+", "م": "م i6 م+", "ص": "ص a6 د", "ر": "ر a2",
    "ك": "ك a6 ف", "ه": "ه a2", "ي": "ي a2", "ع": "ع a ي ن+", "ط": "ط a2",
    "س": "س i6 ن+", "ح": "ح a2", "ق": "ق a6 ف", "ن": "ن u6 ن+",
}
OPENINGS = {"الم", "المص", "الر", "المر", "كهيعص", "طه", "طسم", "طس", "يس", "ص", "حم", "عسق", "ق", "ن"}
OPENINGS_IZHAR = {"يس", "ن"}


@dataclass
class U:
    kind: str            # C consonant, V vowel, TN tanween noon, W hamzat wasl, P ready token
    c: str = ""          # consonant letter, or the token of a P
    q: str = ""          # vowel quality
    w: int = -1          # word index
    gem: bool = False
    nasal: bool = False
    sukun: bool = False  # written sukun: the letter is read clearly
    tm: bool = False     # taa marbuta
    long: bool = False
    madd: bool = False   # carries the maddah sign
    cls: str = ""        # 2 M F 6
    waqf_long: bool = False
    split: bool = False  # the particle يا or ها written joined to its word


def _letters(word):
    """[letter, marks] pairs. A tatweel only matters as the seat of a hamza or a small letter."""
    out = []
    for ch in word:
        if ch == HIGH_SEEN and out and out[-1][0] == "ص":
            out[-1][0] = "س"  # 2:245, 7:69
        if ch in IGNORE:
            continue
        if ch in MARKS:
            if out:
                out[-1][1].add(ch)
        elif ch in (HIGH_YEH, HIGH_NOON) and out and out[-1][0] == TATWEEL:
            out[-1][0] = ch
        else:
            out.append([ch, set()])
    res = []
    for ch, m in out:
        if HAMZA_ABOVE in m:
            ch, m = "ء", m - {HAMZA_ABOVE}
        if ch != TATWEEL:
            res.append((ch, m))
    return res


def _wasl_vowel(wl):
    if len(wl) > 1 and wl[1][0] == "ل":
        m = wl[1][1]
        bare = not (m & (set(QUALITY) | {SUKUN}))
        if SHADDA in m or bare or (SUKUN in m and len(wl) > 2 and wl[2][0] not in SUN):
            return "a"  # the article
    word = "".join(ch for ch, _ in wl)
    if word.startswith(WASL_KASRA):
        return "i"
    return "u" if len(wl) > 2 and DAMMA in wl[2][1] else "i"


def _opening(word, w, izhar_last):
    units = []
    names = [LETTER_NAMES[ch] for ch in word]
    for n, name in enumerate(names):
        for tok in name.split():
            if tok[0] in "aiu":
                units.append(U("V", q=tok[0], w=w, long=len(tok) > 1, cls=tok[1:]))
            else:
                assim = tok.endswith("+") and not (izhar_last and n == len(names) - 1)
                units.append(U("C", c=tok[0], w=w, sukun=not assim))
    return units


def _parse(words):
    us = []

    def lengthen(q, madd):
        p = us[-1] if us else None
        if p and p.kind == "V" and p.q == q and not p.long:
            p.long, p.madd = True, madd

    for w, word in enumerate(words):
        wl = _letters(word)
        bare = "".join(ch for ch, _ in wl)
        if bare in OPENINGS and not any(m - {MADDAH} for _, m in wl):
            us += _opening(bare, w, bare in OPENINGS_IZHAR)
            continue
        start = len(us)
        for k, (ch, m) in enumerate(wl):
            nxt = wl[k + 1] if k + 1 < len(wl) else None
            vowel = next((QUALITY[x] for x in m if x in QUALITY), None)
            marked = bool(vowel) or SHADDA in m or SUKUN in m
            madd = MADDAH in m
            cons = None
            if ch == WASLA:
                us.append(U("W", q=_wasl_vowel(wl), w=w))
            elif ch in HAMZAS:
                cons = "ء"
            elif ch == "ا":
                p = us[-1] if us else None
                if ZERO_RECT in m:
                    if p and p.kind == "V":
                        p.waqf_long = True
                elif ZERO_ROUND not in m:
                    lengthen("a", madd)
            elif ch == DAGGER:
                lengthen("a", madd)
            elif ch in "ىي":
                if marked:
                    cons = "ي"
                elif not (nxt and nxt[0] == DAGGER):
                    lengthen("a" if ch == "ى" and us and us[-1].q == "a" else "i", madd)
            elif ch == "و":
                if marked:
                    cons = "و"
                elif ZERO_ROUND not in m and not (nxt and nxt[0] == DAGGER):
                    lengthen("u", madd)
            elif ch == SMALL_WAW:
                lengthen("u", madd)
            elif ch in (SMALL_YEH, HIGH_YEH):
                if vowel:
                    cons = "ي"
                else:
                    lengthen("i", madd)
            elif ch == HIGH_NOON:
                cons = "ن"
            elif ch == "ة":
                cons = "ت"
            else:
                cons = ch
            if not cons:
                continue
            us.append(U("C", c=cons, w=w, gem=SHADDA in m, sukun=SUKUN in m, tm=ch == "ة"))
            if vowel:
                v = U("V", q=vowel, w=w)
                # The name of Allah is written without its alif.
                if (cons == "ل" and SHADDA in m and vowel == "a" and k and wl[k - 1][0] == "ل"
                        and nxt and nxt[0] == "ه" and nxt[1] & set(QUALITY)
                        and (k + 2 == len(wl) or wl[k + 2][0] == "م")):
                    v.long = True
                us.append(v)
                if m & TANWEEN:
                    us.append(U("TN", w=w))
        # يَـٰٓأَيُّهَا and هَـٰٓأَنتُمْ are two words written as one: the madd is munfasil.
        if word[:1] in "يه" and word[1:5] == FATHA + TATWEEL + DAGGER + MADDAH and len(us) > start + 1:
            us[start + 1].split = True
    return us


def _join(us):
    """Hamzat wasl: read only when it starts the utterance; a long vowel before it is cut short."""
    out = []
    for u in us:
        if u.kind != "W":
            out.append(u)
        elif not out:
            out += [U("C", c="ء", w=u.w), U("V", q=u.q, w=u.w)]
        elif out[-1].kind == "V":
            out[-1].long = out[-1].madd = False
        elif out[-1].kind == "TN":
            out[-1:] = [U("C", c="ن", w=u.w), U("V", q="i", w=u.w)]
    if out and out[0].kind == "C":
        out[0].gem = False  # a shadda on the first letter belongs to the end of the previous ayah
    return out


def _assimilate(x):
    """Noon sakinah and tanween, meem sakinah, the lam of the article, and written idgham."""
    i = 0
    while i < len(x):
        u = x[i]
        nx = x[i + 1] if i + 1 < len(x) else None
        if u.kind in ("C", "TN") and nx and nx.kind == "C":
            free = u.kind == "TN" or not (u.sukun or u.gem)
            if free and (u.kind == "TN" or u.c == "ن"):
                if nx.c == "ب":
                    x[i] = U("P", c="M")
                elif nx.c in "يومنلر":
                    nx.gem, nx.nasal = True, nx.c not in "لر"
                    del x[i]
                    continue
                elif nx.c in THROAT:
                    x[i] = U("C", c="ن", sukun=True, w=u.w)
                else:
                    x[i] = U("P", c="N")
            elif free and u.c == "م" and nx.c == "ب":
                x[i] = U("P", c="M")
            elif free and (nx.gem or (u.c == "م" and nx.c == "م")):
                nx.gem = True
                del x[i]
                continue
        i += 1
    for u in x:
        if u.kind == "C" and u.gem and u.c in "نم":
            u.nasal = True
    return x


def _madd(x):
    for i, u in enumerate(x):
        if u.kind != "V" or not u.long or u.cls:
            continue
        nx = x[i + 1] if i + 1 < len(x) else None
        if not u.madd:
            u.cls = "2"
        elif nx and nx.kind == "C" and nx.c == "ء":
            u.cls = "M" if nx.w == u.w and not u.split else "F"
        elif nx and (nx.kind == "P" or nx.gem or i + 2 >= len(x) or x[i + 2].kind != "V"):
            u.cls = "6"
        else:
            u.cls = "F"
    return x


def _stop(x):
    """Waqf: the last short vowel is dropped, fathatan becomes a long a, taa marbuta becomes haa."""
    if x and x[-1].kind == "TN":
        x.pop()
        if x[-1].q == "a" and not x[-2].tm:
            x[-1].long, x[-1].cls = True, "2"
        else:
            x.pop()
    elif x and x[-1].kind == "V" and not x[-1].long:
        if x[-1].waqf_long:
            x[-1].long, x[-1].cls = True, "2"
        else:
            x.pop()
    if x and x[-1].kind == "C" and x[-1].tm:
        x[-1].c = "ه"
    if len(x) > 1 and x[-1].kind == "C" and x[-2].kind == "V" and x[-2].cls == "2":
        x[-2].cls = "F"
    return x


def phonemize(text):
    """One utterance of Uthmani text -> list of tokens."""
    out = []
    for u in _stop(_madd(_assimilate(_join(_parse(text.split()))))):
        if u.kind == "V":
            out.append(u.q + u.cls)
        else:
            out.append(u.c)
            if u.gem:
                out.append("~" if u.nasal else ":")
    return out


def load(path):
    """Tanzil `sura|ayah|text` file -> {(sura, ayah): text}.

    Tanzil prefixes ayah 1 of every sura but 1 and 9 with the basmala (four words); it is
    removed here, so an ayah is only its own words. 1:1 is the basmala itself.
    """
    ayat = {}
    for line in open(path, encoding="utf-8"):
        parts = line.rstrip("\n").split("|", 2)
        if len(parts) == 3 and parts[0].isdigit():
            s, a, text = int(parts[0]), int(parts[1]), parts[2]
            if a == 1 and s not in (1, 9):
                text = " ".join(text.split()[4:])
            ayat[(s, a)] = text
    return ayat


def main():
    ayat = load(sys.argv[1])
    keys = sorted(ayat) if sys.argv[2] == "--all" else [tuple(map(int, k.split(":"))) for k in sys.argv[2:]]
    for s, a in keys:
        print(f"{s}:{a}\t{' '.join(phonemize(ayat[(s, a)]))}")


if __name__ == "__main__":
    main()
