#!/usr/bin/env python3
"""Hand-checked ayat. Run: python3 test_quran_phonemizer.py data/uthmani.txt"""

import sys

from quran_phonemizer import TOKENS, load, phonemize

EXPECTED = {
    (1, 1): "ب i س م i ل : a2 ه i ر : a ح م a2 ن i ر : a ح iF م",
    (1, 2): "ء a ل ح a م د u ل i ل : a2 ه i ر a ب : i ل ع a2 ل a م iF ن",
    (1, 4): "م a2 ل i ك i ي a و م i د : iF ن",
    # long a cut short before hamzat wasl; lazim madd; free madd at the stop
    (1, 7): "ص i ر a2 ط a ل : a ذ i2 ن a ء a ن ع a م ت a ع a ل a ي ه i م غ a ي ر i ل م a غ ض u2 ب i "
            "ع a ل a ي ه i م و a ل a ض : a6 ل : iF ن",
    # opening letters by name, meem into meem with ghunnah
    (2, 1): "ء a ل i ف ل a6 م ~ i6 م",
    # tanween into lam without ghunnah
    (2, 2): "ذ a2 ل i ك a ل ك i ت a2 ب u ل a2 ر a ي ب a ف i2 ه i ه u د a ل : i ل م u ت : a ق iF ن",
    # munfasil madd, ikhfa, taa marbuta in wasl
    (97, 1): "ء i ن ~ aF ء a N ز a ل ن a2 ه u ف i2 ل a ي ل a ت i ل ق a د ر",
    (112, 1): "ق u ل ه u و a ل : a2 ه u ء a ح a د",
    (112, 2): "ء a ل : a2 ه u ص : a م a د",
    (112, 3): "ل a م ي a ل i د و a ل a م ي u2 ل a د",
    # noon into lam, sila, tanween read clearly before hamza
    (112, 4): "و a ل a م ي a ك u ل : a ه u2 ك u ف u و a ن ء a ح a د",
    # ikhfa of noon, tanween read clearly, last vowel dropped
    (113, 5): "و a م i N ش a ر : i ح a2 س i د i ن ء i ذ a2 ح a س a د",
    # iqlab
    (2, 27): "ء a ل : a ذ i2 ن a ي a N ق u ض u2 ن a ع a ه د a ل : a2 ه i م i M ب a ع د i م i2 ث a2 ق i ه i2 و a ي a ق ط a ع u2 ن a م aF ء a م a ر a ل : a2 ه u ب i ه iF ء a ي ~ u2 ص a ل a و a ي u ف س i د u2 ن a ف i ل ء a ر ض i ء u ل aM ء i ك a ه u م u ل خ a2 س i ر uF ن",
    # muttasil madd, taa marbuta at a stop
    (98, 1): "ل a م ي a ك u ن i ل : a ذ i2 ن a ك a ف a ر u2 م i ن ء a ه ل i ل ك i ت a2 ب i و a ل م u ش ر i ك i2 ن a م u N ف a ك : i2 ن a ح a ت : a2 ت a ء ت i ي a ه u م u ل ب a ي : i ن a ه",
    # a shadda on the first letter of an ayah is not read
    (15, 5): "م a2 ت a س ب i ق u م i ن ء u م ~ a ت i ن ء a ج a ل a ه a2 و a م a2 ي a س ت a ء خ i ر uF ن",
    # opening letters: noon of seen read clearly in 36:1, merged into meem in 26:1
    (36, 1): "ي a2 س i6 ن",
    (26, 1): "ط a2 س i6 م ~ i6 م",
    # sakt: the noon is not merged into the raa
    (75, 27): "و a ق i2 ل a م a ن ر aF ق",
    # the particle yaa written joined to its word: munfasil, not muttasil
    (12, 11): "ق a2 ل u2 ي aF ء a ب a2 ن a2 م a2 ل a ك a ل a2 ت a ء م a ن ~ a2 ع a ل a2 ي u2 س u ف a و a ء i ن ~ a2 ل a ه u2 ل a ن a2 ص i ح uF ن",
}


def main():
    ayat = load(sys.argv[1])
    bad = 0
    for key, want in EXPECTED.items():
        got = " ".join(phonemize(ayat[key]))
        if got != want:
            bad += 1
            print(f"FAIL {key[0]}:{key[1]}\n  got  {got}\n  want {want}")
    # Every ayah must come out in known tokens, and never empty.
    known = set(TOKENS)
    for key, text in ayat.items():
        toks = phonemize(text)
        assert toks and set(toks) <= known, (key, set(toks) - known)
    assert len(ayat) == 6236, len(ayat)
    print("FAILED" if bad else f"ok: {len(EXPECTED)} hand-checked, {len(ayat)} ayat tokenized, {len(TOKENS)} tokens")
    sys.exit(bad)


if __name__ == "__main__":
    main()
