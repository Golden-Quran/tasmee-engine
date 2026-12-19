"""python -m tasmee check SURA [FIRST [LAST]] recitation.wav   — every word, with its verdict
   python -m tasmee listen recitation.wav                     — what the model heard"""
import argparse
import sys

import tasmee


def main(argv=None):
    # The output is Arabic: a console or a pipe in a legacy code page (Windows) cannot take it.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="python -m tasmee", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="grade a recitation of ayat FIRST..LAST of SURA")
    c.add_argument("sura", type=int)
    c.add_argument("ayat", type=int, nargs="*", metavar="AYAH", help="first and last ayah (default: all)")
    c.add_argument("wav")
    listen = sub.add_parser("listen", help="print every take the model heard")
    listen.add_argument("wav")
    listen.add_argument("--phonemes", action="store_true", help="the model's own script, not readable Arabic")
    p.add_argument("--version", action="version", version=tasmee.__version__)
    a = p.parse_args(argv)

    if a.command == "listen":
        for text in tasmee.transcribe(a.wav):
            print(text if a.phonemes else tasmee.readable(text))
        return 0
    first = a.ayat[0] if a.ayat else 1
    last = a.ayat[1] if len(a.ayat) > 1 else (first if a.ayat else None)
    marked = 0
    for ayah in tasmee.check(a.wav, a.sura, first, last):
        for w in ayah.words:
            note = w.reason or ""
            if w.heard:
                note = (note + " heard " + w.heard).strip()
            print(f"{a.sura}:{ayah.number}:{w.index + 1}\t{w.status}\t{w.expected}\t{note}")
            marked += w.status in ("harakat", "wrong")
    return 1 if marked else 0


if __name__ == "__main__":
    sys.exit(main())
