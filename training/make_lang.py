#!/usr/bin/env python3
"""Token model for the icefall recipe: one sentencepiece "character" per phoneme token.

The recipe wants a sentencepiece model. A character-level one over the phonemizer's
one-character codes gives it exactly our tokens, so icefall runs unpatched.

    python3 make_lang.py data/uthmani.txt data/lang_phone
"""

import sys
from pathlib import Path

import sentencepiece as spm

from quran_phonemizer import CODE, encode, load, phonemize


def main():
    ayat, out = load(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    text = out / "text"
    text.write_text("\n".join(encode(phonemize(t)) for t in ayat.values()), encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(text), model_prefix=str(out / "bpe"), model_type="char",
        vocab_size=len(CODE) + 3, character_coverage=1.0, normalization_rule_name="identity",
        add_dummy_prefix=False, user_defined_symbols=["<blk>", "<sos/eos>"],
        unk_id=2, bos_id=-1, eos_id=-1,
    )
    sp = spm.SentencePieceProcessor(model_file=str(out / "bpe.model"))
    pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    assert set(pieces[3:]) == set(CODE.values()), set(pieces[3:]) ^ set(CODE.values())
    for t in ayat.values():
        want = encode(phonemize(t))
        assert "".join(sp.encode(want, out_type=str)) == want and len(sp.encode(want)) == len(want)
    (out / "tokens.txt").write_text("".join(f"{p} {i}\n" for i, p in enumerate(pieces)), encoding="utf-8")
    print(f"{out}/bpe.model: {len(pieces)} pieces, every ayah round-trips")


if __name__ == "__main__":
    main()
