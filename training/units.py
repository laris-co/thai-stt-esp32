"""units.py     learns new word pieces from the texts of the training sets: only for another language or alphabet.

It overwrites pieces/bpe512.model and pieces/chars.txt. Then tables.py has to follow, and all networks and language
models have to be made again: those with the old pieces fit no more. The number 512 is part of the C code and of lm.py.
"""

import io
import random

import sentencepiece

from sets import PIECES, rows, units

THAI = [*range(0x0E01, 0x0E3B), *range(0x0E40, 0x0E4F)]
CHARS = "".join(map(chr, [*THAI, *range(ord("a"), ord("z") + 1)]))  # as many as thai_text.OK lets through


def texts(name):
    return [row[2] for row in rows(name)]


def main():
    random.seed(1)
    lines = random.sample(texts("porjai"), 220000) + texts("cv_train") + texts("cv_other") + texts("fleurs_train") * 4
    model = io.BytesIO()
    sentencepiece.SentencePieceTrainer.train(
        sentence_iterator=iter(lines),
        model_writer=model,
        vocab_size=512,
        model_type="bpe",
        character_coverage=1.0,
        required_chars=CHARS,
        add_dummy_prefix=False,
        split_by_whitespace=False,
        split_by_unicode_script=False,
        split_by_number=False,
        max_sentence_length=20000,
        bos_id=-1,
        eos_id=-1,
        unk_id=0,
        minloglevel=2,
        normalization_rule_name="identity",
        max_sentencepiece_length=8,
    )
    with open(f"{PIECES}/bpe512.model", "wb") as f:
        f.write(model.getvalue())
    with open(f"{PIECES}/chars.txt", "w", encoding="utf8") as f:
        f.write(CHARS)
    pieces = units()[0]
    print(len(CHARS), "characters,", len(pieces), "pieces:", *(pieces.id_to_piece(i) for i in range(1, len(pieces))))
    for name in ("fleurs_test", "cv_test"):
        ids = pieces.encode(texts(name))
        letters, count = sum(map(len, texts(name))), sum(map(len, ids))
        print(f"{name}: {letters / count:.2f} characters a piece, unknown: {sum(i == 0 for one in ids for i in one)}")


if __name__ == "__main__":
    main()
