"""Plain sentences for the language model, in the spelling of the training labels, one per line.

texts.py OUT.txt FILE ...     FILE: a .parquet of Thai Wikipedia (wikimedia/wikipedia, 20231101.th); the .zip of
                              scb-mt-en-th-2020, of which it takes the Thai side: dialogues, chat messages, reviews;
                              or a .txt with sentences of your own, one per line

A paragraph is cut at its spaces (Thai puts them between phrases, not between words) and glued together again to pieces
of about one spoken sentence. Lists, tables, headings, foreign words, abbreviations and long numbers stay out: nobody
talks like that.
"""

import json
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import pyarrow.parquet

from thai_text import OK, clean

NOT_SPOKEN = re.compile(
    r"[A-Za-z]{2,}|\d{5,}|[฿$€£=<>|{}\[\]_/\\#*@^~]"
    r"|[ก-ฮ]\.|\.[ก-ฮ]"  # abbreviations
    r"|\d[:.]\d"  # times, decimals
    r"|[\u0400-\u04ff\u0600-\u06ff\u0e80-\u0eff\u3000-\u9fff\uac00-\ud7af]"  # Cyrillic, Arabic, Lao, Chinese ...
)
BREAKS = re.compile(r"[\s()\"“”‘’'«»;:]+")


def article(text, least=60, short=20):
    """-> sentences of 20 to 170 letters.  least: shorter paragraphs are headings or list entries"""
    out = []
    for paragraph in text.split("\n"):
        if len(paragraph) < least or paragraph.count(" ") > len(paragraph) / 6:
            continue
        sentence = ""
        for phrase in BREAKS.split(paragraph) + [""]:
            label = "" if not phrase or NOT_SPOKEN.search(phrase) else clean(phrase)
            fits = label and OK.match(label) and len(sentence) + len(label) <= 170
            if not fits:  # something is missing here: a new sentence begins
                if len(sentence) >= short:
                    out.append(sentence)
                sentence = ""
            sentence += label
            if len(sentence) >= 90:
                out.append(sentence)
                sentence = ""
    return out


def message(text):
    return article(text.replace("\n", " "), 4, 4)


def parts(path):
    """yields a name, how to cut the texts, the texts"""
    if path.endswith(".parquet"):
        yield path, article, pyarrow.parquet.read_table(path, columns=["text"])["text"].to_pylist()
        return
    if path.endswith(".txt"):
        with open(path, encoding="utf8") as f:
            yield path, message, f.read().splitlines()
        return
    with zipfile.ZipFile(path) as archive:
        for name in ("data/train.jsonl", "data/valid.jsonl", "data/test.jsonl"):
            yield name, message, [json.loads(line)["th"] for line in archive.open(name)]


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sentences = letters = 0
    with open(sys.argv[1], "w", encoding="utf8") as f, ProcessPoolExecutor(8) as pool:
        for path in sys.argv[2:]:
            for name, cut, texts in parts(path):
                for found in pool.map(cut, texts, chunksize=200):
                    f.writelines(sentence + "\n" for sentence in found)
                    sentences += len(found)
                    letters += sum(map(len, found))
                print(f"{name}: {len(texts)} texts; so far {sentences} sentences, {letters} letters", flush=True)


if __name__ == "__main__":
    main()
