"""Where things lie, and the prepared sets of speech.

A set is two files that prep.py writes: data/NAME.pcm, all samples one after the other (16 kHz, 16 bit), and
data/NAME.json, [offset, samples, text] of every clip. An empty text means that nobody speaks. Sets whose names end
in _dev or _test are for exams only.
"""

import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.abspath(os.environ.get("STT", f"{HERE}/work"))  # everything big lies in here
CORPORA = f"{WORK}/corpora"  # what fetch.sh brings
ENGLISH = f"{WORK}/en256"  # NVIDIA's English network, from fetch.sh as well
DATA = f"{WORK}/data"  # the sets that prep.py makes
RUNS = f"{WORK}/runs"  # one folder for every training
PIECES = f"{HERE}/pieces"  # the word pieces and the characters of the published model
C_CODE = f"{os.path.dirname(HERE)}/components/thai_stt"  # stt.h, beam.c, mmrt/: the same files as on the boards
SR = 16000


def units():
    """-> the tokenizer of the word pieces, all characters in a row, {character: its number}"""
    import sentencepiece

    pieces = sentencepiece.SentencePieceProcessor(model_file=f"{PIECES}/bpe512.model")
    with open(f"{PIECES}/chars.txt", encoding="utf8") as f:
        chars = f.read()
    return pieces, chars, {char: i for i, char in enumerate(chars)}


def rows(name):
    """[offset, samples, text, ...] of every clip of a set"""
    with open(f"{DATA}/{name}.json", encoding="utf8") as f:
        return json.load(f)


def exam_sentences():
    """what is said in the sets for exams: no network and no language model may learn from it"""
    names = [os.path.basename(path)[:-5] for path in glob.glob(f"{DATA}/*_dev.json") + glob.glob(f"{DATA}/*_test.json")]
    return {row[2] for name in names for row in rows(name)} - {""}


class Set:
    """a prepared set: the sound in a memory map, the labels as numbers of word pieces and of characters"""

    def __init__(self, name, leave_out=()):
        clips = [row for row in rows(name) if row[2] not in leave_out]
        pieces, _, number = units()
        self.name, self.pcm = name, None
        self.offset = np.array([row[0] for row in clips])
        self.n = np.array([row[1] for row in clips])  # samples
        self.text = [row[2] for row in clips]
        self.pieces = [np.array(ids, np.int16) for ids in pieces.encode(self.text)]
        self.chars = [np.array([number[char] for char in text if char in number], np.int16) for text in self.text]

    def __getstate__(self):
        return {**self.__dict__, "pcm": None}  # on its way to another process: that opens the file by itself

    def wav(self, i):
        if self.pcm is None:
            self.pcm = np.memmap(f"{DATA}/{self.name}.pcm", np.int16, "r")
        return self.pcm[self.offset[i] : self.offset[i] + self.n[i]]

    def hours(self):
        return self.n.sum() / SR / 3600
