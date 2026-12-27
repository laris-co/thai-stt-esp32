"""Where may a line of Thai end? Thai writes no spaces between words, and the chip has no room for a dictionary.

breaks.py OUT.bin     the result lies in components/thai_stt/font/breaks.bin; needs PyThaiNLP

It learns from a dictionary (PyThaiNLP, newmm) on the training texts: groups of three and four letters around a gap have
one byte each, found by a hash (8 tables of 8192). A word ends where the sum of the bytes is above 20 (they are 14 times
the log odds). Then it counts, on sentences it has never seen, how many lines would end inside a word. words() in
components/thai_stt/thai_text.h does the same arithmetic on the chip.
"""

import sys

import numpy as np
import torch
from pythainlp.tokenize import word_tokenize

from hear import device
from sets import rows

LEFT, RIGHT = 4, 4  # letters that count before and behind the gap
SIZE, SCALE, OVER = 8192, 14, 20
GROUPS = ((-2, 3), (-1, 3), (0, 3), (-4, 4), (-3, 4), (-2, 4), (-1, 4), (0, 4))  # first letter from the gap, how many


def number(char):
    """0: outside of the sentence, and everything that is not Thai"""
    return ord(char) - 0xE00 if 0xE01 <= ord(char) <= 0xE4E else 0


def can_begin(char):
    """only consonants and the vowels that are written before them begin a word"""
    return 0xE01 <= ord(char) <= 0xE2E or 0xE40 <= ord(char) <= 0xE44


def before_vowel(char):
    return 0xE40 <= ord(char) <= 0xE44


def is_mark(char):
    """stands above or below a letter and takes no room in the line"""
    return ord(char) == 0xE31 or 0xE34 <= ord(char) <= 0xE3A or 0xE47 <= ord(char) <= 0xE4E


def sentences(names, most):
    texts = sorted({row[2] for name in names for row in rows(name)} - {""})
    np.random.default_rng(1).shuffle(texts)
    return texts[:most]


def word_ends(text):
    """by the dictionary"""
    ends, at = set(), 0
    for word in word_tokenize(text, engine="newmm", keep_whitespace=True):
        at += len(word)
        ends.add(at)
    return ends


def gaps(text):
    """-> places where a word could begin, the letters around each of them"""
    letters = [0] * LEFT + [number(char) for char in text] + [0] * RIGHT
    at = [i for i in range(1, len(text)) if can_begin(text[i])]
    return at, np.array([letters[i : i + LEFT + RIGHT] for i in at], np.uint32).reshape(-1, LEFT + RIGHT)


def entries(letters):
    """for every gap, which byte of each table"""
    out = []
    for table, (first, count) in enumerate(GROUPS):
        x = np.zeros(len(letters), np.uint32)
        for k in range(first, first + count):
            x = (x ^ letters[:, LEFT + k]) * np.uint32(16777619)
            x ^= x >> np.uint32(13)
        out.append((x >> np.uint32(19)).astype(np.int64) + table * SIZE)
    return np.stack(out, 1)


def learn(texts):
    """-> the 8 tables, as bytes"""
    found = [(*gaps(text), word_ends(text)) for text in texts]
    where = device()
    entry = torch.from_numpy(entries(np.concatenate([letters for _, letters, _ in found]))).to(where)
    is_end = np.array([i in ends for at, _, ends in found for i in at])
    print(f"{len(texts)} sentences, {len(is_end)} gaps, {100 * is_end.mean():.1f}% of them between words", flush=True)
    is_end = torch.from_numpy(is_end).float().to(where)
    torch.manual_seed(1)
    weight = torch.zeros(len(GROUPS) * SIZE, device=where, requires_grad=True)
    optimizer = torch.optim.Adam([weight], 0.05)
    for _ in range(8):
        for some in torch.randperm(len(is_end), device=where).split(65536):
            optimizer.zero_grad()
            odds = weight[entry[some]].sum(1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(odds, is_end[some])
            (loss + 3e-8 * (weight**2).sum()).backward()
            optimizer.step()
    return np.clip(np.rint(weight.detach().cpu().numpy() * SCALE), -127, 127).astype(np.int8)


def lines(text, width, allowed, anywhere):
    """Where the lines of a text end when they hold `width` letters, marks not counted: at the last allowed
    place, else at the last place before any letter"""
    begin = 0
    while True:
        letters, i = 0, begin
        while i < len(text) and letters < width:
            letters += not is_mark(text[i])
            i += 1
        if i >= len(text):
            return
        end = max((at for at in allowed if begin < at <= i), default=0)
        begin = end or max((at for at in anywhere if begin < at <= i), default=i)
        yield begin


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    tables = learn(sentences(("porjai", "cv_train", "cv_other", "fleurs_train"), 200000))
    tables.tofile(sys.argv[1])
    right = named = there = 0
    count = {}  # (width of a line, how it ends): lines, lines that end inside a word
    for text in sentences(("cv_test", "fleurs_test"), 3000):
        at, letters = gaps(text)
        ends = word_ends(text)
        likely = tables[entries(letters)].astype(int).sum(1) > OVER if at else []
        by_table = [i for i, yes in zip(at, likely) if yes]
        anywhere = [i for i in at if not before_vowel(text[i - 1])]
        right, named, there = right + len(ends & set(by_table)), named + len(by_table), there + len(ends & set(at))
        for width in (16, 22, 30):
            for how, allowed in (("before any letter", anywhere), ("table", by_table)):
                inside = [end not in ends for end in lines(text, width, allowed, anywhere)]
                all_lines, bad = count.get((width, how), (0, 0))
                count[width, how] = all_lines + len(inside), bad + sum(inside)
    print(f"unseen sentences: {100 * right / named:.1f}% of the word ends it names are right", end=", ")
    print(f"{100 * right / there:.1f}% of all found")
    for (width, how), (all_lines, bad) in count.items():
        print(f"lines of {width} letters, {how}: {100 * bad / all_lines:.1f}% end inside a word")


if __name__ == "__main__":
    main()
