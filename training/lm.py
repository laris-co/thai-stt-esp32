"""A language model over the 512 word pieces, small enough for the flash of the chip, and what it is worth.

lm.py build OUT.lm --text train:4 more.txt:1     counts sequences of up to 5 pieces in texts: of the sets, and others
lm.py scores runs/NAME/final.pt OUT.npz          what a network makes of the dev and test sets, for the next command
lm.py test FILE.lm SCORES.npz [--tune]           letters wrong per 100, without and with the language model

The search is components/thai_stt/beam.c, the same file as on the chip. Sentences of the dev and test sets are not
counted. The probabilities are interpolated Kneser-Ney with three discounts for each text. A sequence is one number:
10 bits for every piece, the last one lowest.
"""

import argparse
import concurrent.futures
import ctypes
import functools
import os
import re
import subprocess
import tempfile

import numpy as np

from hear import device, greedy, listen, load, load_mel, wrong
from sets import C_CODE, DATA, Set, exam_sentences, rows, units

TRAIN = ("porjai", "cv_train", "cv_other", "fleurs_train")
START, END = 512, 513  # behind the pieces: the beginning and the end of a sentence
BITS = 10


def on_the_board():
    """weight and bonus that the firmware uses"""
    with open(f"{C_CODE}/stt.h", encoding="utf8") as f:
        header = f.read()
    return [float(re.search(rf"#define {name} ([\d.]+)f", header)[1]) for name in ("STT_WEIGHT", "STT_BONUS")]


# ---- counting


def last(k):
    """a mask for the last k pieces of a sequence"""
    return np.uint64((1 << BITS * k) - 1)


def count(sentences, order):
    """sentences: arrays of pieces  -> {k: (all sequences of k pieces, how often each occurs)}"""
    lengths = np.array([len(pieces) + 2 for pieces in sentences])
    begins = np.concatenate([[0], np.cumsum(lengths)])
    row = np.empty(begins[-1], np.uint64)  # all sentences, one behind the other
    inside = np.ones(len(row), bool)
    inside[begins[:-1]] = inside[begins[1:] - 1] = False
    row[begins[:-1]] = START
    row[begins[1:] - 1] = END
    row[inside] = np.concatenate(sentences)
    place = np.arange(len(row)) - np.repeat(begins[:-1], lengths)  # in its sentence
    out, sequence = {}, row.copy()
    for k in range(1, order + 1):
        if k > 1:  # the piece k - 1 places earlier goes on top
            earlier = np.concatenate([np.zeros(k - 1, np.uint64), row[: -(k - 1)]])
            sequence = earlier << np.uint64(BITS * (k - 1)) | sequence
        out[k] = np.unique(sequence[place >= k - 1], return_counts=True)
    return out


class Model:
    """Kneser-Ney from the counts of several texts, each with its weight. For every k: the sequences of k
    pieces, sorted (keys), how often each text has them (counts), and where their first k - 1 pieces (context)
    and their last k - 1 pieces (shorter) stand among the sequences of k - 1 pieces"""

    def __init__(self, counts, weights, order, entries):
        self.order, self.weights = order, np.array(weights, np.float32)[:, None]
        self.keys, self.counts, self.context, self.shorter = {}, {}, {}, {}
        for k in range(1, order + 1):
            self.keys[k] = np.unique(np.concatenate([text[k][0] for text in counts]))
            self.counts[k] = np.zeros((len(counts), len(self.keys[k])), np.float32)
            for row, text in zip(self.counts[k], counts):
                row[np.searchsorted(self.keys[k], text[k][0])] = text[k][1]
            if k > 1:
                self.context[k] = np.searchsorted(self.keys[k - 1], self.keys[k] >> np.uint64(BITS))
                self.shorter[k] = np.searchsorted(self.keys[k - 1], self.keys[k] & last(k - 1))
        self.start = int(np.searchsorted(self.keys[1], np.uint64(START)))
        self.counts[1][:, self.start] = 0  # nobody says the beginning
        self.choose(entries)
        # {k: (sequences that stay, their probability, what a longer sequence pays that falls back on them)}
        self.table = {}
        self.estimate()

    def choose(self, entries):
        """Which sequences stay (keep)? Those whose loss would cost the most: count * log of what they say over
        what the shorter sequence says. The contexts of a sequence that stays have to stay, too"""
        count = {k: (self.weights * c).sum(0) for k, c in self.counts.items()}
        total = {k: np.bincount(self.context[k], count[k], len(self.keys[k - 1])) for k in self.context}
        cost = {}
        for k in self.context:
            of_shorter = count[1].sum() if k == 2 else total[k - 1][self.context[k - 1][self.shorter[k]]]
            discount = 0.6 * (self.weights * (self.counts[k] > 0)).sum(0)
            said = (count[k] - discount) / total[k][self.context[k]]
            cost[k] = count[k] * np.log(said / (count[k - 1][self.shorter[k]] / of_shorter))
        self.keep = {}

        def stay(least):
            """keeps what costs more than that  -> how many"""
            needed, n = np.zeros(0, np.int64), 0
            for k in range(self.order, 1, -1):
                self.keep[k] = cost[k] > least
                self.keep[k][needed] = True
                n += int(self.keep[k].sum())
                needed = np.unique(self.context[k][self.keep[k]])
            return n

        low, high = -5.0, 15.0
        for _ in range(24):
            middle = (low + high) / 2
            low, high = (low, middle) if stay(np.exp(middle)) <= entries else (middle, high)
        stay(np.exp(high))
        self.keep[1] = np.ones(len(self.keys[1]), bool)

    def kneser_ney_counts(self):
        """In how many different places does a sequence occur? A shorter sequence counts 1 for every longer one
        that stays, and the whole count of one that goes, for which it speaks from now on (Siivola and others,
        2007)"""
        counts = {self.order: self.counts[self.order].astype(np.float64)}
        for k in range(self.order, 1, -1):
            n = len(self.keys[k - 1])
            shorter, keep = self.shorter[k], self.keep[k]
            counts[k - 1] = np.stack([np.bincount(shorter, np.where(keep, c > 0, c), n) for c in counts[k]])
            first = self.keys[k - 1] >> np.uint64(BITS * (k - 2)) == START  # nothing can stand before the beginning
            counts[k - 1][:, first] = self.counts[k - 1][:, first]
        return counts

    @staticmethod
    def discounted(counts):
        """What is left of the counts after each has given something away to sequences that were never seen: a
        count of 1, of 2, and of 3 or more its own share, which every text decides by how many sequences it has
        once, twice, ... (Chen and Goodman)"""
        out = np.empty_like(counts)
        for row, c in zip(out, counts):
            n = [(np.abs(c - j) < 0.5).sum() for j in (1, 2, 3, 4)]
            y = n[0] / max(n[0] + 2 * n[1], 1)
            shares = [min(max(j - (j + 1) * y * n[j] / max(n[j - 1], 1), 0.2), j - 0.2) for j in (1, 2, 3)]
            row[:] = c - np.array([0, *shares])[np.minimum(np.ceil(c), 3).astype(np.int64)]
        return out

    def estimate(self):
        counts = self.kneser_ney_counts()
        for k in range(1, self.order + 1):
            c, keep, sequences = counts[k], self.keep[k], self.keys[k][self.keep[k]]
            sure = (self.weights * self.discounted(c)).sum(0).clip(0) * keep
            context = self.context[k] if k > 1 else np.zeros(len(sure), np.int64)
            n = len(self.keys[k - 1]) if k > 1 else 1
            total = np.maximum(np.bincount(context, (self.weights * c).sum(0), n), 1e-9)
            left = 1 - np.bincount(context, sure, n) / total  # for what has not been seen in this context
            shorter = self.probability(sequences & last(k - 1), k - 1)
            chance = sure[keep] / total[context[keep]] + left[context[keep]] * shorter
            self.table[k] = sequences, chance, np.ones(len(sequences))
            if k > 1:
                goes_on = np.bincount(context[keep], minlength=n) > 0
                self.table[k - 1][2][:] = np.where(goes_on, left, 1)[self.keep[k - 1]]
            else:
                self.table[1][1][self.start] = 1e-7

    def probability(self, sequences, k):
        """of the last piece after the k - 1 others, from the tables so far"""
        if k == 0:
            return np.full(len(sequences), 1 / 513)
        known, chance, _ = self.table[k]
        at = np.searchsorted(known, sequences).clip(max=len(known) - 1)
        hit = known[at] == sequences
        out = np.empty(len(sequences))
        out[hit] = chance[at[hit]]
        if not hit.all():
            missing = sequences[~hit]
            chance = self.probability(missing & last(k - 1), k - 1)
            if k > 1:
                known, _, back_off = self.table[k - 1]
                context = missing >> np.uint64(BITS)
                at = np.searchsorted(known, context).clip(max=len(known) - 1)
                chance = chance * np.where(known[at] == context, back_off[at], 1)
            out[~hit] = chance
        return out


# ---- the file for the chip

LINE = 64  # bytes that the caches of the chips fetch in one go
LONG = 42  # a list of more entries gets a bit for every piece in front


def tree(levels):
    """levels: {k: (sequences of k pieces, sorted, what the last piece costs, the back-off)}, costs and back-offs in
    steps of 1/8  -> the file. All pieces that may follow a sequence are one list, and the lists of what follows
    them stand right behind it. beam.c says how lists look"""
    order, begin, follows, entries = max(levels), {}, {}, {}
    for k in range(1, order + 1):
        sequences, cost, back_off = levels[k]
        after = levels[k + 1][0] >> np.uint64(BITS) if k < order else sequences[:0]
        # the followers of sequence i stand from begin[i] to begin[i] + follows[i] among the sequences of one piece more
        begin[k], end = (np.searchsorted(after, sequences, side).tolist() for side in ("left", "right"))
        follows[k] = [b - a for a, b in zip(begin[k], end)]
        words = (sequences & last(1)).astype(np.int64) | cost.astype(np.int64) << 10 | back_off.astype(np.int64) << 17
        entries[k] = (words | (np.array(follows[k]) > 0) << 23).tolist()
    file, holes = bytearray(32 + 6 * (END + 1)), []

    def room(size):
        """a place for a list, all of it in one line if it can be: in a hole that is left not far away, or at the end"""
        for h, (at, free) in enumerate(holes):
            if size <= free:
                holes[h] = at + size, free - size
                return at
        at, free = len(file), -len(file) % LINE
        if free < min(size, LINE):
            holes.append((at, free))
            del holes[:-8]
            at += free
        file.extend(bytes(at - len(file) + size))
        return at

    def put(at, *numbers):
        for number in numbers:
            file[at : at + 3] = number.to_bytes(3, "little")
            at += 3

    def place(k, i, answer):
        """the list of what follows sequence i of k pieces, and behind it all that follows its entries. Where it
        lies gets written at `answer`"""
        some = range(begin[k][i], begin[k][i] + follows[k][i])
        words, more = [entries[k + 1][j] for j in some], [j for j in some if k + 1 < order and follows[k + 1][j]]
        if len(some) > LONG:
            at = len(file) + -(len(file) + 3 * len(more)) % LINE + 3 * len(more)
            kind, bits, ends, places = 3, 0, 0, 0
            for n, word in enumerate(words):
                piece, followed = word & 1023, word >> 23
                words[n] = word & ~1023 | followed * places
                places += followed
                if piece == END:
                    ends = word & ~1023 | 1  # not 0: it is there
                else:
                    bits |= 1 << piece
            words = [ends] + words[: bits.bit_count()]
            file.extend(bytes(at - len(file)) + bits.to_bytes(64, "little") + bytes(3 * len(words)))
            put(at + 64, *words)
            answers = [at - 3 * n - 3 for n in range(len(more))]
        else:
            kind = len(some) if len(some) < 3 else 0
            size = 3 * (len(some) + len(more)) + (not kind)
            at = room(size)
            if not kind:
                file[at] = len(some)
            put(at + (not kind), *words)
            answers = [at + size - 3 * (len(more) - n) for n in range(len(more))]
        put(answer, at | kind << 22)
        for j, a in zip(more, answers):
            place(k + 1, j, a)

    for i, piece in enumerate((levels[1][0]).tolist()):
        put(32 + 6 * piece, entries[1][i])
        if follows[1][i]:
            place(1, i, 35 + 6 * piece)
    file.extend(bytes(-len(file) % 4))
    file[:32] = np.array([0x334D4C54, len(file), order, START, END, 0, 0, 0], np.uint32).tobytes()
    if len(file) >= 1 << 22:
        raise ValueError(f"{len(file)} bytes: a place in the file has 22 bits. Take fewer --entries")
    return bytes(file)


def write(model, path):
    def steps(values, most):
        return np.clip(np.rint(-8 * np.log(values)), 0, most).astype(np.uint32)

    table = model.table
    file = tree({k: (sequences, steps(chance, 127), steps(rest, 63)) for k, (sequences, chance, rest) in table.items()})
    with open(path, "wb") as f:
        f.write(file)
    lengths = {k: len(sequences) for k, (sequences, _, _) in table.items()}
    print(f"{sum(lengths.values())} sequences {lengths}, {len(file)} bytes")


# ---- the search


@functools.cache
def beam():
    """beam.c as a library"""
    with tempfile.TemporaryDirectory() as folder:  # nobody needs the file once it is loaded
        library = f"{folder}/beam.so"
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", library, f"{C_CODE}/beam.c", "-lm"], check=True)
        lib, pointer, number = ctypes.CDLL(library), ctypes.c_void_p, ctypes.c_float
    lib.beam_new.restype = pointer
    lib.beam_new.argtypes = [pointer, ctypes.c_int, ctypes.c_int, number, number, pointer]
    lib.beam_step.argtypes = [pointer, pointer]
    lib.beam_text.argtypes = [pointer, pointer, ctypes.c_int, pointer]
    lib.lm_open.argtypes = [pointer, pointer, ctypes.c_size_t]
    lib.lm_score.argtypes = [pointer, ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
    lib.lm_score.restype = number
    return lib


class Decoder:
    """Turns the scores of a clip into word pieces. path: a language model, or None. weight: how much it counts,
    bonus: what every piece gets for it; without them the values of the firmware"""

    def __init__(self, path, weight=None, bonus=None):
        self.beam, self.model, usual = beam(), None, on_the_board()
        self.weight, self.bonus = usual[0] if weight is None else weight, usual[1] if bonus is None else bonus
        if self.weight < 0:
            raise ValueError(
                "the search leaves out what a language model can only make worse: the weight must not be below 0"
            )
        self.c = ctypes.CDLL(None)
        self.c.free.argtypes = [ctypes.c_void_p]
        self.malloc = ctypes.cast(self.c.malloc, ctypes.c_void_p)
        if path:
            self.file, self.model = np.fromfile(path, np.uint8), (ctypes.c_uint8 * 64)()
            if self.beam.lm_open(self.model, self.file.ctypes.data, len(self.file)) != 0:
                raise ValueError(f"{path}: not a language model that beam.c can read")

    def __call__(self, scores):
        """scores: log probabilities [frames, outputs], "nothing said" last"""
        scores = np.ascontiguousarray(scores, np.float32)
        frames, outputs = scores.shape
        search = self.beam.beam_new(self.model, outputs - 1, frames, self.weight, self.bonus, self.malloc)
        for t in range(frames):
            self.beam.beam_step(search, scores.ctypes.data + t * scores.strides[0])
        pieces = np.zeros(1000, np.uint16)
        n = self.beam.beam_text(search, pieces.ctypes.data, len(pieces), None)
        self.c.free(search)
        return pieces[:n].tolist()

    def log_probability(self, before, piece):
        """of a piece after the pieces before it"""
        context = sum(p << BITS * k for k, p in enumerate(reversed(before)))
        return self.beam.lm_score(self.model, context, len(before), piece)


# ---- the three commands


def sentences(name):
    """of the sets that the network learns from ("train"), of some sets (names joined by +), or the lines of a
    file that texts.py has written"""
    names = TRAIN if name == "train" else name.split("+")
    if name == "train" or all(os.path.exists(f"{DATA}/{n}.json") for n in names):
        return {row[2] for n in names for row in rows(n)}
    with open(name, encoding="utf8") as f:
        return {line.rstrip("\n") for line in f}


def count_text(name, weight, seen, order):
    """-> count() of the sentences that have not been seen before, the first of them as pieces"""
    new = sorted(sentences(name) - seen)
    seen.update(new)
    ids = [np.array(i, np.uint64) for i in units()[0].encode(new, num_threads=12) if i]
    counts = count(ids, order)
    lengths = {k: len(found[0]) for k, found in counts.items()}
    print(
        f"{name}: {len(new)} sentences, {sum(map(len, ids))} pieces, weight {weight}, sequences {lengths}", flush=True
    )
    return counts, ids[:100000]


def build(a):
    texts = [(name, float(weight)) for name, _, weight in (text.rpartition(":") for text in a.text)]
    seen = exam_sentences() | {""}
    counts, samples = zip(*[count_text(name, weight, seen, a.order) for name, weight in texts])
    del seen  # gigabytes
    write(Model(counts, [weight for _, weight in texts], a.order, a.entries), a.file)
    check(Decoder(a.file), samples, a.order)


def check(model, samples, order):
    """Do the probabilities in the file, in steps of 1/8, still add up to one? And between how many pieces does the
    model hesitate in the dev sets (perplexity)?"""
    rng, off = np.random.default_rng(1), []
    for ids in samples:
        for i in rng.permutation(len(ids))[:100]:
            before = [START, *map(int, ids[i][: rng.integers(0, len(ids[i]) + 1)])][-(order - 1) :]
            off.append(abs(sum(np.exp(model.log_probability(before, piece)) for piece in range(END + 1)) - 1))
    print(f"sum of the probabilities: 1 within {np.median(off):.3f} (middle), {np.max(off):.3f} (worst)")
    for name in ("cv_dev", "fleurs_dev"):
        if os.path.exists(f"{DATA}/{name}.json"):
            texts = units()[0].encode([row[2] for row in rows(name)][:400])
            texts = [[START, *ids, END] for ids in texts]
            chances = [
                model.log_probability(t[max(0, j - order + 1) : j], t[j]) for t in texts for j in range(1, len(t))
            ]
            print(f"perplexity {name}: {np.exp(-np.mean(chances)):.2f}")


def scores(a):
    where = device()
    net, mel, out = load(a.file, where), load_mel(where), {}
    for part in a.sets:
        name, _, clips = part.partition(":")
        clip_set = Set(name)
        numbers = np.random.default_rng(7).permutation(len(clip_set.n))[: int(clips) if clips else None]
        for i, y in listen(net, mel, clip_set, numbers.tolist()):
            out[f"{name}/{i}"] = y.astype(np.float16)
        print(name, len(numbers), flush=True)
    np.savez(a.out, **out)


def test(a):
    file, clips = np.load(a.scores), {}  # {set: {clip: scores}}
    for name in file.files:
        clips.setdefault(name.split("/")[0], {})[int(name.split("/")[1])] = file[name].astype(np.float32)
    pieces, texts = units()[0], {name: Set(name).text for name in clips}
    pool = concurrent.futures.ThreadPoolExecutor(12)

    def result(search, names=clips):
        """letters wrong per 100 in every set"""
        out = {}
        for name in names:
            found = pool.map(search, clips[name].values())
            out[name] = round(wrong(texts[name], {i: pieces.decode(ids) for i, ids in zip(clips[name], found)}), 2)
        return out

    print("plain", result(greedy), flush=True)
    print("search without language model", result(Decoder(None, 0, 0)), flush=True)
    model = Decoder(a.file, a.weight, a.bonus)
    if a.tune:
        dev, sums = [name for name in clips if "dev" in name], {}
        for weight in (0.4, 0.5, 0.6, 0.7, 0.8):
            for bonus in (1.2, 1.8, 2.4, 3):
                sums[weight, bonus] = round(sum(result(Decoder(a.file, weight, bonus), dev).values()), 2)
        print("sums over the dev sets", sums)
        model = Decoder(a.file, *min(sums, key=sums.get))
    print("with language model, weight and bonus", (model.weight, model.bonus), result(model))
    name = "fleurs_dev" if "fleurs_dev" in clips else next(iter(clips))
    for i in list(clips[name])[-3:]:
        y = clips[name][i]
        print(f"  said  {texts[name][i]}\n  plain {pieces.decode(greedy(y))}\n  model {pieces.decode(model(y))}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(required=True)
    c = commands.add_parser("build")
    c.add_argument("file", help="the language model to write")
    c.add_argument(
        "--text", nargs="+", default=["train:1"], help='texts with their weights: "train", SET+SET or a file'
    )
    c.add_argument("--entries", type=int, default=850000, help="sequences that stay; one takes 4.5 bytes")
    c.add_argument("--order", type=int, default=5, help="pieces in the longest sequence")
    c.set_defaults(do=build)
    c = commands.add_parser("scores")
    c.add_argument("file", help="a network: best.pt or final.pt")
    c.add_argument("out", help="the scores, .npz")
    usual = ["cv_dev:1000", "fleurs_dev", "cv_test:3000", "fleurs_test"]
    c.add_argument("sets", nargs="*", default=usual, help="SET or SET:how many clips")
    c.set_defaults(do=scores)
    c = commands.add_parser("test")
    c.add_argument("file", help="a language model")
    c.add_argument("scores", help="from lm.py scores")
    c.add_argument("--weight", type=float, help="how much the language model counts; default: as on the board")
    c.add_argument("--bonus", type=float, help="what every piece gets back for it; default: as on the board")
    c.add_argument("--tune", action="store_true", help="look for the best weight and bonus on the dev sets")
    c.set_defaults(do=test)
    a = p.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
