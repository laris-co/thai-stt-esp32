"""Speech sets as the training wants them: 16 kHz, 16 bit, clips of 0.6 to 20 s with clean Thai labels.

prep.py fleurs porjai cv22 noise nothing     what fetch.sh has brought, one or several of them; "nothing" needs "noise"
prep.py own NAME FOLDER                      your own recordings: x.wav, .flac or .mp3 with what is said in x.txt
prep.py room NAME FOLDER                     your own recordings in which nobody speaks, of any length

Every set becomes data/NAME.pcm and data/NAME.json, see sets.py. $W processes work at the same time; 12 without it.
"""

import collections
import csv
import glob
import io
import json
import multiprocessing
import os
import sys
import tarfile
import types
import zipfile

import numpy as np
import soundfile
import soxr

from sets import CORPORA, DATA, ENGLISH, SR, rows
from thai_text import OK, clean, clean_words

SHORTEST, LONGEST = 0.6, 20.0  # seconds
FASTEST = 22.0  # characters a second: more than anybody speaks, so the text does not belong to the sound


def sound(data):
    """the bytes of a sound file  -> samples between -1 and 1, mono, 16 kHz"""
    x, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
    x = x.mean(1)
    return x if rate == SR else soxr.resample(x, rate, SR)


def pcm(data):
    """the bytes of a sound file  -> 16 bit samples"""
    return (np.clip(sound(data), -1, 1) * 32767).astype(np.int16)


def fault(n, label):
    """why a clip of n samples with this label is of no use for a training, or None"""
    seconds = n / SR
    if not SHORTEST <= seconds <= LONGEST:
        return "length"
    if not label:
        return "no text"
    if not OK.match(label):
        return "other letters"
    if len(label) / seconds > FASTEST:
        return "too fast"
    return None


class Writer:
    """data/NAME.pcm and data/NAME.json, clip after clip. They get their names at the end, when they are
    complete"""

    def __init__(self, name):
        self.name, self.rows, self.samples, self.dropped = name, [], 0, collections.Counter()
        self.path = f"{DATA}/{name}"
        self.file = open(f"{self.path}.pcm.new", "wb")

    def add(self, x, *labels):
        self.file.write(x.tobytes())
        self.rows.append([self.samples, len(x), *labels])
        self.samples += len(x)

    def add_checked(self, x, label):
        why = fault(len(x), label)
        if why:
            self.dropped[why] += 1
        else:
            self.add(x, label)

    def close(self, say=True):
        self.file.close()
        with open(f"{self.path}.json.new", "w", encoding="utf8") as f:
            json.dump(self.rows, f, ensure_ascii=False)
        os.replace(f"{self.path}.pcm.new", f"{self.path}.pcm")
        os.replace(f"{self.path}.json.new", f"{self.path}.json")
        if say:
            hours = self.samples / SR / 3600
            print(f"{self.name}: {len(self.rows)} clips, {hours:.2f} h, dropped {dict(self.dropped)}", flush=True)


# ---- big sets: many processes, a part of the set each


def write_part(name, part, clips):
    """clips give (bytes of a sound file, label)"""
    out = Writer(f"{name}.{part}")
    for data, label in clips:
        try:
            x = pcm(data)
        except soundfile.SoundFileError:
            out.dropped["unreadable"] += 1
            continue
        out.add_checked(x, label)
    out.close(say=False)
    return part, out.dropped


def join(name, parts):
    """puts the parts together, in their order  -> how many clips there were, with the dropped ones"""
    out = Writer(name)
    for part, dropped in parts:
        path = f"{DATA}/{name}.{part}"
        out.rows += [[out.samples + offset, n, label] for offset, n, label in rows(f"{name}.{part}")]
        with open(path + ".pcm", "rb") as f:
            while some := f.read(1 << 25):
                out.file.write(some)
            out.samples += f.tell() // 2
        out.dropped.update(dropped)
        os.remove(path + ".pcm")
        os.remove(path + ".json")
    out.close()
    return len(out.rows) + sum(out.dropped.values())


def porjai_part(path):
    import pyarrow.parquet

    def clips():
        for batch in pyarrow.parquet.ParquetFile(path).iter_batches(batch_size=200, columns=["audio", "sentence"]):
            for row in batch.to_pylist():
                yield row["audio"]["bytes"], clean_words(row["sentence"].split())

    return write_part("porjai", os.path.basename(path).split("-")[1], clips())


def porjai(pool):
    """Porjai, Central Thai"""
    files = sorted(glob.glob(f"{CORPORA}/porjai/data/*.parquet"))
    assert files, "first: fetch.sh porjai"
    if len(files) < 16:
        print(f"porjai: only {len(files)} of 16 files are there")
    join("porjai", pool.map(porjai_part, files, chunksize=1))


def common_voice_part(job):
    path, name, texts_file = job
    with open(texts_file, encoding="utf8") as f:
        texts = json.load(f)

    def clips():
        with tarfile.open(path) as archive:
            for member in archive:
                text = texts.get(os.path.basename(member.name))
                if member.isfile() and text is not None:
                    yield archive.extractfile(member).read(), clean(text)

    return write_part(name, os.path.basename(path)[:-4], clips())


def cv22(pool):
    """Common Voice 22, Thai. The part "other" (nobody has checked these clips yet) also has speakers and
    sentences of the test parts: such clips stay out of the training"""
    csv.field_size_limit(1 << 30)
    clips = {}
    for part in ("test", "dev", "train", "other"):
        with open(f"{CORPORA}/cv22/transcript/th/{part}.tsv", encoding="utf8") as f:
            clips[part] = [
                (row["path"], row["client_id"], row["sentence"])
                for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            ]
    speakers = {speaker for _, speaker, _ in clips["test"] + clips["dev"]}
    sentences = {clean(text) for _, _, text in clips["test"] + clips["dev"]}
    for part, all_clips in clips.items():
        texts = {
            path: text
            for path, speaker, text in all_clips
            if part in ("test", "dev") or (speaker not in speakers and clean(text) not in sentences)
        }
        texts_file = f"{DATA}/cv_{part}.texts"
        with open(texts_file, "w", encoding="utf8") as f:
            json.dump(texts, f, ensure_ascii=False)
        files = sorted(glob.glob(f"{CORPORA}/cv22/audio/th/{part}/*.tar"))
        jobs = [(path, f"cv_{part}", texts_file) for path in files]
        found = join(f"cv_{part}", pool.map(common_voice_part, jobs, chunksize=1))
        os.remove(texts_file)
        if found < len(texts):
            print(
                f"cv_{part}: {len(texts) - found} of {len(texts)} clips are missing. Has fetch.sh cv22 come to its end?"
            )


# ---- small sets


def shorten(x):
    """A clip a little longer than 20 s loses its end, from the quietest tenth of a second on. None: more than
    half a second would go"""
    if len(x) <= LONGEST * SR:
        return x
    window = x[8 * SR : 20 * SR].astype(np.float32).reshape(-1, SR // 10)
    end = 8 * SR + int((window**2).mean(1).argmin()) * (SR // 10) + SR // 20
    return x[:end] if len(x) - end <= SR // 2 else None


def fleurs(pool):
    """FLEURS, configuration th_th: sentences read aloud. The labels are made of the raw text, which still has
    its digits. Clips of more than 20 s stay out, also of the test sets: a board hears 10 s at most in one go"""
    folder = f"{CORPORA}/fleurs/data/th_th"
    for part in ("train", "dev", "test"):
        with open(f"{folder}/{part}.tsv", encoding="utf8", newline="") as f:
            texts = {row[1]: row[2] for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)}
        sounds = {}
        with tarfile.open(f"{folder}/audio/{part}.tar.gz") as archive:
            for member in archive:
                if member.isfile():
                    x = np.floor(sound(archive.extractfile(member).read()) * 32768 + 0.5)
                    sounds[os.path.basename(member.name)] = np.clip(x, -32768, 32767).astype(np.int16)
        out = Writer(f"fleurs_{part}")
        for file, text in texts.items():
            x = shorten(sounds[file])
            if x is None:
                out.dropped["longer than 20 s"] += 1
            elif part == "train":
                out.add_checked(x, clean(text))
            else:  # an exam is not sorted out any further
                out.add(x, clean(text), text)
        out.close()


def noise(pool):
    """Sounds and music that the training mixes into the speech, and the echoes of real rooms. The third field
    of a row says where the sound comes from. The order is that of the first training: it decides which noise
    meets which clip"""
    import pyarrow.parquet

    out = Writer("noise")
    audio = pyarrow.parquet.read_table(f"{CORPORA}/noises/data/bal_train/09.parquet", columns=["audio"])["audio"]
    sounds = (audio[i]["bytes"].as_py() for i in sorted(range(len(audio)), key=str))
    for x in pool.imap(pcm, sounds, chunksize=8):
        out.add(x, "AudioSet")
    with zipfile.ZipFile(f"{CORPORA}/noises/fma_xs.zip") as archive:
        tracks = sorted(name for name in archive.namelist() if name.endswith(".mp3"))
        for x in pool.imap(pcm, map(archive.read, tracks), chunksize=8):
            out.add(x, "FMA")
    out.close()
    files = sorted(glob.glob(f"{CORPORA}/rooms/16khz/*.wav"))
    rooms = [x for x in pool.imap(pcm, map(read_file, files), chunksize=8) if len(x) > 160]
    np.savez(f"{DATA}/rir.npz", **{str(i): x for i, x in enumerate(rooms)})
    print(f"rooms: {len(rooms)}")


def read_file(path):
    with open(path, "rb") as f:
        return f.read()


def cuts(n, rng):
    """(start, length) of pieces of 1.5 to 8 s, one behind the other"""
    at = 0
    while n - at > 1.5 * SR:
        length = min(int(rng.uniform(1.5, 8) * SR), n - at)
        yield at, length
        at += length


def nothing(pool):
    """Pieces of the noises in which nobody speaks, with an empty label: there the network learns to write
    nothing.

    Who says that nobody speaks? NVIDIA's English network, the one that the training begins with. It writes
    letters for Thai speech, too: 6 to 9 a second, and in 97 to 99 of 100 pieces of speech more than the 1.5
    that are allowed here. A Thai network that was trained without this set would be a worse judge: it sorts out
    just the noises in which it hears words, and those are the ones to learn from."""
    from hear import device, greedy, listen
    from net import Mel, english

    rng = np.random.default_rng(5)
    pieces = [[at + begin, length, ""] for at, n, _ in rows("noise") for begin, length in cuts(n, rng)]
    samples = np.memmap(f"{DATA}/noise.pcm", np.int16, "r")
    clips = types.SimpleNamespace(
        n=np.array([n for _, n, _ in pieces]), wav=lambda i: samples[pieces[i][0] : pieces[i][0] + pieces[i][1]]
    )
    net, weights, words = english(ENGLISH)
    where = device()
    keep = []
    for i, scores in listen(net.to(where), Mel(weights).to(where), clips, range(len(pieces)), seconds=300):
        text = "".join(words[k] for k in greedy(scores) if words[k][0] != "[")  # without [CLS] and [SEP]
        if sum(map(str.isalpha, text)) <= 1.5 * clips.n[i] / SR:
            keep.append(i)
    quiet = [pieces[i] for i in sorted(keep)]
    with open(f"{DATA}/nothing.json", "w") as f:
        json.dump(quiet, f)
    if not os.path.lexists(f"{DATA}/nothing.pcm"):
        os.symlink("noise.pcm", f"{DATA}/nothing.pcm")
    print(f"nothing: {len(quiet)} of {len(pieces)} pieces, {sum(n for _, n, _ in quiet) / SR / 3600:.2f} h")


# ---- your own recordings


def recordings(folder):
    files = [path for path in sorted(glob.glob(f"{folder}/*")) if path.lower().endswith((".wav", ".flac", ".mp3"))]
    if not files:
        sys.exit(f"{folder}: no .wav, .flac or .mp3 there")
    return files


def own(name, folder):
    """recordings with what is said in them"""
    files, out = recordings(folder), Writer(name)
    for path in files:
        with open(os.path.splitext(path)[0] + ".txt", encoding="utf8") as f:
            out.add_checked(pcm(read_file(path)), clean(f.read()))
    out.close()


def room(name, folder):
    """recordings in which nobody speaks, for train.py --room, and with an empty label also for --sets"""
    files, out, rng = recordings(folder), Writer(name), np.random.default_rng(5)
    for path in files:
        x = pcm(read_file(path))
        for begin, length in cuts(len(x), rng):
            out.add(x[begin : begin + length], "")
    out.close()


SETS = {"fleurs": fleurs, "porjai": porjai, "cv22": cv22, "noise": noise, "nothing": nothing}


def main():
    what = sys.argv[1:]
    os.makedirs(DATA, exist_ok=True)
    if len(what) == 3 and what[0] in ("own", "room"):
        (own if what[0] == "own" else room)(*what[1:])
    elif what and all(name in SETS for name in what):
        with multiprocessing.get_context("spawn").Pool(int(os.environ.get("W", 12))) as pool:
            for name in what:
                SETS[name](pool)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
