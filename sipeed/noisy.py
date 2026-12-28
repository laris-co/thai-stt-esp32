#!/usr/bin/env python3
"""The sentences of ../test/speech in more and more noise, for both simulators: how many letters are wrong, against what was really said.

  noisy.py make FRAMES          build/ai/noisy-FRAMES: input for every sentence that fits, clean and with 20 to 0 dB, three noises each. Never used to measure steps:
                                sentences 4 and 5 are left out. For 501 frames sentence 3 is too long: two sentences remain
  noisy.py kpu FRAMES NAME      the same through ../k230/kpu/build/NAME.kmodel in the simulator of the K230: build/ai/kpu-FRAMES-NAME
  noisy.py count FOLDER ...     after that, or after tpu/noisy.sh or npu/run.sh"""
import multiprocessing
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "k230/kpu"))
import kpu  # noqa: E402

AI = pathlib.Path("/ai")
LEVELS = [(None, 0), *((below, seed) for below in (20, 15, 10, 5, 0) for seed in (1, 2, 3))]
TODO = {f"{i}-{'clean' if below is None else below}-{seed}": (i, below, seed) for i in (1, 2, 3) for below, seed in LEVELS}


def ready(frames):
    for n, how in TODO.items():
        kpu.sentence(*how).tofile(kpu.OUT / f"n{n}.pcm")
    long = {n: x[0] for n, x in zip(TODO, kpu.engine([kpu.OUT / f"n{n}.pcm" for n in TODO]))}
    names = [n for n in TODO if long[n] <= frames]
    for n in names:
        kpu.filled(kpu.features(f"n{n}"), frames).tofile(kpu.OUT / f"n{n}-{frames}.feat")
    return names, long


def make(frames):
    folder = AI / f"noisy-{frames}"
    folder.mkdir(exist_ok=True)
    for n in ready(frames)[0]:
        x = kpu.given(kpu.filled(kpu.features(f"n{n}"), frames))
        np.savez(folder / f"{n}.npz", features=x), np.save(folder / f"{n}.npy", x)
    print(folder.name, len(list(folder.glob("*.npz"))), "inputs")


def through_kpu(frames, name):
    folder, names = AI / f"kpu-{frames}-{name}", ready(frames)[0]
    folder.mkdir(exist_ok=True)
    with multiprocessing.get_context("spawn").Pool(kpu.AT_ONCE) as pool:
        for n, y in zip(names, pool.imap(kpu.simulate, [(name, f"n{n}-{frames}") for n in names], 1)):
            np.save(folder / f"noisy-{n}.npy", y.T.astype(np.float32))
    print(folder.name, len(names))


def count(folders):
    frames = int(folders[0].split("-")[1])
    names, long = ready(frames)
    real = {i: (kpu.ROOT / f"test/speech/{i}.txt").read_text().strip().replace(" ", "") for i in (1, 2, 3)}
    kpu.engine([kpu.OUT / f"n{n}-{frames}.feat" for n in names])
    cut = {n: kpu.out_frames(long[n]) for n in names}
    float_ = kpu.in_floating_point()
    ways = {"the engine": {n: kpu.scores(f"n{n}-{frames}")[: cut[n]] for n in names},
            "floating point": {n: float_(kpu.filled(kpu.features(f"n{n}"), frames))[: cut[n]] for n in names}}
    for f in folders:
        ways[f] = {n: np.load(AI / f / f"noisy-{n}.npy").reshape(513, -1).T[: cut[n]] for n in names}
    said = {w: [t for t, _ in kpu.texts([(f"n{n}-w", y[n]) for n in names])] for w, y in ways.items()}
    letters = sum(len(real[TODO[n][0]]) for n in names)
    print(f"{len(names)} recordings, {letters} letters\n{'':18}{'wrong letters':>15}{'of 100':>9}{'texts as the engine':>22}{'nearer / further':>19}{'mean gap of scores':>21}")
    wrong = {w: np.array([kpu.edits(real[TODO[n][0]], t.replace(' ', '')) for n, t in zip(names, x)]) for w, x in said.items()}
    lo, hi = -128 * kpu.step(), 127 * kpu.step()
    for w, k in wrong.items():
        same = sum(a == b for a, b in zip(said[w], said["the engine"]))
        gap = np.mean([np.abs(np.clip(ways[w][n], lo, hi) - ways["the engine"][n]).mean() for n in names])
        better, worse = (k < wrong["the engine"]).sum(), (k > wrong["the engine"]).sum()
        print(f"{w:18}{k.sum():15}{100 * k.sum() / letters:9.1f}{f'{same} of {len(names)}':>22}{f'{better} / {worse}':>19}{gap:21.2f}")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what == "make":
        make(int(rest[0]))
    elif what == "kpu":
        through_kpu(int(rest[0]), rest[1])
    else:
        count(rest)
