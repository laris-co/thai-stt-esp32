"""How much worse does it get in a real room?

noisy.py runs/NAME/final.pt SET[:CLIPS] ... [--lm FILE.lm]

The same clips again: in a room (echoes that were measured in real rooms), with noise 20, 10 and 5 dB below the voice,
and with both. Noises and rooms are those of the training. Loudness counts from 300 to 4000 Hz only: a hum below the
voice would otherwise set the level.
"""

import argparse

import numpy as np

from hear import device, greedy, load, load_mel, read, wrong
from lm import Decoder
from sets import DATA, Set, rows
from train import echo, voice_band

PLACES = {  # with echo?  noise: so many dB below the voice
    "as recorded": (False, None),
    "in a room": (True, None),
    "noise 20 dB": (False, 20),
    "noise 10 dB": (False, 10),
    "noise 5 dB": (False, 5),
    "room and 10 dB": (True, 10),
}


class There:
    """a set as it would sound in such a place; the same clip always gets the same room and the same noise"""

    def __init__(self, clips, with_echo, below):
        self.clips, self.n, self.with_echo, self.below = clips, clips.n, with_echo, below
        self.noises, self.pcm = rows("noise"), np.memmap(f"{DATA}/noise.pcm", np.int16, "r")
        self.rooms = [room.astype(np.float32) for room in np.load(f"{DATA}/rir.npz").values()]

    def wav(self, i):
        x, rng = self.clips.wav(i).astype(np.float32), np.random.default_rng(i)
        if self.with_echo:
            y = echo(x, self.rooms[rng.integers(len(self.rooms))])
            x = (y * level(x) / level(y)).astype(np.float32)
        if self.below is not None:
            at, length, _ = self.noises[rng.integers(len(self.noises))]
            noise = np.resize(self.pcm[at : at + length], len(x)).astype(np.float32)
            x = x + noise * level(x) / level(noise) * 10 ** (-self.below / 20)
        return np.clip(np.rint(x), -32768, 32767).astype(np.int16)


def level(x):
    return np.sqrt((voice_band(x) ** 2).sum()) / len(x) + 1e-6


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("network", help="best.pt or final.pt")
    p.add_argument("sets", nargs="+", help="SET or SET:how many clips")
    p.add_argument("--lm", help="a language model")
    a = p.parse_args()
    where = device()
    net, mel, search = load(a.network, where), load_mel(where), Decoder(a.lm) if a.lm else greedy
    for part in a.sets:
        name, _, count = part.partition(":")
        clips = Set(name)
        numbers = np.random.default_rng(7).permutation(len(clips.n))[: int(count) if count else None].tolist()
        result = {}
        for place, how in PLACES.items():
            result[place] = round(wrong(clips.text, read(net, mel, There(clips, *how), numbers, search)), 2)
        print(name, len(numbers), result, flush=True)


if __name__ == "__main__":
    main()
