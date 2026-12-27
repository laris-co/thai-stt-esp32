"""What does a network write when nobody speaks?

silence.py runs/NAME/final.pt [CLIPS] [--lm FILE.lm]

The first 4 s of random noises: sounds of AudioSet (some with voices in them) and music, as loud as they are and 40 dB
softer. Then digital silence.
"""

import argparse
import types

import numpy as np

from hear import device, greedy, load, load_mel, read
from lm import Decoder
from sets import DATA, SR, rows

LENGTH = 4 * SR


def at_loudness(sounds, loudness):
    """as something that read() takes"""
    return types.SimpleNamespace(n=np.full(len(sounds), LENGTH), wav=lambda i: (sounds[i] * loudness).astype(np.int16))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("network", help="best.pt or final.pt")
    p.add_argument("clips", type=int, nargs="?", default=300, help="half of them sounds, half of them music")
    p.add_argument("--lm", help="a language model")
    a = p.parse_args()
    where = device()
    net, mel, search = load(a.network, where), load_mel(where), Decoder(a.lm) if a.lm else greedy
    pcm, rng = np.memmap(f"{DATA}/noise.pcm", np.int16, "r"), np.random.default_rng(3)
    for kind in ("AudioSet", "FMA", "digital silence"):
        begins = [at for at, n, source in rows("noise") if source == kind and n >= LENGTH]
        sounds = [pcm[begins[i] : begins[i] + LENGTH] for i in rng.permutation(len(begins))[: a.clips // 2]]
        if kind == "digital silence":
            sounds = [np.zeros(LENGTH, np.int16)]
        for loudness in (1, 0.01) if sounds else ():
            texts = read(net, mel, at_loudness(sounds, loudness), range(len(sounds)), search).values()
            letters = np.array([len(text) for text in texts])
            some, more = (f"{100 * (letters > least).mean():.0f}% with" for least in (0, 3))
            print(
                f"{kind} x{loudness}: {len(texts)} clips, {some} text, {more} more than 3 letters,",
                f"{letters.mean():.1f} letters on average; e.g.",
                [text[:20] for text in texts if text][:5],
                flush=True,
            )


if __name__ == "__main__":
    main()
