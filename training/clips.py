"""Clips of a prepared set as sound files, to listen to them or to give them to tools/pc.py.

clips.py SET[:NUMBER] ... FOLDER     ten random clips of a set, or the one with this number: x.wav and x.txt
"""

import os
import sys

import numpy as np
import soundfile

from sets import SR, Set


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    *wanted, folder = sys.argv[1:]
    os.makedirs(folder, exist_ok=True)
    for part in wanted:
        name, _, number = part.partition(":")
        clips = Set(name)
        for i in [int(number)] if number else np.random.default_rng().permutation(len(clips.n))[:10].tolist():
            path = f"{folder}/{name}-{i}"
            soundfile.write(f"{path}.wav", clips.wav(i), SR, subtype="PCM_16")
            with open(f"{path}.txt", "w", encoding="utf8") as f:
                f.write(clips.text[i] + "\n")
            print(f"{path}.wav {clips.n[i] / SR:.1f} s: {clips.text[i]}")


if __name__ == "__main__":
    main()
