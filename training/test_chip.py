"""Does chip.py compute what the chip computes? PyTorch and MMRT's C code must find the same numbers, bit by bit.

test_chip.py [sound.wav ...]      16 kHz, mono; without a name the sentences in test/speech

It takes the English network, rounded to 8 and to 4 bits: only numbers count here, not the text.
"""

import glob
import os
import sys
import tempfile

import numpy as np
import soundfile
import torch

from chip import Chip, engine
from net import Mel, english
from sets import ENGLISH, HERE, SR


def main():
    files = sys.argv[1:] or sorted(glob.glob(f"{HERE}/../test/speech/*.wav"))
    net, weights, _ = english(ENGLISH)
    mel, run, clips = Mel(weights), engine(), []
    for file in files:
        x, rate = soundfile.read(file, dtype="int16")
        assert rate == SR and x.ndim == 1, f"{file}: 16 kHz, mono"
        frames = len(x) // SR * 100 + len(x) % SR // 160 + 1
        x = np.pad(x, (0, frames * 160 - len(x)))
        clips.append(mel(torch.from_numpy(x)[None], torch.tensor([len(x)]), frames))
    different = 0
    for bits in (8, 4):
        chip = Chip(net, bits=bits).eval()
        chip.calibrate(clips)
        chip = Chip.load(chip.state_dict())  # as it comes back from a file
        with tempfile.TemporaryDirectory() as folder:
            path = f"{folder}/test.mmrt"
            print(f"{bits} bits: {chip.write(path)} bytes")
            for file, (x, n) in zip(files, clips):
                with torch.no_grad():
                    ours = (chip(x, n)[0][0].T * 2.0 ** -chip.e["y"]).round().numpy().astype(np.int32)
                features = np.clip(np.floor(x[0].T.numpy() * 2.0 ** -chip.e["in"] + 0.5), -128, 127).astype(np.int8)
                for reference in (True, False):
                    theirs = run(path, features, reference)
                    wrong = int((ours != theirs).sum())
                    kind = "reference" if reference else "fast     "
                    print(f"  {os.path.basename(file)}, {kind} C code: {theirs.size} scores, {wrong} differ")
                    different += wrong
    sys.exit(different > 0)


if __name__ == "__main__":
    main()
