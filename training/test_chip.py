"""Does chip.py compute what the chip computes? PyTorch and MMRT's C code must find the same numbers, bit by bit.

test_chip.py [sound.wav ...]      16 kHz, mono; without a name the sentences in test/speech

It takes the English network, rounded to 8 and to 4 bits: only numbers count here, not the text. Then again in another
shape: longer frames sooner, short kernels, fewer layers and channels, blocks without their volume knob or their
shortcut.
"""

import glob
import os
import sys
import tempfile

import numpy as np
import soundfile
import torch

from chip import Chip, engine
from even import even
from net import Mel, english, sooner, tighter, volumes, without
from sets import ENGLISH, HERE, SR
from thin import thin


def compare(net, bits, files, clips, run):
    """-> how many numbers differ"""
    chip, different = Chip(net, bits=bits).eval(), 0

    def exact():
        chip.quant = False
        with torch.no_grad():
            scores = [chip(x, n)[0] for x, n in clips]
        chip.quant = True
        return scores

    before = exact()
    even(chip, clips)
    apart = max(float((x - y).abs().max()) for x, y in zip(exact(), before))
    print(f"without rounding the factors of even() move no score by more than {apart:.4f}")
    different += apart > 0.02
    chip.calibrate(clips)
    chip = Chip.load(chip.state_dict())  # as it comes back from a file
    with tempfile.TemporaryDirectory() as folder:
        path = f"{folder}/test.mmrt"
        print(f"{sum(shape.repeats for shape in net.plan)} convolutions, {bits} bits: {chip.write(path)} bytes")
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
    return different


def main():
    torch.backends.mkldnn.enabled = False  # this library gives up on our small layers on some ARM servers
    files = sys.argv[1:] or sorted(glob.glob(f"{HERE}/../test/speech/*.wav"))
    net, weights, _ = english(ENGLISH)
    mel, run, clips = Mel(weights), engine(), []
    for file in files:
        x, rate = soundfile.read(file, dtype="int16")
        assert rate == SR and x.ndim == 1, f"{file}: 16 kHz, mono"
        frames = len(x) // SR * 100 + len(x) % SR // 160 + 1
        x = np.pad(x, (0, frames * 160 - len(x)))
        clips.append(mel(torch.from_numpy(x)[None], torch.tensor([len(x)]), frames))
    quick = sooner(net, [2, -2, 1, 1, 1, 1, 1, 2] + [1] * 15)
    quick = tighter(quick, [min(shape.kernel, 13) for shape in quick.plan])
    gone = {3: (0, 2), 4: ("knob",), 5: ("shortcut", 1), 9: (0, 1, 2, 3), 10: ("knob", "shortcut", 1), 12: ("knob", 2)}
    quick = without(quick, gone, volumes(quick, clips)).eval()
    quick = thin(quick, clips, {0: 224, 1: 192, 3: 128, 6: 96, 9: 64, 13: 160, 21: 240})
    different = sum(compare(shape, bits, files, clips, run) for shape in (net, quick) for bits in (8, 4))
    sys.exit(different > 0)


if __name__ == "__main__":
    main()
