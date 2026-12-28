#!/usr/bin/env python3
"""What the compilers of the two AI units get: the network as ONNX for 5.01 s and 10.31 s of sound, sounds to measure its numbers with, and sounds to try it on.
Into build/ai. Runs in the image of ../k230/kpu, after `./nncase.sh ./kpu.py engine` there: prepare.sh does both.

  tNNN.onnx         [1, 80, 1, NNN] in, floating point
  measure-NNN/      features as .npz (TPU-MLIR) and .npy (Pulsar2): sentences 4 and 5 of ../test/speech, without and with noise
  try-NNN/          the five recordings of ../bench, those that fit. The two groups share no sentence"""
import pathlib
import sys

import numpy as np
import onnx

HERE = pathlib.Path(__file__).resolve().parent
KPU, OUT = HERE.parent / "k230/kpu", pathlib.Path("/out")
sys.path.insert(0, str(KPU))
import kpu  # noqa: E402
import to_onnx  # noqa: E402

for frames in 501, 1031:
    onnx.save(to_onnx.convert(kpu.MODEL[0], frames)[0], OUT / f"t{frames}.onnx")
    for group, names in ("measure", kpu.MEASURE), ("try", kpu.BOARDS):
        folder = OUT / f"{group}-{frames}"
        folder.mkdir(exist_ok=True)
        for name in names:
            f = kpu.features(name)
            if len(f) <= frames:
                x = kpu.given(kpu.filled(f, frames))
                np.savez(folder / f"{name}.npz", features=x), np.save(folder / f"{name}.npy", x)
                print(folder.name, name, len(f), "frames", x.shape, f"{x.min()} to {x.max()}")
