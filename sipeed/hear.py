#!/usr/bin/env python3
"""What the simulators of the two AI units heard, against the boards' engine for the same input. After tpu/tpu.sh or npu/npu.sh; ./hear.sh runs it.

  hear.py FOLDER ...      folders of build/ai: tpu-501-BF16, tpu-501-INT8, npu-501-U8, npu-501-U16"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "k230/kpu"))
import kpu  # noqa: E402

AI = pathlib.Path("/ai")


def said(folder, name, frames):
    """scores [frames out][513] of one recording"""
    n = kpu.out_frames(frames) * 513
    if folder.name.startswith("tpu"):
        z = np.load(folder / f"said-{name}.npz")
        y = [z[k] for k in z.files if k == "scores_Conv_f32" and z[k].size == n]  # the layer before it is in there, too
    else:
        y = [np.fromfile(f, np.float32) for f in (folder / "said" / name).glob("*.bin") if f.stat().st_size == 4 * n]
    assert len(y) == 1, f"{folder.name}, {name}: {len(y)} outputs of the right size"
    return y[0].astype(np.float32).reshape(513, -1).T      # the network gives [1, 513, 1, frames]


for folder in (AI / a for a in sys.argv[1:]):
    frames = int(folder.name.split("-")[1])
    names = [n for n in kpu.BOARDS if (AI / f"try-{frames}/{n}.npy").exists()]
    for n in names:
        kpu.filled(kpu.features(n), frames).tofile(kpu.OUT / f"{n}-{frames}.feat")
    kpu.engine([kpu.OUT / f"{n}-{frames}.feat" for n in names])
    rows = []
    for n in names:
        t = kpu.out_frames(len(kpu.features(n)))
        rows.append((f"{n}-{folder.name}", said(folder, n, frames)[:t], kpu.scores(f"{n}-{frames}")[:t]))
    print(f"\n{folder.name}:")
    kpu.against(rows)
