"""Makes a network that needs less time on the chips.

faster.py time NETWORK.pt ...                                       milliseconds for every block, on both chips
faster.py begin NAME --init WHOLE.pt                                the start of a quicker one: runs/NAME/start.pt
faster.py cut NAME --init NETWORK.pt --parent WHOLE.pt --until 0.5  fewer and fewer layers

begin: the whole network makes its frames twice as long in blocks 1, 7 and 14. When that happens sooner, all layers
behind have half as much to do; the kernels are converted. Then the kernels get shorter, and the layers and volume knobs
go that nobody misses much. All that the network has learned stays in the rest, but it hears worse until train.py has
taught it again, with the whole network as its teacher (--parent). Without other switches it gets the shape of our own
quick network.

cut: in every round each part that may go is left out once by itself: every convolution but the last one of its block,
every volume knob, every shortcut. Two things decide which ones go: how much worse the network gets by that (the CTC
loss of the exam, after the batch norms have got used to it), and how much time it saves on the chips. Then train.py
teaches the rest again. Every round leaves a network in runs/NAME-<thousandths of the time>/, so that afterwards
everybody can choose between faster and better. Switches that faster.py does not know go to train.py: --lr, ...
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch

from hear import device, load, load_mel
from net import PLAN, padded, settle, sooner, tighter, volumes, without
from sets import HERE, RUNS, Set
from thin import look, thin, thinner
from train import Batches, Exam, blank, ctc, plan, table

# Milliseconds, fitted to every layer of two networks as bench/ measured them on 28 December 2026. For f frames, a kernel of
# K taps, i inputs and o outputs, w = i * o / 65536 (256 of each: 1):
#   a depthwise convolution with its 1x1 convolution   a + b * w + f * (c * w + d * K * i / 256)
#   the 1x1 convolution of a shortcut, and the sum     e + g * w + f * h * w
#   the small layers of a volume knob                  k
#   the output layer for 58 frames and 640 inputs, with the small layers before it   last
CHIPS = {
    "ESP32-S3": dict(a=0.017, b=0.159, c=0.01131, d=0.00015, e=-0.058, g=0.272, h=0.01257, k=0.31, last=5.4),
    "ESP32-P4": dict(a=0.013, b=0.014, c=0.00709, d=0.00005, e=0.000, g=0.015, h=0.00767, k=0.10, last=2.3),
}
SOUND = 460  # frames of 10 ms: a sentence of 4.6 s

# Our quick network. "cut" has chosen what goes
REPEATS, KNOBS = "1 5 5 5 5 5 5 5 5 1 2 5 5 5 2 2 1 2 2 2 5 5 1", "1 2 3 4 6 8 12 22"
CHANNELS = "256 224 192 224 224 192 224 192 256 192 224 256 256 224 192 224 224 224 224 256 256 256 640"


def milliseconds(net_plan, chip):
    """-> [(milliseconds of every convolution of a block, of its knob and its shortcut together)] for all blocks"""
    t, frames, inputs, out = CHIPS[chip], SOUND, 80, []
    for shape in net_plan:
        pairs, first = [], inputs
        for j in range(shape.repeats):
            frames /= shape.step(j)
            w = inputs * shape.outputs / 65536
            pairs.append(t["a"] + t["b"] * w + frames * (t["c"] * w + t["d"] * shape.kernel * inputs / 256))
            inputs = shape.outputs
        w = first * shape.outputs / 65536
        out.append((pairs, shape.knob * t["k"] + shape.shortcut * (t["e"] + t["g"] * w + frames * t["h"] * w)))
    return out


def whole(net_plan, chip):
    """the time of the network with its output layer"""
    parts = milliseconds(net_plan, chip)
    return sum(sum(pairs) + end for pairs, end in parts) + CHIPS[chip]["last"] * net_plan[-1].outputs / 640


def part_of(net_plan, full=PLAN):
    """how long a network takes, as a part of the time of the full one, on average over the chips"""
    return float(np.mean([whole(net_plan, chip) / whole(full, chip) for chip in CHIPS]))


class Judge:
    """the same clips for every candidate, on the GPU once and for all  -> CTC loss of a clip, on average"""

    def __init__(self, exam, mel, where):
        self.batches = []
        for (s, _), clips in zip(exam.sets, exam.clips):
            clips = sorted(clips, key=lambda i: s.n[i])
            for k in range(0, len(clips), 64):
                some = clips[k : k + 64]
                frames = padded(int(s.n[some[-1]]))
                sound = np.zeros((len(some), frames * 160), np.int16)
                for row, i in zip(sound, some):
                    row[: s.n[i]] = s.wav(i)
                n = torch.tensor([int(s.n[i]) for i in some])
                features = mel(torch.from_numpy(sound).to(where), n.to(where), frames)
                pieces, count = table([s.pieces[i] for i in some])
                self.batches.append((*features, pieces.to(where), count))

    @torch.no_grad()
    def __call__(self, net):
        total = clips = 0
        for x, n, pieces, count in self.batches:
            with torch.autocast(x.device.type, dtype=torch.bfloat16):
                scores, frames, *_ = net(x, n)
            total += float(ctc(scores, frames, pieces, count)) * len(count)
            clips += len(count)
        return total / clips


def some_speech(mel, where, batches=8):
    """features of random clips out of the training sets, changed as in the training"""
    sets, weights = [Set("porjai"), Set("cv_train"), Set("cv_other"), Set("fleurs_train")], [1, 2, 1.5, 4]
    changed, numbers = Batches(sets, 0.35, 0.2), plan(sets, weights, 300, 99, 0.12)
    torch.manual_seed(99)
    speech = []
    for _ in range(batches):
        _, frames, sound, n, *_ = changed[next(numbers)]
        features, n = mel(sound.to(where), n.to(where), frames)
        speech.append((blank(features, n), n))
    return speech


def parts_of(net_plan):
    knobs, shortcuts = (sum(getattr(shape, part) for shape in net_plan) for part in ("knob", "shortcut"))
    return f"{sum(shape.repeats for shape in net_plan)} convolutions, {knobs} knobs, {shortcuts} shortcuts"


def show_time(a):
    for file in a.networks:
        net_plan = load(file, "cpu").plan
        print(f"{file}: {parts_of(net_plan)}, {100 * part_of(net_plan):.0f}% of the time of the full network")
        for chip in CHIPS:
            blocks = [f"{i}:{sum(pairs) + end:.1f}" for i, (pairs, end) in enumerate(milliseconds(net_plan, chip))]
            now, full = whole(net_plan, chip), whole(PLAN, chip)
            print(f"  {chip} {now:.0f} ms for {SOUND / 100} s of sound (full: {full:.0f}):", *blocks)


def begin(a):
    where, strides, gone = device(), [1] * len(PLAN), {}
    for block in a.longer.split(","):
        strides[abs(int(block))] = -2 if block.startswith("-") else 2
    mel, net = load_mel(where), sooner(load(a.init, "cpu"), strides)
    net = tighter(net, [min(shape.kernel, a.taps) for shape in net.plan]).to(where)
    knobs = [int(block) for block in a.knobs.split()]
    for i, (shape, repeats) in enumerate(zip(net.plan, map(int, a.repeats.split()), strict=True)):
        gone[i] = [j for j in range(repeats - 1, shape.repeats - 1)] + ["knob"] * (shape.knob and i not in knobs)
        assert shape.step(0) == 1 or 0 not in gone[i], f"block {i} needs its first convolution, for longer frames"
    speech = some_speech(mel, where)
    net = settle(without(settle(net, speech), gone, volumes(net, speech)).to(where), speech)
    net = thin(net, speech, dict(enumerate(map(int, a.channels.split()))), print)
    os.makedirs(f"{RUNS}/{a.name}", exist_ok=True)
    torch.save({"net": net.state_dict()}, f"{RUNS}/{a.name}/start.pt")
    print(f"{RUNS}/{a.name}/start.pt: {parts_of(net.plan)}, {100 * part_of(net.plan):.0f}% of the time")
    print("letters wrong per 100, before any training:", Exam(a.exam, mel)(net)[0])


def cut(a, more):
    where, now = device(), a.init
    mel = load_mel(where)
    judge, speech = Judge(Exam(a.exam, mel), mel, where), some_speech(mel, where)
    history = []
    while True:
        net = load(now, where)
        if max(shape.kernel for shape in net.plan) > a.taps:
            net = tighter(net, [min(shape.kernel, a.taps) for shape in net.plan])
        time, exact = part_of(net.plan), judge(settle(net, speech))
        shapes = " ".join(
            f"{shape.repeats}x{shape.outputs}{'k' * shape.knob}{'s' * shape.shortcut}" for shape in net.plan
        )
        print(f"{100 * time:.1f}% of the time, {parts_of(net.plan)}: {shapes}  loss {exact:.3f}", flush=True)
        history.append({"file": now, "time": time, "loss": exact, "plan": net.plan})
        json.dump(history, open(f"{RUNS}/{a.name}.json", "w"), indent=1)
        if time <= a.until:
            break
        best, knobs, seen = {}, volumes(net, speech), look(net, speech)
        for i, shape in enumerate(net.plan):
            candidates = [j for j in range(shape.repeats - 1) if shape.step(j) == 1 and shape.repeats > a.least]
            if 0 < i < len(net.plan) - 1:
                candidates += [part for part in ("knob", "shortcut") if getattr(shape, part)]
                candidates += ["channels"] if shape.outputs - 32 >= a.narrowest else []
            for part in candidates:
                if part == "channels":
                    short = thinner(net, seen, i, shape.outputs - 32)[0]
                else:
                    short = without(net, {i: (part,)}, knobs).to(where)
                saves = 100 * (time - part_of(short.plan))  # per cent of the time of the full network
                price = (judge(settle(short, speech)) - exact) / saves
                if i not in best or price < best[i][0]:
                    best[i] = price, part
        go = sorted(best, key=lambda i: best[i][0])[: a.at_once]
        prices = [f"{i}.{part}:{price:.2f}" for i, (price, part) in sorted(best.items())]
        print("  loss for 1% of the time:", *prices, flush=True)
        print("  gone: " + " ".join(f"{i}.{best[i][1]}" for i in go), flush=True)
        fewer = {i: net.plan[i].outputs - 32 for i in go if best[i][1] == "channels"}
        short = without(net, {i: (best[i][1],) for i in go if i not in fewer}, knobs).to(where)
        short = thin(settle(short, speech), speech, fewer)
        run = f"{a.name}-{1000 * part_of(short.plan):.0f}"
        os.makedirs(f"{RUNS}/{run}", exist_ok=True)
        start = f"{RUNS}/{run}/start.pt"
        torch.save({"net": short.state_dict()}, start)
        del net, short
        torch.cuda.empty_cache()
        seed = 1000 * len(history)  # other clips in every round
        switches = f"--init {start} --parent {a.parent} --steps {a.steps} --every {a.steps} --seed {seed}".split()
        command = [sys.executable, f"{HERE}/train.py", run, *switches, *more]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        now = f"{RUNS}/{run}/final.pt"
        with open(f"{RUNS}/{run}/log.txt", encoding="utf8") as log:
            print("  " + [line for line in log if "letters wrong" in line][-1].split("e.g.")[0].strip(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    todo = p.add_subparsers(dest="todo", required=True)
    q = todo.add_parser("time")
    q.add_argument("networks", nargs="+")
    q = todo.add_parser("begin")
    q.add_argument("name")
    q.add_argument("--init", required=True)
    longer = "blocks that make the frames twice as long, in their last convolution or, with a minus, in the first one"
    q.add_argument("--longer", default="0,-1,7", help=longer)
    q.add_argument("--taps", type=int, default=13, help="no kernel stays longer than this")
    q.add_argument("--repeats", default=REPEATS, help="convolutions that a block keeps: the first ones and the last")
    q.add_argument("--knobs", default=KNOBS, help="blocks that keep their volume knob")
    q.add_argument("--channels", default=CHANNELS, help="channels of every block: multiples of 32")
    q.add_argument("--exam", default="cv_dev:400,fleurs_dev:200")
    q = todo.add_parser("cut")
    q.add_argument("name")
    q.add_argument("--init", required=True)
    q.add_argument("--parent", required=True)
    q.add_argument("--until", type=float, default=0.35, help="stop at this part of the time of the full network")
    q.add_argument("--taps", type=int, default=99, help="no kernel stays longer than this")
    q.add_argument("--at-once", type=int, default=6, help="parts that go in one round, at most one of a block")
    q.add_argument("--least", type=int, default=1, help="so many convolutions stay in every block")
    q.add_argument("--narrowest", type=int, default=160, help="so many channels stay in every block")
    q.add_argument("--steps", type=int, default=600, help="of training after every round")
    q.add_argument("--exam", default="cv_dev:400,fleurs_dev:200", help="decides what goes")
    a, more = p.parse_known_args()  # all other switches are for train.py
    if a.todo == "cut":
        cut(a, more)
    elif more:
        p.error("unknown: " + " ".join(more))
    else:
        begin(a) if a.todo == "begin" else show_time(a)


if __name__ == "__main__":
    main()
