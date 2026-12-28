"""Which layers get weights of 8 bits, and which have to do with 4?

A shorter network leaves room in the file. The layers that 4 bits hurt most get 8 bits, as many as fit. To find them,
every layer gets 4 bits once by itself while all others have 8. What counts is how far that moves the scores away from
those of the network with full precision.
train.py --chip 4 --bytes 6200000 uses this. By itself it shows the list, and how well the network does before training:

bits.py work/runs/x/best.pt 6200000"""

import argparse
import copy

import torch
import torch.nn.functional as F

from chip import Chip, key
from even import even
from hear import device, load, load_mel
from net import valid
from sets import Set


def size(chip):
    """bytes of the .mmrt file"""
    total = 64 + 16 * 1024  # header, tensors, operations and the tables: 15 to 16 KB
    for layer in chip.layers():
        outputs, inputs = chip.w[key(layer)].shape
        if layer.endswith("dw"):
            total += outputs * inputs
            continue
        outputs = -(-outputs // 16) * 16
        total += outputs * 16 + outputs * -(-inputs // 2) if chip.four(layer) else outputs * inputs
        total += 4 * outputs if key(layer) in chip.b else 0
    return total


@torch.no_grad()
def spread(net, speech, clips, limit, say=print):
    """-> the 1x1 layers of the network that keep 8 bits in a file of at most `limit` bytes. speech: features to choose
    the scales with, clips: others to compare the scores on"""
    right = [net(x, n)[0].float().log_softmax(1) for x, n in clips]

    def apart(chip):
        """how far its scores are from the right ones, a frame on average"""
        total = frames = 0
        for (x, n), good in zip(clips, right):
            y, n, *_ = chip.eval()(x, n)
            far = F.kl_div(y.float().log_softmax(1), good, reduction="none", log_target=True).sum(1)
            total += float((far * valid(n, y.shape[-1])[:, 0]).sum())
            frames += int(n.sum())
        return total / frames

    whole = Chip(net, bits=8).to(speech[0][0].device)
    with torch.enable_grad():  # it goes downhill to find its scales
        even(whole, speech, say)
    biases = {name: bias.detach().clone() for name, bias in whole.b.items()}
    whole.calibrate(speech)
    exact = apart(whole)
    everywhere = Chip(net, int8=("0.0.pw", "out"), bits=4)
    layers = [layer for layer in everywhere.layers() if everywhere.four(layer)]
    say(f"8 bits everywhere: {size(whole)} bytes, {exact:.4f} apart. 4 bits everywhere: {size(everywhere)} bytes")
    price = {}
    for layer in layers:
        one = copy.deepcopy(whole)  # with the scales of all activations
        for name, bias in biases.items():  # fix() begins with the exact ones: from its own result it would overdo it
            one.b[name].data.copy_(bias)
        one.bits, one.keep = 4, tuple(other for other in one.layers() if other != layer)
        one.scale_weights()
        one.gptq(speech)
        one.fix(speech)
        saves = size(whole) - size(one)
        price[layer] = (apart(one) - exact) / saves * 1e8, saves
    small, bytes_now = [], size(whole)
    for layer in sorted(price, key=lambda layer: price[layer][0]):
        if bytes_now <= limit:
            break
        small.append(layer)
        bytes_now -= price[layer][1]
    keep = ["0.0.pw", "out"] + [layer for layer in layers if layer not in small]
    prices = " ".join(f"{layer}:{price[layer][0]:.1f}" for layer in sorted(price, key=lambda layer: price[layer][0]))
    say(f"how much further apart for every 100 KB saved, in thousandths: {prices}")
    say(f"{len(small)} layers with 4 bits, {len(keep)} with 8, about {bytes_now} bytes")
    return tuple(keep)


def main():
    from train import Batches, Exam, plan  # not above: train.py needs this file, too

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("net")
    p.add_argument("bytes", type=int)
    a = p.parse_args()
    where = device()
    mel = load_mel(where)
    sets, weights = [Set("cv_train"), Set("fleurs_train")], [1, 4]
    clean, batches = Batches(sets), plan(sets, weights, 300, 99, 0)
    speech = [clean[next(batches)] for _ in range(12)]
    speech = [mel(sound.to(where), n.to(where), frames) for _, frames, sound, n, *_ in speech]
    net = load(a.net, where)
    keep = spread(net, speech[:4], speech[4:], a.bytes)
    chip = Chip(net, int8=keep, bits=4).to(where)
    even(chip, speech)
    chip.calibrate(speech)
    exam = Exam("cv_dev:1000,fleurs_dev:420", mel)
    print("full precision", exam(net)[0], " mixed, not trained", exam(chip.eval())[0], f" {size(chip)} bytes")


if __name__ == "__main__":
    main()
