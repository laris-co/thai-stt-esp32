"""What a network writes down: loading it, running clips through it, counting its mistakes."""

import numpy as np
import torch

from chip import Chip
from net import Mel, Net, padded
from sets import ENGLISH, units


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load(checkpoint, where):
    """a trained network: a Net, or a Chip after a training with --chip"""
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["net"]
    if "w.out" in weights:
        return Chip.load(weights, where)
    net = Net(len(weights["out.bias"]) - 1, len(weights["mid_out.bias"]) - 1)
    net.load_state_dict(weights)
    return net.to(where).eval()


def load_mel(where):
    """the sound features that NVIDIA's network was trained with"""
    return Mel(torch.load(f"{ENGLISH}/model_weights.ckpt", map_location="cpu", weights_only=True)).to(where)


def listen(net, mel, clips, numbers, seconds=600, amp=False):
    """Runs some clips through a network, the longest first, in batches of about `seconds` of sound.

    clips.n[i] is the length of clip i in samples, clips.wav(i) are the samples: a Set, or anything like it.
    Yields i and the log probabilities [frames of 80 ms, outputs]"""
    where = next(net.parameters()).device
    todo = sorted(numbers, key=lambda i: clips.n[i])
    while todo:
        frames = padded(int(clips.n[todo[-1]]))
        batch = todo[-max(1, int(seconds * 100 / frames)) :]
        todo = todo[: -len(batch)]
        sound = np.zeros((len(batch), frames * 160), np.int16)
        for k, i in enumerate(batch):
            sound[k, : clips.n[i]] = clips.wav(i)
        n = torch.tensor([int(clips.n[i]) for i in batch])
        with torch.no_grad(), torch.autocast(where.type, dtype=torch.bfloat16, enabled=amp):
            scores, n, *_ = net(*mel(torch.from_numpy(sound).to(where), n.to(where), frames))
        scores = scores.float().log_softmax(1).transpose(1, 2).cpu().numpy()
        for i, y, length in zip(batch, scores, n.tolist()):
            yield i, y[:length]


def greedy(scores):
    """the likeliest output of every frame, without repeats and without "nothing said" (the last output)"""
    best = scores.argmax(1)
    best = best[np.concatenate([[True], best[1:] != best[:-1]])]
    return [int(i) for i in best if i != scores.shape[1] - 1]


def read(net, mel, clips, numbers, search=greedy, seconds=600, amp=False):
    """What is said in these clips?  -> {i: text}

    search makes numbers of word pieces out of scores: greedy, or a Decoder with a language model (lm.py)"""
    pieces = units()[0]
    return {i: pieces.decode(search(y)) for i, y in listen(net, mel, clips, numbers, seconds, amp)}


def wrong(texts, heard):
    """letters wrong per 100: replaced, missing and additional ones"""
    from rapidfuzz.distance import Levenshtein

    mistakes = sum(Levenshtein.distance(text, texts[i]) for i, text in heard.items())
    return 100 * mistakes / sum(len(texts[i]) for i in heard)
