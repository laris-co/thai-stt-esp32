"""Trains the recogniser.

train.py full --epochs 8                                          from NVIDIA's English weights to Thai
train.py board --chip 4 --init work/runs/full/best.pt             the same network in the numbers of the chip
train.py --help                                                   all switches

Everything goes to runs/NAME/: log.txt, last.pt (the same command again goes on from there after a break), best.pt (best
result on the dev sets), final.pt, and with --chip the file for the board, model.mmrt.

One item of the loader is a whole batch: clips of about the same length, with changed speed, echo, noise and loudness.
The loss is CTC on the word pieces plus 0.3 times CTC on the characters in the middle of the network. With --chip the
second part is the opinion of the full-precision network about every 80 ms. An average of the weights is what gets
examined and saved. NVIDIA's weights are small (typical size 0.015): a learning rate of 1e-3 wipes them out within
minutes, so only the new output layers learn that fast.
"""

import argparse
import copy
import math
import os
import subprocess
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from bits import spread
from chip import Chip
from even import even
from hear import device, load, load_mel, read, wrong
from net import Net, load_english, padded, valid
from sets import DATA, ENGLISH, RUNS, SR, Set, exam_sentences, rows, units


def arguments():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("run", help="name of this training")
    sets = p.add_argument_group("what to learn from")
    sets.add_argument(
        "--sets", default="porjai:1,cv_train:2,cv_other:1.5,fleurs_train:4", help="SET:how often in an epoch,..."
    )
    sets.add_argument("--exam", default="cv_dev:1000,fleurs_dev:420,cv_test:1000", help="SET:how many clips,...")
    sets.add_argument("--noise", type=float, default=0.35, help="share of the clips that get a noise, 2 to 25 dB below")
    sets.add_argument("--echo", type=float, default=0.2, help="share of the clips that are played in a room")
    sets.add_argument("--eq", type=float, default=0.0, help="share of the clips that get duller or uneven")
    sets.add_argument(
        "--room", help="SET:SHARE  so much of the noise comes from this set, recordings of your own rooms"
    )
    sets.add_argument("--speed", type=float, default=0.12, help="6 of 10 clips get up to so much faster or slower")
    how = p.add_argument_group("how to learn")
    how.add_argument("--init", help="weights to begin with: best.pt of another training. With --chip: the parent")
    how.add_argument(
        "--chip", type=int, default=0, choices=(0, 4, 8), help="compute as the chip, weights of 4 or 8 bits"
    )
    how.add_argument("--bytes", type=int, help="with --chip 4: keep 8 bits in as many layers as fit into such a file")
    how.add_argument("--child", help="with --chip: go on with this network instead of a rounded copy of the parent")
    how.add_argument("--parent", help="learn from this network, too. With --chip: instead of from --init")
    how.add_argument("--teach", type=float, default=1.0, help="how much the parent's opinion counts")
    how.add_argument(
        "--alike", type=float, default=0.0, help="and how much it counts what its blocks say, less and less"
    )
    how.add_argument("--alike-from", type=int, default=1, metavar="BLOCK", help="the first block that counts")
    how.add_argument("--epochs", type=float, default=40, help="how long")
    how.add_argument("--steps", type=int, help="how long, instead of --epochs")
    how.add_argument("--seconds", type=int, default=1000, help="sound in one step; less needs less memory")
    how.add_argument("--lr", type=float, default=3e-4, help="learning rate")
    how.add_argument("--head", type=float, default=10, help="new output layers learn so many times faster")
    how.add_argument("--warm", type=int, default=1000, help="steps until the full learning rate")
    how.add_argument("--wd", type=float, default=0.01, help="weight decay")
    how.add_argument("--ema", type=float, default=0.9995, help="the average of the weights keeps so much of itself")
    how.add_argument("--seed", type=int, default=1)
    work = p.add_argument_group("computer")
    work.add_argument("--every", type=int, default=1500, help="steps between two exams")
    work.add_argument("--workers", type=int, default=8, help="processes that prepare the sound")
    work.add_argument("--gb", type=float, default=24, help="never take more memory than this (CUDA only)")
    return p.parse_args()


# ---- batches


def plan(sets, weights, seconds, seed, speed):
    """Endless list of batches: all clips in random order, collected by length in steps of 0.64 s. Yields the
    epoch, frames, [(set, clip, speed, samples)], a seed for the changes to the sound"""
    epoch = 0
    while True:
        rng = np.random.default_rng((seed, epoch))
        clips = []
        for s, (one, weight) in enumerate(zip(sets, weights)):
            rounds = [rng.permutation(len(one.n)) for _ in range(math.ceil(weight))]
            numbers = np.concatenate(rounds)[: int(len(one.n) * weight)]
            clips.append(np.stack([np.full(len(numbers), s), numbers], 1))
        clips = np.concatenate(clips)
        rng.shuffle(clips)
        changed = rng.random(len(clips)) < 0.6
        speeds = np.where(changed, rng.uniform(1 - speed, 1 + speed, len(clips)), 1.0)
        waiting, full = {}, 0
        for (s, i), v in zip(clips.tolist(), speeds.tolist()):
            samples = int(sets[s].n[i] / v)
            frames = padded(samples)
            batch = waiting.setdefault(frames, [])
            batch.append((s, i, v, samples))
            if len(batch) >= max(4, min(max(256, seconds // 4), int(seconds * 100 / frames))):
                yield epoch, frames, batch, int(rng.integers(1 << 62))
                waiting[frames] = []
                full += 1
        if not full:
            raise ValueError(
                f"{len(clips)} clips do not fill a single batch: add a larger set, or give fewer --seconds"
            )
        epoch += 1


def voice_band(x):
    """how strong the frequencies from 300 to 4000 Hz are, where speech is: a hum below them does not count"""
    return np.abs(np.fft.rfft(x)[len(x) * 300 // SR : len(x) * 4000 // SR])


def loudness(x):
    return 2 * (voice_band(x) ** 2).sum() / len(x) ** 2


def echo(x, room):
    """x as it sounds in a room with this measured echo. The words keep their place in time"""
    room = room[:12000]
    direct = int(np.abs(room).argmax())
    size = 1 << (len(x) + len(room)).bit_length()
    return np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(room, size), size)[direct : direct + len(x)]


def dull(x, rng):
    """a voice from the side or from behind, and microphones that hear unevenly: less treble, some bands up or
    down"""
    frequency = np.fft.rfftfreq(len(x), 1 / SR)
    octave = np.log2(np.maximum(frequency, 50) / 1000)
    db = np.minimum(0, -rng.uniform(0, 9) * octave) * (octave > 0)  # up to 9 dB less with every octave above 1 kHz
    for _ in range(rng.integers(4)):
        db = db + rng.uniform(-8, 6) * np.exp(-0.5 * ((octave - rng.uniform(-3, 2.8)) / rng.uniform(0.2, 0.8)) ** 2)
    return np.fft.irfft(np.fft.rfft(x) * 10 ** (db / 20), len(x)).astype(np.float32)


class Noises:
    """a set of noises, opened when it is needed first"""

    def __init__(self, name):
        self.name, self.rows = name, None

    def take(self, n, rng):
        """n samples of a random one, from a random place, over and over when it is too short"""
        if self.rows is None:
            self.rows, self.pcm = rows(self.name), np.memmap(f"{DATA}/{self.name}.pcm", np.int16, "r")
        at, length, _ = self.rows[rng.integers(len(self.rows))]
        x = np.resize(self.pcm[at : at + length], max(n, length))
        return np.roll(x, rng.integers(length))[:n].astype(np.float32)


class Batches(torch.utils.data.Dataset):
    """An item is a batch from plan(). noise, echo, eq: how many of the clips are changed in this way. room:
    (set, share), so much of the noise is what one microphone hears when nobody speaks"""

    def __init__(self, sets, noise=0.0, echo=0.0, eq=0.0, room=None):
        self.sets, self.noise, self.echo, self.eq = sets, noise, echo, eq
        self.anywhere, self.here, self.rooms = Noises("noise"), room and Noises(room[0]), None
        self.share = room and room[1]

    def change(self, x, rng):
        """one clip with a random echo, sound, noise and loudness"""
        if self.echo and rng.random() < self.echo:
            if self.rooms is None:
                self.rooms = [room.astype(np.float32) for room in np.load(f"{DATA}/rir.npz").values()]
            y = echo(x, self.rooms[rng.integers(len(self.rooms))])
            x = (y * (np.sqrt((x**2).mean()) / (np.sqrt((y**2).mean()) + 1e-6))).astype(np.float32)
        if self.eq and rng.random() < self.eq:
            x = dull(x, rng)
        if self.noise and rng.random() < self.noise:
            noises = self.here if self.here and rng.random() < self.share else self.anywhere
            noise = noises.take(len(x), rng)
            as_loud = min((x**2).mean() / ((noise**2).mean() + 1), loudness(x) / (loudness(noise) + 1))
            x = x + noise * (np.sqrt(as_loud) * 10 ** (-rng.uniform(2, 25) / 20))
        if rng.random() < 0.5:
            x = x * 10 ** (rng.uniform(-24, 6) / 20)
        return x

    def __getitem__(self, item):
        """-> epoch, frames, sound [clips, samples], samples; word pieces, how many; characters, how many"""
        import soxr

        epoch, frames, batch, seed = item
        rng = np.random.default_rng(seed)
        sound, n = np.zeros((len(batch), frames * 160), np.int16), np.zeros(len(batch), np.int64)
        for k, (s, i, speed, samples) in enumerate(batch):
            x = self.sets[s].wav(i).astype(np.float32)
            if speed != 1:
                x = soxr.resample(x, SR * speed, SR, quality="MQ")[:samples]
            x = self.change(x, rng)
            sound[k, : len(x)] = np.clip(np.rint(x), -32768, 32767)
            n[k] = len(x)
        pieces = table([self.sets[s].pieces[i] for s, i, *_ in batch])
        chars = table([self.sets[s].chars[i] for s, i, *_ in batch])
        return epoch, frames, torch.from_numpy(sound), torch.from_numpy(n), *pieces, *chars


def table(labels):
    """rows of different length  -> one table filled up with zeros, the lengths"""
    out = np.zeros((len(labels), max(1, *map(len, labels))), np.int64)
    for row, label in zip(out, labels):
        row[: len(label)] = label
    return torch.from_numpy(out), torch.tensor([len(label) for label in labels])


def blank(features, n, bands=2, band=22, moments=6, moment=0.05):
    """SpecAugment: some bands and some moments of every clip are wiped out. band: at most so many of the 80
    bands at once, moment: at most this part of the clip"""
    clips, _, frames = features.shape

    def random(k):
        return torch.rand(clips, k, 1, device=features.device)

    width = random(bands) * band
    start = random(bands) * (80 - width)
    k = torch.arange(80, device=features.device)
    no_band = ((k >= start) & (k < start + width)).any(1)
    width = random(moments) * moment * n[:, None, None]
    start = random(moments) * (n[:, None, None] - width)
    k = torch.arange(frames, device=features.device)
    no_moment = ((k >= start) & (k < start + width)).any(1)
    return features.masked_fill(no_band[:, :, None] | no_moment[:, None], 0)


# ---- learning


def ctc(scores, frames, labels, lengths):
    """CTC loss, the average of the clips"""
    chances = scores.float().log_softmax(1).permute(2, 0, 1)
    nothing = scores.shape[1] - 1
    lengths = lengths.to(frames.device)
    loss = F.ctc_loss(chances, labels, frames, lengths, blank=nothing, reduction="sum", zero_infinity=True)
    return loss / len(lengths)


def distance(scores, frames, parent, speaks):
    """How far the scores are from the parent's: summed over the frames of a clip, the average of the clips. Not
    where nobody speaks: there the label knows better"""
    apart = F.kl_div(scores.float().log_softmax(1), parent, reduction="none", log_target=True).sum(1)
    inside = torch.arange(scores.shape[2], device=scores.device)[None] < frames[:, None]
    return (apart * inside * speaks[:, None]).sum() / len(frames)


class Alike:
    """What comes out of the blocks of a network and of its parent. The scores say little about how the parent came to
    them: most of the time they say that nothing new was spoken"""

    def __init__(self, net, parent, first=1):
        """first: the first block that has to be alike. A frame may be as long as several of the parent's"""
        self.blocks, self.seen, mine, right = {}, {}, 1, 1  # how many frames of 10 ms are in one of the network's
        for i, (block, other) in enumerate(zip(net.blocks, parent.blocks)):
            mine, right = mine * block.stride, right * other.stride
            if i >= first:
                self.blocks[i] = mine, right, block.who
                block.show = lambda y, key=(0, i): self.seen.update({key: y})
                other.show = lambda y, key=(1, i): self.seen.update({key: y})
        self.longest = mine

    def __call__(self, n, speaks):
        """how far apart they are, as a part of what the parent's blocks say: the average of the blocks, summed over the
        frames of a clip, the average of the clips. n: frames of 10 ms. Below zero the ReLU makes everything the same"""
        total = 0
        for i, (frame, parents, channels) in self.blocks.items():
            mine, right = self.seen[0, i].float(), self.seen[1, i][:, channels, :: frame // parents].float()
            apart = torch.where(right > 0, mine - right, F.relu(mine)).square().sum(1)
            inside = valid(-(-n // frame), mine.shape[2])[:, 0]
            usual = (F.relu(right).square().sum(1) * inside).sum() / inside.sum()
            total = total + (apart * inside * speaks[:, None]).sum() / usual * frame / self.longest
        self.seen.clear()
        return total / len(self.blocks) / len(n)


def begin(a, sets, weights, where, mel, say):
    """-> the network that learns, its parent (only with --chip or --parent)"""
    if a.init:
        net = load(a.init, where)
    else:
        net = Net(512, len(units()[1]))
        load_english(net, f"{ENGLISH}/model_weights.ckpt")
        net.to(where)
    parent = load(a.parent, where) if a.parent else net.eval() if a.chip else None
    if not a.chip:
        return net, parent
    if a.child:
        return load(a.child, where), parent
    clean, batches = Batches(sets), plan(sets, weights, 300, 99, 0)
    some = [clean[next(batches)] for _ in range(12)]  # an hour of sound chooses the scales
    some = [mel(sound.to(where), n.to(where), frames) for _, frames, sound, n, *_ in some]
    eight = {"int8": spread(net, some[:4], some[4:], a.bytes, say)} if a.bytes else {}
    chip = Chip(net, bits=a.chip, **eight).to(where)
    even(chip, some, say)
    chip.calibrate(some)
    return chip, parent


def make_optimizer(a, net, where):
    """AdamW; the new output layers learn faster, and only matrices decay"""
    new = {name for name, _ in net.named_parameters() if not a.init and name.startswith(("out.", "mid_out."))}
    fast = [p for name, p in net.named_parameters() if name in new]
    matrices = [p for name, p in net.named_parameters() if name not in new and p.ndim > 1]
    others = [p for name, p in net.named_parameters() if name not in new and p.ndim < 2]
    groups = [
        {"params": fast, "weight_decay": 0, "factor": a.head},
        {"params": matrices, "weight_decay": a.wd, "factor": 1},
        {"params": others, "weight_decay": 0, "factor": 1},
    ]
    return torch.optim.AdamW(groups, a.lr, betas=(0.9, 0.98), fused=True)


def numbers_of(net):
    return [v for v in net.state_dict().values() if torch.is_tensor(v) and v.is_floating_point()]


def ours(process):
    """is it a training that somebody started in this folder, like this one?"""
    try:
        return os.path.samefile(f"/proc/{process}/cwd", ".")
    except OSError:  # a program of somebody else, or it has ended
        return False


class Polite(threading.Thread):
    """How busy are other programs on this NVIDIA card? The training rests in proportion, so that they keep
    their speed. Two trainings side by side do not count each other"""

    def __init__(self):
        super().__init__(daemon=True)
        self.others = 0.0  # percent
        self.start()

    def run(self):
        ask = ["nvidia-smi", "pmon", "-c", "1", "-s", "u"]
        while True:
            try:
                lines = subprocess.run(ask, capture_output=True, text=True, timeout=20).stdout.splitlines()
                fields = [line.split() for line in lines if line.split() and line.split()[0].isdigit()]
                busy = sum(float(f[3]) for f in fields if f[3] != "-" and not ours(f[1]))
                self.others = 0.5 * self.others + 0.5 * busy
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                pass  # no answer this time
            time.sleep(1.5)

    def rest(self, since):
        """sleeps as long as the last step took, twice as long when the card is busy  -> seconds"""
        if self.others <= 8:
            return 0
        torch.cuda.synchronize()
        seconds = min((time.time() - since) * (2 if self.others > 40 else 1), 1)
        time.sleep(seconds)
        return seconds


class Log:
    def __init__(self, path):
        self.file = open(path, "a", encoding="utf8")

    def __call__(self, *words):
        line = time.strftime("%H:%M:%S ") + " ".join(map(str, words))
        print(line, flush=True)
        self.file.write(line + "\n")
        self.file.flush()


def with_numbers(text):
    """from "a:2,b:0.5,c" to [("a", 2.0), ("b", 0.5), ("c", 1.0)]"""
    parts = [part.partition(":") for part in text.split(",")]
    return [(name, float(number or 1)) for name, _, number in parts]


class Exam:
    """the same clips every time, without any change to their sound"""

    def __init__(self, sets, mel):
        self.sets, self.mel = [(Set(name), int(clips)) for name, clips in with_numbers(sets)], mel
        self.clips = [np.random.default_rng(7).permutation(len(s.n))[:clips].tolist() for s, clips in self.sets]

    def __call__(self, net):
        """-> {set: letters wrong per 100}, an example"""
        result, full_precision = {}, not isinstance(net, Chip)
        for (s, _), clips in zip(self.sets, self.clips):
            heard = read(net, self.mel, s, clips, seconds=1200, amp=full_precision)
            result[s.name] = round(wrong(s.text, heard), 2)
        return result, f"{heard[clips[0]][:80]} | {s.text[clips[0]][:80]}"


def mark(result):
    """what counts when best.pt is chosen: the sum over the dev sets, or over all when none is called that"""
    return sum(v for name, v in result.items() if "dev" in name) or sum(result.values())


def save(path, **what):
    torch.save(what, path + ".new")
    os.replace(path + ".new", path)


def main():
    a = arguments()
    out, where = f"{RUNS}/{a.run}", device()
    os.makedirs(out, exist_ok=True)
    say = Log(f"{out}/log.txt")
    say(a)
    torch.manual_seed(1)
    if where == "cuda":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # batches of many sizes fit better
        torch.backends.cudnn.benchmark = False
        memory = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gb * 2**30 / memory))

    names, weights = zip(*with_numbers(a.sets))
    forbidden = exam_sentences()
    sets = [Set(name, forbidden) for name in names]
    hours = sum(s.hours() * weight for s, weight in zip(sets, weights))
    total = a.steps or int(hours * 3600 / a.seconds * 1.06 * a.epochs)
    say("; ".join(f"{s.name} {len(s.n)} clips {s.hours():.2f} h x{weight:g}" for s, weight in zip(sets, weights)))
    say(f"{hours:.0f} h an epoch, about {total} steps")

    mel = load_mel(where)
    exam = Exam(a.exam, mel)
    net, parent = begin(a, sets, weights, where, mel, say)
    if parent:
        say("parent", exam(parent)[0])
        say("child" if a.child or not a.chip else "rounded only", exam(net)[0])
    average = copy.deepcopy(net).eval()  # of the weights over the last steps: this one is examined and saved
    alike = Alike(net, parent, a.alike_from) if a.alike else None
    optimizer = make_optimizer(a, net, where)
    step, best = 0, math.inf
    if os.path.exists(f"{out}/last.pt"):
        state = torch.load(f"{out}/last.pt", map_location=where, weights_only=True)
        net.load_state_dict(state["raw"])
        average.load_state_dict(state["net"])
        optimizer.load_state_dict(state["optimizer"])
        step, best = state["step"], state["best"]
        say("goes on from step", step)

    room = with_numbers(a.room)[0] if a.room else None
    loader = torch.utils.data.DataLoader(
        Batches(sets, a.noise, a.echo, a.eq, room),
        batch_size=None,
        sampler=plan(sets, weights, a.seconds, a.seed + step, a.speed),
        num_workers=a.workers,
        prefetch_factor=4 if a.workers else None,
        pin_memory=where == "cuda",
        persistent_workers=a.workers > 0,
    )
    batches = iter(loader)
    polite = Polite() if where == "cuda" else None
    parameters, slow, fast = list(net.parameters()), numbers_of(average), numbers_of(net)
    sums = torch.zeros(3, device=where)  # of loss, second loss and gradient
    usual = None  # size of the gradient
    heard, rested, started, lap, begun = 0.0, 0.0, time.time(), time.time(), step
    net.train()
    while step < total:
        decay = 0.5 + 0.5 * math.cos(math.pi * min(1, step / total))
        rate = a.lr * min(1, (step + 1) / a.warm) * decay + 1e-6
        for group in optimizer.param_groups:
            group["lr"] = rate * group["factor"]
        epoch, frames, sound, n, pieces, piece_count, chars, char_count = next(batches)
        since = time.time()
        heard += float(n.sum()) / SR
        sound, n, pieces, chars = (v.to(where, non_blocking=True) for v in (sound, n, pieces, chars))
        with torch.no_grad():
            features, n = mel(sound, n, frames)
            features = blank(features, n)
        with torch.autocast(where, dtype=torch.bfloat16, enabled=not a.chip):
            scores, scores_n, middle, middle_n = net(features, n)
        loss = ctc(scores, scores_n, pieces, piece_count)
        second, both = torch.zeros((), device=where), loss
        if parent:
            with torch.no_grad(), torch.autocast(where, dtype=torch.bfloat16):
                opinion = parent(features, n)[0].float().log_softmax(1)
            second = distance(scores, scores_n, opinion, (piece_count > 0).to(where))
            both = both + a.teach * second
            if alike:
                third = alike(n, (piece_count > 0).to(where))
                second, both = second + third, both + a.alike * decay * third
        if middle is not None:
            third = ctc(middle, middle_n, chars, char_count)
            second, both = second + third, both + 0.3 * third
        optimizer.zero_grad(set_to_none=True)
        both.backward()
        most = 1e9 if usual is None else 2.5 * usual
        gradient = torch.nn.utils.clip_grad_norm_(parameters, most, foreach=where == "cuda" or None)
        optimizer.step()
        step += 1
        torch._foreach_lerp_(slow, fast, 1 - min(a.ema, step / (step + 20)))
        if a.chip == 4 and step % 10 == 0:
            net.levels()

        sums += torch.stack([loss.detach(), second.detach(), gradient])
        if usual is None:
            usual = float(sums[2])
        if step % 50 == 0:
            means = (sums / min(50, step - begun)).tolist()  # fewer after a break
            sums.zero_()
            usual, now = means[2], time.time()
            if step % 250 == 0 or step < 400:
                others = f"others on the GPU {polite.others:.0f}%, rested {rested:.0f} s, " if polite else ""
                say(
                    f"step {step}/{total} epoch {epoch} loss {means[0]:.2f} second {means[1]:.2f} gradient {usual:.1f}"
                    f" rate {rate:.2e}  {heard / (now - lap):.0f} times real time, {others}"
                    f"{(total - step) * (now - lap) / 50 / 60:.0f} min left"
                )
            lap, heard, rested = now, 0.0, 0.0
        if polite:
            rested += polite.rest(since)

        if step % a.every == 0 or step == total:
            if a.chip == 4:
                for _ in range(5):
                    average.levels()
            result, example = exam(average)
            say("letters wrong per 100:", result, " e.g.", example)
            if mark(result) < best:
                best = mark(result)
                save(f"{out}/best.pt", net=average.state_dict(), step=step, cer=result)
            state = {"raw": net.state_dict(), "net": average.state_dict(), "optimizer": optimizer.state_dict()}
            save(f"{out}/last.pt", **state, step=step, best=best)
            if step == total:
                save(f"{out}/final.pt", net=average.state_dict(), step=step, cer=result)
            net.train()
            lap, heard = time.time(), 0.0
    if a.chip:
        say(f"model.mmrt, {average.write(f'{out}/model.mmrt')} bytes for the board")
    memory = f", at most {torch.cuda.max_memory_reserved() / 2**30:.1f} GB on the GPU" if where == "cuda" else ""
    say(f"done after {(time.time() - started) / 3600:.2f} h{memory}, best sum over the dev sets {best:.2f}")


if __name__ == "__main__":
    main()
