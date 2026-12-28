# Parts after tlack/babytalk, export/ at 25c9a73: MIT, Copyright (c) 2026 Thomas Lackner, ../components/thai_stt/mmrt/LICENSE
"""Citrinet-256 in plain PyTorch: NVIDIA's English weights fit in, and MMRT can run the result on a chip.

80 bands of a log-mel spectrogram go in, a frame every 10 ms. A score for every word piece comes out, every 80
ms. A second, small output reads single characters in the middle of the network, every 40 ms: it only helps the
training and never goes to the chip.

Tensors are [batch, channels, frames]; n is the number of frames that belong to each clip, the rest is padding.
"""

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class Shape(NamedTuple):
    """one block of the network"""

    outputs: int  # channels
    repeats: int
    kernel: int
    stride: int  # 2: the last repeat makes the frames twice as long, -2: the first one does
    knob: bool = True  # behind the last repeat a volume for every channel (squeeze and excite)
    shortcut: bool = True  # a 1x1 convolution around the block

    def step(self, j):
        """the stride of repeat j"""
        return abs(self.stride) if j == (0 if self.stride < 0 else self.repeats - 1) else 1

    @property
    def end(self):
        """does anything stand between the last repeat and its ReLU?"""
        return self.knob or self.shortcut


# the 23 blocks of nvidia/stt_en_citrinet_256_ls
PLAN = [Shape(256, 1, 5, 1, shortcut=False)]
PLAN += [Shape(256, 5, 11, 2)] + [Shape(256, 5, kernel, 1) for kernel in (13, 15, 17, 19, 21)]
PLAN += [Shape(256, 5, 13, 2)] + [Shape(256, 5, kernel, 1) for kernel in (15, 17, 19, 21, 23, 25)]
PLAN += [Shape(256, 5, 25, 2)] + [Shape(256, 5, kernel, 1) for kernel in (27, 29, 31, 33, 35, 37, 39)]
PLAN += [Shape(640, 1, 41, 1, shortcut=False)]
MIDDLE = 13  # the last block with a frame every 40 ms


def padded(samples):
    """frames of 10 ms for a batch with clips of up to so many samples: a multiple of 64, so that sizes occur
    again"""
    return -(-(samples // 160 + 1) // 64) * 64


def valid(n, frames):
    """[batch, 1, frames]: true where a frame belongs to its clip"""
    return (torch.arange(frames, device=n.device)[None] < n[:, None])[:, None]


class Norm(nn.BatchNorm1d):
    """batch norm that leaves the padding out of its averages"""

    def forward(self, x, mask=None):
        if self.training:
            values, mask = x.float(), mask.float()
            count = mask.sum()
            mean = (values * mask).sum((0, 2)) / count
            var = ((values - mean[None, :, None]) ** 2 * mask).sum((0, 2)) / count
            with torch.no_grad():
                self.running_mean.lerp_(mean, self.momentum)
                self.running_var.lerp_(var, self.momentum)
        else:
            mean, var = self.running_mean, self.running_var
        scale = self.weight / torch.sqrt(var + self.eps)
        shift = self.bias - mean * scale
        return x * scale[None, :, None].to(x.dtype) + shift[None, :, None].to(x.dtype)


class Sep(nn.Module):
    """a depthwise convolution over time, then a 1x1 convolution across the channels"""

    def __init__(self, inputs, outputs, kernel, stride):
        super().__init__()
        self.stride = stride
        self.dw = nn.Conv1d(inputs, inputs, kernel, stride, kernel // 2, groups=inputs, bias=False)
        self.pw = nn.Conv1d(inputs, outputs, 1, bias=False)
        self.bn = Norm(outputs, eps=1e-3, momentum=0.1)

    def forward(self, x, mask, n):
        x = self.dw(x * mask)
        if self.stride == 2:
            n = (n - 1) // 2 + 1
            mask = valid(n, x.shape[-1])
        return self.bn(self.pw(x * mask), mask), mask, n


class Block(nn.Module):
    """some separable convolutions, a volume knob for every channel (squeeze and excite), and a shortcut around them"""

    def __init__(self, inputs, shape):
        super().__init__()
        outputs, repeats, kernel, stride, knob, shortcut = shape
        self.stride = abs(stride)
        self.convs = nn.ModuleList(
            Sep(outputs if j else inputs, outputs, kernel, shape.step(j)) for j in range(repeats)
        )
        self.se1 = nn.Linear(outputs, outputs // 8, bias=False) if knob else None
        self.se2 = nn.Linear(outputs // 8, outputs, bias=False) if knob else None
        self.res = nn.Conv1d(inputs, outputs, 1, bias=False) if shortcut else None
        self.rbn = Norm(outputs, eps=1e-3, momentum=0.1) if shortcut else None
        self.show = None  # a function that wants to see what comes out, before the ReLU

    def volume(self, y, mask, n):
        """how loud every channel of a clip has to be: [batch, channels]"""
        average = (y * mask).float().sum(-1) / n[:, None]
        return torch.sigmoid(self.se2(F.relu(self.se1(average))))

    def forward(self, x, mask, n):
        y, mask_before = x, mask
        for j, conv in enumerate(self.convs):
            y, mask, n = conv(y, mask, n)
            if j < len(self.convs) - 1:
                y = F.relu(y)
        if self.se1 is not None:
            y = y * self.volume(y, mask, n)[:, :, None]
        if self.res is not None:
            y = y + self.rbn(self.res((x * mask_before)[:, :, :: self.stride]), mask)
        if self.show:
            self.show(y)
        return F.relu(y), mask, n


class Net(nn.Module):
    def __init__(self, pieces=512, chars=0, plan=PLAN, middle=MIDDLE):
        super().__init__()
        self.plan, self.middle = plan, middle
        self.register_buffer("strides", torch.tensor([shape.stride for shape in plan]))  # the weights do not show them
        self.blocks = nn.ModuleList()
        channels = 80
        for shape in plan:
            self.blocks.append(Block(channels, shape))
            channels = shape.outputs
        self.out = nn.Conv1d(channels, pieces + 1, 1)  # the last output means "nothing said" (the blank of CTC)
        self.mid_out = nn.Conv1d(plan[middle].outputs, chars + 1, 1) if chars else None

    def forward(self, x, n):
        """-> scores of the pieces, their n; while it trains also scores of the characters, their n"""
        mask, chars, chars_n = valid(n, x.shape[-1]), None, None
        for i, block in enumerate(self.blocks):
            x, mask, n = block(x, mask, n)
            if i == self.middle and self.mid_out is not None and self.training:
                chars, chars_n = self.mid_out(x), n
        return self.out(x), n, chars, chars_n


def plan_of(weights):
    """the plan of a saved Net or Chip: it may have fewer convolutions than PLAN, shorter kernels and other strides"""
    if "w.out" in weights:
        strides, names = weights["_extra_state"].get("strides"), ("w.{}_{}_dw", "w.{}_{}_pw", "w.{}_se1", "w.{}_res")
    else:
        strides, names = weights.get("strides"), ("convs.{}.dw", "convs.{}.pw", "se1", "res")
        names = ["blocks.{}." + name + ".weight" for name in names]
    strides = [shape.stride for shape in PLAN] if strides is None else [int(stride) for stride in strides]
    dw, pw, knob, shortcut = names
    plan = []
    for i, stride in enumerate(strides):
        repeats = sum(dw.format(i, j) in weights for j in range(9))
        outputs, kernel = len(weights[pw.format(i, 0)]), weights[dw.format(i, 0)].shape[-1]
        plan.append(Shape(outputs, repeats, kernel, stride, knob.format(i) in weights, shortcut.format(i) in weights))
    return plan


def restore(weights):
    """a Net out of its saved weights"""
    plan = plan_of(weights)
    weights = {"strides": torch.tensor([shape.stride for shape in plan]), **weights}
    chars = len(weights["mid_out.bias"]) - 1 if "mid_out.bias" in weights else 0
    with torch.random.fork_rng(devices=[]):  # a new Net draws random weights: that must not change a training
        net = Net(len(weights["out.bias"]) - 1, chars, plan)
    net.load_state_dict(weights)
    return net


def without(net, layers, volumes=None):
    """a copy of the network that lacks some parts. layers: {block: [which of its repeats, "knob", "shortcut"]}, never
    the last repeat of a block, nor one that makes the frames longer. volumes: what volumes() says. The average of a
    knob or shortcut that goes stays in the batch norm of the last repeat"""
    plan = []
    for i, shape in enumerate(net.plan):
        gone = layers.get(i, ())
        repeats = shape.repeats - sum(part not in ("knob", "shortcut") for part in gone)
        knob, shortcut = shape.knob and "knob" not in gone, shape.shortcut and "shortcut" not in gone
        plan.append(shape._replace(repeats=repeats, knob=knob, shortcut=shortcut))
    short = Net(net.out.out_channels - 1, net.mid_out.out_channels - 1 if net.mid_out else 0, plan, net.middle)
    weights, final = {}, {}
    for name, value in net.state_dict().items():
        part = name.split(".")
        if part[0] == "blocks":
            i, gone = int(part[1]), layers.get(int(part[1]), ())
            if part[2] in ("se1", "se2") and "knob" in gone or part[2] in ("res", "rbn") and "shortcut" in gone:
                continue
            if part[2] == "convs":
                j = int(part[3])
                if j in gone:
                    continue
                part[3] = str(j - sum(g < j for g in gone if isinstance(g, int)))
                final[i] = f"blocks.{i}.convs.{part[3]}.bn."
        weights[".".join(part)] = value.detach().clone()
    for i, gone in layers.items():
        block, scale, shift = net.blocks[i], final[i] + "weight", final[i] + "bias"
        if "shortcut" in gone and block.rbn is not None:
            weights[shift] += block.rbn.bias / (volumes[i] if block.se1 is not None else 1)
        if "knob" in gone and block.se1 is not None:
            weights[scale] *= volumes[i]
            weights[shift] *= volumes[i]
    short.load_state_dict(weights)
    return short


@torch.no_grad()
def volumes(net, speech):
    """-> {block: the average position of its volume knob for every channel}. speech: batches of features and frames"""
    seen, hooks = {}, []
    for i, block in enumerate(net.blocks):
        if block.se2 is not None:
            hooks.append(block.se2.register_forward_hook(lambda _, x, y, i=i: seen.setdefault(i, []).append(y.float())))
    for x, n in speech:
        net(x, n)
    for hook in hooks:
        hook.remove()
    return {i: torch.sigmoid(torch.cat(y)).mean(0) for i, y in seen.items()}


def coarser(kernel, times):
    """a depthwise kernel [channels, 1, taps] for sound with so many times fewer frames. What it did to the frames that
    are missing goes to their neighbours, the nearer one gets more of it"""
    half = kernel.shape[-1] // 2
    ends = -(-half // times)
    old, new = torch.arange(-half, half + 1) / times, torch.arange(-ends, ends + 1)
    share = (1 - (old[:, None] - new[None]).abs()).clamp(min=0)
    return kernel @ share.to(kernel)


def sooner(net, strides):
    """A copy of the network that makes its frames longer in other blocks than before, but in the end just as long. With
    long frames right from the start all the layers behind have less to do. No weight gets lost, except some taps of the
    kernels. The characters in the middle go: their frames would be too long"""
    plan, times, before, now = [], [], 1, 1  # frames of 10 ms in one frame
    for shape, stride in zip(net.plan, strides):
        new, times_here = shape._replace(stride=stride), []
        for j in range(shape.repeats):  # how much longer the frames get that this one reads
            times_here.append(now // before)
            before, now = before * shape.step(j), now * new.step(j)
        times.append(times_here)
        plan.append(new._replace(kernel=2 * -(-(shape.kernel // 2) // min(times_here)) + 1))
    assert before == now, "the last frames have to be as long as before"
    quick = Net(net.out.out_channels - 1, 0, plan, net.middle)
    weights = {name: value.clone() for name, value in net.state_dict().items() if not name.startswith("mid_out.")}
    for i, shape in enumerate(plan):
        for j in range(shape.repeats):
            name = f"blocks.{i}.convs.{j}.dw.weight"
            kernel = coarser(weights[name], times[i][j])
            weights[name] = F.pad(kernel, 2 * [(shape.kernel - kernel.shape[-1]) // 2])
    weights["strides"] = quick.strides
    quick.load_state_dict(weights)
    return quick


def tighter(net, taps):
    """a copy of the network with shorter kernels: only the middle of each one stays. taps: one number for each
    block"""
    plan = [shape._replace(kernel=kernel) for shape, kernel in zip(net.plan, taps)]
    short = Net(net.out.out_channels - 1, net.mid_out.out_channels - 1 if net.mid_out else 0, plan, net.middle)
    weights = net.state_dict()
    for name, whole in weights.items():
        if name.endswith(".dw.weight"):
            cut = (whole.shape[-1] - plan[int(name.split(".")[1])].kernel) // 2
            weights[name] = whole[:, :, cut : whole.shape[-1] - cut].clone()
    short.load_state_dict(weights)
    return short.to(net.out.weight.device)


def narrower(net, outputs, speech):
    """a copy of the network whose last block, the wide one, has fewer channels: those that tell the output layer most.
    speech: batches of features and their frames"""
    last, heard = net.blocks[-1], []
    keep = net.out.register_forward_pre_hook(lambda _, x: heard.append(x[0].float().pow(2).sum((0, 2))))
    with torch.no_grad():
        for x, n in speech:
            net(x, n)
    keep.remove()
    strength = sum(heard) * net.out.weight[:, :, 0].pow(2).sum(0)
    best = strength.argsort(descending=True)[:outputs].sort()[0]
    inner = last.se1.weight.norm(dim=1) * last.se2.weight.norm(dim=0)
    inner = inner.argsort(descending=True)[: outputs // 8].sort()[0]
    plan = net.plan[:-1] + [net.plan[-1]._replace(outputs=outputs)]
    small = Net(net.out.out_channels - 1, net.mid_out.out_channels - 1 if net.mid_out else 0, plan, net.middle)
    weights, block, final = net.state_dict(), f"blocks.{len(plan) - 1}", len(last.convs) - 1
    for name in (f"{block}.convs.{final}.pw.weight", f"{block}.se2.weight"):
        weights[name] = weights[name][best]
    for name in ("weight", "bias", "running_mean", "running_var"):
        weights[f"{block}.convs.{final}.bn.{name}"] = weights[f"{block}.convs.{final}.bn.{name}"][best]
    weights[f"{block}.se1.weight"] = weights[f"{block}.se1.weight"][inner][:, best]
    weights[f"{block}.se2.weight"] = weights[f"{block}.se2.weight"][:, inner]
    weights["out.weight"] = weights["out.weight"][:, best]
    small.load_state_dict(weights)
    return small.to(net.out.weight.device)


def load_english(net, checkpoint):
    """puts NVIDIA's weights into all layers but the two outputs, which stay new  -> everything in NVIDIA's file"""
    theirs, ours, used = torch.load(checkpoint, map_location="cpu", weights_only=True), {}, set()

    def take(their_name, our_name):
        ours[our_name] = theirs[their_name]
        used.add(their_name)

    def take_norm(their_name, our_name):
        for part in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
            take(f"{their_name}.{part}", f"{our_name}.{part}")

    for i, block in enumerate(net.blocks):
        encoder, layer = f"encoder.encoder.{i}", 0
        for j in range(len(block.convs)):
            take(f"{encoder}.mconv.{layer}.conv.weight", f"blocks.{i}.convs.{j}.dw.weight")
            take(f"{encoder}.mconv.{layer + 1}.conv.weight", f"blocks.{i}.convs.{j}.pw.weight")
            take_norm(f"{encoder}.mconv.{layer + 2}", f"blocks.{i}.convs.{j}.bn")
            layer += 3 if j == len(block.convs) - 1 else 5  # between two repeats lie a ReLU and a dropout
        take(f"{encoder}.mconv.{layer}.fc.0.weight", f"blocks.{i}.se1.weight")
        take(f"{encoder}.mconv.{layer}.fc.2.weight", f"blocks.{i}.se2.weight")
        if block.res is not None:
            take(f"{encoder}.res.0.0.conv.weight", f"blocks.{i}.res.weight")
            take_norm(f"{encoder}.res.0.1", f"blocks.{i}.rbn")
    left = [name for name in theirs if name not in used and not name.startswith(("decoder.", "preprocessor."))]
    assert not left, f"nobody takes these weights: {left[:5]}"
    result = net.load_state_dict(ours, strict=False)
    new = ("out.", "mid_out.", "strides")
    assert not result.unexpected_keys and all(name.startswith(new) for name in result.missing_keys), result
    return theirs


def english(folder):
    """NVIDIA's whole English recogniser  -> network, everything in its file, its 256 word pieces"""
    net = Net(256)
    weights = load_english(net, f"{folder}/model_weights.ckpt")
    net.out.weight.data.copy_(weights["decoder.decoder_layers.0.weight"])
    net.out.bias.data.copy_(weights["decoder.decoder_layers.0.bias"])
    return net.eval(), weights, open(f"{folder}/vocab.txt", encoding="utf8").read().split("\n")[:256]


class Mel(nn.Module):
    """NeMo's sound features: pre-emphasis 0.97, a Hann window of 25 ms in a 512-point FFT every 10 ms, 80
    slaney bands, log(x + 2^-24), then every band to mean 0 and deviation 1 over the clip. Window and bands come
    out of NVIDIA's file"""

    def __init__(self, weights):
        super().__init__()
        self.register_buffer("window", F.pad(weights["preprocessor.featurizer.window"].float(), (56, 56)))
        self.register_buffer("bands", weights["preprocessor.featurizer.fb"].float()[0])

    def forward(self, x, n, frames):
        """16-bit samples [batch, frames * 160], samples of each clip  -> [batch, 80, frames], frames of each
        clip"""
        x = x.float() / 32768
        x = torch.cat([x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]], 1) * valid(n, x.shape[1])[:, 0]
        n = n // 160 + 1
        mask = valid(n, frames).float()
        spectrum = torch.fft.rfft(F.pad(x, (256, 256)).unfold(1, 512, 160)[:, :frames] * self.window, dim=-1)
        y = torch.log((spectrum.real**2 + spectrum.imag**2) @ self.bands.T + 2.0**-24).transpose(1, 2)
        mean = (y * mask).sum(2, True) / n[:, None, None]
        deviation = torch.sqrt(((y - mean) ** 2 * mask).sum(2, True) / (n[:, None, None] - 1).clamp(min=1)) + 1e-5
        return (y - mean) / deviation * mask, n
