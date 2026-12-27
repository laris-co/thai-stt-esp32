# Parts after tlack/babytalk, export/ at 25c9a73: MIT, Copyright (c) 2026 Thomas Lackner, ../components/thai_stt/mmrt/LICENSE
"""Citrinet-256 in plain PyTorch: NVIDIA's English weights fit in, and MMRT can run the result on a chip.

80 bands of a log-mel spectrogram go in, a frame every 10 ms. A score for every word piece comes out, every 80
ms. A second, small output reads single characters in the middle of the network, every 40 ms: it only helps the
training and never goes to the chip.

Tensors are [batch, channels, frames]; n is the number of frames that belong to each clip, the rest is padding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# channels, repeats, kernel, stride of the 23 blocks of nvidia/stt_en_citrinet_256_ls
PLAN = [(256, 1, 5, 1)]
PLAN += [(256, 5, 11, 2)] + [(256, 5, kernel, 1) for kernel in (13, 15, 17, 19, 21)]
PLAN += [(256, 5, 13, 2)] + [(256, 5, kernel, 1) for kernel in (15, 17, 19, 21, 23, 25)]
PLAN += [(256, 5, 25, 2)] + [(256, 5, kernel, 1) for kernel in (27, 29, 31, 33, 35, 37, 39)]
PLAN += [(640, 1, 41, 1)]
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

    def __init__(self, inputs, outputs, repeats, kernel, stride):
        super().__init__()
        self.stride = stride
        last = repeats - 1
        self.convs = nn.ModuleList(
            Sep(outputs if j else inputs, outputs, kernel, stride if j == last else 1) for j in range(repeats)
        )
        self.se1 = nn.Linear(outputs, outputs // 8, bias=False)
        self.se2 = nn.Linear(outputs // 8, outputs, bias=False)
        self.res = nn.Conv1d(inputs, outputs, 1, bias=False) if repeats > 1 else None
        self.rbn = Norm(outputs, eps=1e-3, momentum=0.1) if repeats > 1 else None

    def forward(self, x, mask, n):
        y, mask_before = x, mask
        for j, conv in enumerate(self.convs):
            y, mask, n = conv(y, mask, n)
            if j < len(self.convs) - 1:
                y = F.relu(y)
        average = (y * mask).float().sum(-1) / n[:, None]
        y = y * torch.sigmoid(self.se2(F.relu(self.se1(average))))[:, :, None]
        if self.res is not None:
            y = y + self.rbn(self.res((x * mask_before)[:, :, :: self.stride]), mask)
        return F.relu(y), mask, n


class Net(nn.Module):
    def __init__(self, pieces=512, chars=0, plan=PLAN, middle=MIDDLE):
        super().__init__()
        self.plan, self.middle = plan, middle
        self.blocks = nn.ModuleList()
        channels = 80
        for outputs, repeats, kernel, stride in plan:
            self.blocks.append(Block(channels, outputs, repeats, kernel, stride))
            channels = outputs
        self.out = nn.Conv1d(channels, pieces + 1, 1)  # the last output means "nothing said" (the blank of CTC)
        self.mid_out = nn.Conv1d(plan[middle][0], chars + 1, 1) if chars else None

    def forward(self, x, n):
        """-> scores of the pieces, their n; while it trains also scores of the characters, their n"""
        mask, chars, chars_n = valid(n, x.shape[-1]), None, None
        for i, block in enumerate(self.blocks):
            x, mask, n = block(x, mask, n)
            if i == self.middle and self.mid_out is not None and self.training:
                chars, chars_n = self.mid_out(x), n
        return self.out(x), n, chars, chars_n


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
    assert not result.unexpected_keys and all(k.startswith(("out.", "mid_out.")) for k in result.missing_keys), result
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
