# Parts after tlack/babytalk, export/ at 25c9a73: MIT, Copyright (c) 2026 Thomas Lackner, ../components/thai_stt/mmrt/LICENSE
"""The network as the chip computes it: 8-bit activations, weights of 8 bits or 16 levels, every scale a power of two.

Chip(net)    folds the batch norms into the weights. forward() then gives the same whole numbers as the C code
             (MMRT, components/thai_stt/mmrt), with gradients that ignore the rounding
calibrate()  chooses the scales on real speech, rounds the weights with care and corrects what rounding has shifted
levels()     one k-means step for the 16 levels of every row of weights
write()      an .mmrt file for the engine
engine()     runs such a file through MMRT's own C code on this computer, to compare bit by bit

A number is stored as a whole number q and an exponent e: q * 2**e.

Layers are called "3.1.dw" and "3.1.pw" (block 3, repeat 1: depthwise and 1x1 convolution), "3.se1" and "3.se2" (the
volume knob of block 3), "3.res" (its shortcut) and "out". Activations are called "in", "3.1.d" and "3.1.p" (behind
these convolutions), "3.m", "3.h", "3.g" (in the volume knob), "3.z" (end of the block) and "y" (the scores).
"""

import ctypes
import struct
import subprocess
import tempfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from net import Net, plan_of, valid
from sets import C_CODE

LARGEST_BIAS = (1 << 19) - 1  # the S3 adds up in 20 bits
NONE = 0xFFFFFFFF  # "no weights" in an .mmrt file


def rounded(values, exponent, lowest=-128):
    """to whole numbers of 8 bits, half rounds up as in the engine, and back. The gradient passes where nothing
    is cut off"""
    scaled = values * 2.0**-exponent
    inside = scaled.clamp(lowest, 127)
    return (inside + (torch.floor(scaled + 0.5).clamp(lowest, 127) - inside).detach()) * 2.0**exponent


def exactly(whole, values):
    """whole numbers with the gradient of the values that they stand for. In this order nothing is lost, even when a
    value is a million times larger than its whole number may be: that happens where a volume knob is always zero"""
    return whole + (values - values.detach())


def smallest_exponent(values, largest, least):
    """the smallest one with which all values stay within `largest`; values below `least` count as that"""
    return int(np.ceil(np.log2(max(float(values.abs().max()), least) / largest)))


def borders(levels):
    """halfway between neighbouring levels, for every row"""
    return ((levels[:, 1:] + levels[:, :-1]) / 2).contiguous()


def key(layer):
    return layer.replace(".", "_")  # PyTorch allows no dots in the names of parameters


class Chip(nn.Module):
    def __init__(self, net, int8=("0.0.pw", "out"), bits=8):
        """net: a trained Net. int8: 1x1 layers that keep 8-bit weights when bits is 4. (Layers with 32 inputs
        or fewer keep them anyway: there the table of levels would cost more than it saves)"""
        super().__init__()
        self.plan, self.keep, self.bits = net.plan, int8, bits
        self.w = nn.ParameterDict()  # weights [outputs, inputs], of depthwise layers [channels, kernel]
        self.b = nn.ParameterDict()  # biases
        self.e = {}  # exponents: of activations, and of the weights of layer x as "w.x"
        self.book = {}  # 4-bit layers: the 16 levels of every row
        self.power = {}  # 4-bit layers: how strong every input is, on average 1
        self.quant = True  # False: compute without any rounding
        self.seen = None  # samples of all activations, while calibrate() watches
        self.products = None  # the sums that gptq() needs, while it collects them
        self.rate, self.exact_bias = 0, None  # for fix()

        def put(layer, weight, bias=None):
            self.w[key(layer)] = nn.Parameter(weight.detach().clone().float())
            if bias is not None:
                self.b[key(layer)] = nn.Parameter(bias.detach().clone().float())

        def fold(layer, conv, norm):
            """a 1x1 convolution with the batch norm behind it: one convolution with a bias"""
            scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
            put(layer, conv.weight[:, :, 0] * scale[:, None], norm.bias - norm.running_mean * scale)

        for i, block in enumerate(net.blocks):
            for j, conv in enumerate(block.convs):
                put(f"{i}.{j}.dw", conv.dw.weight[:, 0])
                fold(f"{i}.{j}.pw", conv.pw, conv.bn)
            if block.se1 is not None:
                put(f"{i}.se1", block.se1.weight)
                put(f"{i}.se2", block.se2.weight)
            if block.res is not None:
                fold(f"{i}.res", block.res, block.rbn)
        put("out", net.out.weight[:, :, 0], net.out.bias)

    def layers(self):
        for i, shape in enumerate(self.plan):
            for j in range(shape.repeats):
                yield f"{i}.{j}.dw"
                yield f"{i}.{j}.pw"
            if shape.knob:
                yield f"{i}.se1"
                yield f"{i}.se2"
            if shape.shortcut:
                yield f"{i}.res"
        yield "out"

    def around(self, layer):
        """the names of the activations before and behind a layer"""
        if layer == "out":
            return self.behind(len(self.plan) - 1), "y"
        i, *rest = layer.split(".")
        before_block = "in" if i == "0" else self.behind(int(i) - 1)
        if rest == ["se1"]:
            return f"{i}.m", f"{i}.h"
        if rest == ["se2"]:
            return f"{i}.h", f"{i}.g"
        if rest == ["res"]:
            return before_block, f"{i}.z"
        j, kind = rest
        if kind == "pw":
            shape = self.plan[int(i)]  # into a sum both sides have to come with the same exponent
            sum_next = int(j) == shape.repeats - 1 and shape.shortcut and not shape.knob
            return f"{i}.{j}.d", f"{i}.z" if sum_next else f"{i}.{j}.p"
        return before_block if j == "0" else f"{i}.{int(j) - 1}.p", f"{i}.{j}.d"

    def behind(self, i):
        """the name of what comes out of block i"""
        return f"{i}.z" if self.plan[i].end else f"{i}.{self.plan[i].repeats - 1}.p"

    def four(self, layer):
        """has this layer weights of 4 bits, that is 16 levels?"""
        if self.bits != 4 or layer.endswith("dw") or layer in self.keep:
            return False
        return self.w[key(layer)].shape[1] > 32

    # ---- computing

    def act(self, name, values, lowest=-128):
        """an activation: noted down while calibrate() watches, rounded otherwise.  lowest = 0: with a ReLU"""
        if self.seen is not None:
            self.note(name, values, lowest)
        if self.quant:
            return rounded(values, self.e[name], lowest)
        return values.clamp(min=0) if lowest == 0 else values

    def note(self, name, values, lowest):
        """keeps a random part of the values"""
        values = values.detach()
        values = values.transpose(1, 2).flatten(0, 1) if name == "y" else values.flatten()  # whole frames of scores
        most = 3000 if name == "y" else 20000
        if name == "y" or len(values) > most:
            values = values[torch.randint(len(values), (most,), device=values.device)]
        self.seen.setdefault(name, [lowest, []])[1].append(values)

    def weight(self, layer):
        weight = self.w[key(layer)]
        if not self.quant:
            return weight
        exponent = self.e["w." + layer]
        scaled = weight * 2.0**-exponent
        if self.four(layer):
            levels = self.book[layer]
            whole = torch.gather(levels, 1, torch.searchsorted(borders(levels), scaled.detach().contiguous()))
        else:
            whole = scaled.detach().round().clamp(-128, 127)
        return exactly(whole, scaled) * 2.0**exponent

    def pointwise(self, layer, x, x_name):
        """a 1x1 convolution, not rounded yet; the bias is a whole number at the scale of the products"""
        if self.products is not None and layer in self.products:
            frames = x.transpose(1, 2).flatten(0, 1)
            self.products[layer] = self.products[layer] + frames.T @ frames
        bias = self.b[key(layer)] if key(layer) in self.b else None
        if bias is not None and self.quant:
            unit = 2.0 ** (self.e[x_name] + self.e["w." + layer])
            scaled = bias / unit
            bias = exactly(scaled.detach().round().clamp(-LARGEST_BIAS, LARGEST_BIAS), scaled) * unit
        y = F.conv1d(x, self.weight(layer)[:, :, None], bias)
        if self.rate and bias is not None:
            exact = F.conv1d(x, self.w[key(layer)][:, :, None], self.exact_bias[layer])
            missing = (exact - y).mean((0, 2)) * self.rate
            self.b[key(layer)] += missing
            y = y + missing[None, :, None]
        return y

    def forward(self, x, n):
        """as Net.forward(), without the characters"""
        mask = valid(n, x.shape[-1])
        x, x_name = self.act("in", x) * mask, "in"
        for i, shape in enumerate(self.plan):
            kernel, before, before_name = shape.kernel, x, x_name
            for j in range(shape.repeats):
                last = j == shape.repeats - 1
                weight = self.weight(f"{i}.{j}.dw")
                x = F.conv1d(x, weight[:, None], None, shape.step(j), kernel // 2, groups=len(weight))
                if shape.step(j) == 2:
                    n = (n - 1) // 2 + 1
                    mask = valid(n, x.shape[-1])
                x = self.act(f"{i}.{j}.d", x) * mask
                layer = f"{i}.{j}.pw"
                x = self.pointwise(layer, x, f"{i}.{j}.d")
                x = self.act(self.around(layer)[1], x, -128 if last and shape.end else 0) * mask
            x_name = self.behind(i)
            if not shape.end:
                continue
            if shape.knob:
                volume = self.act(f"{i}.m", (x * mask).sum(-1, True) / n[:, None, None])
                volume = self.act(f"{i}.h", self.pointwise(f"{i}.se1", volume, f"{i}.m"), 0)
                volume = torch.sigmoid(self.act(f"{i}.g", self.pointwise(f"{i}.se2", volume, f"{i}.h")))
                if self.quant:  # the chip looks the sigmoid up in a table, in steps of 1/128
                    volume = volume + (torch.floor(volume * 128 + 0.5).clamp(0, 127) / 128 - volume).detach()
                x = self.act(f"{i}.z", x * volume)
            if shape.shortcut:
                shortcut = self.pointwise(f"{i}.res", before[:, :, :: abs(shape.stride)], before_name)
                x = self.act(f"{i}.z", x + self.act(f"{i}.z", shortcut))
            x = F.relu(x) * mask
        y = self.act("y", self.pointwise("out", x, x_name))
        return (y + self.tie(y) if self.quant else y), n, None, None

    def tie(self, y):
        """a hair more for "nothing said", the last output: it wins when rounding makes scores equal, as in the
        chip"""
        extra = torch.zeros(y.shape[1], device=y.device)
        extra[-1] = 2.0 ** (self.e["y"] - 6)
        return extra[None, :, None]

    # ---- choosing scales and levels

    @torch.no_grad()
    def calibrate(self, batches):
        """batches: [(features, frames)] of real speech"""
        quant, self.quant, self.seen = self.quant, False, {}
        for x, n in batches:
            self(x, n)
        for name, (lowest, values) in self.seen.items():
            values = torch.cat(values)
            top = smallest_exponent(values.clamp(min=0) if lowest == 0 else values, 127, 1e-6)
            self.e[name] = self.best_for_scores(values, top) if name == "y" else self.best(values, top, lowest)
        self.seen, self.quant = None, quant
        self.scale_weights()
        if self.bits == 4:
            self.gptq(batches)
        self.fix(batches)

    @staticmethod
    def best(values, top, lowest):
        """the exponent with the smallest squared error"""
        values = values.clamp(min=0) if lowest == 0 else values
        return min(range(top - 5, top + 1), key=lambda e: float(((rounded(values, e, lowest) - values) ** 2).mean()))

    @staticmethod
    def best_for_scores(scores, top):
        """the exponent that changes the winner in the fewest frames; when scores are equal, "nothing said" wins"""
        nothing, winner = scores.shape[1] - 1, scores.argmax(1)

        def same(exponent):
            y = rounded(scores, exponent)
            return int((torch.where(y[:, nothing] >= y.max(1)[0], nothing, y.argmax(1)) == winner).sum())

        return max(range(-6, top + 1), key=lambda exponent: (same(exponent), -exponent))

    @torch.no_grad()
    def scale_weights(self):
        """exponents for the weights, and the first 16 levels of every row of a 4-bit layer"""
        for layer in self.layers():
            weight = self.w[key(layer)]
            exponent = smallest_exponent(weight, 127.49, 1e-9)
            if not self.four(layer):
                exponent = min(
                    range(exponent - 3, exponent + 1),
                    key=lambda e: float(((weight * 2.0**-e).round().clamp(-128, 127) * 2.0**e - weight).pow(2).mean()),
                )
            before, behind = self.around(layer)
            most = self.e[behind] - self.e[before]
            # The engine shifts sums by 0 to 12 bits. With 12 at most, every sum that fits the output fits 20 bits, too
            exponent = self.e["w." + layer] = min(max(exponent, most - 12), most)
            if self.four(layer):
                at = (torch.arange(16, device=weight.device) + 0.5) / 16
                self.book[layer] = torch.quantile((weight * 2.0**-exponent).contiguous(), at, dim=1).T.contiguous()
        for _ in range(25):
            self.levels()

    @torch.no_grad()
    def levels(self, only=None):
        """one k-means step on the 16 levels of each row, which stay whole numbers. Weights of strong inputs
        count more"""
        for layer in [only] if only else self.book:
            levels = self.book[layer]
            weight = (self.w[key(layer)] * 2.0 ** -self.e["w." + layer]).contiguous()
            power = self.power[layer][None].expand_as(weight) if layer in self.power else torch.ones_like(weight)
            nearest = torch.searchsorted(borders(levels), weight)
            count = torch.zeros_like(levels).scatter_add_(1, nearest, power)
            total = torch.zeros_like(levels).scatter_add_(1, nearest, weight * power)
            # A level that no weight is near stays where it is
            levels = torch.where(count > 0, total / count.clamp(min=1e-9), levels)
            self.book[layer] = levels.round().clamp(-128, 127).sort(1)[0].contiguous()

    @torch.no_grad()
    def gptq(self, batches, damp=0.01):
        """Sixteen levels a row are too few for plain rounding: the text falls apart. So the weights of a layer
        are rounded one input after the other, the strongest first, and the weights still to come take over the
        error, as far as the inputs move together in real speech (GPTQ, Frantar and others, 2022; to use it here
        was BabyTalk's idea)"""
        self.bits, self.products = 8, dict.fromkeys(self.book, 0)
        for x, n in batches:
            self(x, n)
        self.bits, products, self.products = 4, self.products, None
        for layer, product in products.items():
            weight = self.w[key(layer)]
            unit = 2.0 ** -self.e["w." + layer]
            product = product.cpu().double()
            strength = product.diag().clone()
            order = strength.argsort(descending=True)
            product = product[order][:, order]
            rest = (weight * unit).cpu()[:, order]
            silent = product.diag() == 0  # inputs that are always zero
            product[silent, silent] = 1
            rest[:, silent] = 0
            damped = product + damp * strength.mean() * torch.eye(len(strength), dtype=product.dtype)
            share = torch.linalg.cholesky(torch.linalg.inv(damped)).T.float()
            self.power[layer] = (strength / strength.mean()).float().clamp(min=1e-6).to(weight.device)
            for _ in range(40):
                self.levels(layer)
            levels = self.book[layer].cpu()
            between = borders(levels)
            done = torch.zeros_like(rest)
            for i in range(len(strength)):
                column = rest[:, i : i + 1].contiguous()
                done[:, i] = column[:, 0]  # the exact weight: weight() rounds it to the same level again
                error = column - levels.gather(1, torch.searchsorted(between, column))
                rest[:, i + 1 :] -= error / share[i, i] * share[i, i + 1 :][None]
            weight[:, order.to(weight.device)] = done.to(weight.device) / unit

    @torch.no_grad()
    def fix(self, batches):
        """Rounded weights shift the average of every channel a little, always in the same direction, and 22
        blocks add that up. Every layer gets it back through its bias: exact and rounded weights on the same
        input, averaged over real speech.

        (To compare with the averages of the full-precision network does not work: a few frames have huge values
        there, which the chip rightly cuts off.) Only once: a second time it would begin with its own result and overdo
        it."""
        self.exact_bias = {
            layer: self.b[key(layer)].detach().clone() for layer in self.layers() if key(layer) in self.b
        }
        for i, (x, n) in enumerate(batches):
            self.rate = 1 / (i + 1)
            self(x, n)
        self.rate, self.exact_bias = 0, None

    # ---- in and out: exponents and levels travel with the weights

    def get_extra_state(self):
        return {
            "e": dict(self.e),
            "book": {layer: levels.detach().cpu().clone() for layer, levels in self.book.items()},
            "power": {layer: power.detach().cpu().clone() for layer, power in self.power.items()},
            "bits": self.bits,
            "keep": list(self.keep),
            "strides": [shape.stride for shape in self.plan],
        }

    def set_extra_state(self, state):
        self.e, self.bits, self.keep = dict(state["e"]), state["bits"], tuple(state["keep"])
        where = self.w["out"].device
        self.book = {layer: levels.to(where) for layer, levels in state["book"].items()}
        self.power = {layer: power.to(where) for layer, power in state["power"].items()}

    @staticmethod
    def load(weights, where="cpu"):
        with torch.random.fork_rng(devices=[]):  # a new Net draws random weights: that must not change a training
            chip = Chip(Net(weights["w.out"].shape[0] - 1, plan=plan_of(weights))).to(where)
        chip.load_state_dict(weights)
        return chip.eval()

    @torch.no_grad()
    def write(self, path):
        """an .mmrt file (mmrt/mmrt.h describes it)  -> its size in bytes"""
        file = File()
        x = file.tensor(80, self.e["in"])
        for i, shape in enumerate(self.plan):
            outputs, before = shape.outputs, x
            for j in range(shape.repeats):
                last = j == shape.repeats - 1
                x = self.write_depthwise(file, f"{i}.{j}.dw", x, shape.step(j))
                x = self.write_pointwise(file, f"{i}.{j}.pw", x, relu=not (last and shape.end))
            if not shape.end:
                continue
            z = self.e[f"{i}.z"]
            if shape.knob:
                volume = file.op(3, x, file.tensor(outputs, self.e[f"{i}.m"]), exponent_a=file.exponent[x])
                volume = self.write_pointwise(file, f"{i}.se1", volume, relu=True)
                volume = self.write_pointwise(file, f"{i}.se2", volume)
                volume = file.table(volume, lambda v: 1 / (1 + np.exp(-v)), -7)
                x = file.op(5, x, file.tensor(outputs, z), volume, exponent_a=file.exponent[x], exponent_b=-7)
            if shape.shortcut:
                shortcut = self.write_pointwise(file, f"{i}.res", before, stride=abs(shape.stride))
                x = file.op(6, x, file.tensor(outputs, z), shortcut, exponent_a=z, exponent_b=z)
            x = file.table(x, lambda v: np.maximum(v, 0), z)
        y = self.write_pointwise(file, "out", x)
        return file.save(path, y, len(self.w["out"]))

    def whole(self, layer):
        """the weights as whole numbers"""
        return torch.round(self.weight(layer) * 2.0 ** -self.e["w." + layer]).cpu().numpy().astype(np.int8)

    def shift(self, file, layer, x):
        """by how many bits the engine shifts the sums of a layer"""
        shift = self.e[self.around(layer)[1]] - file.exponent[x] - self.e["w." + layer]
        assert 0 <= shift <= 12, (layer, shift)
        return shift

    def write_depthwise(self, file, layer, x, stride):
        weight = self.whole(layer)
        channels, kernel = weight.shape
        out = file.tensor(channels, self.e[self.around(layer)[1]])
        lanes = file.add(weight.reshape(channels // 16, 16, kernel).transpose(0, 2, 1))
        shift = self.shift(file, layer, x)
        return file.op(1, x, out, kernel=kernel, stride=stride, pad=kernel // 2, shift=shift, weights=lanes)

    def write_pointwise(self, file, layer, x, relu=False, stride=1):
        weight = self.whole(layer)
        outputs, inputs = weight.shape
        groups = -(-outputs // 16)  # the engine computes 16 outputs at a time: fill up with zeros
        lanes = np.zeros((groups * 16, inputs), np.int8)
        lanes[:outputs] = weight
        lanes = lanes.reshape(groups, 16, inputs).transpose(0, 2, 1)
        out = file.tensor(groups * 16, self.e[self.around(layer)[1]])
        shift = self.shift(file, layer, x)
        four = self.four(layer)
        weights = file.add(self.packed(layer, lanes) if four else lanes)
        bias = NONE
        if key(layer) in self.b:
            unit = 2.0 ** (file.exponent[x] + self.e["w." + layer])
            whole = torch.round(self.b[key(layer)] / unit).clamp(-LARGEST_BIAS, LARGEST_BIAS)
            values = np.full(groups * 16, -LARGEST_BIAS, np.int32)
            values[:outputs] = whole.cpu().numpy()
            bias = file.add(values)
        return file.op(
            2, x, out, relu=int(relu), kernel=1, stride=stride, shift=shift, four=int(four), weights=weights, bias=bias
        )

    def packed(self, layer, lanes):
        """4-bit weights: for every 16 outputs their 16 x 16 levels, then the numbers of the levels, two in a byte"""
        levels = self.book[layer].cpu().numpy()
        levels = np.concatenate([levels, np.zeros((len(lanes) * 16 - len(levels), 16), levels.dtype)]).astype(np.int8)
        out = b""
        for group, table in zip(lanes, levels.reshape(-1, 16, 16)):
            number = np.stack([np.searchsorted(table[k], group[:, k]) for k in range(16)], 1).astype(np.uint8)
            assert (table[np.arange(16)[None], number] == group).all()
            out += table.tobytes() + (number[:, 0::2] | number[:, 1::2] << 4).tobytes()
        return out


class File:
    """An .mmrt file in the making: a header, tensors, operations one after the other, then all weights"""

    def __init__(self):
        self.channels, self.exponent = [], []  # of every tensor
        self.ops, self.weights, self.tables = b"", bytearray(), {}

    def tensor(self, channels, exponent):
        self.channels.append(channels)
        self.exponent.append(exponent)
        return len(self.channels) - 1

    def add(self, data):
        """puts an array or bytes behind the weights  -> where"""
        at = len(self.weights)
        self.weights += padded(data if isinstance(data, bytes) else np.ascontiguousarray(data).tobytes())
        return at

    def op(self, kind, x, out, second=0xFFFF, *, relu=0, kernel=0, stride=1, pad=0, shift=0, four=0, **more):
        """one operation (mmrt_op_t). kind: 1 depthwise, 2 1x1 convolution, 3 mean over time, 4 table, 5
        multiply, 6 add"""
        a, b = more.get("exponent_a", 0), more.get("exponent_b", 0)
        weights, bias = more.get("weights", NONE), more.get("bias", NONE)
        numbers = kind, relu, kernel, stride, pad, shift, a, b, self.exponent[out], four, x, second, out, weights, bias
        self.ops += struct.pack("<BBBBbbbbbB2xHHHxxII", *numbers)
        return out

    def table(self, x, function, exponent):
        """a function of one 8-bit number, as a table of its 256 results; equal tables are stored once"""
        values = function(np.arange(-128, 128) * 2.0 ** self.exponent[x])
        values = np.clip(np.floor(values * 2.0**-exponent + 0.5), -128, 127).astype(np.int8).tobytes()
        if values not in self.tables:
            self.tables[values] = self.add(values)
        return self.op(4, x, self.tensor(self.channels[x], exponent), weights=self.tables[values])

    def save(self, path, y, outputs):
        tensors = b"".join(struct.pack("<Hbx", *tensor) for tensor in zip(self.channels, self.exponent))
        at = [64, 64 + len(padded(tensors))]
        at.append(at[1] + len(padded(self.ops)))
        count = len(self.channels), len(self.ops) // 28
        header = struct.pack("<16I", 0x54524D4D, 2, *count, 0, y, *at, len(self.weights), outputs, 0, 0, 0, 0, 0)
        data = header + padded(tensors) + padded(self.ops) + bytes(self.weights)
        with open(path, "wb") as f:
            f.write(data)
        return len(data)


def padded(data):
    return data + b"\0" * (-len(data) % 16)


def engine():
    """MMRT's portable C code as a library  -> a function that runs a file:

    run(file, features [frames, 80] of 8 bits)  -> scores of 8 bits [frames of 80 ms, outputs]"""
    sources = [f"{C_CODE}/mmrt/{name}.c" for name in ("mmrt", "mmrt_ref", "mmrt_port")]
    with tempfile.TemporaryDirectory() as folder:  # nobody needs the file once it is loaded
        library = f"{folder}/mmrt.so"
        build = ["cc", "-O3", "-shared", "-fPIC", "-I", f"{C_CODE}/mmrt", "-o", library, *sources, "-lm"]
        subprocess.run(build, check=True)
        lib, c = ctypes.CDLL(library), ctypes.CDLL(None)
    c.aligned_alloc.restype = ctypes.c_void_p
    c.aligned_alloc.argtypes = [ctypes.c_size_t] * 2
    c.free.argtypes = [ctypes.c_void_p]
    take = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_size_t)(lambda n: c.aligned_alloc(16, (n + 15) // 16 * 16 or 16))
    give = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(lambda p: c.free(p))
    lib.mmrt_run.restype = ctypes.POINTER(ctypes.c_int8)

    def aligned(array, to):
        """a copy that begins at a multiple of `to` bytes"""
        room = np.zeros(array.nbytes + to, np.uint8)
        room = room[-room.ctypes.data % to :][: array.nbytes]
        room[:] = np.frombuffer(array.tobytes(), np.uint8)
        return room

    def run(path, features, reference=False):
        """reference: the plain C code that defines the result, otherwise the faster one for PCs"""
        file = aligned(np.fromfile(path, np.uint8), 64)
        model, frames = (ctypes.c_uint8 * 512)(), ctypes.c_int()
        if lib.mmrt_open(model, ctypes.c_void_p(file.ctypes.data), ctypes.c_size_t(len(file))) != 0:
            raise ValueError(f"{path}: not a network that this engine can run")
        ctypes.c_int.in_dll(lib, "mmrt_use_ref").value = int(reference)
        x = aligned(features.astype(np.int8), 16)
        y = lib.mmrt_run(model, ctypes.c_void_p(x.ctypes.data), len(features), ctypes.byref(frames), take, give)
        header = struct.unpack("<16I", file[:64].tobytes())
        channels = struct.unpack_from("<H", file, header[6] + 4 * header[5])[0]
        scores = np.ctypeslib.as_array(y, shape=(frames.value, channels)).copy()[:, : header[10]]
        lib.mmrt_close(model, give)
        return scores

    return run
