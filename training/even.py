"""Gives every channel its share of the 8 bits. The chip computes not one step more for it.

On the chip all numbers of a tensor have the same exponent. A quiet channel beside a loud one then has only a few
different values left, and what it says drowns in rounding. But a channel may get louder in one layer if the next layer
takes that back: a ReLU, a volume knob and a convolution over time let a factor pass. Before anything is rounded such
factors change nothing, so we are free to choose them.

Which ones lose least? Rounding in steps of size d makes errors with a variance of d * d / 12, and an error costs about
half its variance times the squared slope of the loss at that place. The slopes come out of one pass backward, with
labels drawn from the network's own scores. Then the sum of all these costs is a formula of the factors, and gradient
descent finds good ones within seconds. Larger factors make the values of a channel finer and the weights behind it
coarser: it's a balance.

train.py --chip does this before anything is rounded."""

import math

import torch
import torch.nn.functional as F

from chip import key
from net import valid

LOUDEST = math.log2(127)  # the largest whole number of 8 bits
SIXTEEN = 0.0115  # variance of the error when 16 good levels stand for bell-shaped numbers with a variance of 1


def slopes(chip, batches):
    """what rounding would meet, without rounding anything  -> {activation: [(largest value, squared slope) of its
    channels, for every place where it is rounded]}, {layer: squared slopes of its weights}. Per frame of the scores"""
    places, largest, steep, frames = [], {}, {}, 0

    def look(name, values, lowest=-128):
        values = values.clamp(min=0) if lowest == 0 else values * 1.0
        values.retain_grad()
        places.append((name, values))
        return values

    chip.act, chip.quant = look, False
    weights = {layer: 0 for layer in chip.layers()}
    for x, n in batches:
        places.clear()
        with torch.enable_grad():
            scores, scores_n, *_ = chip(x.detach().clone().requires_grad_(True), n)
            chances = scores.float().log_softmax(1)
            labels = torch.distributions.Categorical(logits=chances.detach().transpose(1, 2)).sample()
            inside = valid(scores_n, scores.shape[-1])
            loss = -(chances.gather(1, labels[:, None]) * inside).sum()
            slope = torch.autograd.grad(loss, [chip.w[key(layer)] for layer in weights], retain_graph=True)
            loss.backward()
        chip.zero_grad(set_to_none=True)
        frames += int(inside.sum())
        for layer, one in zip(weights, slope):
            weights[layer] = weights[layer] + one.square()
        count = {}
        for name, values in places:
            place = name, count.setdefault(name, 0)
            count[name] += 1
            largest.setdefault(place, []).append(values.detach().abs().amax((0, 2)))
            steep[place] = steep.get(place, 0) + (values.grad.square() * (values != 0)).sum((0, 2))
    del chip.act  # the method of the class again
    chip.quant = True
    activations = {}
    for place, tops in largest.items():
        activations.setdefault(place[0], []).append((torch.stack(tops).mean(0), steep[place] / frames))
    return activations, {layer: one / frames for layer, one in weights.items()}


def owners(chip):
    """-> {activation: which factors it has}. The features, the scores and the position of the volume knobs have none"""
    of = {}
    for i, shape in enumerate(chip.plan):
        for j in range(shape.repeats):
            of[f"{i}.{j}.d"], of[f"{i}.{j}.p"] = f"{i}.{j}.d", f"{i}.{j}.p"
        if shape.end:  # what comes out of the last convolution goes through the knob and into the sum with the shortcut
            of[f"{i}.{shape.repeats - 1}.p"] = of[f"{i}.m"] = of[f"{i}.z"] = f"{i}.z"
        if shape.knob:
            of[f"{i}.h"] = f"{i}.h"
    return of


class Costs:
    """The formula. Every tensor is a table [rows, columns]: weights [outputs, inputs] or [channels, taps], values
    [channels, places]. Its rows get a factor, and its rows or columns lose the one of the layer before. Tables of the
    same size are computed together"""

    def __init__(self, chip, batches):
        activations, weights = slopes(chip, batches)
        where, of = chip.w["out"].device, owners(chip)
        self.names = sorted(set(of.values()))
        number = {name: i for i, name in enumerate(self.names)}
        none = len(number)  # a row of the factors that is always 1
        self.widest = max(len(places[0][0]) for places in activations.values())
        self.logs = torch.zeros(none, self.widest, device=where, requires_grad=True)  # log2 of all factors
        groups = {}

        def table(name, values, slope, up, down, by_row, four=False):
            """values, slope: [rows, columns]; up, down: whose factors the rows get, and whose are taken back"""
            up, down = number.get(of.get(up), none), number.get(of.get(down), none)
            size = values.abs().clamp(min=1e-12).log2()
            groups.setdefault((*values.shape, by_row, four), []).append((name, size, slope, up, down))

        for name, places in activations.items():
            if name in of:
                table(name, *(torch.stack(both, 1) for both in zip(*places)), name, None, True)
        for layer, slope in weights.items():
            before, behind = chip.around(layer)
            by_row = layer.endswith("dw")
            table("w." + layer, chip.w[key(layer)].detach(), slope, behind, before, by_row, chip.four(layer))
        self.groups = []
        for (_, _, by_row, four), tables in groups.items():
            names, size, slope, up, down = zip(*tables)
            owners_of = torch.tensor(up, device=where), torch.tensor(down, device=where)
            self.groups.append((names, torch.stack(size), torch.stack(slope), *owners_of, by_row, four))

    def moved(self):
        """for every group: names, log2 of the numbers, slopes, log2 of what every number is multiplied with, 4 bits?"""
        logs = torch.cat([self.logs, self.logs.new_zeros(1, self.widest)])
        for names, size, slope, up, down, by_row, four in self.groups:
            _, rows, columns = size.shape
            move = logs[up][:, :rows, None] - (logs[down][:, :rows, None] if by_row else logs[down][:, None, :columns])
            yield names, size + move, slope, move, four

    def __call__(self, soft=None, exponents=None):
        """what rounding costs, a frame of the scores on average. soft: with steps of any size, and a maximum that lets
        all large numbers have a say. exponents: with these. Otherwise every tensor has the smallest that fits"""
        total = 0
        for names, size, slope, move, four in self.moved():
            flat = size.flatten(1)
            if soft:
                step = torch.logsumexp(flat * soft * math.log(2), 1) / soft / math.log(2) - LOUDEST
            elif exponents:
                step = torch.tensor([exponents[name] for name in names], device=size.device)
                too_large = F.relu(flat - LOUDEST - step[:, None] + 0.01)
                total = total + 30 * too_large.square().sum()
            else:
                step = torch.ceil(flat.amax(1) - LOUDEST)
            total = total + (slope * 4 ** (step[:, None, None] - move)).sum() / 24
            if four:  # there the 16 levels of a row are what counts most
                total = total + (slope * SIXTEEN * (4**size).mean(2, True) * 4**-move).sum() / 2
        return total

    @torch.no_grad()
    def exponents(self):
        steps = {}
        for names, size, *_ in self.moved():
            steps.update(zip(names, torch.ceil(size.flatten(1).amax(1) - LOUDEST).tolist()))
        return steps

    @torch.no_grad()
    def fit(self):
        """One more factor for all channels of an activation together, so that the largest numbers come to lie just
        below a power of two. Two things decide that for a tensor: the largest number, and what steps of size 1 cost"""
        top, price, moves, near = {}, {}, {}, {}
        for (names, _, _, up, down, *_), (_, size, slope, move, _) in zip(self.groups, self.moved()):
            tops, prices = size.flatten(1).amax(1) - LOUDEST, (slope * 4**-move).sum((1, 2))
            for name, *numbers, u, d in zip(names, tops.tolist(), prices.tolist(), up.tolist(), down.tolist()):
                top[name], price[name] = numbers
                moves[name] = [(who, sign) for who, sign in ((u, 1), (d, -1)) if who < len(self.names)]
                for who, _ in moves[name]:
                    near.setdefault(who, []).append(name)
        more = dict.fromkeys(near, 0.0)

        def cost(names, who, much):
            total = 0
            for name in names:
                move = sum(sign * (much if other == who else more[other]) for other, sign in moves[name])
                total += price[name] * 4.0 ** (math.ceil(top[name] + move - 1e-6) - move)
            return total

        for _ in range(30):
            before = dict(more)
            for who, names in near.items():
                more[who] = min((k / 16 for k in range(-16, 17)), key=lambda much: (cost(names, who, much), abs(much)))
            if more == before:
                break
        for who, much in more.items():
            self.logs[who] += much

    def descend(self, steps, rate, limit=6, **how):
        """gradient descent on the logs; keeps what it had when that was better with whole exponents"""
        with torch.no_grad():
            before, was = self.logs.clone(), float(self())
        optimizer = torch.optim.Adam([self.logs], rate)
        for k in range(steps):
            optimizer.param_groups[0]["lr"] = rate * (0.52 + 0.48 * math.cos(math.pi * k / steps))
            soft = {"soft": 8 * 8 ** (k / steps)} if not how else how
            optimizer.zero_grad()
            self(**soft).log().backward()
            optimizer.step()
            with torch.no_grad():
                self.logs.clamp_(-limit, limit)
        with torch.no_grad():
            if float(self()) > was:
                self.logs.copy_(before)


def even(chip, batches, say=print):
    """multiplies the weights of a new Chip with good factors, before it has any scales. batches: features and frames"""
    costs = Costs(chip, batches)
    with torch.no_grad():
        before = float(costs())
    costs.descend(500, 0.05)
    for _ in range(3):
        costs.fit()
        costs.descend(200, 0.02, exponents=costs.exponents())
    costs.fit()
    of, number = owners(chip), {name: i for i, name in enumerate(costs.names)}
    with torch.no_grad():
        say(f"equal channels: rounding costs {float(costs()):.4f} instead of {before:.4f} (nats a frame, estimated)")

        def factors(name, channels):
            return 2 ** costs.logs[number[of[name]], :channels] if name in of else costs.logs.new_ones(channels)

        for layer in chip.layers():
            before, behind = chip.around(layer)
            weight = chip.w[key(layer)]
            rows, columns = weight.shape
            up = factors(behind, rows)
            weight *= up[:, None]
            weight /= factors(before, rows)[:, None] if layer.endswith("dw") else factors(before, columns)[None]
            if key(layer) in chip.b:
                chip.b[key(layer)] *= up
