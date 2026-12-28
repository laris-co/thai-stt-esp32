"""Takes channels out of the blocks of a network. Nearly all of its time goes into the 1x1 convolutions, and those get
smaller in both directions by it: with 192 channels instead of 256 they have little more than half as much to do.

Which channels can go? Those whose part the others can take over. For every 1x1 convolution real speech shows how its
inputs move together, and how much the loss minds an error at each of its outputs (the squared slope, as in even.py).
From both follows what it costs to take one input out while the weights of all the others are mended for that (optimal
brain surgeon: Hassibi and Stork, 1993). The cheapest one goes, the weights are mended, then the next one, until enough
are gone. A channel that feeds two layers, the next convolution and the shortcut around the next block, has to be cheap
for both together.

faster.py uses this."""

import torch

from net import Net, settle, valid


def look(net, speech):
    """-> {name of a 1x1 layer: (covariance of its inputs, squared slopes of the loss at its outputs, per frame)}, for
    labels drawn from the network's own scores. speech: batches of features and their frames"""
    layers = {"out": net.out}
    for i, block in enumerate(net.blocks):
        layers |= {f"blocks.{i}.convs.{j}.pw": conv.pw for j, conv in enumerate(block.convs)}
        layers |= {f"blocks.{i}.res": block.res} if block.res is not None else {}
    sums, steep, hooks, frames = {}, {}, [], 0

    def inputs(name):
        def note(_, x):
            x = x[0].detach().float().transpose(0, 1).flatten(1).double()
            x = x[:, x.abs().sum(0) > 0]  # without the padding
            products, total, count = sums.get(name, (0, 0, 0))
            sums[name] = products + x @ x.T, total + x.sum(1), count + x.shape[1]

        return note

    def outputs(name):
        def note(_, x, y):
            y.register_hook(lambda slope: add(name, slope.double().square().sum((0, 2))))

        return note

    def add(name, squares):
        steep[name] = steep.get(name, 0) + squares

    for name, layer in layers.items():
        hooks += [layer.register_forward_pre_hook(inputs(name)), layer.register_forward_hook(outputs(name))]
    for x, n in speech:
        with torch.enable_grad():
            with torch.autocast(x.device.type, dtype=torch.bfloat16):
                scores, n, *_ = net(x.detach().clone().requires_grad_(True), n)
            chances = scores.float().log_softmax(1)
            labels = torch.distributions.Categorical(logits=chances.detach().transpose(1, 2)).sample()
            inside = valid(n, scores.shape[-1])
            (-(chances.gather(1, labels[:, None]) * inside).sum()).backward()
        net.zero_grad(set_to_none=True)
        frames += int(inside.sum())
    for hook in hooks:
        hook.remove()
    seen = {}
    for name, (products, total, count) in sums.items():
        mean = total / count
        seen[name] = products / count - torch.outer(mean, mean), steep[name] / frames
    return seen


def choose(users, keep):
    """users: [(weights [outputs, inputs] of a layer, covariance of these inputs, slopes at its outputs)], all with the
    same inputs. -> which `keep` of the inputs stay, the mended weights of each user for them, what that costs"""
    states = []
    for weight, covariance, slopes in users:
        size = len(covariance)
        damp = 1e-3 * covariance.diagonal().mean() * torch.eye(size, dtype=torch.float64, device=covariance.device)
        states.append([weight.double(), torch.linalg.inv(covariance + damp), slopes])
    left, cost = torch.ones(size, dtype=bool, device=covariance.device), 0
    for _ in range(size - keep):
        price = sum(
            (slopes[:, None] * weight.square()).sum(0) / inverse.diagonal() for weight, inverse, slopes in states
        )
        price[~left] = float("inf")
        c = int(price.argmin())
        left[c] = False
        cost += float(price[c]) / 2
        for state in states:
            weight, inverse, _ = state
            share = inverse[c] / inverse[c, c]
            weight = weight - torch.outer(weight[:, c], share)
            inverse = inverse - torch.outer(inverse[:, c], share)
            inverse[c], inverse[:, c], weight[:, c] = 0, 0, 0  # exactly
            inverse[c, c] = 1
            state[:2] = weight, inverse
    stay = left.nonzero()[:, 0]
    return stay, [weight[:, stay] for weight, *_ in states], cost


def thinner(net, seen, i, channels):
    """-> a copy of the network whose block i has so many channels, how much that costs (nats a frame, estimated).
    seen: what look() says about this very network. The batch norms need new averages after it: settle()"""
    shape = net.plan[i]
    plan = [one._replace(outputs=channels) if k == i else one for k, one in enumerate(net.plan)]
    weights, total = {name: value.detach().clone() for name, value in net.state_dict().items()}, 0

    def pick(name, stay):
        weights[name] = weights[name][stay]

    for j in range(shape.repeats):
        last = j == shape.repeats - 1
        users, block = [f"blocks.{i}.convs.{j + 1}"] if not last else [f"blocks.{i + 1}.convs.0"], f"blocks.{i}"
        if last and i == len(plan) - 1:
            users = ["out"]
        elif last and plan[i + 1].shortcut:
            users += [f"blocks.{i + 1}.res"]
        layers = [user + ".pw" if "convs" in user else user for user in users]
        stay, mended, cost = choose([(weights[f"{layer}.weight"][:, :, 0], *seen[layer]) for layer in layers], channels)
        total += cost
        for user, layer, weight in zip(users, layers, mended):
            weights[f"{layer}.weight"] = weight[:, :, None].to(weights[f"{layer}.weight"].dtype)
            if user != layer:
                pick(f"{user}.dw.weight", stay)
        pick(f"{block}.convs.{j}.pw.weight", stay)
        norms = [f"{block}.convs.{j}.bn"]
        if last:
            pick(f"{block}.who", stay)
        if last and shape.shortcut:
            pick(f"{block}.res.weight", stay)
            norms.append(f"{block}.rbn")
        for norm in norms:
            for part in ("weight", "bias", "running_mean", "running_var"):
                pick(f"{norm}.{part}", stay)
        if last and shape.knob:
            pick(f"{block}.se2.weight", stay)
            weights[f"{block}.se1.weight"] = weights[f"{block}.se1.weight"][:, stay]
    short = Net(net.out.out_channels - 1, net.mid_out.out_channels - 1 if net.mid_out else 0, plan, net.middle)
    if shape.knob:  # fewer channels may mean fewer numbers inside of the knob, too: the strongest ones stay
        first, second = weights[f"{block}.se1.weight"], weights[f"{block}.se2.weight"]
        strong = (first.norm(dim=1) * second.norm(dim=0)).argsort(descending=True)[: len(short.blocks[i].se1.weight)]
        strong = strong.sort()[0]
        weights[f"{block}.se1.weight"], weights[f"{block}.se2.weight"] = first[strong], second[:, strong]
    if i == net.middle and net.mid_out is not None:
        raise ValueError("the second output reads this block: take it off first")
    short.load_state_dict(weights)
    return short.to(net.out.weight.device).train(net.training), total


def thin(net, speech, channels, say=lambda text: None):
    """-> a copy of the network with other numbers of channels. channels: {block: how many}. speech: features of random
    clips, changed as in the training, and their frames"""
    for i, many in channels.items():
        if many < net.plan[i].outputs:
            net, cost = thinner(net, look(net, speech), i, many)
            say(f"block {i}: {many} channels, {cost:.4f} nats a frame (estimated)")
            net = settle(net, speech)
    return net
