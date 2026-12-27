#!/usr/bin/env python3
"""How good is nncase's model of the time, the last line of "kpu.py compile"? Networks for pictures go through it whose speed the maker of nncase publishes.

  ./nncase.sh ./yardstick.py            2 minutes

Only their shapes are true, the weights are dice: the model asks how much there is to compute and to move, and nothing else. YOLOv8n-pose comes without the
arithmetic behind its nine outputs, which makes places in the picture of them."""

import pathlib
import tempfile

import numpy as np
from onnx import TensorProto, checker, helper, numpy_helper

import kpu

# pictures a second, "benchmark test" in https://github.com/kendryte/nncase. How they were measured, and what else is in that time, it does not say
PUBLISHED = (("MobileNetV2", 224, 600.24), ("ResNet-50 V2", 224, 86.17), ("YOLOv8n-pose", 320, 36.066), ("YOLOv8n-pose", 640, 10.88))


class Net:
    """a network that grows layer by layer. What a layer gives: (name, channels, width of the square picture)"""

    def __init__(self, size):
        self.nodes, self.dice, self.count, self.picture = [], np.random.default_rng(1), 0, ("picture", 3, size)
        self.constants = [numpy_helper.from_array(np.asarray(v, np.float32), n) for n, v in (("0", 0), ("6", 6), ("twice", [1, 1, 2, 2]))]

    def node(self, kind, inputs, **how):
        name = f"{kind}{len(self.nodes)}"
        self.nodes.append(helper.make_node(kind, inputs, [name], name=name, **how))
        return name

    def conv(self, x, out, k=1, stride=1, groups=1, then=None):
        name, channels, size = x
        w = self.dice.standard_normal((out, channels // groups, k, k)) / np.sqrt(k * k * channels / groups / 2)
        self.constants.append(numpy_helper.from_array(w.astype(np.float32), f"w{len(self.nodes)}"))
        y = self.node("Conv", [name, self.constants[-1].name], kernel_shape=[k, k], strides=[stride] * 2, pads=[k // 2] * 4, group=groups)
        size = (size - 1) // stride + 1
        self.count += w.size * size * size
        return self.then(y, then), out, size

    def then(self, y, what):
        if what == "SiLU":
            return self.node("Mul", [y, self.node("Sigmoid", [y])])
        return self.node(what, [y, "0", "6"] if what == "Clip" else [y]) if what else y

    def add(self, x, y, then=None):
        return self.then(self.node("Add", [x[0], y[0]]), then), *y[1:]

    def largest(self, x, k, stride=1):
        return self.node("MaxPool", [x[0]], kernel_shape=[k, k], strides=[stride] * 2, pads=[k // 2] * 4), x[1], x[2] // stride

    def halves(self, x):
        names = [f"half{len(self.nodes)}_{i}" for i in range(2)]
        self.nodes.append(helper.make_node("Split", [x[0]], names, name=names[0], axis=1))
        return [(n, x[1] // 2, x[2]) for n in names]

    def together(self, xs):
        return self.node("Concat", [x[0] for x in xs], axis=1), sum(x[1] for x in xs), xs[0][2]

    def larger(self, x):
        return self.node("Resize", [x[0], "", "twice"], mode="nearest", coordinate_transformation_mode="asymmetric", nearest_mode="floor"), x[1], 2 * x[2]

    def kinds(self, x):
        """the mean of the picture, and 1000 kinds of things"""
        return [self.conv((self.node("GlobalAveragePool", [x[0]]), x[1], 1), 1000)]

    def model(self, ends):
        first, *last = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, c, size, size]) for n, c, size in (self.picture, *ends)]
        graph = helper.make_graph(self.nodes, "yardstick", [first], last, self.constants)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
        checker.check_model(model, full_check=True)
        return model


def mobilenet_v2(net):
    x = net.conv(net.picture, 32, 3, 2, then="Clip")
    for wider, out, times, stride in ((1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)):
        for i in range(times):
            y = net.conv(x, wider * x[1], then="Clip") if wider > 1 else x
            y = net.conv(net.conv(y, y[1], 3, 1 if i else stride, y[1], "Clip"), out)
            x = net.add(x, y) if i else y
    return net.kinds(net.conv(x, 1280, then="Clip"))


def resnet_50(net):
    x = net.largest(net.conv(net.picture, 64, 7, 2, then="Relu"), 3, 2)
    for width, times, stride in ((64, 3, 1), (128, 4, 2), (256, 6, 2), (512, 3, 2)):
        for i in range(times):
            s = 1 if i else stride
            y = net.conv(net.conv(net.conv(x, width, then="Relu"), width, 3, s, then="Relu"), 4 * width)
            x = net.add(x if i else net.conv(x, 4 * width, 1, s), y, "Relu")
    return net.kinds(x)


def yolov8n_pose(net):
    def conv(x, out, k=3, stride=1):
        return net.conv(x, out, k, stride, then="SiLU")

    def block(x, out, times, add):
        parts = net.halves(conv(x, out, 1))
        for _ in range(times):
            y = conv(conv(parts[-1], out // 2), out // 2)
            parts.append(net.add(parts[-1], y) if add else y)
        return conv(net.together(parts), out, 1)

    x, steps = conv(net.picture, 16, stride=2), []
    for out, times in ((32, 1), (64, 2), (128, 2), (256, 1)):
        x = block(conv(x, out, stride=2), out, times, True)
        steps.append(x)
    parts = [conv(x, 128, 1)]
    for _ in range(3):
        parts.append(net.largest(parts[-1], 5))
    _, p3, p4, _ = steps
    p5 = conv(net.together(parts), 256, 1)
    p4 = block(net.together([net.larger(p5), p4]), 128, 1, False)
    p3 = block(net.together([net.larger(p4), p3]), 64, 1, False)
    p4 = block(net.together([conv(p3, 64, stride=2), p4]), 128, 1, False)
    p5 = block(net.together([conv(p4, 128, stride=2), p5]), 256, 1, False)
    return [net.conv(conv(conv(x, wide), wide), out) for x in (p3, p4, p5) for wide, out in ((64, 64), (64, 1), (51, 51))]


def main():
    for (name, size, speed), make in zip(PUBLISHED, (mobilenet_v2, resnet_50, yolov8n_pose, yolov8n_pose)):
        net = Net(size)
        model = net.model(make(net))
        print(f"\n{name}, {size} x {size}: {net.count / 1e6:.0f} M multiplications. The maker says {speed} pictures a second: {1e3 / speed:.1f} ms for one,",
              f"{net.count * speed / 1e9:.0f} billion multiplications a second", flush=True)
        with tempfile.TemporaryDirectory() as dump:
            kpu.kmodel(model, [[net.dice.standard_normal((1, 3, size, size)).astype(np.float32)]], dump, must=False)
            left = {kind: n for (kind, unit), n in kpu.operations(dump).items() if unit != "KPU" and kind != "GetItem"}  # that one only names a half
            print("left to the processor:", ", ".join(f"{n} {kind}" for kind, n in left.items()) or "nothing")
            kpu.ideal(pathlib.Path(dump))


if __name__ == "__main__":
    main()
