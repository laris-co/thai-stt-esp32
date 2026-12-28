#!/usr/bin/env python3
"""pads.py IN.onnx OUT.onnx      the same network, but where a layer looks at 11 frames or more, the empty frames at both ends are a step of their own (Pad).
The simulator of Pulsar2 8.0 stops with "assert(layer_cfg.ifm_buffer_width_m1==..." at a single such layer that adds them itself; with up to 9 it does not"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

m = onnx.load(sys.argv[1])
nodes, n = [], 0
for x in m.graph.node:
    a = {a.name: a for a in x.attribute}
    if x.op_type == "Conv" and a["kernel_shape"].ints[1] > 9:
        top, left, bottom, right = a["pads"].ints
        name = f"{x.output[0]}_empty"
        m.graph.initializer.append(numpy_helper.from_array(np.int64([0, 0, top, left, 0, 0, bottom, right]), name + "_n"))
        nodes.append(helper.make_node("Pad", [x.input[0], name + "_n"], [name], name))
        x.input[0], a["pads"].ints[:] = name, [0, 0, 0, 0]
        n += 1
    nodes.append(x)
del m.graph.node[:]
m.graph.node.extend(nodes)
onnx.checker.check_model(m)
onnx.save(m, sys.argv[2])
print(n, "layers changed")
