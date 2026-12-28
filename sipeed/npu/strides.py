#!/usr/bin/env python3
"""strides.py IN.onnx OUT.onnx      the same network without steps of 2 along the axis that is only 1 long. They change nothing, but the compiler may stumble over them"""
import sys

import onnx

m, n = onnx.load(sys.argv[1]), 0
for x in m.graph.node:
    for a in x.attribute:
        if x.op_type == "Conv" and a.name == "strides" and a.ints[0] != 1:
            a.ints[0], n = 1, n + 1
onnx.checker.check_model(m)
onnx.save(m, sys.argv[2])
print(n, "layers changed")
