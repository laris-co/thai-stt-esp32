#!/usr/bin/env python3
"""The network of an .mmrt file as ONNX in floating point, for compilers that want it that way (the K230's KPU: nncase).

  to_onnx.py MODEL.mmrt OUT.onnx [--frames 501] [--like-engine] [--clip]

  --frames       a fixed length, in sound features of 10 ms; without it any length
  --like-engine  with the engine's rounding and saturation after every layer: gives its scores bit for bit. That proves the conversion, it is not for a compiler
  --clip         only the saturation: every layer's output stays within what the engine's 8 bits can hold

Time lies in the last of four dimensions: [1, 80, 1, frames] in, [1, 513, 1, frames / 8] out. A filter over time is then a Conv of 1 x K, the mean over the
whole recording a mean over an "image", and both are what a chip for pictures knows. Input: the engine's features times 2^-3 (stt_mel(), int8)."""

import argparse
import struct

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

DWCONV, CONV1X1, MEAN, LUT, MUL, ADD = range(1, 7)


def read(file):
    """what mmrt.h describes: (header, [(channels, exponent)], [op], blob)"""
    b = open(file, "rb").read()
    names = "magic version n_tensors n_ops input output tensors_off ops_off blob_off blob_size out_valid".split()
    h = dict(zip(names, struct.unpack_from("<11I", b)))
    assert h["magic"] == 0x54524D4D and h["version"] in (1, 2, 3), "not an .mmrt file for this version"
    tensors = [struct.unpack_from("<Hb", b, h["tensors_off"] + 4 * i) for i in range(h["n_tensors"])]
    names = "kind relu K stride pad shift e_a e_b e_out wfmt in0 in1 out W w_off b_off".split()
    ops = [dict(zip(names, struct.unpack_from("<4B5bB2x4H2I", b, h["ops_off"] + 28 * i))) for i in range(h["n_ops"])]
    return h, tensors, ops, b[h["blob_off"] : h["blob_off"] + h["blob_size"]]


def weights(op, C, N, blob):
    """[C][K] of a depthwise layer, [N][C] of a 1x1 layer, as the int8 the engine computes with"""
    at = op["w_off"]
    if op["kind"] == DWCONV:  # [C/16][K][16]
        return np.frombuffer(blob, np.int8, C * op["K"], at).reshape(C // 16, op["K"], 16).transpose(0, 2, 1).reshape(C, op["K"])
    if op["wfmt"] == 0:  # [N/16][C][16]
        return np.frombuffer(blob, np.int8, N * C, at).reshape(N // 16, C, 16).transpose(0, 2, 1).reshape(N, C)
    size, out = 256 + 8 * C, np.empty((N, C), np.int8)  # 4 bits: for every 16 outputs a table [16 outputs][16 levels], then C rows of 16 half bytes
    for g in range(N // 16):
        table = np.frombuffer(blob, np.int8, 256, at + g * size).reshape(16, 16)
        row = np.frombuffer(blob, np.uint8, 8 * C, at + g * size + 256).reshape(C, 8)
        level = np.stack([row & 15, row >> 4], 2).reshape(C, 16)
        out[16 * g : 16 * g + 16] = table[np.arange(16)[:, None], level.T]
    return out


def function_of(table, e_in, e_out):
    """the function a table of 256 entries stands for; every entry must be what that function gives"""
    x = np.arange(-128, 128) * 2.0**e_in
    for name, y in (("Relu", np.maximum(x, 0)), ("Sigmoid", 1 / (1 + np.exp(-x)))):
        if (np.clip(np.floor(y * 2.0**-e_out + 0.5), -128, 127) == table).all():
            return name
    raise SystemExit("a table that is neither ReLU nor Sigmoid")


def convert(file, frames=None, like_engine=False, clip=False):
    """(ONNX model, {name of a result or of weights: e}): the engine holds these numbers as int8 in steps of 2^e.
    like_engine="even": the same as the engine, but halves go to the even number and not upwards. That is how the KPU rounds"""
    h, tensors, ops, blob = read(file)
    nodes, constants, made, steps = [], [], {}, {"features": tensors[h["input"]][1]}

    def constant(name, value):
        if name not in made:
            made[name] = 1
            constants.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def node(kind, inputs, name, **more):
        nodes.append(helper.make_node(kind, inputs, [name], name=name, **more))
        return name

    name = {h["input"]: "features"}
    for i, op in enumerate(ops):
        kind, (C, e_in), (N, e_out) = op["kind"], tensors[op["in0"]], tensors[op["out"]]
        x, end = name[op["in0"]], "scores" if op["out"] == h["output"] else None
        valid = h["out_valid"] if end else N  # the last layer has 528 outputs, a multiple of 16; the ones after 513 mean nothing
        last = lambda n: end if end and not (like_engine or clip) else n
        assert op["kind"] in (MEAN, MUL, ADD) or op["e_out"] == e_out
        if kind in (DWCONV, CONV1X1):
            what = f"dw{i}_k{op['K']}" if kind == DWCONV else f"pw{i}"
            steps[what + "_w"] = e_out - op["shift"] - e_in
            w = weights(op, C, N, blob)[:valid].astype(np.float32) * np.float32(2.0 ** steps[what + "_w"])
            inputs = [x, constant(what + "_w", w.reshape(C, 1, 1, op["K"]) if kind == DWCONV else w.reshape(valid, C, 1, 1))]
            if kind == CONV1X1 and op["b_off"] != 0xFFFFFFFF:
                b = np.frombuffer(blob, np.int32, N, op["b_off"])[:valid]
                inputs.append(constant(what + "_b", (b * 2.0 ** (e_out - op["shift"])).astype(np.float32)))
            # nncase 2.11 joins a 1x1 layer with the addition behind it, and then fails if that is 450 to 1023 wide ("exceeds L1 size", "Index was out of
            # range"), but only with a stride of 1. In a picture of height 1 a stride of 2 from row to row changes nothing else
            joined = kind == CONV1X1 and any(o["kind"] == ADD and op["out"] in (o["in0"], o["in1"]) for o in ops)
            y = node("Conv", inputs, last(what + "_out" if op["relu"] else what), kernel_shape=[1, op["K"]], pads=[0, op["pad"], 0, op["pad"]],
                     strides=[2 if joined else 1, op["stride"]], group=C if kind == DWCONV else 1)
            if op["relu"]:
                y = node("Relu", [y], what)
        elif kind == MEAN:
            what = f"mean{i}"
            y = node("ReduceMean", [x], what, axes=[2, 3], keepdims=1)
        elif kind == LUT:
            f = function_of(np.frombuffer(blob, np.int8, 256, op["w_off"]), e_in, e_out)
            what = f"{f.lower()}{i}"
            y = node(f, [x], what)
        elif kind in (MUL, ADD):
            assert (op["e_a"], op["e_b"], op["e_out"]) == (e_in, tensors[op["in1"]][1], e_out)
            what = f"{'mul' if kind == MUL else 'add'}{i}"
            y = node("Mul" if kind == MUL else "Add", [x, name[op["in1"]]], what)
        else:
            raise SystemExit(f"layer {i}: kind {kind} is not made for sound")
        if like_engine:  # to the nearest step of 2^e_out, halves upwards. The sums before are whole numbers under 2^24: a float holds them exactly
            y = node("Mul", [y, constant(f"by{-e_out}", np.float32(2.0**-e_out))], what + "_steps")
            if like_engine == "even":
                y = node("Round", [y], what + "_round")
            else:
                y = node("Floor", [node("Add", [y, constant("half", np.float32(0.5))], what + "_half")], what + "_floor")
            y = node("Clip", [y, constant("least", np.float32(-128)), constant("most", np.float32(127))], what + "_clip")
            y = node("Mul", [y, constant(f"by{e_out}", np.float32(2.0**e_out))], end or what + "_engine")
        elif clip and kind != MEAN:  # a mean cannot leave the range of what goes into it, but for a finer step
            least, most = (constant(f"{end_of}{e_out}", np.float32(k * 2.0**e_out)) for end_of, k in (("least", -128), ("most", 127)))
            y = node("Clip", [y, least, most], end or what + "_clip")
        name[op["out"]] = y
        steps[end or what] = e_out

    n = frames or "frames"
    for i in range(3 if frames else 0):
        n = (n - 1) // 2 + 1
    graph = helper.make_graph(
        nodes, "thai-stt", [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, tensors[h["input"]][0], 1, frames or "frames"])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, h["out_valid"], 1, n if frames else "frames_out"])], constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="to_onnx.py", ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    return model, steps


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model"), p.add_argument("out"), p.add_argument("--frames", type=int)
    p.add_argument("--like-engine", action="store_true"), p.add_argument("--clip", action="store_true")
    a = p.parse_args()
    model, _ = convert(a.model, a.frames, a.like_engine, a.clip)
    onnx.save(model, a.out)
    kinds = [n.op_type for n in model.graph.node]
    print(f"{a.out}: {len(kinds)} nodes ({', '.join(f'{kinds.count(k)} {k}' for k in sorted(set(kinds)))}),",
          f"{sum(np.prod(c.dims) for c in model.graph.initializer) / 1e6:.2f} M numbers")


if __name__ == "__main__":
    main()
