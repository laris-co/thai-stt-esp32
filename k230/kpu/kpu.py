#!/usr/bin/env python3
"""Does the recogniser's network fit the AI unit of a K230, its KPU? Asked of nncase, the compiler for that unit, and of its simulator. No board needed.

  ./nncase.sh ./kpu.py engine                          first: the boards' engine on this PC. What goes into the network for every recording, and its scores
  ./nncase.sh ./kpu.py onnx                            the same network in floating point (to_onnx.py), on this PC: how far are its scores from the engine's?
  ./nncase.sh ./kpu.py compile NAME FRAMES [OPTIONS]   build/NAME.kmodel, for sounds of so many frames of 10 ms and no others. Takes minutes. At the end it says
                                                       what runs where, and how much there is to compute and to move
  ./nncase.sh ./kpu.py hear NAME [RECORDING ...]       the simulator with that kmodel: scores and texts, against the engine
  ./nncase.sh ./kpu.py errors NAME                     the same with the sentences of ../../test/speech in more and more noise, against what was really said
  ./nncase.sh ./kpu.py layers [NUMBER ...]             single layers in the simulator, with the numbers that the engine gives them, against exact arithmetic

  --steps measured  8 bits need a step for every layer's numbers. measured: nncase looks at the smallest and the largest in four recordings that hear never uses
          model     those of our .mmrt file, all of them powers of two. Recordings play no part then: any others give the same kmodel
  --data int16      12 bits instead of 8 for the numbers between the layers. Not with --steps model: those are for 8 bits
  --dump            keep what the compiler writes about each of its steps: build/dump-NAME, 250 MB"""

import argparse
import functools
import hashlib
import json
import multiprocessing
import os
import pathlib
import re
import resource
import struct
import subprocess
import sys
import tempfile
import time
import wave
from collections import Counter

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT, OUT = HERE.parent.parent, HERE / "build"
sys.path[:0] = [str(ROOT / "tools"), str(HERE)]
import pc  # noqa: E402
import to_onnx  # noqa: E402

MODEL = [str(ROOT / "model" / f) for f in ("thai-stt.mmrt", "thai-stt.lm")]
BOARDS = {"short": "cab0dd0d", "middle": "aafba112", "long": "64dd0df6", "middle-noise": "81e29d8e", "long-noise": "ff79becc"}  # checksums of the scores
MEASURE = ["4", "4-noise", "5", "5-noise"]  # the sentences of ../../test/speech that those five are not made of
AT_ONCE = int(os.environ.get("CPUS", 2))  # what nncase.sh gives us: Python would count all processors of the PC


# ---------------------------------------------------------------- sounds, and the engine

def sentence(i, below=None, seed=0):
    """a sentence of ../../test/speech as samples; below: with noise so many dB below the voice, more low than high tones, as in ../../bench"""
    with wave.open(str(ROOT / f"test/speech/{i}.wav")) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64)
    if below is None:
        return x.astype(np.int16)
    noise = np.random.default_rng([i, seed]).standard_normal(len(x) + 40)
    noise = sum(0.9**k * noise[40 - k : len(noise) - k] for k in range(40))
    return np.clip(np.round(x + noise * np.sqrt((x**2).sum() / (noise**2).sum()) * 10 ** (-below / 20)), -32768, 32767).astype(np.int16)


def engine(files, steps=False):
    """what the engine says about every file: [(frames, checksum, text, text without the search)]"""
    env = os.environ | ({"STEPS": "1"} if steps else {})
    said = subprocess.run([OUT / "engine", *MODEL, *files], check=True, stdout=subprocess.PIPE, env=env).stdout.decode()
    return [(int(t), crc, text, plain) for _, t, crc, text, plain in (line.split("\t") for line in said.splitlines())]


def features(name):
    return np.fromfile(OUT / f"{name}.feat", np.int8).reshape(-1, 80)


@functools.cache
def step():
    """what one step of the engine's scores is worth: 1/2 in the first network, 1/4 in the one after it"""
    _, tensors, ops, _ = to_onnx.read(MODEL[0])
    return 2.0 ** tensors[ops[-1]["out"]][1]


def scores(name):
    return np.fromfile(OUT / f"{name}.scores", np.int8).reshape(-1, 513) * step()


def filled(f, frames):
    """a short recording once more, and again, with 16 empty frames in between: silence would pull down every mean over time"""
    if len(f) == frames:
        return f
    return np.tile(np.concatenate([f, np.zeros((16, 80), np.int8)]), (frames // (len(f) + 16) + 1, 1))[:frames]


def given(x, e=-3):
    """int8 [T][C] in steps of 2^e as an input of the ONNX model: [1, C, 1, T]"""
    return np.ascontiguousarray(x.T[None, :, None, :] * 2.0**e, np.float32)


def out_frames(t):
    for _ in range(3):
        t = (t - 1) // 2 + 1
    return t


def make_engine(_):
    (OUT / "stand-ins").mkdir(exist_ok=True)
    include, stt = pc.stand_ins(str(OUT / "stand-ins")), ROOT / "components/thai_stt"
    source = [HERE / "engine.c", *(stt / f for f in pc.SOURCES)]
    subprocess.run(["gcc", "-O3", "-Wall", "-ffp-contract=off", *include, "-o", OUT / "engine", *source, "-lm"], check=True)
    b = (ROOT / "bench/clips.bin").read_bytes()
    for i in range(struct.unpack_from("<I", b, 4)[0]):
        name, n, at = struct.unpack_from("<16sII", b, 8 + 24 * i)
        (OUT / f"{name.rstrip(bytes(1)).decode()}.pcm").write_bytes(b[at : at + 2 * n])
    for name in MEASURE:
        sentence(int(name[0]), 5 if name[1:] else None).tofile(OUT / f"{name}.pcm")
    names = [*BOARDS, *MEASURE]
    for name, (t, crc, text, _) in zip(names, engine([OUT / f"{n}.pcm" for n in names])):
        print(f"{name:14}{t:5} frames  {crc} {('as on the boards' if BOARDS[name] == crc else 'NOT AS ON THE BOARDS') if name in BOARDS else '':20}  {text}")
        if BOARDS.get(name, crc) != crc:
            sys.exit(1)


# ---------------------------------------------------------------- comparisons

def edits(a, b):
    """letters to change, to add or to take away"""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def texts(rows):
    """[(text, text without the search)] for every (name, scores)"""
    for name, y in rows:
        y.astype(np.float32).tofile(OUT / f"{name}.f32")
    return [said[2:] for said in engine([OUT / f"{name}.f32" for name, _ in rows])]


def against(rows):
    """a line for every (name, scores from elsewhere, the engine's scores), and where the texts are not the same, both"""
    its, ours = texts([(n, y) for n, y, _ in rows]), texts([(f"{n}-engine", y) for n, _, y in rows])
    print(f"{'':26}{'difference of scores':>24}{'other likeliest':>19}   letters that differ in the text")
    print(f"{'':26}{'mean':>12}{'largest':>12}{'piece':>19}   without the search, with it")
    for (name, y, want), (text, plain), (text_e, plain_e) in zip(rows, its, ours):
        d, other = np.abs(np.clip(y, -128 * step(), 127 * step()) - want), (y.argmax(1) != want.argmax(1)).sum()  # the engine's 8 bits hold no more than that
        letters = f"{edits(plain_e, plain)} of {len(plain_e)}, {edits(text_e, text)} of {len(text_e)}"
        print(f"{name:26}{d.mean():12.2f}{d.max():12.1f}{f'{other} of {len(y)}':>19}   {letters}")
        for what, e, i in (("without the search", plain_e, plain), ("with it", text_e, text)):
            if e != i:
                print(f"    {what}: {i}\n    {'the engine':>{len(what)}}: {e}")


def in_floating_point(**how):
    """the ONNX model as a function from sound features to scores, on this PC"""
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.log_severity_level, options.intra_op_num_threads = 3, AT_ONCE
    net = onnxruntime.InferenceSession(to_onnx.convert(MODEL[0], **how)[0].SerializeToString(), options, providers=["CPUExecutionProvider"])
    return lambda f: net.run(None, {"features": given(f)})[0][0, :, 0].T


def onnx(_):
    engine([OUT / f"{n}.feat" for n in BOARDS])
    for what, how in (("rounded and cut after every layer as in the engine", {"like_engine": True}),
                      ("the same, but halves go to the even number", {"like_engine": "even"}), ("cut only", {"clip": True}), ("plain floating point", {})):
        net = in_floating_point(**how)
        print(f"\n{what}:")
        against([(f"{n}-onnx", net(features(n)), scores(n)) for n in BOARDS])


# ---------------------------------------------------------------- the compiler

def kmodel(model, inputs, dump, steps=None, data="uint8", must=True):
    """model for the KPU. inputs: samples for every input. dump: a folder for the compiler's notes. steps: {name: e}, the steps 2^e to use; without them nncase
    measures its own on the samples. must: end with an error if anything is left to the processor"""
    # nncase searches for the best place for every layer with half of the processors as searchers, and takes what it has after 120 s. On two processors that
    # left 86 operations to the processor. Eight searchers are done within seconds, on two processors as well, and the same steps then give the same file
    os.environ |= {"SOLVE_PROCESSOR_COUNT": "8", "SOLVE_MAX_TIME": "600"}
    import nncase

    o = nncase.CompileOptions()
    o.target, o.dump_ir, o.dump_dir = "k230", True, str(dump)
    c, p = nncase.Compiler(o), nncase.PTQTensorOptions()
    c.import_onnx(model.SerializeToString(), nncase.ImportOptions())
    p.quant_type, p.w_quant_type = data, "uint8"
    p.calibrate_method, p.finetune_weights_method = "NoClip", "NoFineTuneWeights"
    if steps:  # from -128 to 127 times 2^e: then nncase's step is 2^e, too, and its uint8 is our int8 plus 128
        ranges = [{"Name": n, "DataType": "u8", "DataRangeMode": "by_tensor", "DataRange": [{"Min": -128 * 2.0**e, "Max": 127 * 2.0**e}]}
                  for n, e in steps.items()]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"Version": "1.0", "Outputs": ranges}, f)
        p.quant_scheme, p.quant_scheme_strict_mode = f.name, True
    p.samples_count = len(inputs[0])
    p.set_tensor_data(inputs)
    c.use_ptq(p)
    c.compile()
    if must and (left := {kind: n for (kind, unit), n in operations(dump).items() if unit != "KPU"}):
        sys.exit(f"not all of it runs on the KPU. Left to the processor: {left}")
    return c.gencode_tobytes()


def operations(dump):
    """{(kind, where it runs): how many}, from the notes of the compiler"""
    place, unit, made = Counter(), None, {}
    for line in (pathlib.Path(dump) / "7_TargetDependentAfterQuantPass/9_Fusion/main/End_main.il").read_text().splitlines():
        if m := re.match(r"  %\w+ = fusion<(\w+)>", line):
            unit, made = "KPU" if m[1] == "k230" else m[1], {}
        elif line == "  }":
            unit = None
        elif m := re.match(r"\s+%(\d+) = (%?)(\w+)\((.*)\): // ", line):
            made[m[1]], kind = m[4], m[3]
            if kind == "GNNEConv2D":  # its second input: the weights [outputs, inputs, 1, taps]; the fourth whole number: groups
                taps = int(re.search(r",(\d+)\]", made["1"])[1])
                kind = f"depthwise, {'5 to 31' if taps <= 31 else '33 to 41'} taps" if re.findall(r"const\(i32 : (-?\d+)\)", m[4])[3] != "1" else "1x1"
            elif kind == "GNNEActivation":  # one input or two, and a table: a slope, a height and an end for every straight line that it is made of
                one, two, table = m[4].split(", ")[:3]
                lines = int(re.search(r",(\d+)\]", made[table[1:]])[1]) // 3
                kind = (f"Sigmoid, as {lines} straight lines" if lines > 2 else ("add", "scale")[made[two[1:]].endswith(",1]")] if two != "None" else
                        "sound features to whole numbers" if ": f32[" in made[one[1:]] else "ReLU")
            kind = {"GNNEPdp1": "mean over the whole length"}.get(kind, kind)
            if not m[2] and kind not in ("GNNELoad", "GNNELoadW", "GNNEStore"):  # and not the call of a part
                place[kind, unit or "processor"] += 1
    return place


def sections(b):
    """what an nncase 2 kmodel is made of: {(module, section): bytes}"""
    out, at = {}, 32
    assert b[:4] == b"LDMK"
    for _ in range(struct.unpack_from("<I", b, 16)[0]):
        kind, n, functions, size = struct.unpack_from("<16s4xII4xQ", b, at)
        p = at + 40
        for _ in range(functions):
            p += struct.unpack_from("<24xQ", b, p)[0]
        for _ in range(n):
            name, step, body = struct.unpack_from("<16s8xQ8xQ", b, p)
            out[kind.rstrip(b"\0").decode(), name.rstrip(b"\0").decode()] = body
            p += step
        at += size
    return out


def compile(a):
    if a.data == "int16" and a.steps == "model":
        sys.exit("--data int16 not with --steps model")
    model, steps = to_onnx.convert(MODEL[0], a.frames)
    sounds, t = [given(filled(features(n), a.frames)) for n in MEASURE], time.time()
    with tempfile.TemporaryDirectory() as away:
        dump = OUT / f"dump-{a.name}" if a.dump else pathlib.Path(away)
        b = kmodel(model, [sounds], dump, steps if a.steps == "model" else None, a.data)
        (OUT / f"{a.name}.kmodel").write_bytes(b)
        (OUT / f"{a.name}.json").write_text(json.dumps({"frames": a.frames, "steps": a.steps, "data": a.data}))
        s = sections(b)
        print(f"{a.name}.kmodel: {len(b)} bytes, of them weights and tables {s['k230', '.rdata']}, instructions for the KPU {s['k230', '.text']},",
              f"for the processor {s['stackvm', '.text']}. sha256 {hashlib.sha256(b).hexdigest()[:16]}")
        print(f"{time.time() - t:.0f} s, most memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 10} MB")
        where(dump)
        ideal(dump)


def where(dump):
    """what runs where, and in how many parts"""
    place, ours = operations(dump), len(to_onnx.read(MODEL[0])[2])
    for (kind, unit), n in sorted(place.items()):
        print(f"{n:5}  {kind:34} {unit}")
    if inside := ours + 1 - sum(place.values()):
        print(f"Our model has {ours} layers. The {inside} that are missing here are ReLU: done together with the layer before")
    program = (dump / "7_TargetDependentAfterQuantPass/10_FusionToTirPass/End/main.il").read_text()
    taps = {int(t) for t in re.findall(r"I\.PU_W_CONF\(.*?kernel_w: (\d+)", program)}
    print("taps of a filter that the KPU computes in one go:", *sorted(taps))

    # the values that go from one part to the next through the common memory: how much of it do they need at the same time?
    size, calls = {}, re.findall(r"^  (%\w+) = %func_\d+\((.*?)\): // (\w\d+)\[([\d,]+)\]", program, re.M)
    for out, _, kind, shape in calls:
        size[out] = int(kind[1:]) // 8 * int(np.prod([int(n) for n in shape.split(",")]))
    last = {v: i for i, (_, args, _, _) in enumerate(calls) for v in args.split(", ")}
    most = max(sum(size[c[0]] for j, c in enumerate(calls[: i + 1]) if j == i or last[c[0]] >= i) for i in range(len(calls)))
    print(f"what one part of the program hands on to later ones takes at most {most} bytes at the same time")


def ideal(dump):
    """how long an ideal KPU would take: nncase's own model of the time, as in draw_roofline.py, which it leaves among its notes. Nothing is measured"""
    head, *rows = [line.strip().split(", ") for line in (dump / "7_TargetDependentAfterQuantPass/10_FusionToTirPass/mac.csv").read_text().splitlines()]
    n = {k: np.array([float(r[i]) for r in rows]) for i, k in enumerate(head) if i}
    compute, chip, data, weights = n["FLOPs"] / 0.6e12, n["OnChipMemTraffic"] / 25.6e9, n["OffChipMemTraffic"] / 3.2e9, n["OffChipMemLWTraffic"] / 3.2e9
    inside = np.maximum(compute, chip)
    total = np.where(n["OffChipLoadStoreCnt"] == 2, data + np.maximum(inside, weights), np.maximum(inside, data + weights)).sum()
    print(f"parts of the program, one after the other: {len(rows)}. All together {n['FLOPs'].sum() / 1e6:.0f} M multiplications,",
          f"{n['OffChipMemTraffic'].sum() / 1e6:.1f} MB of data and {n['OffChipMemLWTraffic'].sum() / 1e6:.1f} MB of weights through the common memory")
    print(f"ESTIMATE, never measured: {1e3 * total:.1f} ms, says nncase's model of an ideal KPU. Alone, computing would take {1e3 * compute.sum():.1f} ms,",
          f"moving in the KPU's own memory {1e3 * chip.sum():.1f} ms, moving through the common memory {1e3 * (data + weights).sum():.1f} ms")


# ---------------------------------------------------------------- the simulator

def simulator(kmodel, inputs):
    import nncase

    os.chdir(tempfile.mkdtemp())  # it writes files to where it is started
    s = nncase.Simulator()
    s.load_model(kmodel)
    for i, x in enumerate(inputs):
        s.set_input_tensor(i, nncase.RuntimeTensor.from_numpy(x))
    s.run()
    return s.get_output_tensor(0).to_numpy()[0, :, 0].T


def simulate(todo):
    name, sound = todo
    return simulator((OUT / f"{name}.kmodel").read_bytes(), [given(features(sound))])


def heard(name, sounds):
    """[(scores by the simulator, scores by the engine)] for the same input: sounds filled up to the length of the kmodel. Only the sound's own frames"""
    frames = json.loads((OUT / f"{name}.json").read_text())["frames"]
    filled_up = [f"{n}-{frames}" for n in sounds]
    for n, m in zip(sounds, filled_up):
        filled(features(n), frames).tofile(OUT / f"{m}.feat")
    engine([OUT / f"{m}.feat" for m in filled_up])
    with multiprocessing.get_context("spawn").Pool(AT_ONCE) as pool:
        out = pool.map(simulate, [(name, m) for m in filled_up], 1)
    return [(y[: out_frames(len(features(n)))], scores(m)[: out_frames(len(features(n)))]) for n, m, y in zip(sounds, filled_up, out)]


def beside(name, sounds, two):
    """{way: scores} for what heard() gives, and for two networks on this PC with the same input. The first of these tells how much is mere chance"""
    frames, ways = json.loads((OUT / f"{name}.json").read_text())["frames"], {}
    for way, how in (("halves to even", {"like_engine": "even"}), ("floating point", {})):
        net = in_floating_point(**how)
        ways[way] = [net(features(f"{n}-{frames}"))[: len(y)] for n, (y, _) in zip(sounds, two)]
    return ways | {"KPU": [y for y, _ in two]}


def hear(a):
    names = a.recording or list(BOARDS)
    two = heard(a.name, names)
    for way, ys in beside(a.name, names, two).items():
        print(f"\n{way}{' in the simulator' if way == 'KPU' else ', on this PC'}:")
        against([(f"{n}-{a.name if way == 'KPU' else 'pc'}", y, want) for n, y, (_, want) in zip(names, ys, two)])
    alone = [said[2:] for said in engine([OUT / f"{n}.feat" for n in names])]
    for n, one, other in zip(names, alone, texts([(f"{n}-filled", want) for n, (_, want) in zip(names, two)])):
        if one != other:
            print(f"{n}: filled up to this length, the engine itself says {other[0]}, and without the search {other[1]}")
            print(f"{'':{len(n)}}  not {one[0]}, and {one[1]}")


def errors(a):
    frames = json.loads((OUT / f"{a.name}.json").read_text())["frames"]
    said = {i: (ROOT / f"test/speech/{i}.txt").read_text().strip().replace(" ", "") for i in range(1, 6)}
    levels = [(None, 0), *((below, seed) for below in (20, 15, 10, 5, 0) for seed in range(1, a.noises + 1))]
    todo = {f"{i}-{below}-{seed}": (i, below, seed) for below, seed in levels for i in said}
    for name, how in todo.items():
        sentence(*how).tofile(OUT / f"{name}.pcm")
    alone = {name: x for name, x in zip(todo, engine([OUT / f"{name}.pcm" for name in todo])) if x[0] <= frames}
    todo, two = [todo[name] for name in alone], heard(a.name, list(alone))
    ways = {"engine": [x[2:] for x in alone.values()]}
    ways["engine, filled up"] = texts([(f"{n}-e", want) for n, (_, want) in zip(alone, two)])
    ways |= {way: texts([(f"{n}-x", y) for n, y in zip(alone, ys)]) for way, ys in beside(a.name, list(alone), two).items()}
    wrong = {w: np.array([[edits(said[i], plain), edits(said[i], text)] for (i, *_), (text, plain) in zip(todo, x)]) for w, x in ways.items()}
    letters = np.array([len(said[i]) for i, *_ in todo])
    print(f"letters that are wrong, without the search / with it\n{'noise':12}{'letters':>9}" + "".join(f"{w:>20}" for w in ways))
    for what in [*dict.fromkeys(below for below, _ in levels), "all"]:
        mine = np.array([what in (below, "all") for _, below, _ in todo])
        name = {None: "none", 0: "0 dB", "all": "all"}.get(what, f"-{what} dB")
        print(f"{name:12}{letters[mine].sum():9}" + "".join(f"{' / '.join(map(str, wrong[w][mine].sum(0))):>20}" for w in ways))
    print("the texts of the search beside those of the engine for the same input")
    for w in list(ways)[2:]:
        d, same = wrong[w][:, 1] - wrong["engine, filled up"][:, 1], sum(x[0] == e[0] for x, e in zip(ways[w], ways["engine, filled up"]))
        print(f"{w}: {same} of {len(todo)} the same, {(d < 0).sum()} nearer to what was said, {(d > 0).sum()} further away.",
              f"{d.sum():+} letters; mere chance would give +-{np.sqrt((d**2).sum()):.0f}")


# ---------------------------------------------------------------- where the differences come from

def exactly(op, tensors, blob, xs):
    """what a layer gives for int8 inputs [T][C] in exact arithmetic, in steps of its own, before anything is rounded or cut"""
    kind, x, (C, e), (N, e_out) = op["kind"], xs[0], tensors[op["in0"]], tensors[op["out"]]
    if kind == to_onnx.DWCONV:
        w, p = to_onnx.weights(op, C, C, blob).astype(np.int64), np.pad(x, ((op["pad"],) * 2, (0, 0)))
        return sum(p[k : len(p) - op["K"] + 1 + k] * w[:, k] for k in range(op["K"]))[:: op["stride"]] / 2.0 ** op["shift"]
    if kind == to_onnx.CONV1X1:
        bias = np.frombuffer(blob, np.int32, N, op["b_off"]) if op["b_off"] != 0xFFFFFFFF else 0
        y = (x[:: op["stride"]] @ to_onnx.weights(op, C, N, blob).astype(np.int64).T + bias) / 2.0 ** op["shift"]
        return np.maximum(y, 0) if op["relu"] else y
    if kind == to_onnx.MEAN:
        return x.sum(0, keepdims=True) / len(x) * 2.0 ** (e - e_out)
    if kind in (to_onnx.MUL, to_onnx.ADD):
        e_1 = tensors[op["in1"]][1]
        return x * xs[1] * 2.0 ** (e + e_1 - e_out) if kind == to_onnx.MUL else x * 2.0 ** (e - e_out) + xs[1] * 2.0 ** (e_1 - e_out)
    f = to_onnx.function_of(np.frombuffer(blob, np.int8, 256, op["w_off"]), e, e_out)
    return (np.maximum(x * 2.0**e, 0) if f == "Relu" else 1 / (1 + np.exp(-x * 2.0**e))) / 2.0**e_out


def as_kpu(x):
    """to 8 bits as the KPU does it. Its bytes count from -128: it adds the 128 in a floating-point number of 16 bits, and halves go to the even number"""
    return np.round((x + 128).astype(np.float16).astype(np.float64)) - 128


def layers(a):
    import onnx as o

    h, tensors, ops, blob = to_onnx.read(MODEL[0])
    engine([OUT / "middle.feat"], steps=True)
    b, at, got = np.fromfile(OUT / "middle.steps", np.int8), 0, {h["input"]: features("middle").astype(np.int64)}  # {tensor: what the engine has in it}
    while at < len(b):
        i, t, c = np.frombuffer(b[at : at + 12].tobytes(), np.int32)
        got[ops[i]["out"]] = b[at + 12 : at + 12 + t * c].reshape(t, c).astype(np.int64)
        at += 12 + t * c
    model, steps = to_onnx.convert(MODEL[0], len(got[h["input"]]))
    graph, names = model.graph, dict(zip([h["input"], *(op["out"] for op in ops)], (n for n in steps if not n.endswith("_w"))))
    known = {v.name: v for v in [*o.shape_inference.infer_shapes(model).graph.value_info, *graph.input, *graph.output]}
    print(f"{'':50}{'from exact arithmetic,':>24}\n{'':50}{'in steps of its 8 bits':>24}{'rounded, the same':>20}")
    print(f"{'':50}{'mean':>12}{'largest':>12}{'as in the engine':>20}")
    for i in a.number or (1, 9, 17, 18, 21, 22, 24, 25, 0, 8, 26, 170, 368):
        op = ops[i]
        pair = op["kind"] == to_onnx.DWCONV  # it hands on 8 bits only if there is a layer behind it: so that comes along
        end = ops[i + 1] if pair else op
        ins = [op["in0"]] + ([op["in1"]] if op["kind"] in (to_onnx.MUL, to_onnx.ADD) else [])
        nodes = [n for n in graph.node if n.name.removesuffix("_out") in (names[op["out"]], names[end["out"]])]
        used = {x for n in nodes for x in n.input}
        part = o.helper.make_graph(nodes, "part", [known[names[t]] for t in ins], [known[names[end["out"]]]], [c for c in graph.initializer if c.name in used])
        part = o.helper.make_model(part, opset_imports=model.opset_import, ir_version=8)
        x = [given(got[t], tensors[t][1]) for t in ins]
        with tempfile.TemporaryDirectory() as dump:
            y = simulator(kmodel(part, [[v] for v in x], dump, steps), x) / 2.0 ** tensors[end["out"]][1]
        want, first = got[end["out"]][:, : y.shape[1]], exactly(op, tensors, blob, [got[t] for t in ins])
        ways = {"": first}
        if pair:
            ways = {f" behind {names[op['out']]}, {how}": exactly(end, tensors, blob, [np.clip(r, -128, 127)])
                    for how, r in (("rounded as in the engine", np.floor(first + 0.5)), ("rounded as_kpu()", as_kpu(first)))}
        off = np.abs(np.clip(np.floor(y + 0.5), -128, 127) - want)
        for how, z in ways.items():
            z = z[:, : y.shape[1]]
            d = np.abs(y - z)[np.abs(z) <= 127]
            print(f"{names[end['out']] + how:50}{d.mean():12.4f}{d.max():12.3f}{100 * (off == 0).mean():18.2f} %, else at most {off.max():.0f} off", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    todo = p.add_subparsers(required=True, metavar="engine | onnx | compile | hear | errors | layers")
    for f, name in ((make_engine, "engine"), (onnx, "onnx"), (compile, "compile"), (hear, "hear"), (errors, "errors"), (layers, "layers")):
        q = todo.add_parser(name)
        q.set_defaults(do=f)
        if f in (compile, hear, errors):
            q.add_argument("name")
        if f is compile:
            q.add_argument("frames", type=int)
            q.add_argument("--steps", choices=("measured", "model"), default="measured")
            q.add_argument("--data", choices=("uint8", "int16"), default="uint8")
            q.add_argument("--dump", action="store_true")
        if f is hear:
            q.add_argument("recording", nargs="*")
        if f is errors:
            q.add_argument("--noises", type=int, default=2, help="different noises for every sentence and loudness")
        if f is layers:
            q.add_argument("number", nargs="*", type=int)
    a = p.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
