#!/usr/bin/env python3
"""The steps of the network as they stand in the model file, and who needs whom (made for this book; not in the repository of the project).

  ch05.py order [BLOCK]    the end of a block, step by step: from which steps each one reads
  ch05.py cost             what the end of all blocks cost for every single value, before and after, from the boards' logs"""
import struct, sys

b = open("model/thai-stt.mmrt", "rb").read()
H = struct.unpack_from("<11I", b)
CH = [struct.unpack_from("<H", b, H[6] + 4 * i)[0] for i in range(H[2])]
NAME = {1: "depthwise", 2: "1x1", 3: "mean over time", 4: "table", 5: "scale", 6: "add"}
OPS = []
for i in range(H[3]):
    kind, relu, K, stride, pad, shift, ea, eb, eo, wf, _, _, i0, i1, out, W, w, bias = struct.unpack_from("<4B5b3B4H2I", b, H[7] + 28 * i)
    OPS.append({"i": i, "kind": kind, "K": K, "stride": stride, "pad": pad, "in": [i0] + ([i1] if i1 != 0xFFFF else []), "out": out, "C": CH[i0], "N": CH[out], "w": w})
MAKER = {o["out"]: o["i"] for o in OPS}
RELU = bytes(max(v, 0) for v in range(-128, 128))


def blocks():
    """[(first step, step of the scale, last step)] of every block"""
    r, a = [], 0
    for o in OPS:
        if o["kind"] == 5:
            z = next(q["i"] for q in OPS[o["i"]:] if q["kind"] == 4 and b[H[8] + q["w"]:H[8] + q["w"] + 256] == RELU)
            r.append((a, o["i"], z))
            a = z + 1
    return r


def between(scale):
    """is there a 1x1 between this scale and the add that needs it, which reads nothing of the scale?"""
    one, two = OPS[scale + 1], OPS[scale + 2]
    return one["kind"] == 2 and OPS[scale]["out"] not in one["in"] and two["kind"] == 6 and OPS[scale]["out"] in two["in"]


def order(which=2):
    first, scale, last = blocks()[which - 1]
    print(f"the end of block {which}, in the order of the model file")
    print(f"{'step':>4}  {'what':24}{'reads what these steps wrote'}")
    for o in OPS[scale - 4:last + 1]:
        name = NAME[o["kind"]]
        if o["kind"] == 2 and o["i"] > scale:
            name = "1x1 of the shortcut"
        if o["i"] == last:
            name = "ReLU"
        print(f"{o['i']:4}  {name:24}{' and '.join(str(MAKER.get(t, 'sound')) for t in o['in'])}")
    print(f"a 1x1 stands between scale and add in {sum(between(s) for _, s, _ in blocks())} of {len(blocks())} blocks")
    free = [a["i"] for a, z in zip(OPS, OPS[1:]) if a["out"] not in z["in"]]
    assert free == [s for _, s, _ in blocks() if between(s)]
    print(f"of {len(OPS) - 1} neighbours {len(free)} may change places (neither reads what the other writes): these {len(free)}")


def frames(sound):
    """{tensor: frames} for that many frames of sound"""
    T = {H[4]: sound}
    for o in OPS:
        t = T[o["in"][0]]
        T[o["out"]] = 1 if o["kind"] == 3 else t if o["kind"] in (4, 5, 6) else (t - 1) // o["stride"] + 1
    return T


def cost():
    sys.path.insert(0, "probe")
    import re, lab
    T, inside = frames(465), [s for _, s, _ in blocks() if between(s)]          # 4.6 seconds
    values = sum(T[OPS[s]["out"]] * OPS[s]["N"] for s in inside)
    print(f"4.6 s of sound: {values:,} values at the end of the {len(inside)} blocks with a shortcut")
    print(f"{'milliseconds':18}{'scale':>8}{'add + ReLU':>12}{'together':>10}{'cycles for one value':>23}")
    for chip, old, new, mhz in (("ESP32-S3", "s3-steps", "s3-lab2", 240), ("ESP32-P4", "p4-steps", "p4-lab1", 400)):
        for when, log in (("before", old), ("now", new)):
            t = [dict(tuple(map(int, p.split(":"))) for p in l.split("run ")[1].split()[1:]) for l in lab.text(log) if l.startswith("STEPS middle ")]
            mean = lambda steps: sum(sum(x.get(i, 0) for i in steps) for x in t) / len(t) / 1000
            one, two = mean(inside), mean([s + 3 for s in inside])
            print(f"{chip + ' ' + when:18}" + (f"{one:8.1f}{two:12.1f}" if one else f"{'in one pass':>20}") + f"{one + two:10.1f}{(one + two) * 1000 * mhz / values:23.1f}")


if __name__ == "__main__":
    {"order": lambda: order(int((sys.argv + ["", "2"])[2] or 2)), "cost": cost}.get((sys.argv + [""])[1], lambda: sys.exit(__doc__))()
