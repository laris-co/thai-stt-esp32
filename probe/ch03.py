#!/usr/bin/env python3
"""Reads the logs of builds that time every step of the network (STEPS lines), together with the model's own list of steps.

  ch03.py kinds NAME [CLIP]    milliseconds by kind of step, the middle of all runs of one recording
  ch03.py top NAME FROM TO [CLIP]   some steps of the network one by one: multiplications and milliseconds
  ch03.py least [CLIP]         the least that the S3's inner loops need for the multiplications, by calculation
  ch03.py zeros                filters in the model that hold nothing but zeros"""
import collections, pathlib, re, statistics, struct, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "bench"), "bench"]
sys.dont_write_bytecode = True
import bench, lab  # noqa: E402

OPS = bench.model_ops()
SAMPLES = {"short": 36800, "middle": 74304, "long": 164800, "middle-noise": 74304, "long-noise": 164800}
NAMES = {"both": "depthwise + 1x1 in one pass", "1x1": "1x1", "dw": "depthwise", "scale": "scale", "end": "add, ReLU", "mean": "mean over time", "one": "one frame"}


def frames(clip="middle"):
    """frames that every step puts out"""
    T, r = SAMPLES[clip] // 160 + 1, []
    for o in OPS:
        if o["stride"] > 1 and o["kind"] == "depthwise":
            T = (T - 1) // o["stride"] + 1
        r.append(T)
    one = False
    for i, o in enumerate(OPS):                                # between the mean and the scale there is one frame only
        one = o["kind"] == "mean" or (one and o["kind"] in ("1x1", "table"))
        r[i] = 1 if one else r[i]
    return r


def mults(clip="middle"):
    T = frames(clip)
    return [t * o["out"] * {"depthwise": o["K"], "1x1": o["in"], "scale": 1}.get(o["kind"], 0) for t, o in zip(T, OPS)]


def steps(name, clip="middle"):
    """[(kind, first step, last step, ms)] in the order of the network; steps without a time of their own were done together with a later one"""
    t = collections.defaultdict(list)
    for l in lab.text(name):
        m = re.match(r"STEPS (\S+) run \d+((?: \d+:\d+)+)", l)
        if m and m[1] == clip:
            for p in m[2].split():
                i, us = p.split(":")
                t[int(i)].append(int(us))
    T, r, first = frames(clip), [], 0
    for i, o in enumerate(OPS):
        if i not in t:
            continue
        kinds = {OPS[k]["kind"] for k in range(first, i + 1)}
        one = T[i] == 1 and o["kind"] != "mean"
        kind = "one" if one else "mean" if kinds == {"mean"} else "scale" if kinds == {"scale"} else "both" if kinds >= {"depthwise", "1x1"} else "1x1" if kinds == {"1x1"} else "dw" if kinds == {"depthwise"} else "end"
        r.append((kind, first, i, statistics.median(t[i]) / 1000))
        first = i + 1
    return r


def kinds(name, clip="middle"):
    r = collections.Counter()
    for k, _, _, ms in steps(name, clip):
        r[k] += ms
    return r


def least(clip="middle"):
    """{kind: ms} on both cores of the S3 at 240 MHz: 16 multiplications of a 1x1 take 1.15 cycles, 16 of a depthwise layer 3, and 30 for every 16 results of it"""
    T, a, b = frames(clip), 0, 0
    for t, o in zip(T, OPS):
        if o["kind"] == "1x1" and t > 1:
            a += t * o["in"] * o["out"] / 16 * 1.15
        if o["kind"] == "depthwise":
            b += t * o["out"] / 16 * (o["K"] * 3 + 30)
    return {"1x1": a / 2 / 240e3, "dw": b / 2 / 240e3}


def zeros():
    """(filters of the depthwise layers, those of nothing but zeros, groups of 16, those with nothing in them)"""
    b = (HERE.parent / "model/thai-stt.mmrt" if (HERE.parent / "model").exists() else pathlib.Path("model/thai-stt.mmrt")).read_bytes()
    h = struct.unpack_from("<11I", b)
    n = z = g = e = 0
    for i, o in enumerate(OPS):
        if o["kind"] != "depthwise":
            continue
        at = h[8] + struct.unpack_from("<I", b, h[7] + 28 * i + 20)[0]
        for c in range(0, o["in"], 16):                        # [group of 16][K][16]
            w = b[at + c * o["K"]: at + (c + 16) * o["K"]]
            empty = sum(not any(w[k::16]) for k in range(16))
            n, z, g, e = n + 16, z + empty, g + 1, e + (empty == 16)
    return n, z, g, e


if __name__ == "__main__":
    what, args = (sys.argv + ["", ""])[1], sys.argv[2:]
    clip = args.pop() if args and args[-1] in lab.CLIPS else "middle"
    if what == "kinds":
        k, n = kinds(args[0], clip), collections.Counter(x[0] for x in steps(args[0], clip))
        print(f"{args[0]}, {clip}: milliseconds in the network, the middle of all runs")
        for a, ms in k.most_common():
            print(f"{NAMES[a]:28}{n[a]:4d} steps{ms:8.1f} ms{100 * ms / sum(k.values()):7.1f} %")
        print(f"{'all':28}{sum(n.values()):4d}      {sum(k.values()):8.1f} ms")
    elif what == "top":
        M, T = mults(clip), frames(clip)
        for k, a, b, ms in steps(args[0], clip)[int((args + ["0"])[1]):int((args + ["0", "20"])[2])]:
            print(f"{a:4d}-{b:<4d}{NAMES[k]:28}{T[b]:5d} frames {sum(M[a:b + 1]):12,} multiplications {ms:8.3f} ms")
    elif what == "least":
        r = least(clip)
        print(f"{clip}: 1x1 {r['1x1']:.0f} ms, depthwise {r['dw']:.0f} ms, together {sum(r.values()):.0f} ms")
    elif what == "zeros":
        n, z, g, e = zeros()
        print(f"{n} filters, {z} of nothing but zeros ({100 * z / n:.1f} %)\n{g} groups of 16 filters, {e} with nothing in them")
    else:
        print(__doc__)
