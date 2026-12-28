#!/usr/bin/env python3
"""Two layers at a time, and results that are written over their own input (made for this book; not in the repository of the project).

  ch09.py over      which frames come out wrong when a layer writes over its input: one layer, then all of the network (calculated on a PC)
  ch09.py brought   what each step brought, both chips, three lengths of sound (from the boards' logs)
  ch09.py tiles     how many frames at a time (from the boards' logs)
  ch09.py need      the largest sum of all buffers at one moment (calculated on a PC)"""
import sys
sys.path.insert(0, "probe")
from ch05 import OPS, H, frames

DW, C1, MEAN, TABLE, SCALE, ADD = 1, 2, 3, 4, 5, 6
LAST = {t: o["i"] for o in OPS for t in o["in"]}
LENGTHS = (("2.3 s", 231), ("4.6 s", 465), ("10.3 s", 1031))


# ---- which layers can do it, as the engine decides it
def itself(p, x):
    """how far the filter reaches, if the depthwise layer p and the 1x1 behind it can write over tensor x; else 0"""
    if p + 1 >= len(OPS):
        return 0
    d, w = OPS[p], OPS[p + 1]
    fits = (d["kind"] == DW and w["kind"] == C1 and w["in"][0] == d["out"] and LAST[d["out"]] == p + 1 and d["in"][0] == x and x != H[4]
            and LAST[x] == p and d["stride"] == w["stride"] == 1 and d["K"] % 2 and d["pad"] == d["K"] // 2 and d["C"] == w["N"])
    return d["pad"] if fits else 0


def room(p):
    """frames to leave free on both sides: the widest reach up to the next stride"""
    q = 0
    for o in OPS[p:]:
        if o["kind"] == DW:
            if o["stride"] != 1:
                break
            q = max(q, o["K"] // 2)
    return q


def partners(p, x):
    n, q = 0, itself(p, x)
    while itself(p, x):
        x, p, n = OPS[p + 1]["out"], p + 2, n + 1
    return q if n % 2 else 0


def plan(T, early=True):
    """for every pair of layers: (step, frames in, frames out, reach, gap it finds, gap it leaves, does it make a new buffer, free frames at the sides)"""
    gap, side, r = {}, {}, []
    for o in OPS:
        if o["kind"] != DW:
            continue
        p, x, y = o["i"], o["in"][0], OPS[o["i"] + 1]["out"]
        found, q, q2 = gap.get(x, 0), itself(p, x), itself(p + 2, y)
        leaves = q if not found and q and q <= side.get(x, 0) and q2 and q2 <= q and T[y] >= 4 else 0
        new = not (found or leaves)
        free = room(p + 2) if new else side[x]
        if new and early and T[y] >= 4:
            leaves = partners(p + 2, y)
            leaves = leaves if leaves <= free else 0
        gap[y], side[y] = leaves, free
        r.append((p, T[x], T[y], o["K"] // 2, found, leaves, new, free))
    return r


# ---- one pass over the frames of one layer, both cores, in a memory that knows which frame lies where
def go(mem, base, T, q, tile, found, leaves, back, was, now, turns):
    """returns the frames that were computed from something that is not the input any more"""
    h, wrong, work = T // 2, set(), []
    if found:                                                       # both sides of the gap get the frames that they need from beyond it
        for k in range(h, min(h + q, T)):
            mem[base + k - found] = mem[base + k + found]
        for k in range(max(h - q, 0), h):
            mem[base + k + found] = mem[base + k - found]
    for core, (b, e) in enumerate(((0, h), (h, T))):
        n = -(-(e - b) // tile)
        order = range(n - 1, -1, -1) if back != core else range(n)
        work.append([(core, b + (e - b) * k // n, b + (e - b) * (k + 1) // n) for k in order])
    while work[0] or work[1]:
        core = {"one after the other": 0 if work[0] else 1, "the other first": 1 if work[1] else 0,
                "in turn": 0 if len(work[0]) >= max(len(work[1]), 1) else 1}[turns]
        c, t0, t1 = work[core].pop(0)
        s = 1 if c else -1
        for t in range(t0, t1):
            if any(mem.get(base + k + s * found) != (was, k) for k in range(max(t - q, 0), min(t + q + 1, T))):
                wrong.add(t)
        for t in range(t0, t1):
            mem[base + t + s * leaves] = (now, t)
    return wrong


TURNS = ("in turn", "one after the other", "the other first")


def two(T, q, tile, gap, first=0, second=1):
    """two layers in one buffer, there and back: the most wrong frames of each, whoever is faster"""
    r = []
    for turns in TURNS:
        mem = {q + t: ("x", t) for t in range(T)}
        a = go(mem, q, T, q, tile, 0, gap, first, "x", "y", turns)
        mem = {q + t + (1 if t >= T // 2 else -1) * gap: ("y", t) for t in range(T)}
        r.append((len(a), len(go(mem, q, T, q, tile, gap, 0, second, "y", "z", turns))))
    return max(a for a, _ in r), max(b for _, b in r)


def over():
    T, q, tile = 117, 10, 16
    print(f"one layer of {T} frames, a result needs {q} frames to either side, two cores, {tile} frames at a time")
    print(f"{'where the results go':68}{'wrong':>10}")
    for name, gap, first in (("over the input, at the same place", 0, 0), (f"over the input, {q - 1} places further out, from the ends to the middle", q - 1, 0),
                             (f"over the input, {q} places further out, from the middle to the ends", q, 1), (f"over the input, {q} places further out, from the ends to the middle", q, 0)):
        print(f"{name:68}{two(T, q, tile, gap, first)[0]:4} of {T}")
    print(f"{'the next layer, back into place, from the middle to the ends':68}{two(T, q, tile, q)[1]:4} of {T}")
    print("the network as the engine plans it, 16 and 48 frames at a time")
    for name, sound in LENGTHS:
        bad = n = 0
        P = plan(frames(sound))
        for p, _, t, q, found, leaves, new, _ in P:
            if new:
                continue
            side = lambda k: (1 if k >= t // 2 else -1) * found
            for tile in (16, 48):
                for turns in TURNS:
                    mem = {99 + k + side(k): ("x", k) for k in range(t)}
                    bad += len(go(mem, 99, t, q, tile, found, leaves, 1 if found else 0, "x", "y", turns))
            n += t
        print(f"  {name + ' of sound:':18}{sum(not x[6] for x in P):3} of {len(P)} pairs of layers work over their input, {n:6} frames, wrong: {bad}")


# ---- how much memory the buffers take at the same time
def need(sound, way):
    """way 0: every result has a place of its own; 1: over the input; 2: and the gap from the start"""
    T, live, most, at = frames(sound), {}, 0, None
    P = {x[0]: x for x in plan(T, way == 2)}
    size = lambda t: T[t] * next(o["N"] for o in OPS if o["out"] == t)
    i = 0

    def note(where):
        nonlocal most, at
        s = sum(live.values())
        if s > most:
            most, at = s, (where, sorted(live.values(), reverse=True)[:3])

    def drop(upto):
        for t in [t for t in live if LAST.get(t, len(OPS)) <= upto]:
            del live[t]
    while i < len(OPS):
        o = OPS[i]
        if o["kind"] == DW and OPS[i + 1]["kind"] == C1 and LAST[o["out"]] == i + 1:
            y, new, free = OPS[i + 1]["out"], P[i][6] or not way, P[i][7] if way else 0
            if new:
                live[y] = (T[y] + 2 * free) * OPS[i + 1]["N"]
                note(i)
            else:
                live[y] = live.pop(o["in"][0])
            drop(i + 1)
            i += 2
        elif o["kind"] == SCALE:                                    # the end of a block, in place in the main path's buffer
            z = next(q["i"] for q in OPS[i + 1:] if q["kind"] == TABLE)
            if not way and OPS[i + 1]["kind"] == C1:
                live[OPS[i + 1]["out"]] = size(OPS[i + 1]["out"])
                note(i)
            live[OPS[z]["out"]] = live.pop(o["in"][0])
            drop(z)
            i = z + 1
        else:
            if o["kind"] != ADD:
                live[o["out"]] = size(o["out"])
                note(i)
            drop(i)
            i += 1
    return most, at


def show_need():
    print(f"{'KB for the buffers of all layers, worst moment':54}" + "".join(f"{n:>9}" for n, _ in LENGTHS))
    for way, name in enumerate(("every result has a place of its own", "over the input", "over the input, and the gap open from the start")):
        print(f"{name:54}" + "".join(f"{need(s, way)[0] / 1000:9.0f}" for _, s in LENGTHS))


# ---- from the logs of the boards
CLIP = ("short", "middle", "long")


def brought():
    import lab
    print(f"{'ms from the end of the sound to the text':46}{'2.3 s':>15}{'4.6 s':>15}{'10.3 s':>15}")
    for name, a, b in (("ESP32-S3  the end of a block in the same pass", "s3-lab2", "s3-join0"), ("ESP32-P4  two layers in one pass, new loops", "p4-pr4", "p4-pass1"),
                       ("ESP32-S3  over their own input", "s3-prof1", "s3-over1"), ("ESP32-P4  over their own input", "p4-prof1", "p4-over1")):
        print(f"{name:46}" + "".join(f"{lab.mid(a, c):8.0f} ->{lab.mid(b, c):4.0f}" for c in CLIP))


def tiles():
    import lab
    print(f"{'ESP32-P4, ms until the text is there':44}{'2.3 s':>8}{'4.6 s':>8}{'10.3 s':>8}{'fast memory for both cores':>30}")
    for name, n, log in (("21:57  16 frames at a time", 16, "p4-prof1b"), ("22:00  32", 32, "p4-prof1"), ("22:50  32, the last one shorter", 32, "p4-l1-p1"),
                         ("22:54  32, all of the same size", 32, "p4-even32"), ("22:56  48", 48, "p4-even48"), ("22:56  64", 64, "p4-even64")):
        print(f"{name:44}" + "".join(f"{lab.mid(log, c):8.0f}" for c in CLIP) + f"{2 * n * 256 / 1000:27.0f} KB")


if __name__ == "__main__":
    {"over": over, "brought": brought, "tiles": tiles, "need": show_need}.get((sys.argv + [""])[1], lambda: sys.exit(__doc__))()
