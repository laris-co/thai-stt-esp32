#!/usr/bin/env python3
"""Chapter 10: what the profile, the counters and the timelines of the boards say (made for this book, not in the repository of the project).

  ch10.py sum NAME... [CLIP]       all layers in one line: cycles for 16 outputs and a frame in every phase, both cores
  ch10.py count NAME... [CLIP]     the P4's cache counters during the 1x1, for 16 outputs and a frame, beside its cycles
  ch10.py weight                   the same engine with and without each instrument in it
  ch10.py beside NAME...           a 1x1 step costs how much, while the other core does what? (builds with a timeline)"""
import re, sys

sys.dont_write_bytecode = True
import lab  # noqa: E402

MHZ = {"s3": 240e3, "p4": 400e3}                                 # cycles in a millisecond


def total(name, clip="middle"):
    """(cycles by phase for 16 outputs and a frame, ms by phase, work), over all layers that run together, both cores together; every kind of layer counts by its work"""
    clock, s, w = MHZ[name[:2]], dict.fromkeys(lab.PHASES, 0), 0
    for v in lab.phases(name, clip).values():
        n = v["ms"] * clock / v["all"]                          # groups times frames that a core did
        w += n
        for p in lab.PHASES:
            s[p] += v[p] * n
    return {p: s[p] / w for p in s}, {p: s[p] / clock for p in s}, w


def counters(name, phase="1x1", clip="middle"):
    """{counter: for 16 outputs and a frame} during one phase, over all layers"""
    names, c = lab.counts(name, clip)
    clock, work = MHZ[name[:2]], {}
    for l in lab.text(name):
        m = re.match(r"PROF (\S+)\s+stride (\d) (layer|end)\s+core (\d),.* all ([\d.]+) = ([\d.]+) ms", l)
        if m and m[1] == clip:
            work[m[3], int(m[2]), int(m[4])] = float(m[6]) * clock / float(m[5])
    all_ = sum(work.values())
    return {n: sum(v[phase][i] * work[k] for k, v in c.items() if phase in v) / all_ for i, n in enumerate(names) if n != "-"}


def steps(name, clip="middle"):
    """[(layer, core, what, frames, from, to)]: the timeline as pieces. A, B: a 1x1 step with the first or second half of the weights, C: with all of them, D depthwise, L load, W wait, T end"""
    r = []
    for (layer, core), ev in lab.trace(name, clip).items():
        ev = [(w[0], int(w[1:]), at) for w, at in ev if not w[0].isdigit()]
        r += [(layer, core, a[0], a[1], a[2], b[2]) for a, b in zip(ev, ev[1:])]
    return r


KIND = ("the same half", "the other half", "all weights", "depthwise", "else")


def beside(name, clip="middle", least=.9):
    """{what the other core did: [cycles for 16 outputs and a frame, ...]}, of the 1x1 steps in which it did the same for at least nine tenths of the time; and {kind: share of all 1x1 time}"""
    st, r, t = steps(name, clip), {k: [] for k in KIND}, dict.fromkeys(KIND, 0)
    for layer, core, w, n, a, b in st:
        if w not in "ABC" or not n:
            continue
        part = dict.fromkeys(KIND, 0)
        for l2, c2, w2, _, a2, b2 in st:
            o = min(b, b2) - max(a, a2)
            if l2 == layer and c2 != core and o > 0:
                k = "all weights" if "C" in (w, w2) and w2 in "ABC" else "the same half" if w2 == w else "the other half" if w2 in "AB" else "depthwise" if w2 == "D" else "else"
                part[k] += o
        part["else"] += b - a - sum(part.values())
        for k in KIND:
            t[k] += part[k]
            if part[k] >= least * (b - a):
                r[k].append((b - a) / (n * (16 if w == "C" else 8)))
    return r, {k: v / sum(t.values()) for k, v in t.items()}


WEIGHT = [("S3, start of the night", [("s3-base", "nothing"), ("s3-steps", "time of every step")]),
          ("S3, two streams of weights", [("s3-beat-s", "time of every step"), ("s3-beat", "phases and counters"), ("s3-beat-t", "timeline of four layers")]),
          ("P4, both cores at one tile", [("p4-share48b", "nothing"), ("p4-share48", "phases and counters")]),
          ("P4, state at midnight", [("p4-all2", "nothing"), ("p4-now", "phases and counters")])]

if __name__ == "__main__":
    what, args = (sys.argv + [""])[1], sys.argv[2:]
    clip = args.pop() if args and args[-1] in lab.CLIPS else "middle"
    if what == "sum":
        print(f"{lab.SECONDS[clip]} s: cycles for 16 outputs and a frame, all layers together\n{'':14}" + "".join(f"{p:>7}" for p in lab.PHASES) + f"{'all':>8}{'network':>12}")
        for n in args:
            c, _, _ = total(n, clip)
            print(f"{n:14}" + "".join(f"{c[p]:7.0f}" for p in lab.PHASES) + f"{sum(c.values()):8.0f}{lab.mid(n, clip, 'net'):9.0f} ms")
    elif what == "count":
        print(f"{lab.SECONDS[clip]} s, during the 1x1, for 16 outputs and a frame\n{'':14}{'cycles':>7}{'L1 misses':>11}{'L1 conflicts':>14}{'L2 misses':>11}{'L2 conflicts':>14}{'network':>12}")
        for n in args:
            c = counters(n, "1x1", clip)
            print(f"{n:14}{total(n, clip)[0]['1x1']:7.0f}{c['L1 misses']:11.0f}{c['L1 conflicts']:14.0f}{c['L2 misses']:11.0f}{c['L2 conflicts']:14.0f}{lab.mid(n, clip, 'net'):9.0f} ms")
    elif what == "weight":
        print(f"{'the same source':28}{'what is built into it':25}{'':12}" + "".join(f"{lab.SECONDS[c]:>7} s" for c in ("short", "middle", "long")))
        for source, l in WEIGHT:
            for i, (n, s) in enumerate(l):
                print(f"{'' if i else source:28}{s:25}{n:12}" + "".join(f"{lab.mid(n, c):9.1f}" for c in ("short", "middle", "long")) + (" ms" if not i else ""))
    elif what == "beside":
        print("4.6 s, four layers: a 1x1 step, cycles for 16 outputs and a frame, while the other core works at\n" + f"{'':14}" + "".join(f"{k:>18}" for k in KIND[:4]))
        for n in args:
            r, t = beside(n)
            print(f"{n:14}" + "".join(f"{(f'{sum(r[k]) / len(r[k]):.0f}' if r[k] else '-') + f' ({100 * t[k]:.0f} %)':>18}" for k in KIND[:4]))
        print("(in brackets: the share of the 1x1 time that passed like this)")
    else:
        print(__doc__)
