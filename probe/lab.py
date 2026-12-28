#!/usr/bin/env python3
"""Reads the logs of the boards in data/ (made for this book; the project itself has bench/bench.py, which reads whole BENCH logs).

  lab.py runs NAME...             the middle of all runs of every recording: rest of the features, network, search, all together (ms)
  lab.py phases NAME... [CLIP]    what a layer's time goes into: cycles for 16 outputs and one frame, both cores together (builds with PROF)
  lab.py counts NAME [CLIP]       the same with the counters of the cache (builds with PROFC)
  lab.py lab NAME [WORDS]         the measurements of single parts (LAB lines), those that hold WORDS
  lab.py soak NAME                the endurance test: layers computed and layers wrong
  lab.py builds [s3|p4]           every build that ran the five recordings, in the order of time"""
import collections, datetime, os, pathlib, re, statistics, sys

DATA = pathlib.Path(os.environ.get("DATA") or next(p for p in (pathlib.Path(__file__).resolve().parent.parent / "data", pathlib.Path("data")) if p.exists()))
CLIPS = ("short", "middle", "long", "middle-noise", "long-noise")
SECONDS = {"short": 2.3, "middle": 4.6, "long": 10.3, "middle-noise": 4.6, "long-noise": 10.3}
CRC = {"long": "bcc78cc6", "long-noise": "e53b9cf4", "middle": "30db36cb", "middle-noise": "e2569f49", "short": "64acf06f"}
PHASES = ("load", "wait", "dw", "1x1", "tail", "idle")


def text(name):
    return (DATA / f"{name}.log").read_text(errors="replace").split("\n")


def runs(name):
    """{clip: [{left, net, text, all, crc}, ...]}  in the order of the runs"""
    r = collections.OrderedDict()
    for l in text(name):
        m = re.match(r"BENCH (\S+) run \d+ .* left ([\d.]+) net ([\d.]+) text ([\d.]+) all ([\d.]+) ms crc (\w+)", l)
        if m:
            r.setdefault(m[1], []).append({"left": float(m[2]), "net": float(m[3]), "text": float(m[4]), "all": float(m[5]), "crc": m[6]})
    return r


def mid(name, clip="middle", what="all"):
    return statistics.median(x[what] for x in runs(name)[clip])


def phases(name, clip="middle"):
    """{(kind, stride): {phase: cycles, 'all': cycles, 'ms': ms, 'layers': n}}, the mean of both cores; kind = layer (depthwise and 1x1 together) or end (of a block)"""
    r = {}
    for l in text(name):
        m = re.match(r"PROF (\S+)\s+stride (\d) (layer|end)\s+core (\d),\s+(\d+) layers, cycles[^:]*: load ([\d.]+) wait ([\d.]+) dw ([\d.]+) 1x1 ([\d.]+) tail ([\d.]+) idle ([\d.]+) all ([\d.]+) = ([\d.]+) ms", l)
        if m and m[1] == clip:
            r.setdefault((m[3], int(m[2])), []).append([float(m[i]) for i in range(6, 14)] + [int(m[5])])
    return {k: dict(zip(PHASES + ("all", "ms", "layers"), (sum(c) / len(c) for c in zip(*v)))) for k, v in r.items()}


def counts(name, clip="middle"):
    """(names, {(kind, stride, core): {phase: [counter, ...]}}), for 16 outputs and a frame"""
    names, r = [], {}
    for l in text(name):
        if l.startswith("PROFC the numbers are:"):
            names = [x.strip() for x in l.split(":", 1)[1].split(";") if x.strip()]
        m = re.match(r"PROFC (\S+)\s+stride (\d) (layer|end)\s+core (\d), for a group and frame: \| (.*)", l)
        if m and m[1] == clip:
            r[m[3], int(m[2]), int(m[4])] = {p.split()[0]: [float(x) for x in p.split()[1:]] for p in m[5].split("|")}
    return names, r


def lab(name, words=""):
    return [l[4:].rstrip() for l in text(name) if l.startswith("LAB") and words in l]


def trace(name, clip="middle"):
    """{(layer, core): [(what, cycle), ...]}  T = depthwise done at, B and A = one half of the weights done, D and C = the same after a change, L = weights loaded, W = waited, E = end, numbers = bytes ordered from the cache"""
    r = {}
    for l in text(name):
        m = re.match(r"TRACE (\S+) layer (\d+) core (\d) (.*)", l)
        if m and m[1] == clip:
            r[int(m[2]), int(m[3])] = [(a, int(b)) for a, b in re.findall(r"(\S+):(\d+)", m[4])]
    return r


def when(name):
    return datetime.datetime.strptime(text(name)[0], "TIME %Y-%m-%d %H:%M:%S")        # the first line of every log here


def builds(chip=None):
    """[(time, name, {clip: runs})] of every log with the five recordings"""
    r = [(when(f.stem), f.stem, runs(f.stem)) for f in DATA.glob("*.log") if not chip or f.stem.startswith(chip)]
    return sorted(x for x in r if x[2])


if __name__ == "__main__":
    what, args = (sys.argv + ["", ""])[1], sys.argv[2:]
    clip = args.pop() if args and args[-1] in CLIPS else "middle"
    if what == "runs":
        print(f"{'':18}{'':14}{'features':>9}{'network':>9}{'search':>8}{'all':>7}  runs")
        for n in args:
            for c, v in runs(n).items():
                q = lambda k: statistics.median(x[k] for x in v)
                print(f"{n:18}{c:14}{q('left'):9.0f}{q('net'):9.0f}{q('text'):8.0f}{q('all'):7.0f}  {len(v):4d}  {'same result' if all(x['crc'] == CRC[c] for x in v) else 'NOT THE SAME'}")
    elif what == "phases":
        print(f"{clip}: cycles for 16 outputs and one frame\n{'':18}{'':16}" + "".join(f"{p:>6}" for p in PHASES) + f"{'all':>7}{'ms':>7}")
        for n in args:
            for (kind, stride), v in phases(n, clip).items():
                print(f"{n:18}{kind:6}stride {stride}  " + "".join(f"{v[p]:6.0f}" for p in PHASES) + f"{v['all']:7.0f}{v['ms']:7.1f}")
    elif what == "counts":
        names, r = counts(args[0], clip)
        print(f"{clip}: {'; '.join(names)}")
        for (kind, stride, core), v in r.items():
            print(f"{kind} stride {stride} core {core}  " + "  ".join(f"{p} {' '.join(f'{x:.1f}' for x in w)}" for p, w in v.items()))
    elif what == "lab":
        print("\n".join(lab(args[0], " ".join(args[1:]))))
    elif what == "soak":
        print("\n".join(l[5:] for l in text(args[0]) if l.startswith("SOAK")))
    elif what == "builds":
        for t, n, r in builds(args[0] if args else None):
            print(f"{t:%d %b %H:%M}  {n:16}" + "".join(f"{statistics.median(x['all'] for x in r[c]):7.0f}" if c in r else "      -" for c in CLIPS) + f"  {sum(map(len, r.values())):4d} runs")
    else:
        print(__doc__)
