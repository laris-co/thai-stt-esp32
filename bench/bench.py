#!/usr/bin/env python3
"""How fast is the recogniser on a real board, and is it still the same recogniser?

  bench.py clips                      makes clips.bin out of ../test/speech, before the first build
  bench.py lengths [MODEL]            makes lengths.bin for a build with -DLENGTHS=1: what every length must give, computed here by the plain C code (long)
  bench.py run PORT LOG               starts the board anew and writes down what it says until it is done        (uvx --with pyserial python bench.py run ...)
  bench.py show LOG [BEFORE.log]      the middle of all runs of every recording; with BEFORE: what has changed. Ends with an error if a result is not the same
  bench.py steps LOG [BEFORE.log]     where the network's time goes, from a build with -DSTEPS=1"""

import collections
import concurrent.futures
import os
import pathlib
import random
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import wave
import zlib

HERE = pathlib.Path(__file__).resolve().parent
RATE = 16000
LONGEST = 103 * 1600  # samples: 10.3 s, more than that a board does not take in one go


def clips():
    """Three lengths of clear speech, and two with a noise that comes near to a room with a microphone some steps away: the search has more to choose from then."""
    said = []
    for f in sorted((HERE / "../test/speech").glob("*.wav")):
        with wave.open(str(f)) as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2), f
            said.append(struct.unpack(f"<{w.getnframes()}h", w.readframes(w.getnframes())))
    long = (said[2] + (0,) * 4800 + said[0])[:LONGEST]

    def noisy(x, below, seed):  # below: dB
        r, slow, noise = random.Random(seed), 0.0, []
        for _ in x:
            slow = 0.9 * slow + r.gauss(0, 1)  # more low than high tones, like a room
            noise.append(slow)
        gain = (sum(v * v for v in x) / sum(v * v for v in noise)) ** 0.5 * 10 ** (-below / 20)
        return tuple(max(-32768, min(32767, round(a + gain * b))) for a, b in zip(x, noise))

    todo = {"short": said[0][: int(2.3 * RATE)], "middle": said[1], "long": long, "middle-noise": noisy(said[1], 5, 1), "long-noise": noisy(long, 5, 2)}
    head, body = b"", b""
    at = 8 + 24 * len(todo)
    for name, x in todo.items():
        head += struct.pack("<16sII", name.encode(), len(x), at + len(body))
        body += struct.pack(f"<{len(x)}h", *x) + b"\0" * (-2 * len(x) % 16)
        print(f"{name:14} {len(x) / RATE:5.2f} s")
    data = b"CLIP" + struct.pack("<I", len(todo)) + head + body
    (HERE / "clips.bin").write_bytes(data)
    print(f"clips.bin: {len(data)} bytes, checksum {zlib.crc32(data):08x}")


FEATURES = r"""
int main(int c, char **v) {        // MODEL sound.raw first step: a checksum of the scores for the first so many frames of its sound features. Step 0: the features
    size_t n;
    static stt_out_t o;
    int8_t *q;
    float ms;
    void *m = all(v[1], &n);
    if (stt_open(m, n)) return fprintf(stderr, "%s: not a model for this version\n", v[1]), 1;
    const int16_t *x = all(v[2], &n);
    const int T = stt_mel(x, n / 2, &q, &ms), step = atoi(v[4]);
    if (!step) return fwrite(q, 80, T, stdout) != T;
    for (int t = atoi(v[3]); t <= T; t += step) {
        if (stt_feat(q, t, &o)) return 1;
        printf("%d %08x\n", t, o.crc);
    }
}
"""


def lengths(model=HERE / "../model/thai-stt.mmrt", first=16):
    """The features of the longest recording with noise, and a checksum of the scores for every number of frames of it"""
    sys.path.insert(0, str(HERE / "../tools"))
    import pc

    data = (HERE / "clips.bin").read_bytes()
    entries = [struct.unpack_from("<16sII", data, 8 + 24 * i) for i in range(struct.unpack_from("<I", data, 4)[0])]
    samples, at = next((n, at) for name, n, at in entries if name.rstrip(b"\0") == b"long-noise")
    with tempfile.TemporaryDirectory() as t:
        pathlib.Path(t, "main.c").write_text(pc.MAIN.split("int main")[0] + FEATURES)
        pathlib.Path(t, "sound.raw").write_bytes(data[at : at + 2 * samples])
        sources = [f"{t}/main.c"] + [os.path.join(pc.STT, f) for f in pc.SOURCES]
        subprocess.run([os.environ.get("CC", "cc"), "-O3", *pc.stand_ins(t), "-o", f"{t}/pc", *sources, "-lm"], check=True)
        said = lambda a, step: subprocess.run([f"{t}/pc", str(model), f"{t}/sound.raw", str(a), str(step)], stdout=subprocess.PIPE, check=True).stdout
        features, jobs = said(0, 0), os.cpu_count()
        with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
            parts = pool.map(lambda k: said(first + k, jobs), range(jobs))
            sums = dict(line.split() for part in parts for line in part.decode().splitlines())
    frames = len(features) // 80
    want = [int(sums[str(k)], 16) for k in range(first, frames + 1)]
    (HERE / "lengths.bin").write_bytes(struct.pack("<II", first, frames) + features + struct.pack(f"<{len(want)}I", *want))
    print(f"lengths.bin: {first} to {frames} frames")


def run(port, log, most=1800):
    import serial

    def connect(again):
        s = serial.Serial()
        s.port, s.baudrate, s.timeout = port, 115200, 0.2
        s.dtr = s.rts = False
        s.open()
        if again:
            s.rts = True  # the chip's reset
            time.sleep(0.2)
            s.rts = False
        return s

    end, rest, s = time.time() + most, b"", connect(True)
    with open(log, "wb", buffering=0) as out:
        while time.time() < end:
            try:
                new = s.read(4096)
            except (serial.SerialException, OSError):  # the port goes away when the chip starts anew
                s.close()
                while time.time() < end:
                    time.sleep(0.1)
                    try:
                        s = connect(False)
                        break
                    except (serial.SerialException, OSError):
                        pass
                continue
            out.write(new)
            rest += new
            while b"\n" in rest:
                line, rest = rest.split(b"\n", 1)
                t = line.decode("utf8", "replace").rstrip()
                if re.match("BENCH|FIRST|TEXT|SOAK|LENGTH", t):
                    print(t, flush=True)
                if t.startswith("BENCH DONE"):
                    return
                if re.search(r"BENCH FAILED|Guru Meditation|abort\(\)|assert failed", t):
                    sys.exit(t)
    sys.exit("no end")


LINE = re.compile(rb"BENCH (\S+) run (\d+) samples (\d+) ahead (\d+) left ([\d.]+) net ([\d.]+) text ([\d.]+) all ([\d.]+) ms crc (\w+) words (\w+)( FAILED)?")


def read(log):
    data = pathlib.Path(log).read_bytes()
    out = {}
    for m in LINE.finditer(data):
        c = out.setdefault(m[1].decode(), {"seconds": int(m[3]) / RATE, "left": [], "net": [], "text": [], "all": [], "ahead": [], "sum": collections.Counter()})
        for k, v in zip(("ahead", "left", "net", "text", "all"), m.groups()[3:8]):
            c[k].append(float(v))
        c["sum"][m[9].decode(), m[10].decode(), bool(m[11])] += 1
    if not out:
        sys.exit(f"{log}: no runs in it")
    if b"BENCH DONE" not in data:
        sys.exit(f"{log}: it stops before its end")
    start = re.search(rb"BENCH START (.*)", data)
    count = re.search(rb"BENCH (\d+) runs, (\d+) of them", data)  # the chip's own; older logs do not have it
    return out, start[1].decode("utf8", "replace").strip() if start else "?", tuple(map(int, count.groups())) if count else None


def show(log, before=None):
    new, how, count = read(log)
    old, how_old, _ = read(before) if before else ({}, "", None)
    print(how + (f"\nbefore: {how_old}" if before else ""))
    print("milliseconds, the middle of all runs (widest distance between two runs)")
    print(f"{'':14}{'sound':>7}  {'features left':>15}{'network':>17}{'search':>15}{'all':>19}" + ("     before   faster   same result" if before else ""))
    good = True
    for name, c in new.items():
        cell = lambda k: f"{statistics.median(c[k]):.0f} ({max(c[k]) - min(c[k]):.0f})"
        line = f"{name:14}{c['seconds']:6.1f}s  {cell('left'):>15}{cell('net'):>17}{cell('text'):>15}{cell('all'):>19}"
        usual, often = c["sum"].most_common(1)[0]
        if name in old:
            a, b = statistics.median(old[name]["all"]), statistics.median(c["all"])
            same = old[name]["sum"].most_common(1)[0][0] == usual
            good &= same
            line += f"{a:11.0f}{100 * (a - b) / a:8.1f}%   {'yes' if same else 'NO'}"
        runs = sum(c["sum"].values())
        odd = runs - often
        if odd or usual[2]:
            good, line = False, line + (f"   {odd} OF {runs} RUNS GAVE SOMETHING ELSE" if odd else "   FAILED")
        print(line)
    for name in old.keys() - new.keys():
        good = False
        print(f"{name:14} IS NOT IN THIS LOG")
    if count:
        lines = sum(len(c["all"]) for c in new.values())
        good &= count[1] == 0
        print(f"counted on the chip: {count[0]} runs, {count[1]} of them unlike the first of their recording" + (f" ({count[0] - lines} lines got lost)" if lines != count[0] else ""))
    x, y = [c["seconds"] for c in new.values()], [statistics.median(c["net"]) for c in new.values()]
    mx, my = statistics.mean(x), statistics.mean(y)
    per = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)
    print(f"the network: {my - per * mx:.0f} ms for every text and {per:.0f} ms for every second of sound")
    return good


KINDS = {1: "depthwise", 2: "1x1", 3: "mean", 4: "table", 5: "scale", 6: "add"}


def model_ops():
    b = (HERE / "../model/thai-stt.mmrt").read_bytes()
    h = struct.unpack_from("<11I", b)
    channels = [struct.unpack_from("<H", b, h[6] + 4 * i)[0] for i in range(h[2])]
    ops = []
    for i in range(h[3]):
        kind, _, k, stride, *_, i0, i1, out, _ = struct.unpack_from("<4B5bB2x4H", b, h[7] + 28 * i)
        ops.append({"kind": KINDS[kind], "K": k, "stride": stride, "in": channels[i0], "out": channels[out]})
    return ops


def steps(log, before=None):
    ops = model_ops()

    def name(kinds, one):
        if one:
            return "squeeze-excite, one frame"
        if kinds[-1] == "table" and len(kinds) > 1:
            return "end of a block: " + ", ".join(kinds[:-1]) + ", ReLU"
        return " + ".join(kinds)

    def table(f):
        rows, runs, total = {}, 0, 0
        for m in re.finditer(rb"STEPS (\S+) run \d+((?: \d+:\d+)+)", pathlib.Path(f).read_bytes()):
            runs += 1
            times = dict(tuple(map(int, p.split(b":"))) for p in m[2].split())
            wait, one = [], False  # steps without a time of their own: the engine does them together with a later one
            for i, o in enumerate(ops):
                one = o["kind"] in ("1x1", "table") and (one or ops[i - 1]["kind"] == "mean")  # between the mean and the scale
                wait.append(o["kind"])
                if i not in times:
                    continue
                late = [k for k in wait if k == "scale"] if o["kind"] == "1x1" else []  # it waits for the add
                n = name([k for k in wait if k not in late], one)
                wait = late
                rows[n] = rows.get(n, 0) + times[i] / 1000
                total += times[i] / 1000
        if not runs:
            sys.exit(f"{f}: no steps in it, build with -DSTEPS=1")
        return rows, total, runs

    new, total, runs = table(log)
    old, total_old, runs_old = table(before) if before else ({}, 0, 1)
    print(f"milliseconds of one run, the middle of {runs}" + (", and before" if before else ""))
    for n in sorted({**old, **new}, key=lambda n: -max(new.get(n, 0) / runs, old.get(n, 0) / runs_old)):
        ms = new.get(n, 0)
        print(f"{n:34}{ms / runs:9.1f}{100 * ms / total:7.1f}%" + (f"{old.get(n, 0) / runs_old:12.1f}" if before else ""))
    print(f"{'all':34}{total / runs:9.1f}" + (f"{total_old / runs_old:20.1f}" if before else ""))


def main():
    what, *more = sys.argv[1:] or [""]
    if what == "clips" and not more:
        clips()
    elif what == "lengths" and len(more) < 2:
        lengths(*more)
    elif what == "run" and len(more) == 2:
        run(*more)
    elif what == "show" and len(more) in (1, 2):
        sys.exit(0 if show(*more) else "NOT the same result as before")
    elif what == "steps" and len(more) in (1, 2):
        steps(*more)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
