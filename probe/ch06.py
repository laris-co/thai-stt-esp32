#!/usr/bin/env python3
"""The two cores of the ESP32-P4, layer by layer, from the boards' logs with the time of every step (made for this book; not in the repository of the project).

  ch06.py who             how much of the network's time only one core works: at the start of the night and with the changes of chapters 5 and 6
  ch06.py mean            the mean over time: cycles for one value by the length of the layer, measured, and calculated from the layout of the two caches
  ch06.py cores           what the second core brings to a depthwise layer, by the size of the layer"""
import collections, os, re, statistics, sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ch05, lab  # noqa: E402

OPS, MHZ, NAMES = ch05.OPS, 400, {"short": "2.3 s", "middle": "4.6 s", "long": "10.3 s"}


def steps(name, clip):
    """{step: ms}, the mean of the runs of a recording without its first"""
    r = collections.defaultdict(list)
    for l in lab.text(name):
        m = re.match(r"STEPS (\S+) run (\d+)((?: \d+:\d+)+)", l)
        if m and m[1] == clip and int(m[2]) > 0:
            for p in m[3].split():
                i, us = map(int, p.split(":"))
                r[i].append(us / 1000)
    return {i: statistics.mean(v) for i, v in r.items()}


def frames(name, clip):
    n = next(int(m[1]) for l in lab.text(name) if (m := re.match(rf"BENCH {clip} run 1 samples (\d+)", l)))
    return ch05.frames(n // 160 + 1)


def alone(name, clip):
    """(ms with both cores at work, ms with one) of the engine at the start of the night: only its 1x1 layers over more than one frame used both"""
    T, both, one = frames(name, clip), 0, 0
    for i, ms in steps(name, clip).items():
        if OPS[i]["kind"] == 2 and T[OPS[i]["in"][0]] > 1:
            both += ms
        else:
            one += ms
    return both, one


def now(clip):
    """the same with the changes of both chapters: only the small layers with a single frame are left for one core"""
    T, r = frames("p4-lab1", clip), steps("p4-lab1", clip)
    one = sum(ms for i, ms in r.items() if T[OPS[i]["in"][0]] <= 1)
    return sum(r.values()) - one, one


def who():
    print("ESP32-P4: ms of the network, by how many cores work")
    print(f"{'':10}{'start of the night':^34}{'chapters 5 and 6':^34}")
    print(f"{'recording':10}{'both':>10}{'one alone':>12}{'share':>9}{'both':>13}{'one alone':>12}{'share':>9}")
    for clip, s in NAMES.items():
        (a, b), (c, d) = alone("p4-steps", clip), now(clip)
        print(f"{s:10}{a:10.0f}{b:12.0f}{100 * b / (a + b):8.0f}%{c:13.0f}{d:12.0f}{100 * d / (c + d):8.0f}%")
    old, new = steps("p4-steps", "middle"), steps("p4-lab1", "middle")
    of = lambda t, kind: sum(ms for i, ms in t.items() if OPS[i]["kind"] == kind)
    print(f"4.6 s: the depthwise layers {of(old, 1):.1f}, now {of(new, 1):.1f} ms; the means {of(old, 3):.1f}, now {of(new, 3):.1f} ms")


def cache(size, line, ways):
    """a cache that throws out the oldest line of a place first; answers 1 if the byte was not there"""
    places = [[] for _ in range(size // line // ways)]
    def touch(a):
        a //= line
        s = places[a % len(places)]
        missing = a not in s
        if not missing:
            s.remove(a)
        elif len(s) == ways:
            s.pop(0)
        s.append(a)
        return missing
    return touch


def walk(T, C=256):
    """(share of the values not in the first level, and not in the second) when one channel after the other is read down a layer that was just written"""
    first, second = cache(64 << 10, 64, 2), cache(256 << 10, 128, 8)
    for a in range(0, T * C, 64):
        first(a) and second(a)
    n = m = 0
    for c in range(C):
        for a in range(c, T * C, C):
            if first(a):
                n, m = n + 1, m + second(a)
    return n / (T * C), m / (T * C)


VALUE, CHANNEL = 10.2, 152                          # cycles for a value, and for the end of a channel (a division): the line through the layers of up to 129 frames, which stay in the cache
NEAR, FAR = 9.6, 170                                # more cycles when the line is only in the second level (17.1 for a read against 7.5), and more again when it is only in the PSRAM (187): p4-parts, p4-parts2, p4-parts3


def means():
    """{frames: (cycles a value before, now, layers)} of the mean over 256 channels"""
    r = {}
    for name in ("p4-steps", "p4-lab1"):
        for clip in NAMES:
            T, s = frames(name, clip), steps(name, clip)
            for o in OPS:
                if o["kind"] == 3 and o["C"] == 256:
                    n = T[o["in"][0]]
                    r.setdefault(n, {}).setdefault(name, []).append(s[o["i"]] * MHZ * 1000 / n / 256)
    return {n: (statistics.mean(v["p4-steps"]), statistics.mean(v["p4-lab1"]), len(v["p4-steps"])) for n, v in sorted(r.items())}


def calculated(T):
    a, b = walk(T)
    return VALUE + CHANNEL / T + NEAR * a + FAR * b, a, b


def mean():
    print("the mean over time on the P4: cycles for one value (a frame is 256 bytes)")
    print(f"{'':18}{'measured':^18}{'calculated for the loop of before':^44}")
    print(f"{'frames':>6}{'bytes':>9}{'before':>9}{'now':>8}{'not in level 1':>17}{'not in level 2':>17}{'cycles':>9}")
    for n, (old, new, _) in means().items():
        if n in (29, 59, 117, 233, 258, 465, 516, 1031):
            c, a, b = calculated(n)
            print(f"{n:6}{n * 256:9,}{old:9.1f}{new:8.1f}{100 * a:16.0f}%{100 * b:16.1f}%{c:9.1f}")


def pairs():
    """{frames: (ms a layer with one core, with both, layers)} of the depthwise layers with 256 channels that leave the length as it is"""
    r = {}
    for clip in NAMES:
        T, a, b = frames("p4-steps", clip), steps("p4-steps", clip), steps("p4-lab1", clip)
        for o in OPS:
            if o["kind"] == 1 and o["C"] == 256 and o["stride"] == 1:
                r.setdefault(T[o["in"][0]], []).append((a[o["i"]], b[o["i"]]))
    return {n: (statistics.mean(x for x, _ in v), statistics.mean(x for _, x in v), len(v)) for n, v in sorted(r.items())}


def cores():
    print("depthwise on the P4: ms a layer")
    print(f"{'frames':>6}{'bytes':>9}{'layers':>9}{'one core':>11}{'both cores':>12}{'times as fast':>16}")
    for n, (a, b, k) in pairs().items():
        if n not in (58, 116, 231):
            print(f"{n:6}{n * 256:9,}{k:9}{a:11.3f}{b:12.3f}{a / b:16.2f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] in ("who", "mean", "cores"):
        globals()[a[0]]()
    else:
        sys.exit(__doc__)
