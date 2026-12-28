#!/usr/bin/env python3
"""How far a time of the benchmark can be trusted: reads the logs of all builds of the night.

  ch02.py night              logs (one for every program put on a board), runs, results unlike the others, and how far the runs of one build lie apart
  ch02.py apart NAME...      the same for single logs, recording by recording
  ch02.py cost               what the measuring itself costs: builds that time every step or every phase beside builds that do not"""
import pathlib, re, statistics, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.dont_write_bytecode = True
import lab  # noqa: E402


def apart(name, clip="middle"):
    """(least, middle, most) of the whole time, only runs with the usual result"""
    v = [x["all"] for x in lab.runs(name)[clip] if x["crc"] == lab.CRC[clip]]
    return min(v), statistics.median(v), max(v)


def night(chip):
    """builds, runs, runs with another result, and the distances (ms) between the fastest and the slowest of seven runs, for every build and recording"""
    b = [x for x in lab.builds(chip)]
    runs = [(c, x) for _, _, r in b for c, v in r.items() for x in v]
    far = []
    for _, n, r in b:
        if "writes" in n:                                   # there another task stops both cores on purpose
            continue
        for c, v in r.items():
            a = [x["all"] for x in v if x["crc"] == lab.CRC[c]]
            if len(v) == 7:
                far.append(max(a) - min(a))
    return len(b), len(runs), sum(x["crc"] != lab.CRC[c] for c, x in runs), sorted(far)


def first(name):
    """(the very first run after the start, the middle of the later ones) of the short recording"""
    m = re.search(r"^FIRST short (\d+) ms", "\n".join(lab.text(name)), re.M)
    return int(m[1]), lab.mid(name, "short")


if __name__ == "__main__":
    what, args = (sys.argv + ["", ""])[1], sys.argv[2:]
    if what == "night":
        print(f"{'':10}{'logs':>8}{'runs':>9}{'another result':>17}{'seven runs of a build lie apart':>36}")
        print(f"{'':10}{'':8}{'':9}{'':17}{'half of them':>22}{'widest':>14}")
        total = [0, 0, 0]
        for chip, name in (("s3", "ESP32-S3"), ("p4", "ESP32-P4")):
            n, r, odd, far = night(chip)
            total = [a + b for a, b in zip(total, (n, r, odd))]
            print(f"{name:10}{n:8}{r:9,}{odd:17}{f'up to {statistics.median(far):.1f} ms':>22}{f'{far[-1]:.1f} ms':>14}")
        print(f"{'together':10}{total[0]:8}{total[1]:9,}{total[2]:17}")
    elif what == "apart":
        for n in args:
            for c in lab.runs(n):
                a, m, z = apart(n, c)
                print(f"{n:14}{c:14}{a:8.1f}{m:8.1f}{z:8.1f}   apart {z - a:.1f} ms")
    elif what == "cost":
        for a, b, c in (("s3-base", "s3-steps", "every step"), ("p4-base", "p4-steps", "every step"), ("s3-beat-s", "s3-beat", "every phase"), ("s3-equal4", "s3-equal-t", "moments of four layers")):
            print(f"{a:12} against {b:12} {c:24}" + "  ".join(f"{lab.mid(a, k):7.1f} {lab.mid(b, k):7.1f}" for k in ("short", "middle", "long")))
    else:
        print(__doc__)
