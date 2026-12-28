#!/usr/bin/env python3
"""The night as a whole, from the logs of the boards (chapter 22).

  ch22.py hours      builds and runs in every hour, for each chip
  ch22.py estimate   what an idea was expected to save, and what was measured after it was built"""
import pathlib, re, statistics, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "bench"), "bench"]                # the tool of the project: beside us in the lab, or where we are called from
import lab


def net(log, seconds=5.0):
    """the network's ms for so many seconds of sound, on the line between the recordings of 4.6 and 10.3 s"""
    a, b = lab.mid(log, "middle", "net"), lab.mid(log, "long", "net")
    return a + (b - a) * (seconds - 4.644) / (10.3 - 4.644)


def step(log, clip, kind):
    """ms of all steps of one kind in one run of one recording, the middle of all runs (from a build that times its steps)"""
    import bench
    ops, sums = bench.model_ops(), []
    for l in lab.text(log):
        m = re.match(r"STEPS (\S+) run \d+((?: \d+:\d+)+)", l)
        if m and m[1] == clip:
            times = dict(tuple(map(int, p.split(":"))) for p in m[2].split())
            sums.append(sum(us for i, us in times.items() if ops[i]["kind"] == kind) / 1000)
    return statistics.median(sums)


def hours():
    """[(hour, S3 builds, S3 runs, P4 builds, P4 runs)] from the first build to the last, empty hours too"""
    import datetime
    b, r = lab.builds(), {}
    for when, name, runs in b:
        v = r.setdefault(when.replace(minute=0, second=0), [0, 0, 0, 0])
        i = 0 if name[0] == "s" else 2
        v[i] += 1
        v[i + 1] += sum(len(x) for x in runs.values())
    h, end = min(r), max(r)
    out = []
    while h <= end:
        out.append((h, *r.get(h, (0, 0, 0, 0))))
        h += datetime.timedelta(hours=1)
    return out


# (chip, idea, least, most, measured): what the readers computed from the code, for 5.0 s of sound unless the note says 4.6 s
def ideas():
    mean = step("p4-steps", "middle", "mean") - step("p4-lab1", "middle", "mean")
    return [("S3", "end of a block in one pass", 136, 148, net("s3-pr3") - net("s3-pr2"), ""),
            ("S3", "unpack weights on both cores", 73, 95, net("s3-base") - net("s3-pr3"), "with a faster loop, too"),
            ("P4", "end of a block in one pass", 58, 88, net("p4-base") - net("p4-pr2"), ""),
            ("P4", "mean with the vector unit", 36, 41, mean, "measured at 4.6 s"),
            ("S3", "four changes to the inner loops", 26.4, 26.4, lab.mid("s3-join3", "middle", "net") - lab.mid("s3-kern3", "middle", "net"), "both at 4.6 s"),
            ("P4", "the cache fetches by itself", 13, 39, net("p4-pr4") - net("p4-auto1"), "")]


ENDS = [("S3", "s3-base", "s3-fin", 325, 365, "21:34"), ("P4", "p4-base", "p4-fin", 217, 256, "21:49")]

if __name__ == "__main__":
    what = (sys.argv + [""])[1]
    if what == "hours":
        rows = hours()
        print(f"{'hour':8}{'S3: builds':>12}{'runs':>8}{'P4: builds':>14}{'runs':>8}")
        for h, *v in rows:
            print(f"{h:%H}:00   {v[0]:12d}{v[1]:8,d}{v[2]:14d}{v[3]:8,d}")
        s = [sum(r[i] for r in rows) for i in (1, 2, 3, 4)]
        print(f"together{s[0]:12d}{s[1]:8,d}{s[2]:14d}{s[3]:8,d}")
        print(f"{s[0] + s[2]} builds, {s[1] + s[3]:,} runs of a recording")
    elif what == "estimate":
        print(f"ms of the network that an idea saves, 5.0 s of sound\n{'':38}{'expected':>12}{'measured':>10}")
        for chip, idea, lo, hi, ms, note in ideas():
            print(f"{chip}  {idea:34}{f'{lo:.0f} to {hi:.0f}' if hi > lo else f'{lo:.1f}':>12}{ms:10.1f}   {note}".rstrip())
        print(f"ms that are left of the network, 5.0 s of sound\n{'':28}{'at the start':>12}{'expected':>14}{'measured':>10}")
        for chip, a, b, lo, hi, at in ENDS:
            print(f"{chip}  {'expected at ' + at:24}{net(a):12.0f}{f'{lo} to {hi}':>14}{net(b):10.0f}")
    else:
        sys.exit(__doc__)
