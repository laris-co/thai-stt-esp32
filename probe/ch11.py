#!/usr/bin/env python3
"""Chapter 11: two cores in each other's way (made for this book, not in the repository of the project).

  ch11.py starts        P4: both cores run the 1x1 loop, core 1 begins a little later: cycles for 16 outputs and a frame, for each of the 17 starts
  ch11.py chain         what was tried against it in the engine, one after the other"""
import re, sys

sys.dont_write_bytecode = True
import ch10  # noqa: E402
import lab  # noqa: E402

LATER = list(range(0, 68, 4))


def starts(name="p4-two"):
    """({'one stream': alone, 'two streams': alone}, {(streams, what): (mean, conflicts, [cycles at each start])})"""
    alone, r, part = [], {}, None
    for l in lab.lab(name):
        m = re.match(r"(?:LAB )?alone (\d+) cycles", l)
        if m:
            alone.append(int(m[1]))
        m = re.match(r"---- (.*)", l)
        if m:
            part = m[1].strip()
        m = re.match(r"(.+?)\s{2,}(\d+) cycles a frame \(\d+ to \d+\), conflicts (\d+), misses [\d.]+ \| later by .*?:((?: \d+)+)", l)
        if m:
            r[part, m[1]] = (int(m[2]), int(m[3]), [int(x) for x in m[4].split()])
    return dict(zip(("one stream", "two streams"), alone)), r


def banks(name="p4-banks"):
    """(alone, {(bytes further, bit): (same, conflicts, other, conflicts)}): cycles for a load of 16 bytes on the P4"""
    r = {}
    for l in lab.lab(name):
        m = re.match(r"\s*(\d+) bytes further, bit\s+(\d+): same ([\d.]+) \(([\d.]+)\) other ([\d.]+) \(([\d.]+)\)", l)
        if m:
            r[int(m[1]), int(m[2])] = tuple(float(m[i]) for i in (3, 4, 5, 6))
    return float(re.search(r"alone: ([\d.]+)", "\n".join(lab.lab(name)))[1]), r


# (build, what was built, in Thai, the build before it, kept or not)
CHAIN = [("s3-count", "as it was: two halves, each core begins with its own", "เดิม: คนละครึ่ง เริ่มคนละข้าง", None, 1),
         ("s3-turns", "every 4 frames look which half the other one reads", "ทุก 4 frame ดูว่าอีกฝั่งอ่านครึ่งไหน", "s3-count", 1),
         ("s3-orders16", "(the cache is told in small orders, chapter 8)", "(สั่ง cache ทีละน้อย บทที่ 8)", "s3-turns", 1),
         ("s3-meet4", "begin every tile together", "เริ่มทุก tile พร้อมกัน", "s3-orders16", 0),
         ("s3-equal", "and tiles of the same size", "และให้ tile เท่ากัน", "s3-meet4", 1),
         ("s3-beat", "two streams of weights", "weight สองสาย", "s3-equal", 1),
         ("p4-count0", "as it was: both read the same weights", "เดิม: อ่าน weight ชุดเดียวกัน", None, 1),
         ("p4-apart1", "core 1 steps aside once a group", "core 1 หลบหนึ่งก้าวทุก 16 ช่องออก", "p4-count0", 0),
         ("p4-apart2", "core 1 steps aside whenever it is slow", "core 1 หลบทุกครั้งที่ช้าลง", "p4-count0", 0),
         ("p4-streams", "two streams of weights", "weight สองสาย", "p4-count0", 1)]


def chain():
    return [(n, en, th, b, keep, ch10.total(n)[0], lab.mid(n)) for n, en, th, b, keep in CHAIN]


if __name__ == "__main__":
    what = (sys.argv + [""])[1]
    if what == "starts":
        a, r = starts()
        print("P4, both cores run the 1x1 loop, all data in the first-level cache: cycles for 16 outputs and a frame")
        print(f"{"core 1 begins later by":22}" + "".join(f"{x:4}" for x in LATER) + " cycles")
        for s in a:
            m, c, v = r[s, "the same weights"]
            print(f"{s:22}" + "".join(f"{x:4}" for x in v))
            print(f"{'':22} mean {m}, {c} times a core had to wait; one core alone {a[s]}")
    elif what == "chain":
        print(f"{'':12}{'':56}{'1x1':>5}{'wait':>6}{'4.6 s':>10}")
        for n, en, _, b, _, c, ms in chain():
            print(f"{n:12}{en:56}{c['1x1']:5.0f}{c['wait']:6.0f}{ms:7.1f} ms")
    else:
        print(__doc__)
