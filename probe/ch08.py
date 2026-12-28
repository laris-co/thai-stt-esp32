#!/usr/bin/env python3
"""DMA against a cache that is told to fetch, and what fetching ahead did for the whole network (from the logs of our boards).

  ch08.py copies    how long until a whole block has come out of the PSRAM, by DMA and by the cache, and when the call came back
  ch08.py beside    ESP32-P4: the same loop, while something else brings data in the background
  ch08.py ahead     the time after the recording, with and without orders"""
import pathlib, re, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import lab  # noqa: E402

KB = 1024


def pieces(log, words, unit):
    """[(KB, cycles, cycles until the call came back or None)] of the lines that begin with words, each followed by its 'to start it' line"""
    r, rows = [], lab.lab(log)
    for l, after in zip(rows, rows[1:] + [""]):
        m = re.match(re.escape(words) + r"\s*(\d+) KB\s+(\d+) cycles", l)
        if m:
            s = re.search(r"to start it: (\d+) cycles", after)
            r.append((int(m[1]), int(m[2]), int(s[1]) if s else None))
    return r


def background():
    """{(what, bytes): (cycles alone, [cycles of the loop: all in the first level, sound in the second, results in the second, both])}  from p4-fetch"""
    r = {}
    for l in lab.lab("p4-fetch"):
        m = re.match(r"(.+?)\s+(\d+) bytes, alone\s+(\d+) cycles =\s+\d+ MB/s \|\s+(.*)", l)
        if m:
            r[m[1], int(m[2])] = int(m[3]), [int(x) for x in re.findall(r"(\d+) \(", m[4])]
    return r


def blocks():
    """{(chip, way): [(KB, us until all is there, us until the call came back or None)]}"""
    b = background()
    us = lambda rows, mhz: [(k, c / mhz, s and s / mhz) for k, c, s in rows]
    return {("S3", "DMA"): us(pieces("s3-parts", "DMA far -> near,", "KB"), 240), ("S3", "cache"): us(pieces("s3-parts", "preload of", "KB"), 240),
            ("P4", "DMA"): [(n // KB, c / 400, None) for (w, n), (c, _) in b.items() if w.startswith("DMA")],
            ("P4", "cache"): [(1, b["L2 preload from PSRAM", 1024][0] / 400, None)] + us([x for x in pieces("p4-parts", "second level,", "KB") if x[0] <= 32], 400)}     # 64 KB and more: the order is not carried out


PAIRS = [("S3", "nothing -> one big order", "s3-join0", "s3-join3"), ("S3", "the same order, too late", "s3-join0", "s3-join2"), ("S3", "one big -> many small orders", "s3-turns", "s3-orders-b"),
         ("P4", "nothing -> to the second level", "p4-even64", "p4-even64a"), ("P4", "nothing -> to the first level", "p4-l1-off", "p4-l1-p1")]


if __name__ == "__main__":
    what = (sys.argv + [""])[1]
    if what == "copies":
        print("a block out of the PSRAM: us until all is there, MB/s, us until the call came back")
        r = blocks()
        for chip in ("S3", "P4"):
            d, c = {k: v for k, *v in r[chip, "DMA"]}, {k: v for k, *v in r[chip, "cache"]}
            print(f"ESP32-{chip}   {'DMA into the chip':>24}{'the cache, told to fetch':>36}")
            for k in sorted(set(d) | set(c)):
                f = lambda x: f"{x[0]:9.1f} us {k * KB / x[0]:4.0f} MB/s  {'' if x[1] is None else f'{x[1]:5.1f}':>5}" if x else f"{'-':>12}{'':16}"
                print(f"{k:6d} KB  {f(d.get(k))}     {f(c.get(k))}".rstrip())
    elif what == "beside":
        b = background()
        print("ESP32-P4: 40 frames of a 1x1 on one core, its sound in the second-level cache; cycles")
        base = b["nothing", 0][1][1]
        print(f"{'meanwhile':46}{'by itself':>10}{'the loop':>10}{'longer by':>11}")
        print(f"{'nothing':46}{'-':>10}{base:10,}{'-':>11}")
        for name, key in (("second level fetches 4 KB from the PSRAM", ("L2 preload from PSRAM", 4096)), ("second level fetches 16 KB", ("L2 preload from PSRAM", 16384)),
                          ("first level fetches 1 KB from the PSRAM", ("L1 preload from PSRAM", 1024)), ("first level fetches 4 KB from the PSRAM", ("L1 preload from PSRAM", 4096)), ("first level fetches 4 KB from the second", ("L1 preload from L2", 4096)),
                          ("DMA brings 16 KB into the chip", ("DMA PSRAM -> SRAM", 16384))):
            alone, loop = b[key]
            print(f"{name:46}{alone:10,}{loop[1]:10,}{loop[1] - base:11,}")
    elif what == "ahead":
        print("ms from the end of the recording to the text, bare chip, the middle of 7 runs")
        print(f"{'':35}" + "".join(f"{f'{lab.SECONDS[c]} s':>18}" for c in ("short", "middle", "long")))
        for chip, name, a, b in PAIRS:
            print(f"{chip}  {name:31}" + "".join(f"{lab.mid(a, c):5.0f} -> {lab.mid(b, c):3.0f} ({lab.mid(b, c) - lab.mid(a, c):+3.0f})" for c in ("short", "middle", "long")))
    else:
        print(__doc__)
