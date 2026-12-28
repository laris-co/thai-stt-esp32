#!/usr/bin/env python3
"""What it costs to reach the memory, from the measurements of single parts (LAB lines of our logs), and what the network has to carry for one text (from the model file).

  ch07.py load      ESP32-S3: 16 bytes with one instruction, near and far, alone and beside the other core
  ch07.py levels    ESP32-P4: one byte of every line, from three places; and copies of whole blocks on both chips
  ch07.py bytes     what one text has to fetch and to bring back, by calculation"""
import pathlib, re, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "bench"), "bench"]
sys.dont_write_bytecode = True
import bench, lab  # noqa: E402

MHZ = {"s3": 240, "p4": 400}
BUS = 88.2                                                     # MB/s from the PSRAM of the S3, measured (s3-parts, memcpy far -> near)


def hits(what="loads of 16 bytes"):
    """{what the other core does: (fast memory, in the cache, not in it)}: cycles for 16 bytes, the mean of 24 rounds over 8 KB"""
    r = {}
    for l in lab.lab("s3-hits", what):
        m = re.match(re.escape(what) + r"\s+core 0 (.+?)\s+cycles for 16 bytes, middle \(least\): fast memory\s+([\d.]+) .*?in the cache\s+([\d.]+) .*?not in it\s+([\d.]+) ", l)
        if m:
            r[m[1]] = tuple(float(m[i]) for i in (2, 3, 4))
    return r


def copies(log):
    """{name of the copy: MB/s}"""
    return {m[1].strip(): float(m[2]) for l in lab.lab(log) if (m := re.match(r"(.+?)\s+\d+ cycles\s+([\d.]+) MB/s", l))}


def touches():
    """P4: cycles for one byte of every line of 64 bytes: (in the first level, from the second level, from the PSRAM)"""
    return [int(re.search(r"= (\d+) each", l)[1]) for l in lab.lab("p4-fetch", "touch 80 lines")]


MODEL = next(p for p in (HERE.parent / "model/thai-stt.mmrt", pathlib.Path("model/thai-stt.mmrt")) if p.exists())
SAMPLES = {"short": 36800, "middle": 74304, "long": 164800}


def carried(clip="middle"):
    """bytes for one text if nothing stayed in the cache. weights: the whole model file, read once. read, written: rows of sound for the depthwise and 1x1 layers (written: counted once).
    small: the mean, scale, add and ReLU at the end of a block as passes of their own, as they were at the start: what they read, and what they write there and back"""
    T, one, r = SAMPLES[clip] // 160 + 1, False, {"weights": MODEL.stat().st_size, "read": 0, "written": 0, "small": 0}
    ops = bench.model_ops()
    for i, o in enumerate(ops):
        kind, before = o["kind"], ops[i - 1]["kind"] if i else ""
        if kind == "depthwise":
            r["read"] += T * o["in"]                           # what it gives stays in the chip for the 1x1 behind it
            T = (T - 1) // o["stride"] + 1
        elif kind == "1x1" and not one:                        # between a mean and the scale there is one frame only
            r["read"] += T * o["in"] if before != "depthwise" else 0
            r["written"] += T * o["out"]
        elif kind == "mean":
            one, r["small"] = True, r["small"] + T * o["in"]
        elif kind in ("scale", "add") or (kind == "table" and not one):
            r["small"] += T * o["in"] * (4 if kind == "add" else 3)
            one = False
    return r


def one_layer(clip="middle", K=11):
    """the same for one depthwise and 1x1 of 256 channels at half the frames; weights: 4 bits each, for every output 16 bytes of table and 4 of bias"""
    T = (SAMPLES[clip] // 160 + 1 - 1) // 2 + 1
    return {"frames": T, "read": T * 256, "written": T * 256, "weights": 256 * K + 256 * 256 // 2 + 256 * 20, "mults": T * 65536}


if __name__ == "__main__":
    what = (sys.argv + [""])[1]
    if what == "load":
        h = hits()
        print("ESP32-S3, 240 MHz. One core loads 8 KB, 16 bytes at a time: cycles, mean of 24 rounds")
        print(f"{'the data lies':32}{'the other core':22}{'16 bytes':>9}{'a line of 64':>14}")
        for where, k, other, name in (("in the chip's own memory", 0, "idle", "does nothing"), ("in the cache", 1, "idle", "does nothing"), ("in the PSRAM, not in the cache", 2, "idle", "does nothing"),
                                      ("in the PSRAM, not in the cache", 2, "reads misses", "reads from the PSRAM"), ("in the PSRAM, not in the cache", 2, "writes misses", "writes to the PSRAM")):
            v = h[other][k]
            print(f"{where:32}{name:22}{v:9.1f}{4 * v:14.0f} = {4 * v / 240:.2f} us")
        s = hits("loads of 4 bytes")["idle"]
        print(f"loads of 4 bytes, for 16 bytes: {s[0]:.1f} in the chip, {s[1]:.1f} in the cache, {s[2]:.1f} in the PSRAM")
    elif what == "levels":
        print("ESP32-P4, 400 MHz. One byte of every line of 64 bytes, cycles each:")
        print("  " + "   ".join(f"{n} {v}" for n, v in zip(("in the first level", "from the second level", "from the PSRAM"), touches())))
        a, b = copies("s3-parts"), copies("p4-parts")
        print(f"\n{'copies with memcpy, MB/s':44}{'S3':>6}{'P4':>6}")
        for name, x, y in (("again, from the (first) cache", "the same again (it is in the cache)", "the same again (first level)"), ("from the second level", None, "from the second level"),
                           ("PSRAM to chip, 32 KB", "memcpy far -> near, 32 KB", "memcpy far -> near, 32 KB"), ("chip to PSRAM, still lying in the cache", "memcpy near -> far, 32 KB (into the cache)", "memcpy near -> far, 32 KB"),
                           ("PSRAM to PSRAM, with writing back", "memcpy far -> far, 128 KB", "memcpy far -> far, 256 KB")):
            print(f"{name:44}{a[x] if x else 0:6.0f}{b[y]:6.0f}" if x else f"{name:44}{'-':>6}{b[y]:6.0f}")
    elif what == "bytes":
        print(f"MB carried for one text if nothing stays in the cache; ms at {BUS} MB/s, the S3's speed")
        print(f"{'sound':9}{'model':>7}{'rows read':>12}{'results, both ways':>21}{'all':>7}{'ms':>5}{'end of a block':>17}{'ms':>5}")
        for clip in SAMPLES:
            r = {k: v / 1e6 for k, v in carried(clip).items()}
            big = r["weights"] + r["read"] + 2 * r["written"]
            print(f"{f'{lab.SECONDS[clip]} s':9}{r['weights']:7.1f}{r['read']:12.1f}{2 * r['written']:21.1f}{big:7.1f}{big / BUS * 1e3:5.0f}{r['small']:17.1f}{r['small'] / BUS * 1e3:5.0f}")
    else:
        print(__doc__)
