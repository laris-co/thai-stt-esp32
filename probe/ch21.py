#!/usr/bin/env python3
"""Chapter 21: every try of the night beside the build that it was made from (made for this book, not in the repository of the project).

  ch21.py tries [faster|nothing|slower]     milliseconds more or less than the build before it, for three recordings
  ch21.py count                             how many brought something
  ch21.py pace                              how long until the next number is there
  ch21.py knob                              the same knob at several settings"""
import statistics, sys

sys.dont_write_bytecode = True
import lab  # noqa: E402

LIMIT = {"s3": 1, "p4": 2}                                       # ms at 4.6 s; less than that counts as nothing
# (try, the build it is compared with, what was different, in Thai for the figure, 1 = the same source with one option changed / 0 = one change of the source, in the release now)
TRIES = [
    ("s3-unpack", "s3-base", "fast unpacking, not yet on the main path", "แกะ weight เร็วขึ้น แต่ใส่ผิดทาง", 0, 0),
    ("s3-lab1", "s3-base", "fast unpacking on the main path, both cores", "แกะ weight เร็วขึ้น สอง core", 0, 1),
    ("s3-qio", "s3-base", "flash over four lines", "flash สี่เส้น", 1, 0),
    ("s3-lab2", "s3-lab1", "end of a block in one pass", "จบ block ในรอบเดียว", 0, 1),
    ("s3-join0", "s3-pr2", "mean and shortcut join the layer before", "ค่าเฉลี่ยและทางลัดไปพร้อมชั้นก่อน", 0, 1),
    ("s3-join2", "s3-join0", "fetch weights ahead, begin late", "สั่ง weight ล่วงหน้า เริ่มช้าไป", 1, 0),
    ("s3-join3", "s3-join0", "fetch weights ahead, begin in time", "สั่ง weight ล่วงหน้า เริ่มทันพอดี", 1, 1),
    ("s3-kern3", "s3-join3", "new inner loops", "loop ในแบบใหม่", 0, 1),
    ("s3-kern5", "s3-kern3", "fetch weights ahead, begin earlier still", "สั่งล่วงหน้า เริ่มเร็วขึ้นอีก", 1, 0),
    ("s3-over1", "s3-prof1", "layers write over their input", "เขียนทับที่เดิม", 0, 1),
    ("s3-turns", "s3-count", "cores take turns at the halves, 4 frames", "ผลัดกันอ่าน ทุก 4 frame", 0, 0),
    ("s3-turns8", "s3-turns", "turns of 8 frames", "ผลัดกันอ่าน ทุก 8 frame", 1, 0),
    ("s3-orders", "s3-turns", "small orders to the cache, tiles moved", "สั่ง cache ทีละน้อย แถวเสียงก่อน", 0, 1),
    ("s3-orders-b", "s3-orders", "tiles beside a half of the weights", "วาง tile ข้าง weight ครึ่งหลัง", 1, 0),
    ("s3-orders4", "s3-orders", "orders of 4 KB", "สั่งทีละ 4 KB แทน 8", 1, 0),
    ("s3-orders16", "s3-orders", "orders of 16 KB", "สั่งทีละ 16 KB แทน 8", 1, 1),
    ("s3-meet4", "s3-orders16", "cores begin a tile together", "รอเริ่ม tile พร้อมกัน", 0, 0),
    ("s3-meet8", "s3-meet4", "the same, turns of 8 frames", "เริ่มพร้อมกัน ผลัดทุก 8 frame", 1, 0),
    ("s3-meet16", "s3-meet4", "the same, turns of 16 frames", "เริ่มพร้อมกัน ผลัดทุก 16 frame", 1, 0),
    ("s3-equal", "s3-meet4", "equal tiles, rows ahead for shortcuts too", "tile เท่ากันทุกชิ้น", 0, 1),
    ("s3-equal4", "s3-equal", "fetch weights a little earlier", "สั่งล่วงหน้า เร็วขึ้นนิดหนึ่ง", 1, 0),
    ("s3-equal8", "s3-equal4", "turns of 8 frames, again", "tile เท่ากัน ผลัดทุก 8 frame", 1, 0),
    ("s3-equal16", "s3-equal4", "turns of 16 frames, again", "tile เท่ากัน ผลัดทุก 16 frame", 1, 0),
    ("s3-beat", "s3-equal", "two streams of weights, a slower safe loop", "weight สองสาย กับ loop ที่ช้าแต่ชัวร์", 0, 1),
    ("s3-beat4", "s3-beat", "4 frames a go instead of 2", "ทีละ 4 frame แทน 2", 1, 0),
    ("s3-beat1", "s3-beat", "1 frame a go instead of 2", "ทีละ 1 frame แทน 2", 1, 0),
    ("s3-lists", "s3-clean", "the engine's lists in the PSRAM", "ย้ายรายการของ engine ไป PSRAM", 0, 1),
    ("s3-psram120", "s3-lists", "PSRAM and flash at 120 MHz, experimental", "PSRAM 120 MHz (ยังเป็นของทดลอง)", 1, 0),
    ("s3-search", "s3-lists", "new text search, flash over four lines", "ค้นคำแบบใหม่", 0, 1),
    ("s3-all", "s3-search", "sound features in one pass, two lines again", "ภาพเสียงในรอบเดียว", 0, 1),
    ("p4-lab1", "p4-pr2", "both cores and vectors in every layer", "สอง core และ vector ทุกชั้น", 0, 1),
    ("p4-auto1", "p4-lab1", "cache fetches by itself, both levels", "cache ดึงเอง ทั้งสองชั้น", 1, 0),
    ("p4-auto5", "p4-lab1", "cache fetches by itself, second level", "cache ดึงเอง เฉพาะ L2", 1, 0),
    ("p4-auto9", "p4-lab1", "cache fetches by itself, first level", "cache ดึงเอง เฉพาะ L1", 1, 0),
    ("p4-auto3", "p4-lab1", "cache fetches by itself, after hits too", "cache ดึงเอง แม้ตอนเจอของ", 1, 0),
    ("p4-pass1", "p4-lab1", "new loops, one pass, L2 told ahead", "สองชั้นในรอบเดียว", 0, 1),
    ("p4-prof1b", "p4-prof1", "tiles of 16 frames, as on the S3", "tile 16 frame เหมือน S3", 1, 0),
    ("p4-prof1", "p4-prof1a", "L2 told to fetch ahead", "สั่ง L2 ล่วงหน้า (22:00)", 1, 0),
    ("p4-over1", "p4-prof1", "layers write over their input, to and fro", "เขียนทับที่เดิม", 0, 1),
    ("p4-count", "p4-count0", "L2 told to fetch ahead, again", "สั่ง L2 ล่วงหน้า (22:12)", 1, 0),
    ("p4-apart1", "p4-count0", "one core steps aside once a group", "หลบหนึ่งก้าว ครั้งเดียวต่อกลุ่ม", 0, 0),
    ("p4-apart2", "p4-count0", "steps aside whenever it is slow, 8 cycles", "หลบทุกครั้งที่ช้า 8 cycle", 0, 0),
    ("p4-apart5", "p4-count0", "steps aside whenever it is slow, 5 cycles", "หลบทุกครั้งที่ช้า 5 cycle", 0, 0),
    ("p4-streams", "p4-count0", "two streams of weights", "weight สองสาย", 0, 1),
    ("p4-streams-a", "p4-streams", "L2 told to fetch ahead, again", "สั่ง L2 ล่วงหน้า (22:46)", 1, 0),
    ("p4-l1", "p4-l1-off", "L1 told to fetch the next group, 2 calls", "สั่ง L1 ล่วงหน้า loop สองท่อน", 1, 0),
    ("p4-l1-p4", "p4-l1-off", "the same, 4 calls", "สั่ง L1 ล่วงหน้า loop สี่ท่อน", 1, 0),
    ("p4-l1-p1", "p4-l1-off", "the same, 1 call", "สั่ง L1 ล่วงหน้า loop ท่อนเดียว", 1, 1),
    ("p4-l1-t64", "p4-l1", "tiles of 64 frames instead of 32", "tile 64 frame แทน 32", 1, 0),
    ("p4-even32", "p4-l1-p1", "tiles of the same size", "tile เท่ากันทุกชิ้น", 0, 1),
    ("p4-even48", "p4-even32", "tiles of 48 frames", "tile 48 frame แทน 32", 1, 1),
    ("p4-even64", "p4-even32", "tiles of 64 frames", "tile 64 frame แทน 32", 1, 0),
    ("p4-even64a", "p4-even64", "L2 told to fetch ahead, again", "สั่ง L2 ล่วงหน้า (22:57)", 1, 0),
    ("p4-lists", "p4-clean", "the engine's lists in the PSRAM", "ย้ายรายการของ engine ไป PSRAM", 0, 1),
    ("p4-search", "p4-lists", "the new text search", "ค้นคำแบบใหม่", 0, 1),
    ("p4-touch", "p4-lists", "the loop touches the next lines itself", "ให้ loop แตะ weight ถัดไปเอง", 0, 0),
    ("p4-psram250", "p4-lists", "PSRAM at 250 MHz", "PSRAM 250 MHz", 1, 1),
    ("p4-all", "p4-search", "sound features in one pass", "ภาพเสียงในรอบเดียว", 0, 1),
    ("p4-share48b", "p4-all2", "both cores at the same tile, 48 frames", "สอง core ทำ tile เดียวกัน 48 frame", 0, 0),
    ("p4-share32", "p4-share48b", "the same, 32 frames", "tile เดียวกัน 32 frame", 1, 0),
    ("p4-share64", "p4-share48b", "the same, 64 frames", "tile เดียวกัน 64 frame", 1, 0),
    ("p4-share96", "p4-share48b", "the same, 96 frames", "tile เดียวกัน 96 frame", 1, 0),
    ("p4-pieces2", "p4-pieces1", "the next weights ordered in 2 pieces", "สั่ง weight ถัดไปทีละ 1/2", 1, 0),
    ("p4-pieces4", "p4-pieces1", "in 4 pieces", "สั่ง weight ถัดไปทีละ 1/4", 1, 0),
    ("p4-pieces8", "p4-pieces1", "in 8 pieces", "สั่ง weight ถัดไปทีละ 1/8", 1, 0),
    ("p4-sharepieces", "p4-pieces4", "in 4 pieces, both cores at the same tile", "ทีละ 1/4 และ tile เดียวกัน", 1, 0)]
# (what, [(setting, build, stays in the release)]): inside one line only that setting differs
KNOBS = [("S3  weights ahead: begin N cycles a byte early", [("not", "s3-join0", 0), ("2", "s3-join2", 0), ("3", "s3-join3", 1)]),
         ("S3  orders to the cache of N KB", [("4", "s3-orders4", 0), ("8", "s3-orders", 0), ("16", "s3-orders16", 1)]),
         ("S3  cores change halves every N frames", [("4", "s3-equal4", 0), ("8", "s3-equal8", 0), ("16", "s3-equal16", 0)]),
         ("P4  tiles of N frames, 22:00", [("16", "p4-prof1b", 0), ("32", "p4-prof1", 0)]),
         ("P4  tiles of N frames, 22:55", [("32", "p4-even32", 0), ("48", "p4-even48", 1), ("64", "p4-even64", 0)]),
         ("P4  the next weights ordered in N pieces", [("1", "p4-pieces1", 1), ("2", "p4-pieces2", 0), ("4", "p4-pieces4", 0), ("8", "p4-pieces8", 0)])]


def more(name, base, clip="middle"):
    return lab.mid(name, clip) - lab.mid(base, clip)


def verdict(name, base):
    d = more(name, base)
    return "nothing" if abs(d) < LIMIT[name[:2]] else "faster" if d < 0 else "slower"


if __name__ == "__main__":
    what, args = (sys.argv + [""])[1], sys.argv[2:]
    if what == "tries":
        print(f"{'':15}{'':46}{'compared with':14}{'2.3 s':>7}{'4.6 s':>7}{'10.3 s':>7}")
        for n, b, s, *_ in TRIES:
            if not args or verdict(n, b) in args:
                print(f"{n:15}{s:46}{b:14}" + "".join(f"{more(n, b, c):+7.1f}" for c in ("short", "middle", "long")))
    elif what == "count":
        rows = [("S3", [x for x in TRIES if x[0][0] == "s"]), ("P4", [x for x in TRIES if x[0][0] == "p"]), ("both", TRIES),
                ("one option changed", [x for x in TRIES if x[4]]), ("the source changed", [x for x in TRIES if not x[4]])]
        print("each try against the build it was made from, at 4.6 s; nothing = less than 1 ms (S3), 2 ms (P4)")
        print(f"{'':22}{'tries':>7}" + "".join(f"{k:>10}" for k in ("faster", "nothing", "slower")))
        for s, l in rows:
            v = [verdict(n, b) for n, b, *_ in l]
            print(f"{s:22}{len(l):7}" + "".join(f"{v.count(k):10}" for k in ("faster", "nothing", "slower")))
    elif what == "pace":
        logs = sorted((lab.when(f.stem), f.stem) for f in lab.DATA.glob("*.log"))
        print("one option changed: build, put it on the board, 35 runs")
        for chip in ("s3", "p4"):
            mine = [x for x in logs if x[1].startswith(chip)]
            one = {n for n, _, _, _, o, _ in TRIES if o}
            g = [((b[0] - a[0]).total_seconds(), b[1]) for a, b in zip(mine, mine[1:]) if b[1] in one]
            q = [x for x in g if x[0] < 180]                     # the others waited for something else
            print(f"{chip.upper()}  {statistics.median(x[0] for x in q):3.0f} s from one number to the next (middle of {len(q)} tries, {min(x[0] for x in q):.0f} to {max(x[0] for x in q):.0f} s)")
    elif what == "knob":
        print("one number changed, everything else the same: ms at 4.6 s (* = stayed)")
        for s, k in KNOBS:
            print(f"{s:48}" + "".join(f"{f'{n}: {lab.mid(b):.0f}' + ('*' if stays else ''):11}" for n, b, stays in k).rstrip())
    else:
        print(__doc__)
