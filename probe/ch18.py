#!/usr/bin/env python3
"""The two wrong results of the ESP32-S3 (made for this book): who was there, what one wrong number does to the text, and the endurance test at several voltages.

  ch18.py odd            every build that ran the five recordings, by the loop for depthwise layers in it: how many results were not the right ones, and which
  ch18.py texts N        on this PC: the two recordings N times with one number wrong in one depthwise layer: which texts come out (as checksums)
  ch18.py soak NAME...   the endurance tests of data/NAME.log, line by line: loop, where its data lay, step of the voltage, layers computed, layers wrong"""
import collections, pathlib, random, re, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
sys.dont_write_bytecode = True
import lab  # noqa: E402

# By the names of the loops inside the programs that ran on the board: from this build on the depthwise loop that took a new tap every cycle, until that build, then one with a cycle more
FAST_FROM, FAST_TO, COUNTED_TO = "s3-kern3", "s3-steps3", "s3-equal4"
ODD = {"long-noise": ("s3-kern5", 0x0E32419A), "long": ("s3-trace", 0x847A99EC)}


def words(name):
    """[(recording, run, checksum of the scores, checksum of the text)]"""
    return [m.groups() for m in (re.match(r"BENCH (\S+) run (\d+) .* crc (\w+) words (\w+)", l) for l in lab.text(name)) if m]


def odd():
    b = lab.builds("s3")
    at = {n: t for t, n, _ in b}
    groups = (("the old loop", lambda t: t < at[FAST_FROM]), ("the fast loop", lambda t: at[FAST_FROM] <= t <= at[FAST_TO]), ("a safe new loop, or the old one", lambda t: t > at[FAST_TO]),
              ("all of them", lambda t: True), ("those until 22:36, as first counted", lambda t: t <= at[COUNTED_TO]))
    print(f"{'depthwise layers computed by':37}{'built':>16}{'builds':>8}{'runs':>7}{'wrong':>7}")
    for name, inside in groups:
        mine = [(t, n, r) for t, n, r in b if inside(t)]
        runs = [(c, x) for _, _, r in mine for c, v in r.items() for x in v]
        print(f"{name:37}{f'{mine[0][0]:%H:%M} to {mine[-1][0]:%H:%M}':>16}{len(mine):8}{len(runs):7,}{sum(x['crc'] != lab.CRC[c] for c, x in runs):7}")
    for t, n, r in b:
        usual = {c: collections.Counter(w for c2, _, _, w in words(n) if c2 == c).most_common(1)[0][0] for c in r}
        for c, k, crc, w in words(n):
            if crc != lab.CRC[c]:
                print(f"{t:%H:%M}  {c}, round {int(k) + 1} of {len(r[c])}: scores {crc}, not {lab.CRC[c]}; text {w}, not {usual[c]}")


def texts(n):
    import ch17
    so, r, clips = ch17.library(), random.Random(18), ch17.clips()
    print(f"one number wrong in one depthwise layer, {n} times for each recording: checksum of the text")
    for name in ("long", "long-noise"):
        _, said, back = ch17.tries(so, name, clips[name], n, r, kinds=(1,))
        c = collections.Counter(w for _, w in back)
        build, seen = ODD[name]
        print(f"{name:12}{said:08x}{c.pop(said, 0):5} times  the right text")
        print(f"{'':12}{seen:08x}{c.pop(seen, 0):5} times  the text of the wrong run on the board at {lab.when(build):%H:%M}")
        print(f"{'':12}{'others':8}{sum(c.values()):5} times  {len(c)} different texts")


def soak(name):
    """[{step, loop, taps, far, how, calls: [a, b], wrong: [a, b], words: [a, b], lanes: {core: [16]}, cycles: [a, b]}]; the tests from 23:50 on give one sum for both cores"""
    r, step = [], 0
    for l in lab.text(name):
        l = re.sub(r"^SOAK (both|core \d alone): SOAK ", r"SOAK \1: ", l)
        m = re.match(r"SOAK (?:==== step \d+ \(([+-]\d+)|core voltage (\d) steps?)", l)
        if m:
            step = int(m[1] or m[2])
        m = re.match(r"SOAK (.*?)\s+taps\s+(\d+), (?:([\d.]+)(?: and ([\d.]+))? cycles for 16 multiplications, )?(near|far)\s*(.*?): (\d+) \+ (\d+) times, wrong (\d+) \+ (\d+)(?: \((\d+) \+ (\d+) words\))?", l)
        if m:
            r.append({"step": step, "loop": m[1], "taps": int(m[2]), "far": m[5] == "far", "how": m[6].strip(", "), "cycles": [float(x) for x in m.group(3, 4) if x],
                      "calls": [int(m[7]), int(m[8])], "wrong": [int(m[9]), int(m[10])], "words": [int(x) for x in m.group(11, 12) if x], "lanes": {}})
        m = re.match(r"SOAK (\S.*?)\s+(\d+) layers, (\d+) wrong \((\d+) words", l)
        if m:
            r.append({"step": step, "loop": m[1], "taps": 0, "far": True, "how": "", "cycles": [], "calls": [int(m[2])], "wrong": [int(m[3])], "words": [int(m[4])], "lanes": {}})
        m = re.match(r"SOAK\s+core (\d), wrong in lane 0 to 15: (.*)", l)
        if m:
            r[-1]["lanes"][int(m[1])] = [int(x) for x in m[2].split()]
    return r


if __name__ == "__main__":
    what, args = (sys.argv + [""])[1], sys.argv[2:]
    if what == "odd":
        odd()
    elif what == "texts":
        texts(int(args[0]))
    elif what == "soak":
        for n in args:
            print(n)
            for x in soak(n):
                print(f"  step {x['step']:+d}  {x['loop']:14} {x['taps']:2} taps  {'far ' if x['far'] else 'near'} {x['how']:28}{sum(x['calls']):8,} times {sum(x['wrong']):6} wrong  {x['wrong']}")
    else:
        print(__doc__)
