"""Chapter 15, the finished apps: what they write down while a program plays recordings into them (data/play-*.log).
  python3 probe/ch15.py app      the network's time in the app, and against the bare chip
  python3 probe/ch15.py cores    who has the two cores of the S3 during the look that finds the final text
  python3 probe/ch15.py behind   how far the words on the screen are behind the voice
  python3 probe/ch15.py drawing  how long the screen takes to draw new words"""
import pathlib
import re
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lab

LONG = {"short": 2300, "middle": 4644, "long": 10300, "middle-noise": 4644, "long-noise": 10300}     # ms
PLAYED = re.compile(r"PLAYED (\S+): (-?\d+) ms after .* the text is that of (\d+) of (\d+) samples\), last computing (\d+) \+ (\d+) \+ (\d+) ms")
median = statistics.median


def text(name):
    for d in (HERE.parent / "data", HERE.parent.parent / "data", pathlib.Path("data")):
        if (d / f"{name}.log").exists():
            return (d / f"{name}.log").read_bytes().decode("utf8", "replace").splitlines()
    raise SystemExit(f"no {name}.log")


def looks(name):
    """of every final text: (recording, seconds of sound in the look, its ms: features, network, search, who had the cores meanwhile)"""
    r, tasks = [], None
    for l in text(name):
        m = re.match(r"TASKS (\d+) ms:(.*)", l)
        if m:
            tasks = int(m[1]), {n: float(v) for n, v in re.findall(r" (\S+?)\(\S+?\) ([\d.]+)", m[2])}
        m = PLAYED.match(l)
        if m:
            r.append((m[1], int(m[3]) / 16000, int(m[5]), int(m[6]), int(m[7]), tasks))
    return r


def bare(log):
    """the network's ms on the bare chip for so many seconds of sound: straight lines between the benchmark's 2.3, 4.6 and 10.3 s"""
    p = [(n / 16000, lab.mid(log, c, "net")) for c, n in (("short", 36800), ("middle", 74304), ("long", 164800))]

    def f(s):
        (a, x), (b, y) = p[:2] if s <= p[1][0] else p[1:]
        return x + (y - x) * (s - a) / (b - a)
    return f


STATES = (("first release", ("play-s3-old2", "play-s3-old4"), "s3-base", ("play-p4-old", "play-p4-old4"), "p4-base"),
          ("new engine", ("play-s3-new",), "s3-lists", ("play-p4-new",), "p4-lists"),
          ("recogniser first", ("play-s3-hurry",), "s3-lists", ("play-p4-hurry",), "p4-lists"),
          ("all of it", ("play-s3-last",), "s3-fin", ("play-p4-last",), "p4-fin"))


def ratio(logs, base):
    """over all final texts: the network's ms in the app, divided by its ms on the bare chip for so much sound (median); how many texts"""
    f, r = bare(base), [x for n in logs for x in looks(n)]
    return median(x[3] / f(x[1]) for x in r), len(r)


def shown(name):
    """rounds: (recording, [(ms when words came on the screen, up to which ms of the recording they go)])"""
    r, now = [], None
    for l in text(name):
        m = re.search(r"SHOWN (\S+): at (\d+) ms, up to (-?\d+) ms", l)
        if m:
            at, to = int(m[2]), int(m[3])
            if now is None or now[0] != m[1] or at < now[1][-1][0]:
                now = m[1], []
                r.append(now)
            now[1].append((at, to))
    return r


def behind(name, steps, since=500):
    """the mean over the time from `since` ms to the end of the recording: now minus the newest sound whose words are on the screen"""
    t, up, area, end = since, 0, 0.0, LONG[name]
    for at, to in steps + [(end, None)]:
        at = min(max(at, since), end)
        area += (at - t) * ((t - up) + (at - up)) / 2
        t, up = at, up if to is None else max(up, to)
    return area / (end - since)


def lag(name, clip):
    """(the median over all rounds of this recording in ms, the round that is nearest to it)"""
    r = sorted((behind(n, s), s) for n, s in shown(name) if n == clip)
    m = median(v for v, _ in r)
    return m, min(r, key=lambda e: abs(e[0] - m))[1]


def drawn(name):
    return [int(m[1]) for m in (re.search(r"DRAWN (\d+) ms", l) for l in text(name)) if m]


def cores(name, clip="middle", least=3.8, most=4.1):
    """medians over the looks that found the final text: (ms, {task: ms}, how many looks)"""
    r = [x[5] for x in looks(name) if x[0] == clip and least < x[1] < most]
    return median(a for a, _ in r), {t: median(d.get(t, 0) for _, d in r) for t in {t for _, d in r for t in d}}, len(r)


def main():
    what = (sys.argv + [""])[1]
    if what == "app":
        print("the network's time for a final text: in the finished app / on the bare chip")
        print(f"{'':20}{'S3':>5}{'':9}{'P4':>14}")
        for name, *x in STATES:
            (a, n), (b, m) = ratio(*x[:2]), ratio(*x[2:])
            print(f"{name:20}{a:5.2f} ({n} texts){b:9.2f} ({m} texts)")
    elif what == "cores":
        print("S3, the look that finds the final text (3.9 s of sound): ms, and who had them")
        print(f"{'':21}{'':>5}   {'core 1: recogniser':>18}{'screen':>8}   {'core 0: helper':>14}{'microphone':>12}{'waits':>7}")
        for name, f in (("same rank", "play-s3-tasks"), ("recogniser first", "play-s3-hurry"), ("and search, features", "play-s3-all")):
            ms, d, n = cores(f)
            print(f"{name:21}{ms:5.0f}   {d['thai_stt']:18.0f}{d['loopTask']:8.0f}   {d['mmrt_w0']:14.0f}{d['i2s_duplex']:12.0f}{d['IDLE0']:7.0f}")
    elif what == "behind":
        print("seconds that the words on the screen are behind the voice, and how many times new ones came")
        print(f"{'':14}{'S3, first release':>18}{'now':>7}{'new words':>12}{'P4, first release':>21}{'now':>7}{'new words':>12}")
        for clip in LONG:
            row = ""
            for old, new, w in (("play-s3-old4", "play-s3-last", 18), ("play-p4-old4", "play-p4-last", 21)):
                a, b = (lag(f, clip)[0] / 1000 for f in (old, new))
                p, q = (median(len(s) for n, s in shown(f) if n == clip) for f in (old, new))
                row += f"{a:{w}.2f}{b:7.2f}{f'{p:.0f} -> {q:.0f}':>12}"
            print(f"{clip:14}{row}")
    elif what == "drawing":
        for name, f in (("S3, all lines, same rank", "play-s3-draw"), ("S3, changed lines, screen first", "play-s3-first"), ("P4, all lines", "play-p4-draw"), ("P4, changed lines", "play-p4-rows")):
            d = sorted(drawn(f))
            print(f"{name:34}{len(d):4} times: median {median(d):4.0f} ms, least {d[0]:3}, nine of ten below {d[len(d) * 9 // 10]:4}, most {d[-1]:4}")
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
