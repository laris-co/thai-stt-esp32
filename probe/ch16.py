#!/usr/bin/env python3
"""Chapter 16: how long a silence, until a sentence counts as finished.

  ch16.py moments       from the last sound of a voice to the final text: the lab's replays of 481 recordings (what the lab counted; no sentences here)
  ch16.py rest          one sentence with a rest put into its middle: does it come as one text or as two? The project's own listen.h, at the pace of both chips
  ch16.py last          five sentences with silence behind them: how long after the last sound the text is final, with the rule of before and today's

Needs a C++ compiler and ffmpeg. "before" is today's listen.h without its new rule (#27): no text counts as certain."""
import array, math, os, pathlib, re, subprocess, sys, tempfile, wave

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent                                             # the project (build/lab/thai-stt-esp32); probe/ lies in it
PACE = {"S3": "0.063 0.038", "P4": "0.040 0.030"}               # seconds of computing for a second of sound and for every look, fitted to what the finished apps wrote down
RATE = 16000


def build(folder):
    """{'before': program, 'now': program}: tools/listen.cpp of the project, which also says when every look begins and is done"""
    sys.path.insert(0, str(ROOT / "tools"))
    import pc
    include = pc.stand_ins(folder)
    objects = [f"{folder}/{os.path.basename(f)}.o" for f in pc.SOURCES]
    for f, o in zip(pc.SOURCES, objects):
        subprocess.run(["cc", "-O3", *include, "-c", os.path.join(pc.STT, f), "-o", o], check=True)

    def sub(s, a, b):
        assert s.count(a) == 1, a
        return s.replace(a, b)
    h, c = (ROOT / "components/thai_stt/listen.h").read_text(), (ROOT / "tools/listen.cpp").read_text()
    h = sub(h, "static void hurry(bool on);", "static void look_begins(int n), look_is_done(int given_up);\nstatic void hurry(bool on);")
    h = sub(h, "  const int given_up = stt_so_far(s_pcm, n, &next, enough);\n", "  look_begins(n);\n  const int given_up = stt_so_far(s_pcm, n, &next, enough);\n  look_is_done(given_up);\n")
    c = sub(c, "static double now() { return at / (double) RATE; }\n",
            "static double now() { return at / (double) RATE; }\nstatic void look_begins(int n) { printf(\"LOOK %.3f %.3f\\n\", now(), n / (double) RATE); }\nstatic void look_is_done(int given_up) { printf(\"DONE %.3f %d\\n\", now(), given_up); }\n")
    c = sub(c, "    s_state = READY;\n  }\n  printf(", "    printf(\"BEGAN %.3f\\n\", s_began / (double) RATE);\n    s_state = READY;\n  }\n  printf(")
    out = {}
    for name in ("before", "now"):
        d = pathlib.Path(folder) / name
        d.mkdir()
        (d / "listen.h").write_text(h if name == "now" else sub(h, "s_told = o.sure >= CERTAIN && strength(n) >= STRONG ? n : 0", "s_told = 0"))
        (d / "listen.cpp").write_text(c)
        out[name] = str(d / "listen")
        subprocess.run(["c++", "-std=c++20", "-O2", "-w", "-I", str(d), *include, str(d / "listen.cpp"), *objects, "-o", out[name], "-lm"], check=True)
    return out


def voice(file):
    """from where to where somebody speaks in a WAV file, in seconds, and the quietest place between 0.35 and 0.65 of it: a sentence of test/speech has its rest there"""
    with wave.open(str(file)) as w:
        x = array.array("h", w.readframes(w.getnframes()))
    e = [10 * math.log10(sum(v * v for v in x[i:i + 160]) / 160 + 1) for i in range(0, len(x) - 159, 160)]        # dB of every 10 ms
    on = [i for i, v in enumerate(e) if v > max(e) - 35]
    a, b = on[0], on[-1] + 1
    five = lambda i: sum(10 ** (v / 10) for v in e[i - 2:i + 3])
    lo, hi = a + int(.35 * (b - a)), a + int(.65 * (b - a))
    return a / 100, b / 100, min(range(lo, hi), key=five) / 100


def sound(file, rest=0, behind=2.5, before=.6):
    """16 bit samples of a sentence with so much silence around it, and a rest in its middle; and the second in which its last sound ends"""
    a, b, m = voice(file)
    cut = (f"[0]asplit[p][q];[p]atrim={max(0, a - .03)}:{m},asetpts=PTS-STARTPTS,afade=t=in:d=0.02,afade=t=out:st={m - max(0, a - .03) - .02}:d=0.02,apad=pad_dur={rest}[c];"
           f"[q]atrim={m}:{b + .03},asetpts=PTS-STARTPTS,afade=t=in:d=0.02,afade=t=out:st={b - m}:d=0.03[d];[c][d]concat=v=0:a=1,adelay={int(before * 1000)},apad=pad_dur={behind}")
    x = subprocess.run(["ffmpeg", "-v", "error", "-i", str(file), "-filter_complex", cut, "-ar", str(RATE), "-ac", "1", "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return x, before + (b - max(0, a - .03)) + rest


def run(program, raw, chip, patience=900):
    """[{'looks': [(begins, up to which second of the sound, done, given up)], 'ended', 'text' (moment), 'began', 'at once'}] of every recording that became a text"""
    p = subprocess.run([program, str(ROOT / "model/thai-stt.mmrt"), str(ROOT / "model/thai-stt.lm"), raw], capture_output=True, text=True,
                       env=dict(os.environ, PACE=PACE[chip], PATIENCE=str(patience), STATES="1"))
    assert p.returncode == 0, p.stdout + p.stderr
    out, looks, ended = [], [], None
    for l in p.stdout.splitlines():
        if l.startswith("LOOK"):
            begins = [float(v) for v in l.split()[1:]]
        elif l.startswith("DONE"):
            looks.append((begins[0], begins[1], float(l.split()[1]), l.split()[2] != "0"))
        elif re.match(r" *[\d.]+   thinking", l):
            ended = float(l.split()[0])
        elif m := re.match(r" *([\d.]+) voice +([\d.]+) s  \[(.*)\]", l):
            final = float(m[1]), "at once" in l, bool(m[3])
        elif l.startswith("BEGAN"):
            if final[2]:
                out.append({"looks": looks, "ended": ended, "text": final[0], "at once": final[1], "began": float(l.split()[1])})
            looks = []
    return out


WAYS = (("before", 900), ("now", 900), ("now", 700), ("now", 600))


def final(prog, raw, sentence, chip, rule, patience):
    """one sentence of test/speech with silence behind it; all moments in seconds after its last sound"""
    x, end = sound(ROOT / f"test/speech/{sentence}.wav")
    pathlib.Path(raw).write_bytes(x)
    r = run(prog[rule], raw, chip, patience)[-1]
    return {"looks": [(a - end, b - end, given_up) for a, _, b, given_up in r["looks"]], "ended": r["ended"] - end, "text": r["text"] - end}


# the lab's replays at the pace of both chips, seconds after the last sound: the first look that has heard everything begins and is done, the recording ends, the text is final;
# nine of ten texts are there after; how many texts came out of the 481 recordings; letters wrong of 100
MOMENTS = {("S3", "before"): (0.26, 0.51, 0.88, 1.09, 1.96, 739, 7.87), ("S3", "now"): (0.26, 0.50, 0.88, 0.93, 1.93, 738, 7.82),
           ("S3", "0.7"): (0.26, 0.50, 0.74, 0.80, 1.77, 757, 7.89), ("S3", "0.6"): (0.26, 0.50, 0.68, 0.71, 1.62, 763, 7.84),
           ("P4", "before"): (0.14, 0.30, 0.88, 1.02, 1.73, 742, 7.79), ("P4", "now"): (0.13, 0.30, 0.88, 0.92, 1.75, 743, 7.88),
           ("P4", "0.7"): (0.13, 0.30, 0.74, 0.78, 1.62, 768, 7.80), ("P4", "0.6"): (0.13, 0.29, 0.67, 0.69, 1.38, 771, 7.89)}


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "moments":
        print("481 recordings on a PC at the pace of each chip, the middle of all texts")
        print("seconds after the last sound of the voice")
        print(f"{'':37}{'a look that has':>16}{'the recording':>15}{'the text':>10}{'letters':>10}")
        print(f"{'':37}{'it all is done':>16}{'ends':>15}{'is final':>10}{'wrong':>10}{'texts':>7}")
        for chip in PACE:
            for v, name in (("before", "the rule of before"), ("now", "the first look counts"), ("0.7", "the first look, patience 0.7 s"), ("0.6", "the first look, patience 0.6 s")):
                begins, done, ends, final, _, texts, wrong = MOMENTS[chip, v]
                print(f"{chip:4}{name:33}{done:16.2f}{ends:15.2f}{final:10.2f}{wrong:8.2f} %{texts:7}")
    elif what in ("rest", "last"):
        with tempfile.TemporaryDirectory() as t:
            prog = build(t)
            raw = t + "/sound.raw"
            if what == "rest":
                file = ROOT / "test/speech/2.wav"
                print("a rest in the middle of one sentence: how many texts come out of it")
                print(f"{'':12}{'S3: patience':>14}{'':16}{'P4: patience':>16}")
                print(f"{'rest':12}{'0.9 s':>8}{'0.7 s':>8}{'0.6 s':>8}{'':8}{'0.9 s':>8}{'0.7 s':>8}{'0.6 s':>8}")
                for rest in (.60, .65, .70, .75, .80, .85):
                    x, _ = sound(file, rest)
                    pathlib.Path(raw).write_bytes(x)
                    n = [len(run(prog["now"], raw, chip, p)) for chip in PACE for p in (900, 700, 600)]
                    print(f"{rest:.2f} s{'':6}" + "".join(f"{v:8}" for v in n[:3]) + " " * 8 + "".join(f"{v:8}" for v in n[3:]), flush=True)
            else:
                print("five sentences with silence behind them, seconds from the last sound to the final text")
                print(f"{'':10}" + "".join(f"{chip + ':':6}{'the first look counts,':>30}{'':4}" for chip in PACE).rstrip())
                print(f"{'':10}" + (f"{'rule of':>9}{'patience':>27}{'':4}" * 2).rstrip())
                print(f"{'sentence':10}" + (f"{'before':>9}{'0.9 s':>9}{'0.7 s':>9}{'0.6 s':>9}{'':4}" * 2).rstrip())
                for i in range(1, 6):
                    row = f"{i:<10}"
                    for chip in PACE:
                        r = [final(prog, raw, i, chip, *v) for v in WAYS]
                        row += "".join(f"{v['text']:9.2f}" for v in r) + " " * 4
                    print(row.rstrip(), flush=True)
    else:
        print(__doc__)
