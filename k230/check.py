#!/usr/bin/env python3
"""Is it the same recogniser as on the ESP32 boards? The programs for a K230, with vectors (riscv64) and in plain C (riscv64-c), and for a Cortex-A53 run in
QEMU, the one for this PC without.

  ./tools.sh ./check.py                  the vector kernels by themselves (kernels.c), then the five recordings of ../bench, whose checksums the boards have
                                         given, and the sentences of ../test/speech
  ./tools.sh ./check.py more [300]       so many sounds made out of those: louder, softer, cut, noisy, some without speech. Takes some minutes
  ./tools.sh ./check.py sound.wav ...    these

Compares with the PC: what goes into the network, what comes out of every layer, the scores and the text; the scores also with the boards and ../tools/pc.py.
Where a program differs, it says in which layer that begins. If it begins before the network, in the sound features, the PC's features go into that program as
well, to see whether its network agrees. Ends with an error if anything differs."""

import array
import math
import pathlib
import random
import re
import struct
import subprocess
import sys
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "../tools"), str(HERE / "../bench")]
import bench  # noqa: E402
import pc  # noqa: E402

MODEL = [str((HERE / "../model" / f).resolve()) for f in ("thai-stt.mmrt", "thai-stt.lm")]
BOARDS = {"short": 0x64ACF06F, "middle": 0x30DB36CB, "long": 0xBCC78CC6, "middle-noise": 0xE2569F49, "long-noise": 0xE53B9CF4}  # ESP32-S3 and ESP32-P4 alike
C908 = ["qemu-riscv64", "-cpu", "thead-c908v"]
RUN = {"x86_64": [], "riscv64": C908, "riscv64-c": C908, "aarch64": ["qemu-aarch64", "-cpu", "cortex-a53"]}
AT_ONCE = 6


def write(file, samples):
    with wave.open(str(file), "wb") as w:
        w.setparams((1, 2, bench.RATE, 0, "NONE", ""))
        w.writeframes(samples)
    return str(file)


def recordings(folder):
    """the five of the benchmark, and the sentences"""
    if not (HERE / "../bench/clips.bin").exists():
        bench.clips()
    b = (HERE / "../bench/clips.bin").read_bytes()
    clips = [struct.unpack_from("<16sII", b, 8 + 24 * i) for i in range(struct.unpack_from("<I", b, 4)[0])]
    return [write(folder / f"{name.rstrip(bytes(1)).decode()}.wav", b[at : at + 2 * n]) for name, n, at in clips] + sorted(
        map(str, (HERE / "../test/speech").resolve().glob("*.wav"))
    )


def more(files, n, folder):
    """n sounds made out of these, always the same ones"""
    said, r = [array.array("h", pc.read_wav(f)) for f in files], random.Random(230)

    def one(x):
        slow, keep, gain, level = 0.0, r.choice((0, 0.5, 0.9, 0.99)), 10 ** (r.uniform(-30, 20) / 20), 32768 * 10 ** (r.uniform(-90, -10) / 20)
        for v in x:
            slow = keep * slow + math.sqrt(1 - keep * keep) * r.gauss(0, 1)  # noise from bright to dull
            yield v * gain + slow * level

    sounds = [
        [0] * 32000,
        [20000 * math.sin(0.1728 * t) for t in range(48000)],
        [r.choice((-32768, 32767)) for _ in range(48000)],
        [1000],
        [r.gauss(0, 3000) for _ in range(bench.LONGEST)],
    ]
    while len(sounds) < n:
        x = r.choice(said)
        length = r.randint(4000, len(x))
        at = r.randint(0, len(x) - length)
        sounds.append(one(x[at : at + length]))
    return [write(folder / f"{i:03}.wav", array.array("h", (max(-32768, min(32767, round(v))) for v in x)).tobytes()) for i, x in enumerate(sounds)]


def hear(target, files, *options):
    """what a program says about every sound: (features, [layer, ...], checksum of the scores, text)"""

    def some(part):
        out, layers = [], []
        said = subprocess.run(
            [*RUN[target], HERE / "build" / target / "thai-stt", "-c", *options, *MODEL, *part], check=True, stdout=subprocess.PIPE
        ).stdout.decode()
        for line in said.splitlines():
            if line.startswith("  "):
                layers.append(" ".join(line.split()))
            elif m := re.fullmatch(r".* [\d.]+ s ([0-9a-f]{8}) (.*)", line):
                out.append((layers[0], layers[1:], int(m[1], 16), m[2]))
                layers = []
        return out

    size = max(1, min(10, len(files) // AT_ONCE))
    with ThreadPoolExecutor(AT_ONCE) as pool:
        return [one for part in pool.map(some, [files[i : i + size] for i in range(0, len(files), size)]) for one in part]


def network(its, mine):
    """the first layer in which two programs differ, or None. With vectors the end of a block is one step: they say nothing of its scale and its addition"""
    told = set(its[1])
    layers = [b for b in mine[1] if b in told or b.split()[2] not in ("scale", "add")]
    return next((f"{a}, the PC {b}" for a, b in zip_longest(its[1], layers) if a != b), None)


def where(target, file, its, mine, folder):
    """how a program differs from the one for this PC, or None"""
    if its[0] != mine[0]:
        hear("x86_64", [file], "-f", folder)
        again = hear(target, [str(folder / f"{pathlib.Path(file).stem}.features")])[0]
        return f"{its[0]}, the PC {mine[0]}. From the PC's features " + (network(again, mine) or "every layer is the same")
    return network(its, mine) or (None if its[2:] == mine[2:] else f"the text alone, {its[3]}")


def main():
    what = sys.argv[1:]
    if what and what[0].startswith("-"):
        sys.exit(__doc__)
    if not what:  # with registers of 128 bits, as in a K230, and with longer ones
        for cpu in (C908, ["qemu-riscv64", "-cpu", "max,vlen=256"]):
            if subprocess.run([*cpu, HERE / "build/riscv64/kernels"]).returncode:
                sys.exit("the vector kernels do not compute what plain C does")
    with tempfile.TemporaryDirectory() as t:
        folder = pathlib.Path(t)
        many = what[:1] == ["more"]
        files = recordings(folder) if many or not what else [str(pathlib.Path(f).resolve()) for f in what]
        boards = {} if what else BOARDS
        if many:
            files = more(files, int(what[1]) if what[1:] else 300, folder)
        said = {target: hear(target, files) for target in RUN}
        tool = [None] * len(files) if many else pc.write_down(*MODEL, [pc.read_wav(f) for f in files])
        differ = {target: 0 for target in RUN}
        if not many:
            print(f"{'':14}{'boards':>10}{'pc.py':>10}" + "".join(f"{target:>10}" for target in RUN) + "  text")
        for i, file in enumerate(files):
            name, mine = pathlib.Path(file).stem, said["x86_64"][i]
            if not many:
                sums = [boards.get(name), tool[i][0], *(said[target][i][2] for target in RUN)]
                print(f"{name:14}" + "".join(f"{'-' if s is None else f'{s:08x}':>10}" for s in sums) + f"  {mine[3]}")
            for target in RUN:
                bad = where(target, file, said[target][i], mine, folder)
                if tool[i] and said[target][i][2:] != tool[i]:
                    bad = bad or "not what pc.py says"
                if boards.get(name, said[target][i][2]) != said[target][i][2]:
                    bad = bad or "not what the boards say"
                if bad:
                    differ[target] += 1
                    print(f"  {name} on {target}: {bad}")
        layers = sum(len(m[1]) for m in said["x86_64"])
        print(
            f"{len(files)} sounds, {layers} layers: " + ", ".join(f"{target} " + (f"differs in {n}" if n else "all the same") for target, n in differ.items())
        )
    sys.exit(any(differ.values()))


if __name__ == "__main__":
    main()
