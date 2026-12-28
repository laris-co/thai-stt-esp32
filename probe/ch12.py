#!/usr/bin/env python3
"""What a faster clock for the memory brought, part by part (from the logs of our boards; before and after are the same program)

  ch12.py           ms before and after in the network and in the text search
  ch12.py whole     the whole wait at 4.6 s: the first program, the rewritten one, and that one with a faster PSRAM
  ch12.py waiting   how much of the network must have been waiting for the PSRAM, by calculation
  ch12.py trip      one cache line on its way from the PSRAM at both clocks, by calculation"""
import pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import lab  # noqa: E402

NAMES = {"short": "2.3 s", "middle": "4.6 s", "long": "10.3 s", "middle-noise": "4.6 s, noise", "long-noise": "10.3 s, noise"}
#        chip, what, before, after, faster by, old search or new
STEPS = [("P4", "PSRAM 200 -> 250 MHz", "p4-lists", "p4-psram250", 1.25), ("S3", "PSRAM and flash 80 -> 120 MHz", "s3-lists", "s3-psram120", 1.5),
         ("S3", "flash: 2 -> 4 data lines", "s3-base", "s3-qio", None), ("S3", "the same, with the new search", "s3-all", "s3-search", None)]


# What a read of one line needs on the wires, in clocks of the PSRAM. ESP-IDF 5.5's drivers (esp_psram_impl_octal.c, esp_psram_impl_ap_hex.c): command 16 bits and
# address 32 bits on 8 wires, both edges of the clock = 1 + 2 clocks; the clocks until the first byte are in our boards' boot messages. S3: 8 data wires, P4: 16
TRIPS = [("S3", 80, 10, 64, 2), ("S3", 120, 10, 64, 2), ("P4", 200, 14, 128, 4), ("P4", 250, 18, 128, 4)]


def trip(chip, mhz, latency, line, a_clock):
    """ns until the first byte is there, ns until all the others have come"""
    return (3 + latency) * 1000 / mhz, line / a_clock * 1000 / mhz


def saved(before, after, clip, what="all"):
    return lab.mid(before, clip, what) - lab.mid(after, clip, what)


def waiting(before, after, faster, clip="middle"):
    """if every wait for the PSRAM became as much shorter as its clock is faster: (ms that were waiting, ms that were not). With waits that shrink less it was more waiting."""
    w = saved(before, after, clip, "net") / (1 - 1 / faster)
    return w, lab.mid(before, clip, "net") - w


if __name__ == "__main__":
    what = (sys.argv + [""])[1]
    if what == "":
        print("ms on the bare chip, the middle of 7 runs: before, after, change")
        print(f"{'':34}{'':13}{'network':>14}{'text search':>27}")
        for chip, name, a, b, _ in STEPS:
            for i, clip in enumerate(("middle", "long", "long-noise")):
                n, m, s, u = lab.mid(a, clip, "net"), lab.mid(b, clip, "net"), lab.mid(a, clip, "text"), lab.mid(b, clip, "text")
                if name.endswith("new search"):                # these two programs differ in the network, their search is the same
                    net = f"{'-':>7}{'-':>7}{'-':>7}"
                else:
                    net = f"{n:7.1f}{m:7.1f}{m - n:+7.1f}"
                print(f"{chip + '  ' + name if not i else '':34}{NAMES[clip]:13}{net} {s:7.1f}{u:7.1f}{u - s:+7.1f}")
    elif what == "whole":
        print("ms from the last sound to the text, 4.6 s of sound, bare chip, the middle of 7 runs")
        print(f"{'':4}{'first program':>14}{'rewritten, same clocks':>25}{'and a faster PSRAM':>21}")
        for chip, first, new, fast, note in (("S3", "s3-base", "s3-lists", "s3-psram120", "120 MHz, not released"), ("P4", "p4-base", "p4-lists", "p4-psram250", "250 MHz, released")):
            a, b, c = (lab.mid(n, "middle", "all") for n in (first, new, fast))
            print(f"{chip:4}{a:14.1f}{b:16.1f} ({b - a:+.1f}){c:13.1f} {f'({c - b:+.1f})':7}  {note}")
    elif what == "waiting":
        for chip, name, a, b, f in STEPS[:2]:
            for clip in ("short", "middle", "long"):
                w, c = waiting(a, b, f, clip)
                print(f"{chip}  {name:32}{NAMES[clip]:8} at least {w:4.0f} ms of {w + c:4.0f} were waiting ({100 * w / (w + c):.0f} %); clock +{100 * f - 100:.0f} %, network -{100 * saved(a, b, clip, 'net') / (w + c):.1f} %")
    elif what == "trip":
        for t in TRIPS:
            a, b = trip(*t)
            print(f"{t[0]} {t[1]:4} MHz  {t[3]:4} bytes: {a:6.1f} ns to the first byte + {b:6.1f} ns of data = {a + b:6.1f} ns")
    else:
        print(__doc__)
