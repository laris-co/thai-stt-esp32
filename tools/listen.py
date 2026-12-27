#!/usr/bin/env python3
"""What the screen of a board would show for a recording, and when: components/thai_stt/listen.h on this computer, in the time that a board needs.

  listen.py MODEL.mmrt thai-stt.lm sound.wav [press release ...]      16 kHz, mono, 16 bit, of any length

A finger is on the screen (or the knob is held) between the seconds `press` and `release`; without them the board listens by itself.

  PACE="0.105 0.05"   seconds of computing: for every second of sound, and for every look besides. This is about the ESP32-S3; without PACE: the ESP32-P4, 0.07 and 0.03
  VOICE=0      only the finger begins a recording
  MUTE="3 8"   the microphone is closed between these seconds
  SINGLE=1     one sentence at a time on the screen, instead of what was said within 3 s as one text
  PATIENCE=700 a sentence has ended after so many ms of silence, if its text is there by then: 600 to 900, without it 900
  STATES=1     every change of the state, too"""

import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc import SOURCES, STT, read_wav, stand_ins  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def build(folder):
    include = stand_ins(folder)
    objects = [os.path.join(folder, os.path.basename(f) + ".o") for f in SOURCES]
    cc, cxx = os.environ.get("CC", "cc"), os.environ.get("CXX", "c++")
    jobs = [subprocess.Popen([cc, "-O3", *include, "-c", os.path.join(STT, f), "-o", o]) for f, o in zip(SOURCES, objects)]
    if any([j.wait() for j in jobs]):
        sys.exit("the C code does not compile here")
    program = os.path.join(folder, "listen")
    subprocess.run([cxx, "-std=c++20", "-O2", "-Wall", "-Wno-unused-function", *include, os.path.join(HERE, "listen.cpp"), *objects, "-o", program, "-lm"], check=True)
    return program


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    model, lm, sound, *finger = sys.argv[1:]
    samples = read_wav(sound)
    with tempfile.TemporaryDirectory() as t:
        raw = os.path.join(t, "sound.raw")
        with open(raw, "wb") as f:
            f.write(samples)
        sys.exit(subprocess.run([build(t), model, lm, raw, *finger]).returncode)


if __name__ == "__main__":
    main()
