#!/usr/bin/env python3
"""What the board hears and writes down, on a PC: to find out why a word is wrong, or to collect speech for a training of your own.

  lab.py PORT FOLDER        PORT: /dev/ttyACM0, /dev/cu.usbmodem..., COM5      needs pyserial: uvx --with pyserial python tools/lab.py ...

The board needs a lab build:   ESP32-S3:  esphome -s lab true run es3c28p/thai-stt.yaml        ESP32-P4:  cd p4-eye; idf.py -DLAB=1 flash
Then every recording goes out over the USB cable, and FOLDER gets time.wav, time.txt (the text) and time.how (how long it took, how loud it was).
Such a build tells everything that is said near the board to whoever holds the other end of the cable. Say so to the people in the room."""
import base64
import os
import sys
import time
import wave

import serial


def connect(port):
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = port, 115200, 0.2
    s.dtr, s.rts = True, False
    s.open()
    s.dtr = False       # RTS goes down before DTR: the other way round restarts the chip
    return s


def main():
    port, folder = sys.argv[1:3]
    os.makedirs(folder, mode=0o700, exist_ok=True)
    s, rest, sound, size, broken = connect(port), b"", None, 0, 0
    text = how = ""
    of = ("", "")       # the text and the numbers that belong to the sound that is coming in: the next text may come before its end
    while True:
        try:
            rest += s.read(65536 if s.in_waiting else 1)
        except (serial.SerialException, OSError):       # pulled out, or the board has started again
            time.sleep(0.5)
            try:
                s = connect(port)
            except (serial.SerialException, OSError):
                pass
            continue
        while b"\n" in rest:
            line, rest = rest.split(b"\n", 1)
            line = line.decode("utf8", "replace").rstrip()
            if not line.startswith("SOUND "):
                if line == "TEXT" or line.startswith("TEXT "):
                    text = line[5:]
                if line.startswith("TOOK "):
                    how = line[5:]
                print(line, flush=True)
                continue
            what = line[6:]
            if what.startswith("begin "):
                sound, size, broken, of = bytearray(), int(what.split()[1]) * 2, 0, (text, how)
            elif what == "end" and sound is not None:
                name = os.path.join(folder, time.strftime("%Y%m%d-%H%M%S"))
                with wave.open(name + ".wav", "wb") as w:
                    w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
                    w.writeframes(bytes(sound[:size]))
                for ending, words in zip((".txt", ".how"), of):
                    with open(name + ending, "w", encoding="utf8") as f:
                        f.write(words + "\n")
                print(f"-> {name}.wav, {min(len(sound), size) / 32000:.1f} s" + (f", {broken} lines broken" if broken else ""), flush=True)
                sound = None
            elif sound is not None:
                try:
                    sound += base64.b64decode(what, validate=True)
                except ValueError:
                    broken += 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    try:
        main()
    except KeyboardInterrupt:
        pass
