#!/usr/bin/env python3
"""What a board writes down for a recording, computed on this computer by the same C code.

  pc.py MODEL.mmrt thai-stt.lm sound.wav [more.wav ...]       16 kHz, mono, 16 bit, at most 10 s each

Prints the length of every recording, a checksum of the network's scores and the text. Needs a C compiler ("cc", or what $CC names)."""

import os
import subprocess
import sys
import tempfile
import wave

STT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "components", "thai_stt")
SOURCES = ["stt.c", "beam.c", "stt_core.c", "mmrt/mmrt.c", "mmrt/mmrt_ref.c", "mmrt/mmrt_f32.c", "mmrt/mmrt_port.c"]
LONGEST = 10.3  # seconds: the board takes no more in one go

# The few things that the code needs of ESP-IDF, for a computer
STAND_INS = {
    "esp_heap_caps.h": """#pragma once
#include <stdlib.h>
enum { MALLOC_CAP_INTERNAL = 1, MALLOC_CAP_SPIRAM = 2 };
static inline void *heap_caps_aligned_alloc(size_t a, size_t n, int c) { return aligned_alloc(64, (n + 63) & ~(size_t)63); }
static inline void *heap_caps_malloc(size_t n, int c) { return malloc(n); }
static inline void heap_caps_free(void *p) { free(p); }
static inline size_t heap_caps_get_free_size(int c) { return 1u << 30; }
""",
    "esp_rom_crc.h": """#pragma once
#include <stdint.h>
static inline uint32_t esp_rom_crc32_le(uint32_t c, const uint8_t *p, uint32_t n) {
    for (c = ~c; n--;) { c ^= *p++; for (int k = 0; k < 8; k++) c = c >> 1 ^ (0xEDB88320u & -(c & 1)); }
    return ~c;
}
""",
    "esp_timer.h": """#pragma once
#include <stdint.h>
static inline int64_t esp_timer_get_time(void) { return 0; }
""",
}

MAIN = r"""#include <stdio.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "stt.h"
static void *all(const char *f, size_t *n) {
    FILE *h = fopen(f, "rb");
    if (!h) perror(f), exit(2);
    fseek(h, 0, SEEK_END), *n = ftell(h), rewind(h);
    void *p = heap_caps_aligned_alloc(64, *n + 1, 0);
    if (fread(p, 1, *n, h) != *n) exit(2);
    fclose(h);
    return p;
}
int main(int c, char **v) {        // MODEL LM sound.raw ...
    size_t n;
    static stt_out_t o;
    void *m = all(v[1], &n);
    if (stt_open(m, n)) return fprintf(stderr, "%s: not a model for this version\n", v[1]), 1;
    m = all(v[2], &n);
    if (stt_lm(m, n)) return fprintf(stderr, "%s: not a language model for this version\n", v[2]), 1;
    for (int i = 3; i < c; i++) {
        int16_t *x = all(v[i], &n);
        if (stt_pcm(x, n / 2, &o)) return fprintf(stderr, "no memory\n"), 1;
        printf("%08x %s\n", o.crc, o.text), free(x);
    }
}
"""


def stand_ins(folder):
    for name, text in STAND_INS.items():
        with open(os.path.join(folder, name), "w") as f:
            f.write(text)
    return ["-I", folder, "-I", STT, "-I", os.path.join(STT, "mmrt")]


def write_down(model, lm, sounds):
    """[(checksum, text)] of recordings, each given as the bytes of its 16 bit samples"""
    with tempfile.TemporaryDirectory() as t:
        include = stand_ins(t)
        with open(f"{t}/main.c", "w") as f:
            f.write(MAIN)
        sources = [f"{t}/main.c"] + [os.path.join(STT, f) for f in SOURCES]
        subprocess.run([os.environ.get("CC", "cc"), "-O3", *include, "-o", f"{t}/pc", *sources, "-lm"], check=True)
        files = [f"{t}/{i}.raw" for i in range(len(sounds))]
        for file, sound in zip(files, sounds):
            with open(file, "wb") as f:
                f.write(sound)
        done = subprocess.run([f"{t}/pc", model, lm, *files], stdout=subprocess.PIPE)
        if done.returncode:
            sys.exit(done.returncode)
    return [(int(line[:8], 16), line[9:]) for line in done.stdout.decode().splitlines()]


def read_wav(file):
    """the samples of a recording, or an explanation of what is wrong with it"""
    try:
        with wave.open(file) as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2):
                return w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        pass
    sys.exit(f"{file}: must be a WAV file with 16 kHz, mono, 16 bit. This makes one:\n  ffmpeg -i {file} -ar 16000 -ac 1 -sample_fmt s16 new.wav")


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    model, lm, *files = sys.argv[1:]
    sounds = [read_wav(f) for f in files]
    for file, sound in zip(files, sounds):
        if len(sound) / 32000 > LONGEST:
            sys.exit(f"{file}: longer than {LONGEST} s. A board cuts such a recording where the speaker rests; listen.py does the same:\n  python3 tools/listen.py {model} {lm} {file}")
    for file, sound, (crc, text) in zip(files, sounds, write_down(model, lm, sounds)):
        print(f"{os.path.basename(file)} {len(sound) / 32000:.1f} s {crc:08x} {text}")


if __name__ == "__main__":
    main()
