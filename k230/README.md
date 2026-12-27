# The recogniser on a K230, without a board

The recogniser of the ESP32 boards ([components/thai_stt](../components/thai_stt/), not a copy) as a program for Linux on the K230, the chip of the CanMV-K230
boards. Its big processor is a XuanTie C908 with vector registers of 128 bits. There was no board: everything here ran in QEMU on a PC. The same source also makes
a program for a Cortex-A53, two of which are in Sipeed's MaixCAM2.

So far this is plain C. Neither the vectors of the C908 nor the K230's AI unit (KPU) are used.

## Build it, run it

On a PC (x86_64) with Docker:

```sh
cd k230
docker build -t thai-stt-k230-tools .     # gcc 14.2 and QEMU 11.1.4, some minutes, once
./tools.sh ./build.sh                     # build/riscv64/thai-stt, build/aarch64/thai-stt, build/x86_64/thai-stt
./tools.sh qemu-riscv64 -cpu thead-c908v build/riscv64/thai-stt ../model/thai-stt.mmrt ../model/thai-stt.lm ../test/speech/1.wav
```

```
1.wav 3.7 s aaa231ff ฝนตกอย่างหนักมากเมื่อคืนนี้
```

The program is one file of 0.6 MB that needs no library, and it takes 12 MB of memory with both models (measured on the PC). A board would need this file and the
two of [model](../model/). Sounds are WAV files with 16 kHz, mono, 16 bit, at most 10.3 s, or `/dev/stdin`. The first lines of [main.c](main.c) say what `-t`,
`-i`, `-c` and `-f` do.

## What was checked

```sh
./tools.sh ./check.py                     # the table below, and five more sentences
./tools.sh ./check.py more                # 300 sounds made out of these ten: louder, softer, cut, noisy, some without speech. Some minutes
```

| recording of [bench](../bench/) | ESP32-S3 and ESP32-P4 | K230 in QEMU | Cortex-A53 in QEMU | text |
|---|---|---|---|---|
| short, 2.3 s | `64acf06f` | the same | the same | the same |
| middle, 4.6 s | `30db36cb` | the same | the same | the same |
| long, 10.3 s | `bcc78cc6` | the same | the same | the same |
| middle-noise, 4.6 s | `e2569f49` | the same | the same | the same |
| long-noise, 10.3 s | `e53b9cf4` | the same | the same | the same |

- The number is a checksum of all scores of the network.
- For the ten recordings and for the 300 sounds, all of it is as on the PC, bit for bit: what goes into the network, what comes out of each of its 395 layers, the
  scores, the text.
- That needs `-ffp-contract=off`, see [build.sh](build.sh). Without it gcc fuses a multiplication and an addition on these processors, and 9 of the 300 sounds got a
  sound feature that was rounded to the other side, one of them another text. The network was the same even then, in every layer, when it got the PC's features.

## Instructions

QEMU counts them for us with [count.c](count.c): all of them, exactly, the same number in every run. **They are not a time.**

```sh
./tools.sh qemu-riscv64 -cpu thead-c908v -plugin build/count.so build/riscv64/thai-stt -i ../model/thai-stt.mmrt ../model/thai-stt.lm ../test/speech/2.wav
```

| millions, plain C | features | network | search | all |
|---|---|---|---|---|
| short | 15.8 | 1569.0 | 3.3 | 1588.1 |
| **middle** (`2.wav`) | 31.8 | 3052.5 | 2.6 | **3087.0** |
| long | 70.4 | 6773.9 | 8.2 | 6852.5 |
| middle-noise | 31.8 | 3151.2 | 3.0 | 3186.0 |
| long-noise | 70.4 | 6921.2 | 25.1 | 7016.7 |
| middle on the Cortex-A53 | 28.9 | 2196.8 | 2.4 | 2228.0 |

- Of the network's 3052.5 for `middle`, the 1x1 layers take 2609.4, the depthwise layers 406.9 and everything else 36.2. The vectors have to begin there. gcc does
  not do it by itself: with `-march=rv64gcv_zba_zbb_zbs` it needs 3108.4 for all.
- Arithmetic, not a measurement: whoever speaks for one second gives the chip 665 million instructions. At 1.6 GHz it keeps up if it finishes 0.42 per clock.

## What is not known

- How long anything takes on a K230 or a MaixCAM2. QEMU knows no clocks, no caches and no slow memory, and the program reads 6 MB of weights for
  every sound.
- Whether the programs start on the boards' own Linux. They need Linux 4.15 or newer and nothing else, but no board has tried.
- Anything with a microphone. `/dev/stdin` was tried with a file.
- Python: whether MicroPython on a CanMV board can call this code.
