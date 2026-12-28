# The recogniser on a K230, without a board

The recogniser of the ESP32 boards ([components/thai_stt](../components/thai_stt/), not a copy) as a program for Linux on the K230, the chip of the CanMV-K230
boards. Its big processor is a XuanTie C908 with vector registers of 128 bits (RVV 1.0), and [mmrt_rvv.c](mmrt_rvv.c) has the inner loops of the network for
them. It does not use the K230's AI unit (KPU); [kpu/](kpu/) shows that the network fits there, too. There was no board: everything here ran in QEMU on a PC.
The same source also makes a program for a Cortex-A53, two of which are in Sipeed's MaixCAM2, in plain C.

## Build it, run it

On a PC (x86_64) with Docker:

```sh
cd k230
docker build -t thai-stt-k230-tools .     # gcc 14.2 and QEMU 11.1.4, some minutes, once
./tools.sh ./build.sh                     # build/riscv64/thai-stt, build/riscv64-c/thai-stt (no vectors), build/aarch64/thai-stt, build/x86_64/thai-stt
./tools.sh qemu-riscv64 -cpu thead-c908v build/riscv64/thai-stt ../model/thai-stt.mmrt ../model/thai-stt.lm ../test/speech/1.wav
```

```
1.wav 3.7 s 8afdb1fe ฝนตกแต่งหนักมากเมื่อคืนนี้
```

The program is one file of 0.7 MB that needs no library. It takes about 22 MB of memory with both models: 12, measured on the PC, and 9.6 for unpacked weights,
which the one without vectors does not have. A board would need this file and the two of [model](../model/). Sounds are WAV files with 16 kHz, mono, 16 bit, at
most 10.3 s, or `/dev/stdin`. The first lines of [main.c](main.c) say what `-t`, `-i`, `-c` and `-f` do.

## What was checked

```sh
./tools.sh ./check.py                     # the vector loops by themselves, the table below, and five more sentences
./tools.sh ./check.py more                # 300 sounds made out of these ten: louder, softer, cut, noisy, some without speech. Some minutes
```

| recording of [bench](../bench/) | ESP32-S3 and ESP32-P4 | K230 in QEMU, vectors or not | Cortex-A53 in QEMU | text |
|---|---|---|---|---|
| short, 2.3 s | `cab0dd0d` | the same | the same | the same |
| middle, 4.6 s | `aafba112` | the same | the same | the same |
| long, 10.3 s | `64dd0df6` | the same | the same | the same |
| middle-noise, 4.6 s | `81e29d8e` | the same | the same | the same |
| long-noise, 10.3 s | `ff79becc` | the same | the same | the same |

- The number is a checksum of all scores of the network.
- For the ten recordings, and with the network before this one for the 300 sounds, all of it is as on the PC, bit for bit: what goes into the network, what comes out of each of its layers,
  the scores, the text. (With vectors, the scale, the addition and the ReLU at the end of a block are one step. Then its end is compared.)
- That needs `-ffp-contract=off`, see [build.sh](build.sh). Without it gcc fuses a multiplication and an addition on these processors, and 9 of the 300 sounds
  got a sound feature that was rounded to the other side, one of them another text. The network was the same even then, in every layer, when it got the PC's
  features.
- The vector loops by themselves ([kernels.c](kernels.c)): thousands of layers with random sizes, shifts, numbers and addresses, the largest and the smallest
  numbers among them, against the engine's plain C. No difference with registers of 128, 256, 512 and 1024 bits. This test runs every line of `mmrt_rvv.c`, and
  it noticed 46 of 47 mistakes that were put into copies of it on purpose. (The one left: a bias of 32767 taken for 32766.)

## On the K230's own Linux, in an emulator

[linux/linux.sh](linux/linux.sh) boots the Linux that the maker publishes for the Lushan Pi, a board with a K230
([k230_linux_sdk](https://github.com/kendryte/k230_linux_sdk) v1.6), as a whole machine in QEMU, with our programs in it:

```sh
docker build -t thai-stt-k230-system linux      # QEMU 11.1.4 for whole machines, some minutes, once
linux/linux.sh                                  # after ./tools.sh ./build.sh. Loads 121 MB from the maker, once, and takes some 5 minutes
```

| machine in QEMU | from the maker | program | the five sentences of [test/speech](../test/speech/) |
|---|---|---|---|
| `k230`: the small core, no vectors | the kernel, Linux 6.6.36 | plain C | checksums as on the ESP32 boards, texts as on the PC |
| the same | the same | with vectors | none: "Illegal instruction", as it must be on this core |
| `virt`: a C908 with vectors | the whole card, with Python 3.13.3 | both, started from Python | all the same |
| the same | the same | with vectors, eight at a time on one core, 24 runs | all the same |

- One core for eight: some 60,000 to 70,000 times in a run of the script the kernel took it away from a program in the middle of its work. In a trace, 96 % of the timer's
  interrupts in our program hit the functions with the vector loops. As a counter-test, a copy of the kernel that does not bring the vector registers back: none
  of eight was right and two of them crashed, while plain C stayed right. With the maker's kernel all eight were right.
- Memory: 12.0 MB at most in plain C, 22.5 MB with vectors. In both, 10.1 MB are the two files of the model, which several programs at once share.
- The maker's shell and Python use vectors themselves: they do not run on the small core.
- **What this does not show:** any time. The board's own start: QEMU brings its own OpenSBI, and the maker's U-Boot stops in it. The vectors in QEMU's `k230`:
  that has no big core, so they ran in `virt`, whose devices are not the K230's. The KPU, a microphone, Wi-Fi. And no board has tried it.

## Instructions

This section and the next one were measured with the larger network that `../model` had until 28 December 2026 (commit 4187bc8). Today's has fewer and
narrower layers and needs less.

QEMU counts them for us with [count.c](count.c): all of them, exactly, the same number in every run. **They are not a time.**

```sh
./tools.sh qemu-riscv64 -cpu thead-c908v -plugin build/count.so build/riscv64/thai-stt -i ../model/thai-stt.mmrt ../model/thai-stt.lm ../test/speech/2.wav
```

| millions | features | network, plain C | network, vectors | search | all, plain C | all, vectors |
|---|---|---|---|---|---|---|
| short | 15.3 | 1569.0 | 69.4 | 1.0 | 1585.2 | 85.7 |
| **middle** (`2.wav`) | 30.7 | 3052.5 | 120.0 | 1.5 | **3084.8** | **152.2** |
| long | 68.0 | 6773.9 | 248.3 | 3.8 | 6845.7 | 320.1 |
| middle-noise | 30.7 | 3151.2 | 124.5 | 1.5 | 3183.4 | 156.8 |
| long-noise | 68.0 | 6921.2 | 254.3 | 5.2 | 6994.4 | 327.5 |
| middle on the Cortex-A53 | 29.1 | 2196.8 | | 1.4 | 2227.3 | |

- For 16 multiplications, in `middle`: 1x1 layers 34.7 in plain C and 1.4 with vectors, depthwise layers 87.6 and 2.3.
- The first sound of a program pays for unpacking the weights of the 1x1 layers, 15.5 million. The same sound again takes 136.7 in all.
- gcc does not find this by itself: with `-march=rv64gcv_zba_zbb_zbs` plain C takes 3106.5, more than without vectors.
- [mmrt.c](../components/thai_stt/mmrt/mmrt.c) was changed in four places for these loops, all behind `MMRT_RVV`. Only [build.sh](build.sh) defines that: the
  programs for the ESP32 stay as they are.

## How long would that take? An estimate

**Nobody has measured this on a K230.** Others have measured on a CanMV-K230 how many clocks each vector instruction takes
([rvv-bench](https://camel-cdr.github.io/rvv-bench-results/canmv_k230/index.html)), and how fast it copies and reads memory
([memcpy](https://camel-cdr.github.io/rvv-bench-results/canmv_k230/memcpy.html),
[strlen](https://camel-cdr.github.io/rvv-bench-results/canmv_k230/strlen.html)). With their clocks for each instruction that the network runs, at 1.6 GHz:

| the network, **estimated** | one second of sound | `middle`, 4.6 s |
|---|---|---|
| arithmetic of the vectors, if the chip does everything else beside it | 19 ms | 77 ms |
| or one after the other: arithmetic, loads and stores, the rest | 31 ms | 123 ms |
| waiting for the slower memories, on top of either | 3 to 5 ms | 9 to 12 ms |
| **together** | **22 to 35 ms** | **86 to 135 ms** |

- Which of the first two lines is nearer to the truth, those measurements do not tell.
- Memory: the weights of the 1x1 layers are 5.6 MB in the file and 9.3 MB unpacked, far more than the caches hold (32 and 256 KB). In QEMU's model of such
  caches, one second of sound fetches 10.9 MB from the slow memory, and `middle` 21.8. The chip was measured to fetch 3.0 (memcpy) to 5.2 GB/s (strlen).
- The first sound of a program takes 12 to 22 ms more, estimated in the same way, because the weights are unpacked.
- Not in here: features and search, about 7 million plain instructions for a second of sound.

## What is not known

- How long anything really takes on a K230 or a MaixCAM2.
- Whether a board does what the emulator does. The programs need Linux 4.15 or newer, and one that lets programs use the vectors, like the maker's 6.6.36.
- Anything with a microphone. `/dev/stdin` was tried with a file.
- Whether MicroPython on a CanMV board can call this code.
