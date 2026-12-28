# The recogniser on Sipeed's boards, without a board

The recogniser of the ESP32 boards ([components/thai_stt](../components/thai_stt/), not a copy) as a program for Linux on the LicheeRV Nano and the MaixCAM, and
its network on the AI units of these boards and of the MaixCAM2. **There was no board.** All of it ran on a PC: in the emulator of the processor's maker, and in the
simulators that the makers of the AI units publish. They tell whether a result is right. They do not tell how long it takes.

| | LicheeRV Nano, MaixCAM, MaixCAM Pro | MaixCAM2 |
|---|---|---|
| Chip | SG2002 | AX630C |
| Processor | XuanTie C906 with its older vectors (RVV 0.7.1) | 2 x Cortex-A53 |
| Our program | plain C and with vectors: same checksums as the ESP32 boards | plain C: the same, see [../k230](../k230/) |
| The network on the AI unit | whole, 6.6 MB in 8 bits, 12.5 MB in BF16 | whole, 8 bits, 9.7 MB |

## The program

```sh
cd sipeed
docker build -t thai-stt-sipeed-tools .     # gcc 16 and XuanTie's QEMU, some minutes, once
./tools.sh ./build.sh                       # build/c906/thai-stt in plain C, build/c906-v/thai-stt with vectors
./tools.sh ./check.sh                       # half a minute
```

- **Not the K230's program:** that one uses instructions (zba, zbb, zbs) that the C906 does not have, and stops with "Illegal instruction".
- **The vectors** are those of [../k230/mmrt_rvv.c](../k230/mmrt_rvv.c), one source for both kinds. gcc 14.2 breaks off with an internal error there, gcc 16 does not.
  Checked with 3000 layers 1x1, 3000 depthwise and 1000 of every other kind, with random sizes and numbers: 0 wrong.
- **On Sipeed's own Linux:** with the files of the official images for the LicheeRV Nano and the MaixCAM, their Python 3.11.6 starts the program, and the five
  sentences come out right. This was the emulated processor with their files, not their kernel. The shell and Python there need the old vectors themselves.
- **Thai letters:** none of the 114 fonts in the two images has them.

## The network on the AI units

First the engine and the inputs, with the image of [../k230/kpu](../k230/kpu/):

```sh
../k230/kpu/nncase.sh ./kpu.py engine
./py.sh prepare.py && ./py.sh noisy.py make 501
docker build -t thai-stt-sg2002-tpu tpu     # TPU-MLIR 1.31
tpu/tpu.sh 501 INT8 && tpu/noisy.sh 501 INT8          # or BF16
npu/npu.sh 501 U8 && npu/run.sh npu-501-U8 noisy-501  # Pulsar2 8.0; its first lines say how to get the image. The simulator takes about two minutes for a recording
./py.sh noisy.py count tpu-501-INT8 npu-501-U8
```

Two sentences, clean and with noise 20 to 0 dB below the voice: 32 recordings, 928 letters. That tells whether an AI unit hears what the engine hears. It is far
too little for an error rate.

| | wrong letters of 928 | same text as the engine | mean gap of the scores |
|---|---|---|---|
| the engine of the boards | 16 | | |
| the network in floating point | 16 | 32 of 32 | 0.70 |
| K230, 8 bits | 16 | 32 of 32 | 0.70 |
| SG2002, BF16 | 16 | 32 of 32 | 0.71 |
| SG2002, 8 bits | 18 | 31 of 32 | 1.27 |
| AX630C, 8 bits | 16 | 32 of 32 | 0.84 |

- **AX630C:** the simulator of Pulsar2 8.0 stops at a single layer that looks at 11 frames or more and adds the empty frames at the ends itself. [npu/pads.py](npu/pads.py)
  makes them a step of their own; the numbers stay the same.
- **SG2002 in 8 bits:** the processor turns the input into whole numbers, everything else runs on the AI unit.
- A finished file is for one length, here 5 s. A shorter recording is filled up.
