# The network on the K230's AI unit

The KPU is the part of a K230 that computes neural networks. Can it compute ours? There was no board. The numbers here are
from the larger network that `../../model` had until 28 December 2026 (commit 4187bc8), not from today's: that one is in a table
of [../../sipeed](../../sipeed/README.md), beside the AI units of two other chips. It fits too, in 7.7 MB for 5 s of sound. We asked nncase, the maker's compiler for the KPU, and the
simulator that comes with it.

- **It fits.** All 395 layers run on the KPU, none is left to the processor. That includes the ones we had doubts about: filters over time with up to 41 taps,
  the mean over the whole recording, the sigmoid.
- **8 bits are enough**, as far as four sentences can tell. In 164 sounds, most of them noisy, the KPU in the simulator has 411 of 4,633 letters wrong, or 431:
  that depends on the recordings that nncase looks at first. For the same input the boards' engine has 402 wrong. Mere chance would give about 16 more or less.
- **But it is not the engine bit for bit.** Of the 164 texts 126 are the same. The KPU rounds in another way, and nncase gives it other steps for its 8-bit
  numbers.
- **The file has 13 MB instead of 6**, because nncase has no weights of 4 bits. And every file is for one length of sound: shorter ones have to be filled up.
- **Nobody has seen how fast it is.** Below are two estimates, and they are no more than that.

The sound features before the network and the search behind it stay on the processor.

## Do it again

On a PC (x86_64) with Docker and Python 3. The times are those of two processors of a busy PC.

```sh
cd k230/kpu
docker build -t thai-stt-k230-nncase .            # nncase 2.11.0 and its simulator, 0.7 GB, once
./nncase.sh ./kpu.py engine                       # first: the boards' engine on this PC, checked against the boards' checksums
./nncase.sh ./kpu.py onnx                         # the network in floating point, against the engine
./nncase.sh ./kpu.py compile t1031 1031           # build/t1031.kmodel, for 1031 sound features: 10.3 s. 2 minutes, 2.9 GB of memory
./nncase.sh ./kpu.py hear t1031                   # the five recordings in the simulator. 1 to 2 minutes
./nncase.sh ./kpu.py compile t501 501             # the same for 5 s
./nncase.sh ./kpu.py errors t501 --noises 4       # the 84 sounds, against what was said. 13 minutes
./nncase.sh ./kpu.py layers                       # single layers in the simulator, against exact arithmetic
./nncase.sh ./yardstick.py                        # networks for pictures in nncase's model of the time. 2 minutes
```

Everything lands in `build/`, and nothing of that is in the repository. [to_onnx.py](to_onnx.py) turns the `.mmrt` file into ONNX, [kpu.py](kpu.py) does the
rest. [engine.c](engine.c) is our engine as a PC program that shows every layer and that also searches the text in scores from elsewhere.

**A trap.** nncase searches for the best place for every layer, with half of the PC's processors, and takes what it has after 120 s. On two processors that was
not enough: 86 operations were left to the processor, the file had 18 MB, and nncase said nothing about it. `kpu.py` gives it eight searchers instead, which are
done within seconds, on two processors as well. And it stops if anything is left to the processor.

**Two runs of `compile` do not always give the same file.** nncase measures the steps of the 8-bit numbers anew every time. Five runs for 5 s gave three files,
any two of them different in 4 to 16 bytes. With two of these the 84 sounds had 196 and 197 wrong letters, and 83 of the texts were the same. With our own steps
(`--steps model`, see below) every run gave the same bytes.

**Whose tools these are.** nncase is by Canaan, who also make the K230. Its [source](https://github.com/kendryte/nncase) is public, but not that of the part for
the KPU and of the simulator: these come ready built, as the package `nncase-kpu`. Both packages are under the Apache License 2.0. The [Dockerfile](Dockerfile)
fetches them, and nothing of them is in this repository.

## What runs where

| layers | how many | where |
|---|---|---|
| 1x1 | 175 | KPU |
| depthwise, 5 to 31 taps | 86 | KPU |
| depthwise, 33 to 41 taps | 21 | KPU |
| mean over the whole length | 23 | KPU |
| sigmoid, scale, add | 23, 23, 21 | KPU |
| ReLU | 23 | KPU, together with the layer before it |

- nncase makes 43 parts of them that run one after the other. The processor has 2,121 bytes of code that start them, and nothing else to do.
- Long filters are no problem. nncase cuts them into pieces of at most 4 taps, and the KPU carries the sums on from one piece to the next.
- The mean has a unit of its own. The sigmoid is drawn with 16 straight lines.

## Scores and texts

The five recordings of [bench](../../bench/), each filled up to 10.3 s. The scores reach from -64 to 63.5. The table has the mean and the largest difference
from the engine's scores for the same input. Beside the KPU stand two networks computed on the PC. "Halves to even" is our engine with one thing changed: a
number exactly between two steps goes to the even one, not to the upper one.

| recording | halves to even | floating point | **KPU**, simulated | the KPU's text |
|---|---|---|---|---|
| short, 2.3 s | 1.71, 13.5 | 1.42, 11.3 | 2.12, 14.6 | the engine's |
| middle, 4.6 s | 1.85, 19.5 | 1.61, 18.7 | 1.69, 15.7 | the engine's |
| long, 10.3 s | 1.93, 23.0 | 1.81, 17.6 | 2.37, 22.3 | the engine's |
| middle-noise, 4.6 s | 2.14, 18.0 | 1.38, 12.0 | 1.57, 14.5 | the engine's |
| long-noise, 10.3 s | 1.80, 20.0 | 1.65, 23.1 | 2.03, 21.7 | 4 of 68 letters differ |

- The KPU is hardly further from the engine than the engine is from itself with other halves. The network magnifies the smallest differences, but the likeliest
  piece mostly stays the likeliest, and so does the text.
- The same ONNX network with the engine's own rounding gives the engine's scores bit for bit (`kpu.py onnx`). So the conversion is right.
- The simulator repeats itself: the same file and 84 sounds twice gave the same bytes.
- Filling up can change a text by itself: for `short`, the engine then says another last word. Over all the sounds below it does no harm: 198 wrong letters with
  it, 204 without.

## In noise

With the file for 5 s: the four sentences of [test/speech](../../test/speech/) that are no longer than that, each as it is and with four noises of every
loudness. Letters that the text has wrong, against what was said. Everybody gets the same input.

| noise below the voice | letters | engine | floating point | **KPU, 8 bits** | KPU, our steps | KPU, 12 bits |
|---|---|---|---|---|---|---|
| none | 113 | 3 | 3 | 5 | 3 | 3 |
| 20 dB | 452 | 12 | 12 | 12 | 13 | 12 |
| 15 dB | 452 | 16 | 16 | 13 | 16 | 15 |
| 10 dB | 452 | 20 | 21 | 21 | 23 | 18 |
| 5 dB | 452 | 52 | 57 | 55 | 62 | 59 |
| 0 dB | 452 | 95 | 94 | 90 | 97 | 94 |
| **all** | **2,373** | **198** | **203** | **196** | **214** | **201** |
| all, without the search | 2,373 | 276 | 266 | 237 | 301 | 248 |

- For "KPU, 8 bits" nncase finds the steps of the numbers itself: it looks at the smallest and the largest number of every layer in four recordings.
- "KPU, our steps" (`--steps model`) takes them out of our `.mmrt` file and needs no recordings. Without the search that is worse, with it not for certain: see
  the longer count below. Rounding alone can do as much: with halves to even, our own engine has 221 letters wrong here.
- Our steps are powers of two and count from -128, even where no number is below zero. nncase's are finer, 1.9 times in the middle.
- 12 bits (`--data int16`) are not better than 8, and by nncase's model of the time they take more than twice as long.

**Is that luck?** Partly. Two of the four sentences are also among the recordings that nncase looks at. So we made a second file, for which it looked at the
other two (`MEASURE` in [kpu.py](kpu.py), then `engine` and `compile` again), and four more noises (`--noises 8`). Letters that are wrong, and in brackets
without the search:

| sounds | letters | engine | floating point | **KPU, 8 bits** | KPU, the second file | KPU, our steps |
|---|---|---|---|---|---|---|
| the 84 from above | 2,373 | 198 (276) | 203 (266) | 196 (237) | 222 (274) | 214 (301) |
| 80 with the new noises | 2,260 | 204 (241) | 205 (254) | 215 (247) | 209 (260) | 216 (275) |
| **together** | **4,633** | **402 (517)** | **408 (520)** | **411 (484)** | **431 (534)** | **430 (576)** |

- Mere chance would put 9 to 19 letters between two numbers of the last line. So with the search none of the ways is clearly better or worse than the engine.
  The second file comes closest to that: 29 letters more, which chance would give in one of sixteen cases.
- Without the search our steps are worse than everything else: 42 to 92 letters more, where chance would give 18 or 19.
- Every sentence only with the file for which nncase had not looked at it: 426 letters wrong. Only with the other one: 416. That is no more than chance either.

## Where the differences come from

`kpu.py layers` puts single layers into the simulator, with our steps and with the numbers that the engine has there for `middle`, and compares them with exact
arithmetic.

| layers | largest error, in steps of the layer's 8 bits | rounded to 8 bits, the same as in the engine |
|---|---|---|
| 1x1, three of them | 0.06 to 0.13 | 97.2 to 99.99 % |
| mean | 0.04 | 99.6 % |
| sigmoid | 0.58 | 89.1 % |
| scale, add, ReLU | 0 | 100 % |
| depthwise with the 1x1 behind it, five pairs | 0.9 to 3.3 | 90.1 to 97.3 % |
| the same, if what the first hands to the second is rounded as the KPU does it | 0.08 to 1.1 | |

- So the KPU computes our layers rightly. What differs is how it rounds.
- With our steps its bytes count from -128. It adds the 128 in a floating-point number of 16 bits, which knows only eighths there, and halves go to the even
  number. So 3.47 becomes 4 and 2.5 becomes 2. The engine makes 3 of both.
- What a 1x1 layer gives to an addition stays a floating-point number of 16 bits. The engine rounds it to 8 bits first.
- The sigmoid's straight lines are up to 0.6 of a step away from the curve.

## How long could it take? Two estimates

**Nobody has measured this.** Both estimates are about the network alone, without the features before it and the search behind it.

| **estimated** | 5 s of sound | 10.3 s of sound |
|---|---|---|
| 1. nncase's own model of an ideal KPU | 8 ms | 13 ms |
| 2. as many multiplications a second as the maker says of other networks | 4 to 34 ms | 8 to 69 ms |

**1.** The model takes 600 billion multiplications a second, 25.6 GB/s in the KPU's own memory and 3.2 GB/s through the common memory. In every part of the
program the slowest of them counts; in 22 of our 43 parts the time for fetching and storing the data is added to that. `compile` puts in what the compiler has
written down: for 10.3 s 2,848 million multiplications, 8.9 MB of data and 10.9 MB of weights through the common memory. Computing alone would take 4.7 ms. What
holds it up is the KPU's own memory, with 11.8 ms.

Is that model any good? [yardstick.py](yardstick.py) puts networks for pictures through it whose speed the maker of nncase
[publishes](https://github.com/kendryte/nncase#benchmark-test). How that was measured, and what else is in those times, the list does not say. It has nine
networks. The fastest and the slowest of them, in multiplications a second, are among these four.

| | million multiplications | parts | left to the processor | the model | the maker | billion multiplications a second, by the maker |
|---|---|---|---|---|---|---|
| MobileNetV2 | 301 | 1 | nothing | 1.8 ms | 1.7 ms | 181 |
| ResNet-50 V2 | 4,089 | 2 | nothing | 12.1 ms | 11.6 ms | 352 |
| YOLOv8n-pose, 320 x 320 | 1,147 | 68 | 21 operations | 10.4 ms | 27.7 ms | 41 |
| YOLOv8n-pose, 640 x 640 | 4,588 | 69 | 21 operations | 36.0 ms | 91.9 ms | 50 |
| ours, 5 s | 1,410 | 43 | nothing | 8.0 ms | ? | ? |
| ours, 10.3 s | 2,848 | 43 | nothing | 13.0 ms | ? | ? |

For the first two the model comes within a tenth of the maker's numbers. For YOLOv8n-pose it is 2.6 times too fast, and that network went in without the
arithmetic behind its outputs. Ours lies between them: nothing is left to the processor, but there are 43 parts to start, and what they hand on goes through the
common memory.

**2.** This one only counts: our multiplications, done as fast as in the last column of that table.

**What we would expect** for the network: 12 to 35 ms for 10.3 s of sound, 7 to 21 ms for 5 s. That is the first estimate, once as good as for the first two
networks and once as bad as for the other two. Neither estimate knows what else uses the common memory at the same time. Even the longest time of the second one
is less than a hundredth of the sound's own length.

## For a program on a board

Nobody has written it yet. What it would have to do:

1. The sound features on the processor: `stt_mel()`, as now. Then fill them up to the length of the file: the same sound again and again, 16
   frames of zeros in between.
2. Give them to the KPU, divided by 8, as 32-bit floating-point numbers: `[1, 80, 1, 1031]` for 10.3 s, `[1, 80, 1, 501]` for 5 s.
3. It gives back `[1, 513, 1, 129]` or `[1, 513, 1, 63]`: 513 scores for every 80 ms. Times 2 they are what our search works with, on the processor.

Memory: 13 MB for the file. What its parts hand on to each other takes at most 0.5 MB at a time (0.3 MB for 5 s), say the compiler's notes. The runtime of
nncase comes on top.

## Open until there is a board

- **How long it takes.** One run would replace the whole section above.
- **Whether the chip computes what the simulator computes.** In one [report](https://github.com/kendryte/nncase/issues/1490) (open, August 2026) it does so bit
  for bit, except in depthwise layers with dilation. Ours have none.
- **Whether a board's own nncase loads the file.** The images of CanMV for MicroPython carry its version in their names: 2.11.0 since v1.7 of June 2026, 2.9.0
  before.
- **Which lengths are worth having.** Every length is a file of its own with 12 to 13 MB. We tried 5 s and 10.3 s.
- **Everything around it:** the features and the search beside it on the processor, a microphone, a program at all.
