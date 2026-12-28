# How fast is it?

The recogniser of the finished boards (`components/thai_stt`, not a copy) on a chip that has nothing else to do. Five recordings run through it seven
times each. A checksum of all scores tells whether a change kept the result the same bit for bit.

Milliseconds from the end of a recording to its text on 28 December 2026, the middle of the seven runs; in brackets the day before, when the
[work on speed](https://github.com/laris-co/thai-stt-esp32/issues/17) began:

| recording | ESP32-S3 | ESP32-P4 |
|---|---|---|
| 2.3 s | 90 (505) | 35 (251) |
| 4.6 s | 133 (773) | 62 (451) |
| 10.3 s | 275 (1490) | 135 (1076) |
| 4.6 s, with noise | 134 (778) | 62 (453) |
| 10.3 s, with noise | 283 (1682) | 139 (1151) |

How the 4.6 s came down:

| | ESP32-S3 | ESP32-P4 |
|---|---|---|
| 27 December | 773 | 451 |
| a faster engine, the same results bit for bit | 333 | 208 |
| faster still, the same results bit for bit | 297 | 157 |
| a smaller network, as good as the larger one ([training](../training/)) | 133 | 62 |

This replaces what is on the board: bootloader, partition table and app. **Make a backup first** (`esptool read-flash 0 0x1000000 before.bin`) and write it
back afterwards (`esptool write-flash 0 before.bin`).

| board | chip | flash | PSRAM |
|---|---|---|---|
| Freenove ES3C28P | ESP32-S3, 240 MHz | 16 MB | 8 MB |
| ESP32-P4-EYE | ESP32-P4 from revision 3.1, 400 MHz | 16 MB | 32 MB |

## Run it

With ESP-IDF 5.5 and, for `bench.py run`, a Python that has `pyserial`:

```sh
cd bench
python3 bench.py clips                                                            # test/speech -> clips.bin, once
idf.py -B build-s3 -DIDF_TARGET=esp32s3 -DSDKCONFIG=build-s3/sdkconfig build      # or esp32p4 and build-p4
idf.py -B build-s3 -DIDF_TARGET=esp32s3 -DSDKCONFIG=build-s3/sdkconfig -p PORT flash
python3 bench.py run PORT new.log
python3 bench.py show new.log logs/s3-start.log                                   # the table, against an earlier log
```

`-DSTEPS=1` also times every layer (`python3 bench.py steps new.log logs/s3-start-steps.log`); that costs a millisecond by itself.
`-DKEEP=200` leaves 200 KB of the fast memory to the recogniser. The usual value is what is left beside a finished app: 74 KB on the S3, 168 KB on the P4.

## Is it always right?

Seven runs of five recordings say little about mistakes that are rare. Four more builds look for them, and a new inner loop passes all of them on the board
before it goes in, the test with random numbers with more of the core's voltage ([see below](#the-s3s-core-voltage)):

- `-DRUNS=150` runs every recording so often. The chip counts how many runs gave something else than the first one, and `bench.py show` does so, too.
- `-DWRITES=1`: meanwhile another task writes into the flash all the time (the partition `nvs`). A finished app does so now and then for its settings, and the
  chip stops both cores and their cache for that, wherever they are.
- `-DLENGTHS=1`: a recording of every length from 0.2 to 10.3 s, in steps of 10 ms, against the scores that the plain C code gives on a computer.
  `python3 bench.py lengths` works those out first; that is nine minutes for one core, or less if there are more.
- `-DSOAK=60`: layers with random numbers on both cores, a minute for each line, compared with the plain C code (`-DWIDTH=96` for 96 channels instead of 256). Sound and results lie in the PSRAM, so the
  cores stop for it and go on again all the time. The S3 does it at three voltages of the core.

An option stays with a build folder until it is set to nothing (`-DSOAK=`).

## The S3's core voltage

ESP-IDF sets the voltage of the S3's core at 240 MHz for every chip by itself, from what the factory measured, in steps of about 0.02 V. For this engine that
is too low now and then: a layer comes out with a wrong number. `-DSOAK=60` on an ES3C28P (chip revision 0.2):

| layers with a wrong number | as ESP-IDF sets it | one step more | two steps more |
|---|---|---|---|
| depthwise and 1x1 in one pass | 0 of 32,821 | 0 of 32,821 | 0 of 32,821 |
| depthwise by itself | **224** of 74,381 | **14** of 74,707 | not measured |
| depthwise with a ReLU | **16** of 74,037 | 0 of 74,143 | not measured |
| 1x1 by itself | 0 of 36,571 | 0 of 36,571 | not measured |
| in one pass, 640 outputs | 0 of 13,742 | 0 of 13,742 | not measured |
| 1x1, 640 inputs | 0 of 10,001 | 0 of 10,001 | not measured |

Our networks run all their depthwise layers in the one pass with the 1x1 behind them. But that is not always right either at ESP-IDF's voltage: a second test had
1 of 32,820. How often it happens changes from run to run and with the loops: the engine before this one had 451 mistakes with a ReLU and none by itself, and at
two steps none at all in any line. The last lines at two steps are missing because the program that wrote the log stopped too early. In the second test the board
was gone from the USB after the first voltage, and came back only when it had been without power for some minutes. We do not know why.

The test is harder than real use: with real recordings 750 of 750 results were right at ESP-IDF's voltage (`-DRUNS=150`, `logs/s3-many.log`).

One step is not enough for every loop, so we advise two: `voltage_steps: 2` in the finished app, `-DVOLTAGE=2` in the benchmark. It never gets more than the
1.3 V where ESP-IDF stops, too (`mmrt_s3_voltage()`). Whoever says nothing gets the voltage that ESP-IDF sets. The core's power goes up by about 7 % with two
steps; that is computed, not measured. All this is known from one board. If the soak test finds something on yours at two steps, please
[tell us](https://github.com/laris-co/thai-stt-esp32/issues).

## Read it

- **features left**: levelling out the sound features. Most of them were ready before the recording ended, as in real use.
- **network**: from the features to the scores of 513 pieces of words, 12.5 times for every second of sound.
- **search**: the likeliest text, with the language model.
- **same result**: all scores and the text are the same as in the other log, bit for bit. Compare a chip only with itself: the features are computed
  in floating point, and the last bit may differ between chips and PCs.

One text on a chip that does nothing else repeats within a millisecond. In a finished app a screen, a microphone and a network run beside the recogniser.

## The logs

`logs/` holds what real boards said. `*-now.log` are the numbers at the top, `*-start*.log` those in brackets (commit 383883d, 27 December 2026).
`*-engine.log` are today's engine with the network of that day: every score is the same bit for bit.
`s3-soak.log` is the table of the core's voltage, `s3-many.log` has 150 runs of every recording.
