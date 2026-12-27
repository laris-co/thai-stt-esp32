# How fast is it?

The recogniser of the finished boards (`components/thai_stt`, not a copy) on a chip that has nothing else to do. Five recordings run through it seven
times each. A checksum of all scores tells whether a change kept the result the same bit for bit.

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
before it goes in:

- `-DRUNS=150` runs every recording so often. The chip counts how many runs gave something else than the first one, and `bench.py show` does so, too.
- `-DWRITES=1`: meanwhile another task writes into the flash all the time (the partition `nvs`). A finished app does so now and then for its settings, and the
  chip stops both cores and their cache for that, wherever they are.
- `-DLENGTHS=1`: a recording of every length from 0.2 to 10.3 s, in steps of 10 ms, against the scores that the plain C code gives on a computer.
  `python3 bench.py lengths` works those out first; that is nine minutes for one core, or less if there are more.
- `-DSOAK=60`: layers with random numbers on both cores, a minute for each line, compared with the plain C code. Sound and results lie in the PSRAM, so the
  cores stop for it and go on again all the time. The S3 does it at three voltages of the core.

An option stays with a build folder until it is set to nothing (`-DSOAK=`).

## The S3's core voltage

ESP-IDF sets the voltage of the S3's core at 240 MHz for every chip by itself, in steps of about 0.02 V, as low as the factory's calibration allows. For this
engine that is too low now and then: a layer comes out with a wrong number. `-DSOAK=60` on an ES3C28P (chip revision 0.2):

| layers with a wrong number | as ESP-IDF sets it | one step more | two steps more |
|---|---|---|---|
| depthwise and 1x1 in one pass | **1** of 31,736 | 0 of 31,736 | 0 of 31,736 |
| depthwise by itself | **23** of 73,871 | 0 of 73,894 | 0 of 73,894 |
| 1x1 by itself | 0 of 34,595 | 0 of 34,595 | 0 of 34,595 |

The test is harder than real use. With real recordings the version before the [work on speed](https://github.com/laris-co/thai-stt-esp32/issues/17) gave 750 of
750 results right at ESP-IDF's voltage. A loop that was tried on the way, and is not in here, gave 2 of 1,085 wrong.

Two steps more, one of them in reserve, take care of it: `voltage_steps: 2` in the finished app, `-DVOLTAGE=2` in the benchmark. It never gets more than the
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

`logs/` holds what real boards said. `*-start*.log` are from commit 383883d (27 December 2026), before the
[work on speed](https://github.com/laris-co/thai-stt-esp32/issues/17) began.
