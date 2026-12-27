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
