# Thai speech to text on a small board

Speak Thai, read it on the board. The whole recogniser runs on an ESP32: no server, no internet, no account. Any words, not just a list of commands.

[ภาษาไทย](README.th.md)

| ![The words appear while somebody speaks](docs/listening.png) | ![The finished text](docs/text.png) |
|---|---|
| while you speak | about a second after the last word |

| Board | Chip | Computing time | Text is final |
|---|---|---|---|
| [Freenove/LCDWiki ES3C28P](es3c28p/): 2.8" touch screen, microphone, loudspeaker | ESP32-S3, 16 MB flash, 8 MB PSRAM | 5 s of speech in 0.14 s | 0.9 s after the last word, now and then 2 s |
| [ESP32-P4-EYE](p4-eye/): 1.5" screen, knob, microphone | ESP32-P4, 16 MB flash, 32 MB PSRAM | 5 s of speech in 0.07 s | 0.9 s after the last word, now and then 1.8 s |

## Try it on your computer first

The same C code as on the board. You need Python 3 and a C compiler:

```bash
git clone https://github.com/laris-co/thai-stt-esp32 && cd thai-stt-esp32
python3 tools/pc.py model/thai-stt.mmrt model/thai-stt.lm test/speech/*.wav      # or your own: 16 kHz, mono, 16 bit, at most 10 s
```

## Put it on a board

**ES3C28P**, with [ESPHome](https://esphome.io) 2026.8 and a USB cable:

```bash
pip install esphome
esphome run es3c28p/thai-stt.yaml
```

**ESP32-P4-EYE**, with [ESP-IDF](https://docs.espressif.com/projects/esp-idf/en/v5.5.4/esp32p4/get-started/) 5.5 and a cable in the USB socket marked *Debug*:

```bash
cd p4-eye
idf.py flash
```

Both write the models along with the app, 10.1 MB. Whatever was on the board before is gone.

A board with a version from before 29 December 2026 needs the cable once more: the language model's file has a new form. An app that comes over the air
does without the old file, makes more mistakes, and says so in its log.

## Use it

It listens by itself: just speak. It stops when you stop. What you say within 3 seconds goes on behind the last text, for as long as you like; or let every new
sentence clear the screen.

A sentence has ended when nobody has spoken for 0.9 s. With `patience: 0.7s` under `thai_stt:` (P4-EYE: `patience` in [main.cpp](p4-eye/main/main.cpp)) its text
is there up to 0.2 s sooner. But then a sentence with a rest in it comes as two texts a little more often: of 340 recordings from daily use 1 more, at `0.6s` 2 more.

| | ES3C28P | P4-EYE |
|---|---|---|
| Speak in a loud room: only what is said meanwhile counts | hold a finger on the screen | hold the knob |
| Close the microphone, open it again | tap the screen | tap the knob |
| Microphone louder, softer | | turn the knob |
| Listen by itself: on, off | three bars, *ฟังเอง* | hold the third button |
| One sentence at a time, or all as one text | three bars, *ทีละประโยค* | second button |
| Strip with CPU and memory: on, off | three bars, *CPU RAM* | first button |
| Turn the screen | three bars, *หมุนจอ* | third button |
| Bell when a text is ready: on, off | three bars, *เสียงติ๊ง* | |

While the microphone is closed, nothing gets in, not even with a finger on the screen. The settings survive a restart.

## Use the text

- **Over the USB cable**: every text comes as a line `text: ...`.
- **Home Assistant**: [es3c28p/home-assistant.yaml](es3c28p/home-assistant.yaml) makes it the state of a sensor.
- **Your own ESPHome device** with an ESP32-S3, 16 MB of flash and 8 MB of octal PSRAM:

  ```yaml
  external_components:
    - source: github://laris-co/thai-stt-esp32
      components: [thai_stt]

  thai_stt:
    id: stt
    model: https://github.com/laris-co/thai-stt-esp32/raw/main/model/thai-stt.mmrt
    language_model: https://github.com/laris-co/thai-stt-esp32/raw/main/model/thai-stt.lm
    on_text:                       # x: the text, seconds: length of the sound, took: seconds of computing
      - logger.log: { format: "%s", args: [x.c_str()] }
  ```

  Give it 16 kHz, 16 bit, mono with `id(stt)->feed(samples, count)`, and use [partitions.csv](partitions.csv): the models lie in partitions of their own.

  `voltage_steps: 2` under `thai_stt:` raises the voltage of the chip's core by about 0.04 V, never above the limit that ESP-IDF sets itself. The recogniser
  works both cores harder than most programs do, and at the usual voltage a layer had a wrong number now and then in a hard test
  ([bench/README.md](bench/README.md#the-s3s-core-voltage)). Without this line the voltage stays as ESP-IDF sets it, and so it does on a chip that the factory
  has not calibrated.
- **Your own ESP-IDF app** with an ESP32-P4: `on_text()` in [p4-eye/main/main.cpp](p4-eye/main/main.cpp).

Sound never leaves the board. The text goes where you send it, and nowhere else. (A *lab* build is the exception: it sends every recording over the USB cable, see
[tools/lab.py](tools/lab.py).)

## How good is it

Measured with the files in `model/`, on recordings that the network has never heard. A letter is a Thai consonant, vowel or mark; spaces do not count.

| Test set | Sentences | Letters wrong per 100 | Without any mistake |
|---|---|---|---|
| [Common Voice](https://commonvoice.mozilla.org) 22, Thai: short, everyday, many microphones | 3000 | 4.6 | 62 % |
| [FLEURS](https://huggingface.co/datasets/google/fleurs), Thai: long, from encyclopedia and news | 943 | 8.1 | 16 % |

In worse conditions, letters wrong per 100 (300 sentences of each set; the noises and rooms are of the kind that the network has trained with):

| | as recorded | in a room with echo | noise 20 dB below the voice | 10 dB | 5 dB | echo and 10 dB |
|---|---|---|---|---|---|---|
| Common Voice | 5.3 | 7.4 | 6.3 | 8.6 | 15.3 | 17.3 |
| FLEURS | 8.2 | 9.7 | 8.6 | 11.0 | 16.0 | 17.7 |

What it is bad at: English words, rare names, two people at once, loud music. Now and then it writes a short word for a noise: for 53 of 510 sounds and pieces of music of 4 s, one after the other. The board leaves out a text
when two things are true at once: the network itself hardly believes it, and the sound does not change the way a spoken word does. It also leaves out texts that are nothing but a
grunt like อืม or โอ้, because that is what most noises become. More in [model/README.md](model/README.md).

## How it works

```
 microphone ─► 80 sound features ─► Citrinet, 8-bit weights     ─► 512 word pieces ─► search with a language model ─► text
   16 kHz        every 10 ms          6.1 million weights            every 80 ms        5 pieces in a row, 3.9 MB
```

- The network is written down in [training/](training/): how to make it again from open data, and how to teach it your voice or your words.
- The engine for the chips' vector units is MMRT from [BabyTalk](https://github.com/tlack/babytalk).
- When a recording begins and ends: [listen.h](components/thai_stt/listen.h). While you speak, the board writes down again and again what is there so far; that is also how it tells speech from noise.
- Tests without a board: [test/emulator.sh](test/emulator.sh) runs the real app in Espressif's emulator, with a finger on its screen; `tools/listen.py` shows on a PC what the board
  would show, and when.
- The same recogniser as a program for Linux on a K230, the chip of the CanMV-K230 boards: [k230/](k230/). So far in an emulator only.
- And for Sipeed's LicheeRV Nano, MaixCAM and MaixCAM2, with the network on their AI units: [sipeed/](sipeed/). In emulators and the makers' simulators only.
- The book about how the recogniser got faster belongs to the state with the tag [`book-2`](https://github.com/laris-co/thai-stt-esp32/tree/book-2).

## Licences

Code: [MIT](LICENSE). Models: [CC BY-SA 4.0](LICENSES/CC-BY-SA-4.0.txt), because of the recordings they learned from. A finished ES3C28P program as a
whole: GPL 3.0, because of ESPHome. All parts and their authors, and what goes along when you hand on a board: [CREDITS.md](CREDITS.md).
