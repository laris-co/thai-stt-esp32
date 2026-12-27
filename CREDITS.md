# Where the parts come from

Checked at the sources on 27 December 2026. This says what the licences ask for as we read them; it is not legal advice.

## In this repository

| Part | From | Licence |
|---|---|---|
| Our own code | this project | MIT, [LICENSE](LICENSE) |
| `components/thai_stt/mmrt/`: the engine that runs the network on the chip (`CMakeLists.txt` is ours) | [tlack/babytalk](https://github.com/tlack/babytalk) by Thomas Lackner, `mmrt/` at 25c9a73. Changed here to make it faster: weights are unpacked faster, layers that follow each other run in one pass and over their own input, the P4 uses both cores and its vector unit in every kind of layer | MIT, [mmrt/LICENSE](components/thai_stt/mmrt/LICENSE) |
| in it, `mmrt_s3.S`: the inner loop of the 1x1 convolution and its rounding | adapted by BabyTalk from [ESP-DL](https://github.com/espressif/esp-dl), Copyright (c) 2021 Espressif Systems (Shanghai) Co., Ltd. | MIT, [text](LICENSES/ESP-DL-MIT.txt) |
| `components/thai_stt/stt_core.c`, `stt_core.h`, `citrinet_tables.h`: the sound features | BabyTalk, `stt/main/`; the first two are changed: the work is cut into pieces, so that most of it is done while somebody still speaks, and the last step (`stt_quantize()`) is ours | MIT, the same as `mmrt/` |
| in `citrinet_tables.h`: the numbers, and 256 English word pieces that nothing here uses | read by BabyTalk out of NVIDIA's `stt_en_citrinet_256_ls` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `training/net.py`: `load_english()`; `training/chip.py`: rounding to 4 bits, the `.mmrt` file | written anew after BabyTalk's `export/` | MIT, the same as `mmrt/` |
| `p4-eye/main/main.cpp`: `display_start()` | after `bsp_display_lcd_init()` in Espressif's [board support package](https://components.espressif.com/components/espressif/esp32_p4_eye) 2.0.3, changed | [Apache 2.0](LICENSES/Apache-2.0.txt) |
| `components/thai_stt/font/SarabunForms-Medium.ttf` | [Sarabun](https://github.com/cadsondemak/Sarabun) by The Sarabun Project Authors, with codes for the forms of the Thai marks and three icons added by `tools/font.py` | SIL Open Font License 1.1, [font/OFL.txt](components/thai_stt/font/OFL.txt) |
| `components/thai_stt/font/breaks.bin`: where Thai words end | learned from the texts of Porjai, Common Voice and FLEURS with the word list of [PyThaiNLP](https://github.com/PyThaiNLP/pythainlp) (`words_th.txt`, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)) | [CC BY-SA 4.0](LICENSES/CC-BY-SA-4.0.txt) |
| `training/pieces/`, `components/thai_stt/pieces.h`: the 512 word pieces | learned from the same texts | CC BY-SA 4.0, like `breaks.bin` |
| `model/thai-stt.mmrt`, `model/thai-stt.lm` | trained here, on the data below | CC BY-SA 4.0, [model/README.md](model/README.md) |
| `test/speech/`: five sentences | [Common Voice](https://commonvoice.mozilla.org) 22, Thai, test set. Please do not try to find out who speaks | CC0 1.0 |

Ideas of others in our code: GPTQ for the rounding (Frantar and others, 2022; to use it here was BabyTalk's idea), Kneser-Ney for the language model (after Chen and Goodman, and
Siivola and others), SpecAugment in the training. The hash in `beam.c` and `lm.py` is the last step of [splitmix64](https://prng.di.unimi.it/splitmix64.c) (Sebastiano Vigna, public domain).

## What the models have learned from

| Data | Used for | Licence |
|---|---|---|
| [Porjai Thai voice dataset (Central)](https://huggingface.co/datasets/CMKL/Porjai-Thai-voice-dataset-central) by Artit Suwanbandit, Burin Naowarat, Orathai Sangpetch and Ekapol Chuangsuwanich, *Thai Dialect Corpus*, Interspeech 2023 (CMKL University, SLSCU) | the network, the language model, `breaks.bin`, the word pieces | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [Common Voice](https://commonvoice.mozilla.org) 22, Thai, by Mozilla and its speakers | the same, and tests | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| [FLEURS](https://huggingface.co/datasets/google/fleurs), Thai, by Google | the same, and tests | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [stt_en_citrinet_256_ls](https://huggingface.co/nvidia/stt_en_citrinet_256_ls) by NVIDIA: the English weights that the training began with. Changed: a new last layer, trained further on Thai, rounded to 16 levels | the network | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [scb-mt-en-th-2020](https://github.com/vistec-AI/dataset-releases/releases/tag/scb-mt-en-th-2020_v1.0) 1.0, the Thai side, by the VISTEC-depa AI Research Institute of Thailand, published by Siam Commercial Bank | the language model | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); its Common Voice sentences CC0. See below |
| [Thai Wikipedia](https://th.wikipedia.org) by its authors ([copy of 1 November 2023](https://huggingface.co/datasets/wikimedia/wikipedia)) | the language model | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and GFDL by Wikipedia's terms of that day; the page of the copy says [3.0](https://creativecommons.org/licenses/by-sa/3.0/) |

`training/fetch.sh` takes some of them from copies on Hugging Face and archive.org. What counts is the licence of the original, not the label of a copy.
Common Voice is CC0, but Mozilla [asks](https://github.com/mozilla/legal-docs/blob/main/en/common_voice_terms.md) people to take it from its own platform only and not to post parts of it elsewhere.

**Not for commercial use, or without a licence.** Whether this touches the finished models is not settled:

- 1 % of scb-mt-en-th-2020 (10,371 of 1,001,752 pairs) are translations of Microsoft's *Research Paraphrase Corpus*. Microsoft's own licence allows it and works made from it
  for non-commercial purposes only.
- Other sounds were mixed into the recordings, so that the network copes with noise and rooms. Pieces of the first two were also clips of their own, in which the network learned to
  write nothing. None of these sounds is in this repository:
  - 500 sounds of [AudioSet](https://research.google.com/audioset/). Google's list and labels are CC BY 4.0; the sounds are from YouTube videos and belong to those who made them.
  - 210 pieces of music from [FMA](https://github.com/mdeff/fma), each under the licence that its artist chose: 193 not for commercial use, and 17 of these not to be changed either;
    16 CC BY; one Sampling Plus.
  - the echoes of 271 real rooms by [Traer and McDermott](https://mcdermottlab.mit.edu/Reverb/IR_Survey.html) (MIT), *PNAS* 2016. Their page names no licence.

Two other recognisers helped with the published network. [Pruksa](https://huggingface.co/geniustree/pruksa) v3 by Genius-Tree Co., Ltd. (CC BY-SA 4.0) chose the sounds in which
nobody speaks. [Pathumma](https://huggingface.co/nectec/Pathumma-stt-th-fastconformer-rnnt-large) (FastConformer, large) by NECTEC
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) wrote the labels of 173 pieces of FLEURS recordings.

## In a finished firmware

Read out of the link maps of our builds of 27 December 2026; other versions may bring other parts.

| Part | ES3C28P | P4-EYE | Licence |
|---|---|---|---|
| [ESPHome](https://esphome.io) 2026.8.1 | yes | | its C++ code GPL 3.0, the rest MIT: [text](LICENSES/ESPHome-GPL-3.0-MIT.txt) |
| ESP-IDF 5.5, esp-dsp 1.8.2 | yes | yes | [Apache 2.0](LICENSES/Apache-2.0.txt) |
| inside ESP-IDF: FreeRTOS, newlib, the TLSF heap, on the ES3C28P also Tensilica's HAL | yes | yes | [MIT](LICENSES/FreeRTOS-MIT.txt), [BSD and similar](LICENSES/newlib-BSD.txt), [BSD](LICENSES/TLSF-BSD-3-Clause.txt), MIT; [Espressif's list](LICENSES/ESP-IDF-third-parties.rst) |
| Espressif's board support package 2.0.3, `esp_lvgl_port`, `button`, `knob` | | yes | [Apache 2.0](LICENSES/Apache-2.0.txt) |
| `esp_ipa` 2.5: a closed library for cameras, which the board support package brings along; this app does not use it | | yes | [Espressif's own "MIT"](LICENSES/esp_ipa-ESPRESSIF-MIT.txt): **only on Espressif's products** |
| [LVGL](https://lvgl.io) 9 | yes | yes | [MIT](LICENSES/LVGL-MIT.txt); its TinyTTF on the P4-EYE [MIT](LICENSES/LVGL-TinyTTF-MIT.txt) |
| in LVGL's font for the small numbers: Montserrat, and icons of Font Awesome 5 | yes | yes | OFL 1.1: [Montserrat](LICENSES/Montserrat-OFL-1.1.txt), [Font Awesome](LICENSES/FontAwesome5-OFL-1.1.txt) |
| from this repository: engine and sound features, Sarabun, `breaks.bin`, the models | yes | yes | see the first table |

So the program for the ES3C28P as a whole is GPL 3.0; the font in it stays under the OFL and the models beside it under CC BY-SA 4.0. The program for the P4-EYE has no GPL part of ESPHome.

[es3c28p/home-assistant.yaml](es3c28p/home-assistant.yaml) also links Espressif's Wi-Fi libraries: Apache 2.0, but without source. Whether the GPL's exception for "System
Libraries" covers them is not settled. That matters only to somebody who hands on such a board.

## When a board with this firmware goes to somebody else

Lending it is something else, but given away or sold makes no difference for these licences. (Before you sell one, read about the data above.) With the board go:

1. **ES3C28P: the source.** Either all of it for exactly this image (this repository, ESPHome and every library in the versions used, how to build and flash it), or a written
   offer of it, valid for at least three years. A link to a repository that the other person cannot open is neither. And the text of the GPL, with a note that it applies.
2. **Both boards: the licence texts**: the folder [LICENSES/](LICENSES/), [mmrt/LICENSE](components/thai_stt/mmrt/LICENSE), [font/OFL.txt](components/thai_stt/font/OFL.txt), and this page.
3. **Both boards: the credit for the models**, see [model/README.md](model/README.md). No lock on the flash that keeps people from using the models as their licence allows.

A build with Wi-Fi also carries your Wi-Fi password: erase the flash, and write the version without Wi-Fi.
