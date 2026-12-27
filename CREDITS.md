# Where the parts come from

## In this repository

| Part | From | Licence |
|---|---|---|
| Our own code | this project | MIT, [LICENSE](LICENSE) |
| `components/thai_stt/mmrt/`: the engine that runs the network on the chip (`CMakeLists.txt` is ours) | [tlack/babytalk](https://github.com/tlack/babytalk), `mmrt/` at 25c9a73, unchanged | MIT, [mmrt/LICENSE](components/thai_stt/mmrt/LICENSE) |
| `components/thai_stt/stt_core.c`, `stt_core.h`, `citrinet_tables.h`: the sound features | the same, `stt/main/`; the first two are changed: the work is cut into pieces, so that most of it is done while somebody still speaks | MIT, the same |
| `components/thai_stt/font/SarabunForms-Medium.ttf` | [Sarabun](https://github.com/cadsondemak/Sarabun) by The Sarabun Project Authors, with codes for the forms of the Thai marks and three icons added by `tools/font.py` | SIL Open Font License 1.1, [font/OFL.txt](components/thai_stt/font/OFL.txt) |
| `components/thai_stt/font/breaks.bin`: where Thai words end | learned from the texts below with the word list of [PyThaiNLP](https://github.com/PyThaiNLP/pythainlp) (`words_th.txt`, CC0 1.0) | CC BY-SA 4.0 |
| `model/thai-stt.mmrt`, `model/thai-stt.lm` | trained here, on the data below | CC BY-SA 4.0, [model/README.md](model/README.md) |
| `test/speech/`: five sentences | [Common Voice](https://commonvoice.mozilla.org) 22, Thai, test set | CC0 |

## What the models have learned from

| Data | Used for | Licence |
|---|---|---|
| [Porjai Thai voice dataset (Central)](https://huggingface.co/datasets/CMKL/Porjai-Thai-voice-dataset-central) by CMKL University | the network, the language model, `breaks.bin` | CC BY-SA 4.0 |
| [Common Voice](https://commonvoice.mozilla.org) 22, Thai, by Mozilla and its speakers | the same, and tests | CC0 |
| [FLEURS](https://huggingface.co/datasets/google/fleurs), Thai, by Google | the same, and tests | CC BY 4.0 |
| [stt_en_citrinet_256_ls](https://huggingface.co/nvidia/stt_en_citrinet_256_ls) by NVIDIA: the English weights that the training began with | the network | CC BY 4.0 |
| [scb-mt-en-th-2020](https://airesearch.in.th/releases/machine-translation-datasets/) by VISTEC-depa AI Research Institute of Thailand, the Thai side | the language model | CC BY-SA 4.0 |
| [Thai Wikipedia](https://th.wikipedia.org) by its authors ([dump of 1 November 2023](https://huggingface.co/datasets/wikimedia/wikipedia)) | the language model | CC BY-SA 3.0 |

So that the network copes with noise and rooms, other sounds were mixed into the recordings: [AudioSet](https://research.google.com/audioset/) (from videos, the
rights are with their authors), music from [FMA](https://github.com/mdeff/fma) (each track under the licence that its artist chose, some of them not for commercial
use) and the echoes of MIT's *Statistics of natural reverberation*. Nothing of them is in this repository.

## In a finished firmware

- **ES3C28P**: [ESPHome](https://esphome.io) (its C++ code is GPL 3.0, so a finished image as a whole is, too), ESP-IDF and esp-dsp (Apache 2.0), LVGL (MIT).
- **ESP32-P4-EYE**: ESP-IDF, esp-dsp and Espressif's board support package (Apache 2.0), LVGL (MIT).
