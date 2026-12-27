# The models

| File | What | Size |
|---|---|---|
| `thai-stt.mmrt` | the network: 80 sound features every 10 ms in, one of 512 Thai word pieces (or nothing) every 80 ms out | 6.2 MB |
| `thai-stt.lm` | the language model: how often one word piece follows the last four | 4.3 MB |

- **Network**: Citrinet-256, 9.8 million weights in 16 levels per row (4 bits), computed with 8-bit numbers. It started from NVIDIA's English weights and learned Thai from about 800
  hours of open recordings: Porjai, Common Voice, FLEURS. Format: MMRT, version 2.
- **Language model**: sequences of up to five word pieces, counted in the same recordings' texts, in everyday sentences (scb-mt-en-th-2020) and in Thai Wikipedia.
- They belong together: both use the 512 pieces of `components/thai_stt/pieces.h`. How they were made: [training/](../training/).
- **Licence: [CC BY-SA 4.0](../LICENSES/CC-BY-SA-4.0.txt)**, because of the data they learned from ([CREDITS.md](../CREDITS.md)). You may use them for anything, also commercially; name the
  source, and give your changed models away under the same licence.

## What they cannot do

- English words inside Thai sentences, rare names: they come out as something that sounds like them.
- Punctuation. Spaces are set where words end, not where a writer would set them. Numbers come as words (`ยี่สิบเอ็ด`).
- Several people at once, a voice from the next room, loud music.
- Noises without a voice sometimes become a short word. The network's own scores then say that silence would have been about as likely (`sure` in `components/thai_stt/stt.h`),
  and the sound keeps its colour, as a spoken word does not (`stt_moves()`). When both are true the boards leave the text out (`nobody()` in `listen.h`).
- They learned mostly from sentences read aloud in standard Thai. Children, dialects and mumbling will work less well; how much has not been measured.
