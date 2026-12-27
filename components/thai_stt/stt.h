// Speech in, text out, all on the chip.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define STT_WEIGHT 0.4f       // how much the language model counts, and what every piece gets back for it: between the best for read sentences
#define STT_BONUS 1.6f        // (0.5 and 2.0) and the best for speech as people talk (0.3 and 1.2)

typedef struct {
    char text[768];
    int frames, first, said;                                          // of 80 ms: all, before the first piece of a word, up to the last one (0: nobody spoke)
    int rest_at, rest;                                                // the longest rest between two words in the later part: its first frame, how many
    float sure;                                                       // log of how many times likelier the network finds this text than silence: near 0, nobody said it
    uint32_t crc;                                                     // of the scores, for the tests
    float mel_ms, net_ms, text_ms;
} stt_out_t;

int stt_open(const void *model, size_t size);                         // an .mmrt file in mapped flash or in PSRAM; 0 = ready
int stt_room(int samples);                                            // takes the PSRAM that sounds of up to this length need, once and for all; the bytes, or -1
int stt_lm(const void *file, size_t size);                            // a language model (lm.py), stays where it is; without one the likeliest piece wins
int stt_pcm(const int16_t *pcm, int n, stt_out_t *out);               // 16 kHz mono
void stt_begin(void);                                                 // optional, while a recording grows (after stt_room): a new one begins,
void stt_hear(const int16_t *pcm, int n);                             // and this much of it is there. stt_pcm() then has only the rest to do
float stt_moves(const uint8_t *voice, int pieces);                    // after stt_hear(), before stt_pcm(): how much the sound of the voices in it changes in
                                                                      // 80 ms, dB. voice: for every piece of 20 ms, 0: none. Words mostly 3 to 6, a grunt or a squeak 1.5 to 3
int stt_so_far(const int16_t *pcm, int n, stt_out_t *out, int (*enough)(void));   // in between: the text of what is there. Gives up when enough() says so
int stt_mel(const int16_t *pcm, int n, int8_t **q, float *ms);        // the first half of it: features [T][80] in PSRAM (stt_free them), returns T
int stt_feat(const int8_t *q, int T, stt_out_t *out);                 // the second half, for features from anywhere
void stt_free(void *p);

#ifdef __cplusplus
}
#endif
