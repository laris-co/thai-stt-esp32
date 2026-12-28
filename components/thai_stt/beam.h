// Scores to word pieces with a language model: keeps the best few texts while it listens, instead of only the loudest piece of every 80 ms.
// Plain C, the same file on the chip and on a PC (lm.py).
#pragma once
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BEAMS 24                                                                        // so many texts at a time
#define PICKS 20                                                                        // so many pieces are worth a try in a frame
typedef struct { const uint8_t *file; int order, start, end; } lm_t;                   // made by lm.py: which piece follows which ones, with their probabilities
int lm_open(lm_t *m, const void *file, size_t size);                                  // 0 = ready; the file stays where it is (flash)
float lm_score(const lm_t *m, uint64_t context, int length, int piece);                // log probability of `piece` after the last `length` pieces (10 bits each, newest lowest)

typedef struct beam_s beam_t;
beam_t *beam_new(const lm_t *m, int blank, int frames, float weight, float bonus, void *(*get)(size_t));     // one block of memory; m = NULL: without a language model; weight: not below 0
void beam_step(beam_t *b, const float *logp);                                         // the log probabilities of one frame [blank + 1]
int beam_text(beam_t *b, uint16_t *pieces, int cap, float *own);                      // the best text so far, as pieces; returns how many. own (or NULL): its log probability by the network alone

// The same for the network's scores: int8, in steps of `step`, one frame behind the other, `blank` + 1 of them in every one. beam_hear() finds in every
// frame the pieces worth a try, beam_run() makes the text, frame by frame, as soon as they are ready: so one core can do the first and another the second
typedef struct { float sum; int8_t n, y[PICKS]; int16_t piece[PICKS]; } beam_frame_t;
typedef struct { const int8_t *y; int stride, frames, blank; float step; beam_frame_t *frame; atomic_int ready; } beam_in_t;     // frame: room for all of them; ready: 0
void beam_hear(beam_in_t *in);
// returns how many pieces, -1 = no memory. sure (or NULL): log of how many times likelier the network finds this text than that nobody said anything
int beam_run(const lm_t *m, beam_in_t *in, float weight, float bonus, uint16_t *pieces, int cap, void *(*get)(size_t), void (*put)(void *), float *sure);

#ifdef __cplusplus
}
#endif
