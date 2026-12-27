// From BabyTalk (github.com/tlack/babytalk), stt/main/ at 25c9a73, changed here. Copyright (c) 2026 Thomas Lackner, MIT: mmrt/LICENSE
// Portable Citrinet front end + CTC decoder. Plain C, no ESP-IDF: the same file
// builds on the host (stt/host_test) to be checked against the Python pipeline.
#pragma once

#include <stddef.h>
#include <stdint.h>

#define STT_WIN_FRAMES 1600  // static model input: 16 s of 10 ms frames
#define STT_SUB 8            // encoder time downsampling

#ifdef __cplusplus
extern "C" {
#endif

// Frames produced for n samples (centered STFT): n / hop + 1.
int stt_num_frames(int n_samples);

// 16 kHz mono PCM -> log-mel, time-major [T][80], T = stt_num_frames(n). With the
// normalization below it matches NeMo's inference preprocessor (preemph 0.97, centered
// zero-padded STFT, |X|^2, slaney mel, log(x + 2^-24), mean / (unbiased std + 1e-5)).
// scratch: >= stt_scratch_floats() floats.
// In one go or in pieces, while the sound still comes in (ours): s starts as zeros, stt_frames() adds the frames up to `to`, which is not included.
// Of n samples so far, stt_final_frames(n) frames will not change any more. The result is the same bit for bit.
typedef struct { int t; double sum[80], sumsq[80]; } stt_sums_t;
int stt_final_frames(int n_samples);
void stt_frames(const int16_t *pcm, int n, int to, float *out, float *scratch, stt_sums_t *s);
size_t stt_scratch_floats(void);

// The model's input [s->t][80] from these features: normalized over time, in steps of 2^exponent (round half up, saturating). The features and their
// sums stay as they are, so more frames may follow (ours).
void stt_quantize(const float *feats, const stt_sums_t *s, int exponent, int8_t *q);

// Output frames that belong to T valid input frames (three stride-2 convs).
int stt_out_frames(int T);

// Greedy CTC over int16 logits [frames][vocab_n + 1] (blank = vocab_n), WordPiece
// detokenization ("##" continues a word, apostrophes glue to both neighbours).
// Returns the text length written to out (NUL-terminated, truncated to cap).
int stt_ctc_greedy(const int16_t *logits, int frames, int vocab_n, const char *const *vocab,
                   char *out, size_t cap);

#ifdef __cplusplus
}
#endif
