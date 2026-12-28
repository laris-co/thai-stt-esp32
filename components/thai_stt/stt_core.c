// From BabyTalk (github.com/tlack/babytalk), stt/main/ at 25c9a73, changed here. Copyright (c) 2026 Thomas Lackner, MIT: mmrt/LICENSE
#pragma GCC optimize("O2")  // ESPHome builds for size
#include "stt_core.h"

#include <math.h>
#include <string.h>

#include "citrinet_tables.h"
#include "mmrt.h"

#ifdef STT_USE_DSP  // ESP32-S3: esp-dsp's hand-optimized FFT (device build only)
#include "dsps_fft2r.h"
#ifdef __XTENSA__
// The one with floating point instructions only. The S3's own loads the floating point registers with vector instructions (ee.ldf.64.ip); Espressif's
// emulator does not see that they are floating point registers, so they get lost when another task computes in between. Same results, a little slower.
#define FFT dsps_fft2r_fc32_ae32
#else
#define FFT dsps_fft2r_fc32
#endif
#endif

#define PREEMPH 0.97f
#define LOG_GUARD 5.9604644775390625e-08f  // 2^-24
#define HALF_FFT (MEL_N_FFT / 2)
#define WIN_OFF ((MEL_N_FFT - MEL_WIN) / 2)  // torch.stft centres the window in n_fft

int stt_num_frames(int n_samples) { return n_samples / MEL_HOP + 1; }

int stt_final_frames(int n_samples)
{
    int last = n_samples - MEL_WIN + HALF_FFT - WIN_OFF;  // where the last whole window begins to count
    return last < 0 ? 0 : last / MEL_HOP + 1;
}

size_t stt_scratch_floats(void) { return 2 * HALF_FFT + HALF_FFT + 1; }

#ifndef STT_USE_DSP
// In-place iterative radix-2 complex FFT of size n (a power of two); twiddles
// tw[k * tw_step] = exp(-2 pi i k / n).
static void fft(float *re, float *im, int n, const float *tw_re, const float *tw_im, int tw_step)
{
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        int step = (n / len) * tw_step;
        for (int i = 0; i < n; i += len) {
            for (int k = 0; k < len / 2; k++) {
                float wr = tw_re[k * step], wi = tw_im[k * step];
                int a = i + k, b = a + len / 2;
                float xr = re[b] * wr - im[b] * wi;
                float xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] += xr; im[a] += xi;
            }
        }
    }
}
#endif

void stt_frames(const int16_t *pcm, int n, int to, float *out, float *scratch, stt_sums_t *sums)
{
    // 512-point real FFT as a 256-point complex FFT: z[k] = x[2k] + i x[2k+1], then split
    // the even/odd halves apart (standard real-FFT post-processing).
    float *zr = scratch, *zi = scratch + HALF_FFT, *pw = scratch + 2 * HALF_FFT;
    static float tw_re[HALF_FFT], tw_im[HALF_FFT];  // exp(-2 pi i k / 512), k < 256
    static int tw_ready;
    if (!tw_ready) {
        for (int k = 0; k < HALF_FFT; k++) {
            double a = -2.0 * M_PI * k / MEL_N_FFT;
            tw_re[k] = (float)cos(a);
            tw_im[k] = (float)sin(a);
        }
        tw_ready = 1;
    }
    double *sum = sums->sum, *sumsq = sums->sumsq;

    const float s = 1.0f / 32768.0f;
    float frame[MEL_N_FFT] __attribute__((aligned(16)));
#ifdef STT_USE_DSP
    static int dsp_ready;
    if (!dsp_ready) dsp_ready = dsps_fft2r_init_fc32(NULL, HALF_FFT) == 0;
#endif
    for (int t = sums->t; t < to; t++) {
        // Frame t spans padded positions [t*hop, t*hop + n_fft) = samples
        // [t*hop - n_fft/2, ...): zero outside the clip (center=True, constant pad).
        // Only the MEL_WIN window samples in the middle are nonzero.
        int base = t * MEL_HOP - HALF_FFT + WIN_OFF;
        memset(frame, 0, sizeof(frame));
        for (int k = 0; k < MEL_WIN; k++) {
            int i = base + k;
            if (i < 0 || i >= n) continue;
            float x = pcm[i] * s;
            if (i > 0) x -= PREEMPH * (pcm[i - 1] * s);  // pre-emphasis (y[0] = x[0])
            frame[WIN_OFF + k] = x * MEL_WINDOW[k];
        }
#ifdef STT_USE_DSP
        // frame[] already is the interleaved complex z[k] = x[2k] + i x[2k+1]
        FFT(frame, HALF_FFT);
        dsps_bit_rev_fc32(frame, HALF_FFT);
        for (int k = 0; k < HALF_FFT; k++) {
            zr[k] = frame[2 * k];
            zi[k] = frame[2 * k + 1];
        }
#else
        for (int k = 0; k < HALF_FFT; k++) {
            zr[k] = frame[2 * k];
            zi[k] = frame[2 * k + 1];
        }
        fft(zr, zi, HALF_FFT, tw_re, tw_im, 2);
#endif
        for (int k = 0; k <= HALF_FFT; k++) {
            int a = k & (HALF_FFT - 1), b = (HALF_FFT - k) & (HALF_FFT - 1);
            float er = 0.5f * (zr[a] + zr[b]), ei = 0.5f * (zi[a] - zi[b]);   // even part
            float orr = 0.5f * (zi[a] + zi[b]), oi = 0.5f * (zr[b] - zr[a]);  // odd part
            float wr = k < HALF_FFT ? tw_re[k] : -1.0f, wi = k < HALF_FFT ? tw_im[k] : 0.0f;
            float xr = er + wr * orr - wi * oi, xi = ei + wr * oi + wi * orr;
            pw[k] = xr * xr + xi * xi;
        }
        float *o = out + (size_t)t * MEL_N;
        for (int m = 0; m < MEL_N; m++) {
            const mel_row_t *r = &MEL_ROWS[m];
            float acc = 0.0f;
            for (int j = 0; j < r->len; j++) acc += MEL_WEIGHTS[r->off + j] * pw[r->start + j];
            float v = logf(acc + LOG_GUARD);
            o[m] = v;
            sum[m] += v;
            sumsq[m] += (double)v * v;
        }
    }
    if (to > sums->t) sums->t = to;
}

typedef struct { const float *feats; int8_t *q; float scale, mean[MEL_N], std[MEL_N], k[MEL_N]; } level_t;

// Frames t to `to`. The byte is floorf((f - mean) / std * scale + 0.5f). But a division is slow, on the S3 a call into the ROM: so a multiplication, in 1/2048
// steps. Where a byte holds the result, the roundings of both ways (three times 2^-24 of it, twice 2^-17) come to less than 1/20000, whatever std is. So
// they differ only right beside a border between two bytes: what lies within 1/2048 of one, and what fits no byte, gets the division after all.
static void level(void *arg, int t, int to)
{
    const level_t *l = arg;
    const float *f = l->feats + (size_t)t * MEL_N, *mean = l->mean, *std = l->std, *k = l->k;
    int8_t *q = l->q + (size_t)t * MEL_N;
    for (; t < to; t++, f += MEL_N, q += MEL_N) {
        uint8_t again[MEL_N], *a = again;
        for (int m = 0; m < MEL_N; m += 4) {                 // four at a time: a chip waits some cycles for each result
            // 1024: rounds. 2: beside a border the low 11 bits are 0 to 3. That is from 2 steps below it to 2 above, or from 3 to 1 where b is negative,
            // because (int) cuts towards 0. (No overflow: nothing lies sqrt(T) deviations from its mean)
            const float d0 = f[m] - mean[m], d1 = f[m + 1] - mean[m + 1], d2 = f[m + 2] - mean[m + 2], d3 = f[m + 3] - mean[m + 3];
            const float e0 = d0 * k[m] + 1026.0f, e1 = d1 * k[m + 1] + 1026.0f, e2 = d2 * k[m + 2] + 1026.0f, e3 = d3 * k[m + 3] + 1026.0f;
            const int b0 = (int)e0, b1 = (int)e1, b2 = (int)e2, b3 = (int)e3;
#define BYTE(i, b) q[m + i] = b >> 11; if (!(b & 0x7FC) || (unsigned)((b >> 11) + 128) > 255) *a++ = m + i
            BYTE(0, b0); BYTE(1, b1); BYTE(2, b2); BYTE(3, b3);
#undef BYTE
        }
        while (a > again) {
            const int m = *--a;
            const float v = floorf((f[m] - mean[m]) / std[m] * l->scale + 0.5f);
            q[m] = v > 127 ? 127 : v < -128 ? -128 : (int)v;
        }
    }
}

void stt_quantize(const float *feats, const stt_sums_t *sums, int exponent, int8_t *q)
{
    const int T = sums->t;
    const double *sum = sums->sum, *sumsq = sums->sumsq;
    level_t l = {feats, q, ldexpf(1.0f, -exponent)};
    // Per-feature normalization over time, unbiased std + 1e-5.
    for (int m = 0; m < MEL_N; m++) {
        double mu = sum[m] / T, var = (sumsq[m] - sum[m] * mu) / (T > 1 ? T - 1 : 1);
        l.mean[m] = (float)mu;
        l.std[m] = (float)sqrt(var > 0 ? var : 0) + 1e-5f;
        l.k[m] = 2048 * l.scale / l.std[m];
    }
    mmrt_split(level, &l, T);
}

int stt_out_frames(int T)
{
    for (int i = 0; i < 3; i++) T = (T - 1) / 2 + 1;
    return T;
}

int stt_ctc_greedy(const int16_t *logits, int frames, int vocab_n, const char *const *vocab,
                   char *out, size_t cap)
{
    size_t len = 0;
    int prev = -1, glue = 0;
    out[0] = 0;
    for (int t = 0; t < frames; t++) {
        const int16_t *row = logits + (size_t)t * (vocab_n + 1);
        int best = 0;
        for (int c = 1; c <= vocab_n; c++) {
            if (row[c] > row[best]) best = c;
        }
        int emit = best != prev && best != vocab_n;
        prev = best;
        if (!emit) continue;
        const char *tok = vocab[best];
        size_t tl = strlen(tok);
        if (tok[0] == '[' && tok[tl - 1] == ']') continue;  // [PAD], [UNK], ...
        const char *piece = tok;
        int space = len > 0 && !glue;
        if (tl > 2 && tok[0] == '#' && tok[1] == '#') {
            piece = tok + 2;
            space = 0;
        }
        glue = strcmp(tok, "'") == 0;
        if (glue) space = 0;
        size_t pl = strlen(piece);
        if (len + space + pl + 1 > cap) break;
        if (space) out[len++] = ' ';
        memcpy(out + len, piece, pl);
        len += pl;
        out[len] = 0;
    }
    return (int)len;
}
