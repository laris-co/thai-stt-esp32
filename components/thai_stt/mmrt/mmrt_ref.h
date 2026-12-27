// mmrt reference ops: portable C, the arithmetic spec of the runtime.
//
// Activations are int8, time-major [T][C]. Every op computes the exact result and rounds
// it half up at the output exponent, then saturates to int8 -- the rational form of what
// ESP-PPQ simulates. The PIE kernels (mmrt_s3.S) must match these bit for bit.
//
// Weight layouts are ESP-DL's (verified against the ONNX floats by export/mmrt_info.py):
//   depthwise: [C/16][K][16]       1x1 conv: [N/16][C][16]
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Largest |accumulator| seen by the conv refs since the last reset (the S3's QACC lanes
// are 20-bit for int8: |acc| >= 2^19 would wrap in hardware).
extern int32_t mmrt_ref_max_acc;

// y[t][c] = sat8(rnd(sum_k x[t*stride + k - pad][c] * w[c][k] >> shift)), zero padding.
void mmrt_dwconv_ref(const int8_t *x, int T_in, int C, const int8_t *w, int K, int stride, int pad,
                     int shift, int relu, int8_t *y, int T_out);

// The 2-D depthwise conv on an image [H*W][C] (pixel (iy, ix) at row iy*W + ix):
// y[oy][ox][c] = sat8(rnd(sum_{ky,kx} x[oy*stride + ky - pad][ox*stride + kx - pad][c] * w[c][ky*K + kx]
// >> shift)), zero padding; weights [C/16][K*K][16].
void mmrt_dwconv2d_ref(const int8_t *x, int H, int W, int C, const int8_t *w, int K, int stride, int pad,
                       int shift, int relu, int8_t *y, int Ho, int Wo);

// Each output pixel's K x K input patch as one row of Cy >= K*K*C: y[o][(ky*K + kx)*C + c],
// zeros for padding and past K*K*C. A 1x1 conv over it is the dense K x K conv.
void mmrt_im2col_ref(const int8_t *x, int H, int W, int C, int K, int stride, int pad, int8_t *y, int Ho, int Wo,
                     int Cy);

// y[t][n] = act(sat8(rnd((sum_c x[t*stride][c] * w[n][c] + bias[n]) >> shift))).
void mmrt_conv1x1_ref(const int8_t *x, int T_in, int C, const int8_t *w, const int32_t *bias, int N,
                      int stride, int shift, int relu, int8_t *y, int T_out);

// y[c] = sat8(rnd(sum_t x[t][c] * 2^(e_in - e_out) / T)).
void mmrt_mean_ref(const int8_t *x, int T, int C, int e_in, int e_out, int8_t *y);

// The same out of a channel's sum, for the kernels that have added it up: one division for all channels of a layer, not one of 64 bits for
// each. T below 4096 and the exponents at most 6 apart (then all of it fits 32 bits), else the long way.
typedef struct {
    int T, k, up;
    int32_t half, den;
    float per;
} mmrt_mean_t;

static inline mmrt_mean_t mmrt_mean_of(int T, int k)  // k = e_in - e_out
{
    mmrt_mean_t m = {T, k, k > 0 ? k + 1 : 1, 0, 0, 0};
    if (T > 0 && T < 4096 && k >= -6 && k <= 6) {
        m.half = k < 0 ? T << -k : T;
        m.den = 2 * m.half;
        m.per = 1.0f / m.den;
    }
    return m;
}

int8_t mmrt_mean8_ref(int64_t sum, int T, int k);

static inline int8_t mmrt_mean8(int32_t sum, const mmrt_mean_t *m)
{
    if (!m->den) return mmrt_mean8_ref(sum, m->T, m->k);
    const int32_t a = sum * (1 << m->up) + m->half;
    int32_t v = (int32_t)((float)a * m->per);          // one too much or too little at the most, and set right
    while (v * m->den > a) v--;
    while (a - v * m->den >= m->den) v++;
    return v > 127 ? 127 : (v < -128 ? -128 : (int8_t)v);
}

// y[i] = lut[x[i] + 128].
void mmrt_lut_ref(const int8_t *x, int n, const int8_t *lut, int8_t *y);

// y[t][c] = sat8(rnd(x[t][c] * s[c] * 2^(e_x + e_s - e_out))).
void mmrt_mul_bcast_ref(const int8_t *x, int T, int C, const int8_t *s, int e_x, int e_s, int e_out, int8_t *y);

// y[i] = sat8(rnd(a[i] * 2^e_a + b[i] * 2^e_b) / 2^e_out).
void mmrt_add_ref(const int8_t *a, const int8_t *b, int n, int e_a, int e_b, int e_out, int8_t *y);

#ifdef __cplusplus
}
#endif
