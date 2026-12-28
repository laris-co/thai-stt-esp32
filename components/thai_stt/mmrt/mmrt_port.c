#include "mmrt_port.h"

#include <stddef.h>
#include <string.h>

// the reference's output rounding: v * 2^-shift rounded half up, ReLU, saturated to int8
static inline int8_t out8(int32_t acc, int shift, int relu)
{
    int64_t v = shift > 0 ? ((int64_t)acc + ((int64_t)1 << (shift - 1))) >> shift : (int64_t)acc * ((int64_t)1 << -shift);
    if (relu && v < 0) v = 0;
    return v > 127 ? 127 : (v < -128 ? -128 : (int8_t)v);
}

void mmrt_dwconv_port(const int8_t *x, int T_in, int C, const int8_t *w, int K, int stride, int pad,
                      int shift, int relu, int8_t *y, int T_out)
{
    for (int g = 0; g < C / 16; g++) {
        const int8_t *wg = w + (size_t)g * K * 16;
        for (int t = 0; t < T_out; t++) {
            int32_t acc[16] = {0};
            for (int k = 0; k < K; k++) {
                const int ti = t * stride + k - pad;
                if (ti < 0 || ti >= T_in) continue;
                const int8_t *xr = x + (size_t)ti * C + g * 16, *wk = wg + k * 16;
                for (int j = 0; j < 16; j++) acc[j] += xr[j] * wk[j];
            }
            int8_t *yt = y + (size_t)t * C + g * 16;
            for (int j = 0; j < 16; j++) yt[j] = out8(acc[j], shift, relu);
        }
    }
}

void mmrt_dwconv2d_port(const int8_t *x, int H, int W, int C, const int8_t *w, int K, int stride, int pad,
                        int shift, int relu, int8_t *y, int Ho, int Wo)
{
    for (int oy = 0; oy < Ho; oy++) {
        const int iy0 = oy * stride - pad;
        const int ky0 = iy0 < 0 ? -iy0 : 0, ky1 = iy0 + K > H ? H - iy0 : K;
        for (int ox = 0; ox < Wo; ox++) {
            const int ix0 = ox * stride - pad;
            const int kx0 = ix0 < 0 ? -ix0 : 0, kx1 = ix0 + K > W ? W - ix0 : K;
            int8_t *yp = y + ((size_t)oy * Wo + ox) * C;
            for (int g = 0; g < C / 16; g++) {
                const int8_t *wg = w + (size_t)g * K * K * 16;
                int32_t acc[16] = {0};
                for (int ky = ky0; ky < ky1; ky++)
                    for (int kx = kx0; kx < kx1; kx++) {
                        const int8_t *xr = x + ((size_t)(iy0 + ky) * W + ix0 + kx) * C + g * 16;
                        const int8_t *wk = wg + (ky * K + kx) * 16;
                        for (int j = 0; j < 16; j++) acc[j] += xr[j] * wk[j];
                    }
                for (int j = 0; j < 16; j++) yp[g * 16 + j] = out8(acc[j], shift, relu);
            }
        }
    }
}

void mmrt_conv1x1_port(const int8_t *x, int T_in, int C, const int8_t *w, const int32_t *bias, int N,
                       int stride, int shift, int relu, int8_t *y, int T_out)
{
    (void)T_in;
    for (int g = 0; g < N / 16; g++) {
        const int8_t *wg = w + (size_t)g * C * 16;     // this group's 16 x C weights: cached across frames
        for (int t = 0; t < T_out; t++) {
            const int8_t *xt = x + (size_t)t * stride * C;
            int32_t acc[16];
            for (int j = 0; j < 16; j++) acc[j] = bias ? bias[g * 16 + j] : 0;
            const int8_t *wc = wg;
            for (int c = 0; c < C; c++, wc += 16) {
                const int32_t xc = xt[c];
                if (!xc) continue;
                for (int j = 0; j < 16; j++) acc[j] += xc * wc[j];
            }
            int8_t *yt = y + (size_t)t * N + g * 16;
            for (int j = 0; j < 16; j++) yt[j] = out8(acc[j], shift, relu);
        }
    }
}

#ifdef MMRT_P4
static int cb4_p4_ok(void);
void mmrt_p4_cb4_rows(int8_t *dst, const uint8_t *idx, const int8_t *levels, int C);

// the P4's vector decoder (mmrt_p4.S): the table transposed to [level][lane] first. Its 64-bit
// loads need the index rows 8-byte aligned (unaligned, they silently read the wrong bytes):
// otherwise they're copied, 64 rows at a time.
static void cb4_group_p4(int8_t *dst, const uint8_t *src, int C)
{
    int8_t levels[256] __attribute__((aligned(16)));
    for (int k = 0; k < 16; k++)
        for (int i = 0; i < 16; i++) levels[k * 16 + i] = (int8_t)src[i * 16 + k];
    const uint8_t *idx = src + 256;
    if (!((uintptr_t)idx & 7)) {
        mmrt_p4_cb4_rows(dst, idx, levels, C);
        return;
    }
    uint8_t rows[64 * 8] __attribute__((aligned(16)));
    for (int c = 0; c < C; c += 64) {
        const int n = C - c < 64 ? C - c : 64;
        memcpy(rows, idx + (size_t)c * 8, (size_t)n * 8);
        mmrt_p4_cb4_rows(dst + (size_t)c * 16, rows, levels, n);
    }
}
#endif

void mmrt_cb4_group_port(int8_t *dst, const uint8_t *src, int C, uint16_t *pt)
{
#ifdef MMRT_P4
    if (C > 0 && !((uintptr_t)dst & 15) && cb4_p4_ok()) {
        cb4_group_p4(dst, src, C);
        return;
    }
#endif
    const uint8_t *idx = src + 256;
    if (!pt || C < 1024) {            // look each weight up in its lane's table: a row of 16 built
        uint8_t tab[256];             // in registers, stored as four words (tables cost more than
        memcpy(tab, src, 256);        // they save below ~1024 inputs: measured on the P4)
        for (int c = 0; c < C; c++, idx += 8, dst += 16) {
            uint32_t row[4];
            for (int q = 0; q < 4; q++) {
                const uint8_t b0 = idx[2 * q], b1 = idx[2 * q + 1];
                const uint8_t *t = tab + q * 64;   // lanes 4q .. 4q + 3
                row[q] = (uint32_t)t[b0 & 15] | (uint32_t)t[16 + (b0 >> 4)] << 8
                         | (uint32_t)t[32 + (b1 & 15)] << 16 | (uint32_t)t[48 + (b1 >> 4)] << 24;
            }
            memcpy(dst, row, 16);
        }
        return;
    }
    for (int j = 0; j < 8; j++) {     // lanes 2j (low nibble) and 2j + 1 (high): every index byte
        const uint8_t *lo = src + (2 * j) * 16, *hi = src + (2 * j + 1) * 16;
        uint16_t *t = pt + j * 256;
        for (int h = 0; h < 16; h++)
            for (int l = 0; l < 16; l++) t[h * 16 + l] = (uint16_t)(lo[l] | (hi[h] << 8));
    }
    for (int c = 0; c < C; c++, idx += 8, dst += 16) {
        uint8_t pair[16];
        for (int j = 0; j < 8; j++) {
            const uint16_t v = pt[j * 256 + idx[j]];
            pair[2 * j] = (uint8_t)v;
            pair[2 * j + 1] = (uint8_t)(v >> 8);
        }
        memcpy(dst, pair, 16);
    }
}

void mmrt_repack_nc(int8_t *w_nc, const int8_t *w, int C, int N)
{
    for (int g = 0; g < N / 16; g++)
        for (int c = 0; c < C; c++) {
            const int8_t *src = w + ((size_t)g * C + c) * 16;
            for (int j = 0; j < 16; j++) w_nc[(size_t)(g * 16 + j) * C + c] = src[j];
        }
}

// frames [t0, t1) in tiles of TILE_T: each output's row of weights meets a tile's frames while
// both are in cache (TILE_T x C: 12 KB at C 256), so the weights (in PSRAM) are read once per tile
// and the frames (in PSRAM too, once a long clip outgrows internal RAM) once per tile -- rather
// than every frame once per output (8 s of speech took 30 s that way)
#define TILE_T 48
static void conv1x1_nc_frames(const int8_t *x, int C, const int8_t *w_nc, const int32_t *bias, int N,
                              int stride, int shift, int relu, int8_t *y, int t0, int t1)
{
    for (int tb = t0; tb < t1; tb += TILE_T) {
        const int te = tb + TILE_T < t1 ? tb + TILE_T : t1;
        for (int n = 0; n < N; n++) {
            const int8_t *wn = w_nc + (size_t)n * C;
            const int32_t b = bias ? bias[n] : 0;
            for (int t = tb; t < te; t++)
                y[(size_t)t * N + n] = out8(mmrt_dot_s8(x + (size_t)t * stride * C, wn, C / 16) + b, shift, relu);
        }
    }
}

#ifdef MMRT_P4
// ---- both cores: core 0 takes the first half of the frames, the caller the second; each writes its own rows of the output, so the result is the same as one
// core's
#include "mmrt_two.h"

typedef void (*part_fn)(void *arg, int t0, int t1);
typedef struct {
    part_fn fn;
    void *arg;
    int T;
} split_t;

static void split_part(void *arg, int part)
{
    const split_t *s = (const split_t *)arg;
    s->fn(s->arg, part ? s->T / 2 : 0, part ? s->T : s->T / 2);
}

// fn over frames [0, T): half on each core (one after the other on this one if the helper can't start; all at once if T < 2)
static void split_frames(part_fn fn, void *arg, int T)
{
    split_t s = {fn, arg, T};
    if (T < 2) {
        fn(arg, 0, T);
    } else if (xPortGetCoreID() == 0 || !helper_there()) {
        split_part(&s, 0);
        split_part(&s, 1);
    } else {
        together(split_part, &s);
    }
}

typedef struct {
    const int8_t *x, *w_nc;
    const int32_t *bias;
    int8_t *y;
    int C, N, stride, shift, relu;
} c1_job_t;

static void c1_part(void *arg, int t0, int t1)
{
    const c1_job_t *j = (const c1_job_t *)arg;
    conv1x1_nc_frames(j->x, j->C, j->w_nc, j->bias, j->N, j->stride, j->shift, j->relu, j->y, t0, t1);
}
#endif

void mmrt_conv1x1_nc(const int8_t *x, int C, const int8_t *w_nc, const int32_t *bias, int N,
                     int stride, int shift, int relu, int8_t *y, int T_out)
{
#ifdef MMRT_P4
    c1_job_t j = {x, w_nc, bias, y, C, N, stride, shift, relu};
    split_frames(c1_part, &j, T_out);
#else
    conv1x1_nc_frames(x, C, w_nc, bias, N, stride, shift, relu, y, 0, T_out);
#endif
}

#ifndef MMRT_P4  // the P4's is esp.vmulas.s8.xacc (mmrt_p4.S)
int32_t mmrt_dot_s8(const int8_t *a, const int8_t *b, int n16)
{
    int32_t acc = 0;
    for (int i = 0; i < 16 * n16; i++) acc += a[i] * b[i];
    return acc;
}
#endif

#ifdef MMRT_P4
// ---- the depthwise conv on the P4's vector unit (mmrt_p4.S), checked against the portable
// kernel once before its first use
#include <stdio.h>
#include <string.h>

typedef struct {
    int nk, C, groups, K16, shift, frames, x_step;
    uint32_t floor;
    int32_t round[16];
    uint8_t half[16];
} __attribute__((aligned(16))) mmrt_p4_dw_t;
typedef void (*mmrt_p4_dw_fn)(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_p4_dw_t *a);
void mmrt_p4_dw_odd(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_p4_dw_t *a);
void mmrt_p4_dw_even(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_p4_dw_t *a);
#define DW_TAPS 41                                   // the most that they take
#define DW_K(X) X(5) X(7) X(9) X(11) X(13) X(15) X(17) X(19) X(21) X(23) X(25) X(27) X(29) X(31) X(33) X(35) X(37) X(39) X(41)
#define ONE(K) void mmrt_p4_dw_##K(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_p4_dw_t *a);
DW_K(ONE)
#undef ONE
#define ONE(K) mmrt_p4_dw_##K,
static const mmrt_p4_dw_fn s_dw_k[] = {DW_K(ONE)};   // faster ones for so many taps, without relu, shift 0..8
#undef ONE
#define FLOOR(relu) ((relu) ? 0 : 0x80808080u)       // the least that comes out, in four lanes

// the rounding term 2^(shift - 1) as a product of two int8s, rnd_a[i] * rnd_b[0] (shift 1..13)
static void rnd_factors(int8_t rnd_a[16], int8_t rnd_b[16], int shift)
{
    memset(rnd_a, 0, 16);
    memset(rnd_b, 0, 16);
    if (shift <= 0) return;
    const int r = 1 << (shift - 1), A = r < 64 ? r : 64;
    memset(rnd_a, A, 16);
    rnd_b[0] = (int8_t)(r / A);
}

typedef struct {
    const int8_t *x, *w;
    int8_t *y;
    int T_in, C, K, stride, pad, shift, relu;
} dw_job_t;

// frames [t0, t1) into rows from y on: those near the clip's ends one by one, as they have fewer taps, the others together
static void dw_rows(const dw_job_t *j, int8_t *y, int t0, int t1, int core)
{
    const int C = j->C, K = j->K;
    const mmrt_p4_dw_fn fast = K >= 5 && K % 2 && !j->relu && j->shift <= 8 ? s_dw_k[(K - 5) / 2] : NULL;
    mmrt_p4_dw_t a = {0, C, C / 16, K * 16, j->shift, 1, (j->stride - 1) * C, FLOOR(j->relu), {0}, {0}};
    for (int i = 0; i < 16; i++) a.round[i] = j->shift > 0 ? 1 << (j->shift - 1) : 0;
    for (int i = 0; fast && i < 16; i++) a.half[i] = a.round[i];
    for (int t = t0; t < t1; t += a.frames, y += (size_t)a.frames * C) {
        const int start = t * j->stride - j->pad;        // input frame of tap 0
        const int k0 = start < 0 ? -start : 0, k1 = start + K > j->T_in ? j->T_in - start : K;
        a.nk = k1 - k0;
        a.frames = 1;
        if (a.nk <= 0) {                                 // every tap in the padding
            memset(y, out8(0, j->shift, j->relu), (size_t)C);
            continue;
        }
        if (a.nk == K) {
            const int whole = (j->T_in - K - start) / j->stride + 1;   // so many more have all their taps
            a.frames = whole < t1 - t ? whole : t1 - t;
        }
        if (!fast || a.nk < K) {
            (a.nk & 1 ? mmrt_p4_dw_odd : mmrt_p4_dw_even)(y, j->x + (size_t)(start + k0) * C, j->w + k0 * 16, &a);
            continue;
        }
        // With 256 channels all rows of one group lie in the same bank of the first-level cache. So the other core begins in the middle, two banks on
        const int8_t *in = j->x + (size_t)start * C;
        const int all = a.groups, first = core ? C / 128 * 4 : 0;
        if (first) {
            a.groups = all - first;
            fast(y + first * 16, in + first * 16, j->w + first * K * 16, &a);
            a.groups = first;
        }
        fast(y, in, j->w, &a);
        a.groups = all;
    }
}

static void dw_frames(void *arg, int t0, int t1)
{
    const dw_job_t *j = (const dw_job_t *)arg;
    dw_rows(j, j->y + (size_t)t0 * j->C, t0, t1, t0 > 0);
}

static void dw_p4(const int8_t *x, int T_in, int C, const int8_t *w, int K, int stride, int pad, int shift,
                  int relu, int8_t *y, int T_out)
{
    dw_job_t j = {x, w, y, T_in, C, K, stride, pad, shift, relu};
    split_frames(dw_frames, &j, T_out);
}

// 1: the P4 kernel matched the portable one bit for bit on a test layer; 0: it didn't (never used)
static int s_dw_p4_ok = -1;

static int dw_p4_check(void)
{
    enum { C = 144, T = 60, KMAX = DW_TAPS };
    static int8_t x[T * C] __attribute__((aligned(16))), w[C * KMAX] __attribute__((aligned(16))),
        y1[T * C] __attribute__((aligned(16))), y2[T * C] __attribute__((aligned(16)));
    uint32_t r = 12345;
    for (int trial = 0; trial < 4 * KMAX; trial++) {
        for (int i = 0; i < T * C; i++) x[i] = (int8_t)((r = r * 1103515245 + 12345) >> 16);
        for (int i = 0; i < C * KMAX; i++) w[i] = (int8_t)((r = r * 1103515245 + 12345) >> 16);
        const int fast = trial >= 2 * KMAX;              // half of them as the networks have them
        const int K = 1 + trial % KMAX, stride = 1 + trial / (fast ? KMAX : 1) % 2, pad = (K - 1) / 2, shift = trial % (fast ? 9 : 14),
                  relu = fast ? 0 : trial & 1, Ty = (T + 2 * pad - K) / stride + 1;
        mmrt_dwconv_port(x, T, C, w, K, stride, pad, shift, relu, y1, Ty);
        dw_p4(x, T, C, w, K, stride, pad, shift, relu, y2, Ty);
        if (memcmp(y1, y2, (size_t)Ty * C)) {
            printf("mmrt: the P4 depthwise kernel differs from the portable one (K %d shift %d): not used\n", K, shift);
            return 0;
        }
    }
    return 1;
}

// the vector dot product against C's, lengths 1..24 x 16, once before the first row-dot layer
int mmrt_dot_p4_check(void)
{
    static int8_t a[24 * 16] __attribute__((aligned(16))), b[24 * 16] __attribute__((aligned(16)));
    uint32_t r = 777;
    for (int i = 0; i < 24 * 16; i++) {
        a[i] = (int8_t)((r = r * 1103515245 + 12345) >> 16);
        b[i] = (int8_t)((r = r * 1103515245 + 12345) >> 16);
    }
    for (int n16 = 1; n16 <= 24; n16++) {
        int32_t want = 0;
        for (int i = 0; i < 16 * n16; i++) want += a[i] * b[i];
        const int32_t got = mmrt_dot_s8(a, b, n16);
        if (got != want) {
            printf("mmrt: the P4 dot product differs (%d x 16: %ld, not %ld): row dots not used\n", n16, (long)got, (long)want);
            return 0;
        }
    }
    return 1;
}

int mmrt_dwconv_p4(const int8_t *x, int T_in, int C, const int8_t *w, int K, int stride, int pad, int shift,
                   int relu, int8_t *y, int T_out)
{
    if (s_dw_p4_ok < 0) s_dw_p4_ok = dw_p4_check();
    if (!s_dw_p4_ok || shift < 0 || shift > 13 || K > DW_TAPS || C % 16 || ((uintptr_t)x | (uintptr_t)w | (uintptr_t)y) & 15)
        return -1;
    dw_p4(x, T_in, C, w, K, stride, pad, shift, relu, y, T_out);
    return 0;
}
#endif

#ifdef MMRT_P4
// ---- the 2-D depthwise conv: one vector-kernel call per output pixel, taps clipped to the image,
// output rows split across both cores
typedef struct {
    int nky, nkx, C, xrow, wrow, groups, KK16, shift, relu, pad_[3];
    int8_t rnd_a[16], rnd_b[16];
} __attribute__((aligned(16))) mmrt_p4_dw2d_t;
void mmrt_p4_dw2d_px(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_p4_dw2d_t *a);

typedef struct {
    const int8_t *x, *w;
    int8_t *y;
    int H, W, C, K, stride, pad, shift, relu, Ho, Wo;
} dw2d_job_t;

static void dw2d_rows(void *arg, int b, int e)
{
    const dw2d_job_t *j = (const dw2d_job_t *)arg;
    mmrt_p4_dw2d_t a = {0, 0, j->C, j->W * j->C, j->K * 16, j->C / 16, j->K * j->K * 16, j->shift, j->relu,
                        {0, 0, 0}, {0}, {0}};
    rnd_factors(a.rnd_a, a.rnd_b, j->shift);
    for (int oy = b; oy < e; oy++) {
        const int iy0 = oy * j->stride - j->pad;
        const int ky0 = iy0 < 0 ? -iy0 : 0, ky1 = iy0 + j->K > j->H ? j->H - iy0 : j->K;
        a.nky = ky1 - ky0;
        for (int ox = 0; ox < j->Wo; ox++) {
            const int ix0 = ox * j->stride - j->pad;
            const int kx0 = ix0 < 0 ? -ix0 : 0, kx1 = ix0 + j->K > j->W ? j->W - ix0 : j->K;
            int8_t *yp = j->y + ((size_t)oy * j->Wo + ox) * j->C;
            a.nkx = kx1 - kx0;
            if (a.nky <= 0 || a.nkx <= 0) {
                memset(yp, out8(0, j->shift, j->relu), (size_t)j->C);
                continue;
            }
            mmrt_p4_dw2d_px(yp, j->x + ((size_t)(iy0 + ky0) * j->W + ix0 + kx0) * j->C, j->w + (ky0 * j->K + kx0) * 16, &a);
        }
    }
}

static int s_dw2d_p4_ok = -1;

// against the portable kernel on small images: kernel sizes 1..7, strides 1 and 2, every shift
static int dw2d_p4_check(void)
{
    enum { C = 32, H = 9, W = 11, KMAX = 7 };
    static int8_t x[H * W * C] __attribute__((aligned(16))), w[C * KMAX * KMAX] __attribute__((aligned(16))),
        y1[H * W * C] __attribute__((aligned(16))), y2[H * W * C] __attribute__((aligned(16)));
    uint32_t r = 4321;
    for (int trial = 0; trial < 42; trial++) {
        for (int i = 0; i < H * W * C; i++) x[i] = (int8_t)((r = r * 1103515245 + 12345) >> 16);
        for (int i = 0; i < C * KMAX * KMAX; i++) w[i] = (int8_t)((r = r * 1103515245 + 12345) >> 16);
        const int K = 1 + trial % KMAX, stride = 1 + trial % 2, pad = trial % 3 == 2 ? 0 : (K - 1) / 2,
                  shift = trial % 14, relu = trial & 1;
        const int Ho = (H + 2 * pad - K) / stride + 1, Wo = (W + 2 * pad - K) / stride + 1;
        mmrt_dwconv2d_port(x, H, W, C, w, K, stride, pad, shift, relu, y1, Ho, Wo);
        dw2d_job_t j = {x, w, y2, H, W, C, K, stride, pad, shift, relu, Ho, Wo};
        dw2d_rows(&j, 0, Ho);
        if (memcmp(y1, y2, (size_t)Ho * Wo * C)) {
            printf("mmrt: the P4 2-D depthwise kernel differs from the portable one (K %d stride %d shift %d): not used\n",
                   K, stride, shift);
            return 0;
        }
    }
    return 1;
}

int mmrt_dwconv2d_p4(const int8_t *x, int H, int W, int C, const int8_t *w, int K, int stride, int pad,
                     int shift, int relu, int8_t *y, int Ho, int Wo)
{
    if (s_dw2d_p4_ok < 0) s_dw2d_p4_ok = dw2d_p4_check();
    if (!s_dw2d_p4_ok || shift < 0 || shift > 13 || C % 16 || ((uintptr_t)x | (uintptr_t)w | (uintptr_t)y) & 15)
        return -1;
    dw2d_job_t j = {x, w, y, H, W, C, K, stride, pad, shift, relu, Ho, Wo};
    split_frames(dw2d_rows, &j, Ho);
    return 0;
}
#endif

#if defined(MMRT_P4) || defined(MMRT_C1)
// ---- 1x1 convs / matmuls one 16-output group at a time, from the packed [C][16] layout: on the P4 its vector unit (mmrt_p4_c1_group:
// 16 weights times one input per instruction, into accumulator lanes of 32 bits), elsewhere (MMRT_C1: the PC checker) the same
// arithmetic in C.

#ifdef MMRT_P4
typedef struct {
    int T, chunks, y_stride, shift;
    uint32_t floor;
    int x_skip;
    const int32_t *bias;
    int apart;
} mmrt_p4_c1_t;
void mmrt_p4_c1_group(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_p4_c1_t *a);
void mmrt_p4_c1_two(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_p4_c1_t *a);
void mmrt_p4_c1_long(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_p4_c1_t *a);

#include "rom/cache.h"
#include "soc/cache_reg.h"
#include "soc/soc.h"
// The first-level cache fetches the next group's weights by itself, while the cores are busy with this one. One order serves both cores when they are at the
// same group. It takes one at a time: whoever finds it busy goes on without.
static DRAM_ATTR uint32_t s_ordering;
static DRAM_ATTR volatile uint32_t s_ordered;
static inline int cache_is_free(void) { return REG_READ(CACHE_L1_DCACHE_PRELOAD_CTRL_REG) & CACHE_L1_DCACHE_PRELOAD_DONE; }
static inline void ahead(const int8_t *w, size_t n)
{
    if (s_ordered == (uint32_t)w || __atomic_exchange_n(&s_ordering, 1, __ATOMIC_ACQUIRE)) return;
    if (cache_is_free()) {                               // as the ROM's Cache_Start_L1_DCache_Preload, in 50 cycles instead of 230
        REG_WRITE(CACHE_L1_DCACHE_PRELOAD_ADDR_REG, (uint32_t)w & ~63u);
        REG_WRITE(CACHE_L1_DCACHE_PRELOAD_SIZE_REG, (n + 63) & ~63u);
        REG_WRITE(CACHE_L1_DCACHE_PRELOAD_CTRL_REG, CACHE_L1_DCACHE_PRELOAD_ENA);
        s_ordered = (uint32_t)w;
    }
    __atomic_store_n(&s_ordering, 0, __ATOMIC_RELEASE);
}
#else
static inline void ahead(const int8_t *w, size_t n) { (void)w, (void)n; }
#endif

// Which of the two streams has input c's weights: they come in turn, and the P4's loop loads 16 inputs in between, before the weights of input 16, 32, ...
static inline int stream_of(int c) { return (c + c / 16) & 1; }

void mmrt_c1_pack(int8_t *to, const int8_t *rows, int C, const int32_t *bias, int shift)
{
    int8_t *at[2] = {to, to + MMRT_C1_APART(C)};
    if (MMRT_C1_TWO(C)) for (int c = 0; c < C; c++, rows += 16) {
        memcpy(at[stream_of(c)], rows, 16);
        at[stream_of(c)] += 16;
    }
    else memcpy(to, rows, (size_t)C * 16);
    int32_t *b = (int32_t *)(to + MMRT_C1_BIAS(C));
    for (int i = 0; i < 16; i++) b[i] = (bias ? bias[i] : 0) + (shift > 0 ? 1 << (shift - 1) : 0);
}

// one group over T frames: y[t][i] (rows y_stride apart) from x rows C + x_skip apart. two: the weights in two streams
static void c1_group(int8_t *y, const int8_t *x, const int8_t *w, const int32_t *bias, int T, int C,
                     int x_skip, int y_stride, int shift, int relu, int two)
{
#ifdef MMRT_P4
    const mmrt_p4_c1_t a = {T, C / 16, y_stride, shift, FLOOR(relu), x_skip, bias, MMRT_C1_APART(C)};
    (!two ? mmrt_p4_c1_group : C > 256 ? mmrt_p4_c1_long : mmrt_p4_c1_two)(y, x, w, &a);
#else
    for (int t = 0; t < T; t++, x += C + x_skip, y += y_stride)
        for (int i = 0; i < 16; i++) {
            const int8_t *at[2] = {w + i, w + MMRT_C1_APART(C) + i};
            int32_t acc = bias[i];
            for (int c = 0; c < C; c++) {
                const int s = two ? stream_of(c) : 0;
                acc += x[c] * *at[s];
                at[s] += 16;
            }
            y[i] = out8(acc >> shift, 0, relu);
        }
#endif
}

void mmrt_c1_matmul_group(const int8_t *x, int T, int C, const int8_t *w, int shift, int relu, int8_t *y, int y_stride)
{
    int32_t round[16] __attribute__((aligned(16)));
    for (int i = 0; i < 16; i++) round[i] = shift > 0 ? 1 << (shift - 1) : 0;
    c1_group(y, x, w, round, T, C, 0, y_stride, shift, relu, 0);
}

#ifdef MMRT_P4
// ---- the weights come before they are needed
// Most of the layers see 29 frames of a short sound. So a core multiplies each weight by 14 numbers, and then it wants the next one. The cache brings them too
// slowly out of the PSRAM for that: the cores waited for weights up to 40 % of a layer's time. The orders that the cache takes in advance are faster, but
// while it carries them out it serves nobody else. The DMA unit that cameras and displays use (DW-GDMA) brings 420 MB a second into the fast memory, and the
// cores hardly notice.
//
// So all the weights of a run come one after the other, in the order in which the layers use them, into a ring of fast memory: each layer's depthwise weights,
// then its groups. What both cores are through with makes room for what comes next. A layer that fits into the ring as a whole stays there for all of its
// tiles; a bigger one gets its weights again for every tile. A group is never torn apart: one that begins before the ring's end goes on behind it.
#include "esp_cache.h"
#include "esp_heap_caps.h"
#include "esp_private/dw_gdma.h"
#include "hal/dw_gdma_ll.h"

#ifndef RING
#define RING (68 << 10)                                  // the weights of 256 x 256. It takes less if there is not that much in one piece
#endif
#define SPARE_NEAR (40 << 10)                            // and leaves so much of the fast memory to others (as stt.c does)
#define BEHIND ((int)MMRT_C1_GROUP(640))                 // the longest group
#ifndef PIECE
#define PIECE (16 << 10)                                 // so much with one order
#endif
#define LONG (20000 * CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ)   // cycles: 20 ms, a hundred times as long as an order takes

static struct {
    int8_t *near;
    int ring, id, moving;                                // its size, the DMA's channel, and how many bytes that is busy with
    const mmrt_p4_load_t *loads;
    int count;
    int load, group, again;                              // what will be sent next. group -1: the head
    int at, clean;                                       // to where in the ring, and up to where the cache holds nothing of what was there before
    uint32_t sent, came;                                 // places in the stream
    int now, times;                                      // the layer whose turn it is, and how often it gets its weights. 0: it has not begun
    uint32_t begin, through[2];                          // where its weights begin, and what each core needs no more
    int alone;                                           // one core does the whole layer
    int late;                                            // this run does not wait for the DMA any more
    uint32_t busy;
} s_in;

static inline int all_of(const mmrt_p4_load_t *l) { return l->head + l->groups * l->group; }
static inline int dma_done(void) { return dw_gdma_ll_channel_get_intr_status(DW_GDMA_LL_GET_HW(0), s_in.id) & DW_GDMA_LL_CHANNEL_EVENT_DMA_TFR_DONE; }

static int ring_there(void)
{
    static int tried;
    if (tried) return s_in.near != NULL;
    tried = 1;
    const dw_gdma_channel_static_config_t end = {.block_transfer_type = DW_GDMA_BLOCK_TRANSFER_CONTIGUOUS, .role = DW_GDMA_ROLE_MEM, .num_outstanding_requests = 4};
    const dw_gdma_channel_alloc_config_t cfg = {.src = end, .dst = end, .flow_controller = DW_GDMA_FLOW_CTRL_SELF, .chan_priority = 0};
    const dw_gdma_channel_dynamic_config_t how = {.width = DW_GDMA_TRANS_WIDTH_64, .burst_mode = DW_GDMA_BURST_MODE_INCREMENT, .burst_items = DW_GDMA_BURST_ITEMS_64, .burst_len = 16};
    dw_gdma_block_transfer_config_t move = {.src = how, .dst = how, .size = 8};
    dw_gdma_channel_handle_t ch;
    int8_t *near = NULL;
    for (int n = RING; !near && n >= 2 * BEHIND; n -= 4 << 10)
        if (heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA) >= n + BEHIND + SPARE_NEAR)
            near = (int8_t *)heap_caps_aligned_alloc(128, (s_in.ring = n) + BEHIND, MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA);
    if (!near || dw_gdma_new_channel(&cfg, &ch)) {
        printf("mmrt: no %s for the weights: they come through the cache, which is slower\n", near ? "DMA channel" : "fast memory");
        heap_caps_free(near);
        return 0;
    }
    move.src.addr = SOC_EXTRAM_LOW, move.dst.addr = (uint32_t)near;
    dw_gdma_channel_config_transfer(ch, &move);          // all but the addresses and the size stays like this
    dw_gdma_channel_get_id(ch, &s_in.id);
    esp_cache_msync(near, s_in.ring + BEHIND, ESP_CACHE_MSYNC_FLAG_DIR_C2M | ESP_CACHE_MSYNC_FLAG_INVALIDATE);   // no core writes there from now on
    s_in.near = near;
    return 1;
}

// Looks after the DMA: what has come may be used, and the next groups are ordered if there is room for them
static void feed(void)
{
    if ((s_in.load == s_in.count && !s_in.moving) || __atomic_exchange_n(&s_in.busy, 1, __ATOMIC_ACQUIRE)) return;      // or the other core is at it
    if (s_in.moving && dma_done()) {
        __atomic_store_n(&s_in.came, s_in.sent, __ATOMIC_RELEASE);
        s_in.moving = 0;
    }
    while (!s_in.moving && s_in.load < s_in.count) {
        const mmrt_p4_load_t *l = s_in.loads + s_in.load;
        if (s_in.group == l->groups) {                   // a layer is complete. How often a big one gets its weights is known only when it has begun
            const int big = all_of(l) > s_in.ring;
            if (big && (s_in.load != s_in.now || !s_in.times)) break;
            s_in.group = -1;
            if (big && ++s_in.again < s_in.times) continue;
            s_in.again = 0;
            s_in.load++;
            continue;
        }
        const uint32_t a = __atomic_load_n(&s_in.through[0], __ATOMIC_ACQUIRE), b = __atomic_load_n(&s_in.through[1], __ATOMIC_ACQUIRE);
        const int room = ((int32_t)(a - b) < 0 ? a : b) + s_in.ring - s_in.sent, at = s_in.at;
        const int most = at < s_in.clean ? s_in.clean - at : room;
        int n = 0, g = s_in.group;
        for (; g < l->groups && at + n < s_in.ring; g++) {
            const int more = g < 0 ? l->head : l->group;
            if (n + more > most || (n && n + more > PIECE)) break;
            n += more;
        }
        if (!n && at < s_in.clean) {                     // too little of it for a group
            s_in.clean = 0;
            continue;
        }
        if (!n) break;                                   // no room
        if (at >= s_in.clean) {
            // No core reads there before the DMA has written, so the cache can forget it now. It waits until that is much at once, if the cores make room
            // without what is still to come. (All places are multiples of 64 bytes, a line of the cache)
            const int behind = s_in.ring + BEHIND - at, much = room < behind ? room : behind;
            if (much < s_in.ring / 2 && much < behind && (s_in.load > s_in.now || all_of(l) > s_in.ring)) break;
            esp_cache_msync(s_in.near + at, much, ESP_CACHE_MSYNC_FLAG_DIR_M2C);
            s_in.clean = at + much;
        }
        dw_gdma_dev_t *dma = DW_GDMA_LL_GET_HW(0);
        dw_gdma_ll_channel_clear_intr(dma, s_in.id, UINT32_MAX);
        dw_gdma_ll_channel_set_src_addr(dma, s_in.id, (uint32_t)l->from + (s_in.group < 0 ? 0 : l->head + s_in.group * l->group));
        dw_gdma_ll_channel_set_dst_addr(dma, s_in.id, (uint32_t)(s_in.near + at));
        dw_gdma_ll_channel_set_trans_block_size(dma, s_in.id, n / 8);
        dw_gdma_ll_channel_enable(dma, s_in.id, true);
        s_in.moving = n;
        s_in.sent += n;
        s_in.group = g;
        s_in.at = at + n;
        if (s_in.at >= s_in.ring) s_in.at -= s_in.ring, s_in.clean = 0;
    }
    __atomic_store_n(&s_in.busy, 0, __ATOMIC_RELEASE);
}

static inline int there(uint32_t place) { return (int32_t)(__atomic_load_n(&s_in.came, __ATOMIC_ACQUIRE) - place) >= 0; }

// Waits until the stream has come to this place. 0: it takes far too long, so the rest of the run reads what is not there out of the PSRAM. That has not
// happened, but a board that stands still would be worse
static int came_to(uint32_t place)
{
    const uint32_t since = esp_cpu_get_cycle_count();
    while (!there(place)) {
        if (s_in.late || esp_cpu_get_cycle_count() - since > LONG) {
            if (!s_in.late) printf("mmrt: the weights do not come\n");
            s_in.late = 1;
            return 0;
        }
        feed();
    }
    return 1;
}

static inline void through(int core, uint32_t place)
{
    __atomic_store_n(&s_in.through[core], place, __ATOMIC_RELEASE);
    if (s_in.alone) __atomic_store_n(&s_in.through[!core], place, __ATOMIC_RELEASE);
    feed();
}

void mmrt_p4_begin(const mmrt_p4_load_t *loads, int count)
{
    const uint32_t since = esp_cpu_get_cycle_count();
    s_in.count = 0;
    while (s_in.moving && !dma_done())
        if (esp_cpu_get_cycle_count() - since > LONG) return;                        // it still writes into the ring, or it does nothing any more
    s_in.moving = s_in.load = s_in.again = s_in.now = s_in.times = s_in.late = s_in.at = s_in.clean = 0;
    s_in.group = -1;
    s_in.sent = s_in.came = s_in.begin = s_in.through[0] = s_in.through[1] = 0;
    s_in.loads = loads;
    // Only for a task that stays on core 1: the two halves of a layer wait for each other here, so they have to run at the same time
    if (count && xTaskGetCoreID(NULL) == 1 && helper_there() && ring_there()) s_in.count = count, feed();
}

// A layer begins that takes its T frames in `tiles` rounds on each core. 1: its weights come through the ring
static int layer_begins(const int8_t *w, int T, int tiles)
{
    if (s_in.now >= s_in.count) return 0;
    const mmrt_p4_load_t *l = s_in.loads + s_in.now;
    if (l->from + l->head != w) {                        // not in the order that was said: the rest of this run without
        s_in.count = 0;
        return 0;
    }
    s_in.alone = T < 2;
    s_in.times = all_of(l) > s_in.ring ? tiles : 1;
    feed();
    return 1;
}

static void layer_ends(void)
{
    s_in.begin += all_of(s_in.loads + s_in.now) * s_in.times;
    s_in.now++;
    s_in.times = 0;
    s_in.alone = 1;
    through(0, s_in.begin);
}
#else
static int layer_begins(const int8_t *w, int T, int tiles) { return (void)w, (void)T, (void)tiles, 0; }
static void layer_ends(void) {}
#endif

// One tile's way through a layer's groups
typedef struct {
    const int8_t *w;                                     // the first group in the PSRAM
    int gb, near;                                        // near: they come through the ring
    uint32_t first;                                      // where the first group is in the stream
    int at;                                              // and in the ring
    int last;                                            // nobody needs them after this tile
} groups_t;

static groups_t groups_of(const int8_t *w, int near, int gb, int tile, int tiles)
{
#ifdef MMRT_P4
    if (near) {
        const mmrt_p4_load_t *l = s_in.loads + s_in.now;
        const int again = all_of(l) > s_in.ring;
        const uint32_t first = s_in.begin + (again ? tile * all_of(l) : 0) + l->head;
        return (groups_t){w, gb, 1, first, first % s_in.ring, again || tile + 1 == tiles};
    }
#endif
    return (groups_t){w, gb, 0, 0, 0, 0};
}

#ifdef MMRT_P4
static inline const int8_t *near_group(const groups_t *r, int g)
{
    int at = r->at + g * r->gb;
    while (at >= s_in.ring) at -= s_in.ring;
    return s_in.near + at;
}
#endif

static inline const int8_t *group_at(const groups_t *r, int g)
{
#ifdef MMRT_P4
    if (r->near && came_to(r->first + (g + 1) * r->gb)) return near_group(r, g);
#endif
    return r->w + g * r->gb;
}

static inline void group_done(const groups_t *r, int core, int g)
{
#ifdef MMRT_P4
    if (!r->near) return;
    if (r->last) through(core, r->first + (g + 1) * r->gb);
    else feed();
#endif
}

// The cache may fetch it already
static inline void group_soon(const groups_t *r, int g)
{
#ifdef MMRT_P4
    if (!r->near) ahead(r->w + g * r->gb, r->gb);
    else if (there(r->first + (g + 1) * r->gb)) ahead(near_group(r, g), r->gb);
#endif
}

typedef struct {
    const int8_t *x, *w;
    int8_t *y;
    int C, N, stride, shift, relu, tiles, near;
} c1_conv_t;

// frames [t0, t1), in tiles of 12 KB, all of the same size: a tile's inputs stay in the first-level cache while the groups of weights meet
// them. Weights in the PSRAM that don't fit into the second one meet all the tiles in lots of 128 KB, so that every one of them comes from there once
#define LOT_BYTES (128 << 10)
static void c1_frames(void *arg, int t0, int t1)
{
    const c1_conv_t *j = (const c1_conv_t *)arg;
    const int tiles = j->tiles, groups = j->N / 16, gb = MMRT_C1_GROUP(j->C), lots = j->near ? 1 : (gb * groups + LOT_BYTES - 1) / LOT_BYTES;
    for (int l = 0; l < lots; l++)
        for (int k = 0; k < tiles; k++) {
            const int tb = t0 + (t1 - t0) * k / tiles, n = t0 + (t1 - t0) * (k + 1) / tiles - tb;
            const int first = groups * l / lots, end = groups * (l + 1) / lots;
            const groups_t r = groups_of(j->w, j->near, gb, k, tiles);
            if (n > 1) group_soon(&r, first);
            for (int g = first; g < end; g++) {
                const int8_t *w = group_at(&r, g);
                const int next = g + 1 < end || j->near || k + 1 == tiles ? g + 1 : first;
                if (n > 1 && next < groups) group_soon(&r, next);
                c1_group(j->y + (size_t)tb * j->N + g * 16, j->x + (size_t)tb * j->stride * j->C, w, (const int32_t *)(w + MMRT_C1_BIAS(j->C)), n, j->C,
                         (j->stride - 1) * j->C, j->N, j->shift, j->relu, MMRT_C1_TWO(j->C));
                group_done(&r, t0 > 0, g);
            }
        }
}

// each core's half of the frames takes so many rounds, the same on both
static int rounds(int T, int most) { return (T - T / 2 + most - 1) / most; }

void mmrt_conv1x1_c1(const int8_t *x, int C, const int8_t *w, int N, int stride, int shift, int relu, int8_t *y, int T_out)
{
    c1_conv_t j = {x, w, y, C, N, stride, shift, relu, rounds(T_out, C > 256 ? (TILE_T * 256 + C - 1) / C : TILE_T), 0};
    j.near = layer_begins(w, T_out, j.tiles);
#ifdef MMRT_P4
    split_frames(c1_frames, &j, T_out);
#else
    c1_frames(&j, 0, T_out);
#endif
    if (j.near) layer_ends();
}
#endif

#if defined(MMRT_P4) || defined(MMRT_C1)
// ---- a block's tail: C, and on the P4 its vector unit (mmrt_p4_tail_row)
static void tail_c(const int8_t *a, const int8_t *s, const int8_t *r, int T, int C, int shift, int relu, int8_t *y)
{
    for (int t = 0; t < T; t++)
        for (int c = 0; c < C; c++) {
            const size_t k = (size_t)t * C + c;
            int32_t v = a[k];
            if (s) {
                v = (v * s[c] + (1 << (shift - 1))) >> shift;
                v = v > 127 ? 127 : (v < -128 ? -128 : v);
            }
            if (r) {
                v += r[k];
                v = v > 127 ? 127 : (v < -128 ? -128 : v);
            }
            y[k] = (int8_t)(relu && v < 0 ? 0 : v);
        }
}

#ifdef MMRT_P4
typedef struct {
    int groups, shift, relu, pad_;
    int8_t rnd_a[16], rnd_b[16], ones[16];
} __attribute__((aligned(16))) mmrt_p4_tail_t;
void mmrt_p4_tail_row(int8_t *y, const int8_t *a, const int8_t *s, const int8_t *r, const mmrt_p4_tail_t *t);

typedef struct {
    mmrt_p4_tail_t t;
    const int8_t *a, *s, *r;
    int8_t *y;
    int C;
} tail_job_t;

static void tail_frames(void *arg, int t0, int t1)
{
    const tail_job_t *j = (const tail_job_t *)arg;
    for (int i = t0; i < t1; i++) {
        const size_t off = (size_t)i * j->C;
        mmrt_p4_tail_row(j->y + off, j->a + off, j->s, j->r ? j->r + off : NULL, &j->t);
    }
}

static void tail_p4(const int8_t *a, const int8_t *s, const int8_t *r, int T, int C, int shift, int relu, int8_t *y)
{
    tail_job_t j = {{C / 16, shift, relu, 0, {0}, {0}, {0}}, a, s, r, y, C};
    rnd_factors(j.t.rnd_a, j.t.rnd_b, shift);
    memset(j.t.ones, 1, 16);
    split_frames(tail_frames, &j, T);
}

// the vector tail against C, once: with and without the scale and the residual, every shift
static int tail_p4_ok(void)
{
    static int ok = -1;
    if (ok >= 0) return ok;
    enum { T = 3, C = 48 };
    static int8_t a[T * C] __attribute__((aligned(16))), s[C] __attribute__((aligned(16))),
        r[T * C] __attribute__((aligned(16))), y1[T * C] __attribute__((aligned(16))), y2[T * C] __attribute__((aligned(16)));
    uint32_t q = 31337;
    for (int trial = 0; trial < 52; trial++) {
        for (int i = 0; i < T * C; i++) a[i] = (int8_t)((q = q * 1103515245 + 12345) >> 16);
        for (int i = 0; i < T * C; i++) r[i] = (int8_t)((q = q * 1103515245 + 12345) >> 16);
        for (int i = 0; i < C; i++) s[i] = (int8_t)((q = q * 1103515245 + 12345) >> 16);
        const int shift = 1 + trial % 13, with_s = trial % 4 != 0, with_r = trial % 4 != 1, relu = (trial / 4) & 1;
        tail_c(a, with_s ? s : NULL, with_r ? r : NULL, T, C, shift, relu, y1);
        tail_p4(a, with_s ? s : NULL, with_r ? r : NULL, T, C, shift, relu, y2);
        if (memcmp(y1, y2, sizeof(y1))) {
            printf("mmrt: the P4 tail kernel differs (shift %d, scale %d, residual %d): not used\n", shift, with_s, with_r);
            return ok = 0;
        }
    }
    return ok = 1;
}
#endif

void mmrt_tail_c1(const int8_t *a, const int8_t *s, const int8_t *r, int T, int C, int shift, int relu, int8_t *y)
{
#ifdef MMRT_P4
    if (C % 16 == 0 && shift >= 1 && shift <= 13 && !(((uintptr_t)a | (uintptr_t)s | (uintptr_t)r | (uintptr_t)y) & 15)
        && tail_p4_ok()) {
        tail_p4(a, s, r, T, C, shift, relu, y);
        return;
    }
#endif
    tail_c(a, s, r, T, C, shift, relu, y);
}
#endif

#ifdef MMRT_P4
// the group kernels against the same arithmetic in C, once: 1 chunk of inputs and more, strides, every shift, and sums far over 20 bits
static int s_c1_ok = -1;

int mmrt_p4_matmul_ok(void)
{
    if (s_c1_ok >= 0) return s_c1_ok;
    enum { T = 5, STRIDE = 2, CMAX = 384 };
    static int8_t x[T * STRIDE * CMAX] __attribute__((aligned(16))), w[CMAX * 16] __attribute__((aligned(16))), y[T * 32] __attribute__((aligned(16))),
        group[MMRT_C1_GROUP(CMAX)] __attribute__((aligned(16)));
    static int32_t bias[16] __attribute__((aligned(16)));
    uint32_t r = 4242;
    for (int trial = 0; trial < 50; trial++) {
        const int k = trial % 10, C = k < 7 ? 64 + k * 32 : k < 8 ? 16 : k < 9 ? 240 : 384, shift = trial % 14, relu = trial & 1, stride = 1 + (trial & 2) / 2;
        for (int i = 0; i < T * STRIDE * C; i++) x[i] = trial > 39 ? -128 : (int8_t)((r = r * 1103515245 + 12345) >> 16);
        for (int i = 0; i < C * 16; i++) w[i] = trial > 39 ? 127 : (int8_t)((r = r * 1103515245 + 12345) >> 16) >> trial % 4;
        for (int i = 0; i < 16; i++) bias[i] = (int32_t)((r = r * 1103515245 + 12345) >> 14) - 131072;
        mmrt_c1_pack(group, w, C, bias, 0);
        c1_group(y, x, group, (const int32_t *)(group + MMRT_C1_BIAS(C)), T, C, (stride - 1) * C, 32, shift, relu, MMRT_C1_TWO(C));
        for (int t = 0; t < T; t++)
            for (int i = 0; i < 16; i++) {
                int32_t acc = bias[i];
                for (int c = 0; c < C; c++) acc += x[t * stride * C + c] * w[c * 16 + i];
                const int8_t want = out8(acc >> shift, 0, relu);
                if (y[t * 32 + i] != want) {
                    printf("mmrt: the P4 1x1 kernel differs (%d inputs, shift %d, stride %d: %d, not %d): not used\n", C, shift, stride, y[t * 32 + i], want);
                    return s_c1_ok = 0;
                }
            }
    }
    return s_c1_ok = 1;
}
#endif

#ifdef MMRT_P4
// the vector CB4 decoder against the table lookup, once
static int cb4_p4_ok(void)
{
    static int ok = -1;
    if (ok >= 0) return ok;
    enum { C = 80 };   // more than one 64-row chunk
    static uint8_t buf[256 + C * 8 + 8] __attribute__((aligned(16)));
    static int8_t want[C * 16] __attribute__((aligned(16))), got[C * 16] __attribute__((aligned(16)));
    uint32_t r = 99;
    for (int off = 0; off < 4; off++) {       // the source aligned, and not (0, 1, 3, 5 bytes off)
        const uint8_t *src = buf + (off ? 2 * off - 1 : 0);
        for (int i = 0; i < (int)sizeof(buf); i++) buf[i] = (uint8_t)((r = r * 1103515245 + 12345) >> 16);
        for (int c = 0; c < C; c++)
            for (int j = 0; j < 8; j++) {
                const uint8_t b = src[256 + c * 8 + j];
                want[c * 16 + 2 * j] = (int8_t)src[(2 * j) * 16 + (b & 15)];
                want[c * 16 + 2 * j + 1] = (int8_t)src[(2 * j + 1) * 16 + (b >> 4)];
            }
        cb4_group_p4(got, src, C);
        if (memcmp(want, got, sizeof(want))) {
            printf("mmrt: the P4 int4 decoder differs (source %d bytes off: %d %d %d, not %d %d %d): not used\n",
                   off ? 2 * off - 1 : 0, got[0], got[1], got[2], want[0], want[1], want[2]);
            return ok = 0;
        }
    }
    return ok = 1;
}
#endif

#ifdef MMRT_P4
// ---- the mean over time: sums of 16 channels at a time in the vector unit (mmrt_p4_colsum16), half of the frames on each core
#include "mmrt_ref.h"
void mmrt_p4_colsum16(int32_t *sums, const int8_t *x, int T, int C);

#define MEAN_C 640
typedef struct {
    const int8_t *x;
    int C;
    int32_t (*sums)[MEAN_C];   // one row for each half
} mean_job_t;

static void mean_frames(void *arg, int t0, int t1)
{
    const mean_job_t *j = (const mean_job_t *)arg;
    int32_t *s = j->sums[t0 > 0];
    for (int c = 0; c < j->C; c += 16) mmrt_p4_colsum16(s + c, j->x + (size_t)t0 * j->C + c, t1 - t0, j->C);
}

static void mean_of(int32_t sums[2][MEAN_C], int T, int C, int e_in, int e_out, int8_t *y)
{
    const mmrt_mean_t m = mmrt_mean_of(T, e_in - e_out);
    for (int c = 0; c < C; c++) y[c] = mmrt_mean8(sums[0][c] + sums[1][c], &m);
}

static void mean_p4(const int8_t *x, int T, int C, int e_in, int e_out, int8_t *y)
{
    static int32_t sums[2][MEAN_C] __attribute__((aligned(16)));
    mean_job_t j = {x, C, sums};
    memset(sums, 0, sizeof(sums));
    split_frames(mean_frames, &j, T);
    mean_of(sums, T, C, e_in, e_out, y);
}

static int mean_p4_ok(void)
{
    static int ok = -1;
    if (ok >= 0) return ok;
    enum { T = 37, C = 48 };
    static int8_t x[T * C] __attribute__((aligned(16))), y1[C], y2[C];
    uint32_t q = 2718;
    for (int trial = 0; trial < 24; trial++) {
        for (int i = 0; i < T * C; i++) x[i] = (int8_t)((q = q * 1103515245 + 12345) >> 16) >> trial % 3;
        const int n = 1 + trial * 7 % T, e = trial % 5 - 2;
        mmrt_mean_ref(x, n, C, 0, e, y1);
        mean_p4(x, n, C, 0, e, y2);
        if (memcmp(y1, y2, C)) {
            printf("mmrt: the P4 mean differs (%d frames, exponent %d): not used\n", n, e);
            return ok = 0;
        }
    }
    return ok = 1;
}

int mmrt_mean_p4(const int8_t *x, int T, int C, int e_in, int e_out, int8_t *y)
{
    if (C % 16 || C > MEAN_C || (uintptr_t)x & 15 || !mean_p4_ok()) return -1;
    mean_p4(x, T, C, e_in, e_out, y);
    return 0;
}
#endif

#ifdef MMRT_P4
// ---- layers in one pass, TILE_T frames at a time (as mmrt_s3.c does it): what one layer hands to the next stays in fast memory

#define TILE_C 256
static int8_t *s_tile[2];                                // one for each core
static int32_t s_sums[2][MEAN_C] __attribute__((aligned(16)));

typedef struct {
    dw_job_t dw;                                         // K 0: no depthwise layer before, the 1x1 reads dw.x itself (a block's shortcut)
    const int8_t *w;                                     // the 1x1's groups
    int near, tiles;                                     // 1: they come through the ring
    int N, shift, relu;
    int8_t *y;
    const int8_t *end_a, *end_s;                         // not NULL: the end of a block in the same go, y = relu(a * s + what the 1x1 gives)
    mmrt_p4_tail_t end;
    int sums;                                            // add up every output channel for the mean that follows
    int gap_x, gap_y;                                    // frames: the first half lies so much further up, the second half further down
    int back;                                            // the tiles from the middle to both ends, else from the ends to the middle
} pass_t;

// One layer goes one way, the next one the other way: it begins with what the one before wrote last, and that is still in the cache.
static int s_back;

static void pass_frames(void *arg, int t0, int t1)
{
    const pass_t *j = (const pass_t *)arg;
    const int core = t0 > 0, side = core ? 1 : -1, C = j->dw.C, N = j->N, dw = j->dw.K > 0, x_skip = dw ? 0 : (j->dw.stride - 1) * C;
    const int tiles = j->tiles, down = j->back != core, gb = MMRT_C1_GROUP(C);
    int8_t *tile = s_tile[core];
    dw_job_t d = j->dw;
    d.x += side * j->gap_x * C;
    for (int i = 0; i < tiles; i++) {                    // all of the same size: a last one of a few frames would fetch all the weights for them
        const int k = down ? tiles - 1 - i : i, tb = t0 + (t1 - t0) * k / tiles, n = t0 + (t1 - t0) * (k + 1) / tiles - tb;
        const groups_t r = groups_of(j->w, j->near, gb, i, tiles);
        if (n > 1) group_soon(&r, 0);
        if (dw && r.near) {                              // the depthwise weights come before the groups
            const int head = s_in.loads[s_in.now].head;
            d.w = came_to(r.first) ? s_in.near + (r.first - head) % s_in.ring : r.w - head;
        }
        if (dw) dw_rows(&d, tile, tb, tb + n, core);
        const int8_t *in = dw ? tile : d.x + (size_t)tb * d.stride * C;
        int8_t *y = j->y + (tb + side * j->gap_y) * N, *out = j->end_a ? tile : y;
        for (int g = 0; g < N / 16; g++) {
            const int8_t *w = group_at(&r, g);
            if (g + 1 < N / 16) group_soon(&r, g + 1);
            c1_group(out + g * 16, in, w, (const int32_t *)(w + MMRT_C1_BIAS(C)), n, C, x_skip, N, j->shift, j->relu, MMRT_C1_TWO(C));
            group_done(&r, core, g);
        }
        if (j->end_a)
            for (int t = 0; t < n; t++)
                mmrt_p4_tail_row(y + (size_t)t * N, j->end_a + (size_t)(tb + t) * N, j->end_s, tile + (size_t)t * N, &j->end);
        if (j->sums)
            for (int c = 0; c < N; c += 16) mmrt_p4_colsum16(s_sums[core] + c, y + c, n, N);
    }
}

static void pass(pass_t *j, int T)
{
    j->tiles = rounds(T, TILE_T);
    j->near = layer_begins(j->w, T, j->tiles);
    split_frames(pass_frames, j, T);
    if (j->near) layer_ends();
}

static int pass_fits(const void *x, const void *y, const void *w, int C, int shift)
{
    if (C > TILE_C || C % 16 || shift < 0 || shift > 13 || ((uintptr_t)x | (uintptr_t)y | (uintptr_t)w) & 15) return 0;
    for (int i = 0; i < 2; i++)
        if (!s_tile[i] && !(s_tile[i] = (int8_t *)heap_caps_aligned_alloc(64, TILE_T * TILE_C, MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA))) return 0;
    if (s_dw_p4_ok < 0) s_dw_p4_ok = dw_p4_check();
    return s_dw_p4_ok && mmrt_p4_matmul_ok() && tail_p4_ok() && mean_p4_ok();
}

int mmrt_p4_dw_pw(const int8_t *x, int gap_x, int T_in, int C, const int8_t *dw_w, int K, int stride, int pad, int dw_shift, int dw_relu,
                  const int8_t *w, int N, int shift, int relu, int8_t *y, int gap_y, int T, int sums)
{
    if (!pass_fits(x, y, w, C, shift) || N % 16 || (uintptr_t)dw_w & 15 || K > DW_TAPS || dw_shift < 0 || dw_shift > 13 || (sums && N > MEAN_C)) return 0;
    if (gap_x) {                                         // each half's first frames beyond the gap, to its own side of it
        const int h = T / 2, left = h < pad ? h : pad, right = T - h < pad ? T - h : pad;
        int8_t *at = (int8_t *)x + (size_t)h * C;
        memcpy(at - gap_x * C, at + gap_x * C, (size_t)right * C);
        memcpy(at + (gap_x - left) * C, at - (gap_x + left) * C, (size_t)left * C);
    }
    pass_t j = {.dw = {x, dw_w, NULL, T_in, C, K, stride, pad, dw_shift, dw_relu}, .w = w, .N = N, .shift = shift, .relu = relu, .y = y,
                .sums = sums, .gap_x = gap_x, .gap_y = gap_y, .back = s_back = gap_x ? 1 : gap_y ? 0 : !s_back};
    if (sums) memset(s_sums, 0, sizeof(s_sums));
    pass(&j, T);
    return 1;
}

int mmrt_p4_pw_tail(const int8_t *x, int C, int stride, const int8_t *w, int N, int shift, int relu,
                    const int8_t *a, const int8_t *s, int end_shift, int T, int8_t *y)
{
    if (!pass_fits(x, y, w, C, shift) || N % 16 || N > TILE_C || end_shift < 1 || end_shift > 13 || ((uintptr_t)a | (uintptr_t)s) & 15) return 0;
    pass_t j = {.dw = {.x = x, .C = C, .stride = stride}, .w = w, .N = N, .shift = shift, .relu = relu, .y = y,
                .end_a = a, .end_s = s, .end = {.groups = N / 16, .shift = end_shift, .relu = 1}, .back = s_back = !s_back};
    rnd_factors(j.end.rnd_a, j.end.rnd_b, end_shift);
    memset(j.end.ones, 1, 16);
    pass(&j, T);
    return 1;
}

void mmrt_p4_mean_of_sums(int T, int C, int e_in, int e_out, int8_t *y) { mean_of(s_sums, T, C, e_in, e_out, y); }
#endif

#ifdef MMRT_P4
void mmrt_split(void (*fn)(void *arg, int from, int to), void *arg, int n) { split_frames(fn, arg, n); }
#else
void mmrt_split(void (*fn)(void *arg, int from, int to), void *arg, int n) { fn(arg, 0, n); }
#endif
