// mmrt portable kernels: plain C, bit-exact with the reference ops (mmrt_ref.c), for chips
// without the S3's PIE unit (the ESP32-P4, for one). The reference ops are written to be read:
// the 1x1 conv walks each output's weights with a 16-byte stride for every frame. These use the
// same packed layouts ([C/16][K][16] depthwise, [N/16][C][16] 1x1) the way they're laid out:
// sixteen outputs at a time from contiguous weights, a group's weights reused across every
// frame while they're in cache, and zero inputs (after a ReLU, most of them) skipped.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// as mmrt_dwconv_ref / mmrt_conv1x1_ref; C (depthwise) and N (1x1) multiples of 16
void mmrt_dwconv_port(const int8_t *x, int T_in, int C, const int8_t *w, int K, int stride, int pad,
                      int shift, int relu, int8_t *y, int T_out);
void mmrt_conv1x1_port(const int8_t *x, int T_in, int C, const int8_t *w, const int32_t *bias, int N,
                       int stride, int shift, int relu, int8_t *y, int T_out);
// as mmrt_dwconv2d_ref; C a multiple of 16
void mmrt_dwconv2d_port(const int8_t *x, int H, int W, int C, const int8_t *w, int K, int stride, int pad,
                        int shift, int relu, int8_t *y, int Ho, int Wo);

// One CB4 weight group (mmrt.h: 256-byte table, then C x 8 index bytes) -> [C][16] int8. With
// scratch (MMRT_CB4_SCRATCH bytes, 2-byte aligned) and C >= 1024 it builds per-lane-pair tables
// of every index byte's two weights first, then decodes a pair of weights per lookup.
#define MMRT_CB4_SCRATCH (8 * 256 * 2)
void mmrt_cb4_group_port(int8_t *dst, const uint8_t *src, int C, uint16_t *scratch);

// The 1x1 conv as dot products over rows: the weights repacked [N][C] (each output's C weights
// contiguous), so each output is one dot product of C int8s -- which a vector unit does 16 at a
// time (the ESP32-P4's esp.vmulas.s8.xacc: mmrt_p4.S; plain C elsewhere). x's rows and w_nc must
// be 16-byte aligned; C a multiple of 16.
void mmrt_repack_nc(int8_t *w_nc, const int8_t *w, int C, int N);
void mmrt_conv1x1_nc(const int8_t *x, int C, const int8_t *w_nc, const int32_t *bias, int N,
                     int stride, int shift, int relu, int8_t *y, int T_out);
// sum of a[i] * b[i] for i < 16 * n16 (n16 >= 1; a, b 16-byte aligned)
int32_t mmrt_dot_s8(const int8_t *a, const int8_t *b, int n16);

#ifdef MMRT_P4
// the depthwise conv on the P4's vector unit (bit-exact with mmrt_dwconv_port, which it checks
// itself against before first use): 0, or -1 if it can't take this call (misaligned, shift < 0,
// or it failed its check) -- then use the portable kernel
int mmrt_dwconv_p4(const int8_t *x, int T_in, int C, const int8_t *w, int K, int stride, int pad, int shift,
                   int relu, int8_t *y, int T_out);
// the 2-D depthwise conv on the P4's vector unit (checks itself first, as mmrt_dwconv_p4): 0, or -1
// if it can't take this call -- then use the portable kernel
int mmrt_dwconv2d_p4(const int8_t *x, int H, int W, int C, const int8_t *w, int K, int stride, int pad,
                     int shift, int relu, int8_t *y, int Ho, int Wo);
// the mean over time on the P4's vector unit (as mmrt_mean_ref, which it checks itself against first): 0, or -1 if it can't take this call
int mmrt_mean_p4(const int8_t *x, int T, int C, int e_in, int e_out, int8_t *y);
// 1 if the vector dot product matches C's on a range of lengths (checked once, before use)
int mmrt_dot_p4_check(void);
// 1 if the P4's 1x1 group kernel matches the same arithmetic in C (checked once, before use)
int mmrt_p4_matmul_ok(void);

// A depthwise layer and the 1x1 after it in one pass, some frames at a time, so that what goes from one to the other never leaves fast
// memory. w as mmrt_conv1x1_c1 wants it. sums: adds up every output channel, for mmrt_p4_mean_of_sums. y may be x: then
// one of the two lies with a gap of `pad` frames or more to either side of the middle (mmrt.c, "layers that write over their own
// input"). 1, or 0 if it can't take this call -- then the layers one by one.
int mmrt_p4_dw_pw(const int8_t *x, int gap_x, int T_in, int C, const int8_t *dw_w, int K, int stride, int pad, int dw_shift, int dw_relu,
                  const int8_t *w, int N, int shift, int relu, int8_t *y, int gap_y, int T, int sums);
void mmrt_p4_mean_of_sums(int T, int C, int e_in, int e_out, int8_t *y);
// A block's shortcut and its end in one pass: y = relu(sat8(a * s >> end_shift) + the 1x1 of x)
int mmrt_p4_pw_tail(const int8_t *x, int C, int stride, const int8_t *w, int N, int shift, int relu,
                    const int8_t *a, const int8_t *s, int end_shift, int T, int8_t *y);
// What a 1x1 layer reads, from one place in the PSRAM on (there, and not only in the cache): `head` bytes, the weights of the depthwise layer before it if there
// is one, then its groups of `group` bytes. head: a multiple of 64
typedef struct {
    const int8_t *from;
    int head, group, groups;
} mmrt_p4_load_t;
// At the beginning of a run: what its 1x1 layers will read, in their order. A DMA unit then brings it into the fast memory while the layers before are
// computed. The list stays where it is; 0 of them: every layer reads out of the PSRAM. Before weights are freed: mmrt_p4_begin(NULL, 0)
void mmrt_p4_begin(const mmrt_p4_load_t *loads, int count);
#endif

#if defined(MMRT_P4) || defined(MMRT_C1)
// 1x1 convs / matmuls a 16-output group at a time from the packed [C][16] layout (the P4's vector unit; MMRT_C1 on the PC: the same
// arithmetic in C). x, w and y 16-byte aligned, C a multiple of 16, 0 <= shift <= 13.
// How the group kernels want the weights of a group of 16 outputs. With 64, 96, ... 256 inputs, as nearly every layer has them, and with 384, 512, 640 ...:
// in two streams, the second one from MMRT_C1_APART on (see mmrt_p4_c1_two for why). Else: row after row, [C][16].
#define MMRT_C1_APART(C) ((size_t)(C) * 8 + 128)
#define MMRT_C1_TWO(C) ((C) > 256 ? (C) % 128 == 0 : (C) % 32 == 0 && (C) >= 64)
// The group's bias, 16 int32 with the rounding 2^(shift - 1) already added, lies between the two streams, or behind the rows.
#define MMRT_C1_BIAS(C) (MMRT_C1_TWO(C) ? (size_t)(C) * 8 : (size_t)(C) * 16)
#define MMRT_C1_GROUP(C) (MMRT_C1_TWO(C) ? MMRT_C1_APART(C) + (size_t)(C) * 8 : (size_t)(C) * 16 + 64)
void mmrt_c1_pack(int8_t *to, const int8_t *rows, int C, const int32_t *bias, int shift);   // makes such a group. bias: 16, or NULL
void mmrt_conv1x1_c1(const int8_t *x, int C, const int8_t *w, int N, int stride, int shift, int relu, int8_t *y, int T_out);
void mmrt_c1_matmul_group(const int8_t *x, int T, int C, const int8_t *w, int shift, int relu, int8_t *y, int y_stride);

// A block's tail over T rows of C: m = s ? sat8(round_half_up(a * s >> shift)) : a (s a [C]
// vector, shift >= 1), v = r ? sat8(m + r) : m ([T][C]), y = relu ? max(v, 0) : v. On the P4
// its vector unit when it can (mmrt_p4_tail_row), else C.
void mmrt_tail_c1(const int8_t *a, const int8_t *s, const int8_t *r, int T, int C, int shift, int relu, int8_t *y);
#endif

#ifdef __cplusplus
}
#endif
