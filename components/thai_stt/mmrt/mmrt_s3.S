// mmrt PIE (ESP32-S3 SIMD) kernels. Each must match its mmrt_ref.c counterpart bit for
// bit; `ktest` in the stt firmware checks that on random data.
//
// The 1x1-conv inner loop and the QACC rounding sequence are adapted from ESP-DL's
// tie728_s8_conv2d_11c16 / tie728_s8_vector_round_result
// (https://github.com/espressif/esp-dl, MIT License, Copyright (c) 2021 Espressif Systems).

// In the fast memory: out of the flash the two cores get their instructions through one cache, a word of 4 bytes in a cycle for both of them, and these loops need
// one in every cycle. A layer took 15 % longer with both cores in them than with one.
    .section .iram1.mmrt_s3, "ax"
    .align 4

// void mmrt_s3_conv1x1_row(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_s3_c1_t *a)
//
// One output frame of a 1x1 conv: y[0 .. 16*groups) from input row x[0 .. C).
//   x: C int8, 16-byte aligned, C a multiple of 16
//   w: [groups][C][16] int8, 16-byte aligned
//   a: bias_q (QACC-packed biases, 64 bytes per group, or NULL), c16m1 = C/16 - 1,
//      groups, shift (>= 0), relu
// Per group: QACC = bias; QACC[i] += x[c] * w[c][i] (one VSMULAS = 16 MACs);
// y = sat8(round_half_up(QACC >> shift)); relu -> max(y, 0).
    .global mmrt_s3_conv1x1_row
    .type   mmrt_s3_conv1x1_row, @function
mmrt_s3_conv1x1_row:
    entry   a1, 32
    l32i    a6, a5, 0           // bias_q
    l32i    a7, a5, 4           // c16m1
    l32i    a8, a5, 8           // groups
    l32i    a10, a5, 12         // shift
    l32i    a11, a5, 16         // relu
    movi    a12, 0x101          // q7 = 0x01 in every byte (the +1 of the rounding step)
    slli    a13, a12, 16
    or      a12, a12, a13
    ee.movi.32.q q7, a12, 0
    ee.movi.32.q q7, a12, 1
    ee.movi.32.q q7, a12, 2
    ee.movi.32.q q7, a12, 3
    ee.zero.q q6                // relu floor

.Lc1_group:
    mov     a9, a3              // x, again for every group
    ee.zero.qacc
    beqz    a6, .Lc1_nobias
    ee.ld.qacc_l.l.128.ip a6, 16
    ee.ld.qacc_l.h.32.ip  a6, 16
    ee.ld.qacc_h.l.128.ip a6, 16
    ee.ld.qacc_h.h.32.ip  a6, 16
.Lc1_nobias:
    ee.vld.128.ip q0, a9, 16    // x[0..16)
    ee.vld.128.ip q1, a4, 16    // w[0]
    ee.vld.128.ip q2, a4, 16    // w[1]
    loopgtz a7, .Lc1_last
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 0
    ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, 1
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 2
    ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, 3
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 4
    ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, 5
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 6
    ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, 7
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 8
    ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, 9
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 10
    ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, 11
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 12
    ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, 13
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 14
    ee.vsmulas.s8.qacc.ld.incp q0, a9, q2, q0, 15   // next x chunk
    ee.vld.128.ip q2, a4, 16
.Lc1_last:                      // last 16 input channels: no loads past this group's w
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 0
    ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, 1
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 2
    ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, 3
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 4
    ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, 5
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 6
    ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, 7
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 8
    ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, 9
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 10
    ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, 11
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 12
    ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, 13
    ee.vsmulas.s8.qacc q1, q0, 14
    ee.vsmulas.s8.qacc q2, q0, 15

    // round half up: shift by (s-1), add 1 to every lane, shift by 1 (saturating to int8)
    beqz    a10, .Lc1_shift0
    addi    a12, a10, -1
    ee.srcmb.s8.qacc q3, a12, 0
    movi    a12, 1
    ee.movi.32.q q3, a12, 0     // q3[0] = 1
    ee.vsmulas.s8.qacc q7, q3, 0 // QACC[i] += 1 * 1
    ee.srcmb.s8.qacc q3, a12, 0
    j       .Lc1_rounded
.Lc1_shift0:
    ee.srcmb.s8.qacc q3, a10, 0
.Lc1_rounded:
    beqz    a11, .Lc1_store
    ee.vmax.s8 q3, q3, q6
.Lc1_store:
    ee.vst.128.ip q3, a2, 16
    addi    a8, a8, -1
    bnez    a8, .Lc1_group
    retw
    .size   mmrt_s3_conv1x1_row, .-mmrt_s3_conv1x1_row

// void mmrt_s3_c1_beat(int8_t *y, const int8_t *x, const mmrt_s3_c1b_t *a)
//
// The same for frames of 32 * n inputs, n from 1 to 8, about 9 % faster (the rounding is already in the bias, a group's last two multiplications load the first
// weights of the next one, nothing is decided inside, and the end of a group waits for nothing), and out of two streams of weights that lie in two different
// 64 KB blocks of the SRAM, for both cores at the same time.
// In every block only one core can read in one cycle. Here a core changes the block with every load: one cycle this one, one cycle that one. If the cores
// meet in a block, one of them waits a single cycle, and from then on each reads where the other one is not. 16 inputs take 17 loads, their weights and the
// sound (which lies in a third block), so the sound takes the place now of the one stream and now of the other: that way the beat holds.
// With k = (input - 2) mod 32, stream a has the rows with k even below 15 and with k odd from 15 to 30, stream b the others: half of them each.
//   a: bias_q (never NULL; 2^(shift-1) added), groups, shift, floor (0 for relu, else 0x80808080), frames, x_step (bytes from one frame's inputs to the
//      next's), y_step (from the end of one frame's output to the start of the next), stream a, stream b, n - 1
// Reads 32 bytes past stream b and 64 past the bias.
//
// The chip's own loop, which costs nothing, goes over the groups. The inputs lie one after the other without a loop, and with fewer than 256 of them a group
// begins further down. So the loop's begin and end are set by hand: they may lie further apart than the instruction for it allows, but the first one has to be
// a whole word at a multiple of 4. That is why every 32 inputs take instructions of 4 bytes only: 136 bytes.
    .macro C1_14 a b                // 14 of 16 inputs
    ee.vsmulas.s8.qacc.ld.incp q1, \a, q1, q0, 0
    ee.vsmulas.s8.qacc.ld.incp q2, \b, q2, q0, 1
    ee.vsmulas.s8.qacc.ld.incp q1, \a, q1, q0, 2
    ee.vsmulas.s8.qacc.ld.incp q2, \b, q2, q0, 3
    ee.vsmulas.s8.qacc.ld.incp q1, \a, q1, q0, 4
    ee.vsmulas.s8.qacc.ld.incp q2, \b, q2, q0, 5
    ee.vsmulas.s8.qacc.ld.incp q1, \a, q1, q0, 6
    ee.vsmulas.s8.qacc.ld.incp q2, \b, q2, q0, 7
    ee.vsmulas.s8.qacc.ld.incp q1, \a, q1, q0, 8
    ee.vsmulas.s8.qacc.ld.incp q2, \b, q2, q0, 9
    ee.vsmulas.s8.qacc.ld.incp q1, \a, q1, q0, 10
    ee.vsmulas.s8.qacc.ld.incp q2, \b, q2, q0, 11
    ee.vsmulas.s8.qacc.ld.incp q1, \a, q1, q0, 12
    ee.vsmulas.s8.qacc.ld.incp q2, \b, q2, q0, 13
    .endm
    .macro C1_LOAD a                // q2 = [a], a += 16, in 4 bytes: a plain load has 3 (q4 stays as it is)
    ee.vmax.s8.ld.incp q2, \a, q4, q4, q4
    .endm

    .align 4
    .global mmrt_s3_c1_beat
    .type   mmrt_s3_c1_beat, @function
mmrt_s3_c1_beat:
    entry   a1, 32
    l32i    a6, a4, 12          // floor
    l32i    a10, a4, 8          // shift
    l32i    a12, a4, 16         // frames
    l32i    a14, a4, 20         // x_step
    l32i    a15, a4, 24         // y_step
    ee.movi.32.q q6, a6, 0
    ee.movi.32.q q6, a6, 1
    ee.movi.32.q q6, a6, 2
    ee.movi.32.q q6, a6, 3
    l32i    a7, a4, 36          // n - 1
    movi    a8, .Lcb_last
    slli    a5, a7, 7
    slli    a7, a7, 3
    sub     a8, a8, a5
    sub     a8, a8, a7          // where a group of so many inputs begins
    movi    a5, .Lcb_end
    wsr.lbeg a8
    wsr.lend a5
.Lcb_frame:
    l32i    a5, a4, 28          // stream a
    l32i    a11, a4, 32         // stream b
    l32i    a6, a4, 0           // bias_q
    l32i    a7, a4, 4           // groups
    ee.ld.qacc_l.l.128.ip a6, 16
    ee.vld.128.ip q1, a11, 16
    ee.ld.qacc_l.h.32.ip  a6, 16
    mov     a9, a3
    ee.ld.qacc_h.l.128.ip a6, 16
    ee.vld.128.ip q2, a11, 16
    ee.ld.qacc_h.h.32.ip  a6, 16
    ee.vld.128.ip q0, a9, 16
    addi    a7, a7, -1
    wsr.lcount a7
    isync
    jx      a8
    .align 4
    .rept 7
    C1_14 a5, a11
    ee.vsmulas.s8.qacc.ld.incp q1, a5, q1, q0, 14
    ee.vsmulas.s8.qacc.ld.incp q0, a9, q2, q0, 15   // the next 16 inputs
    C1_LOAD a5
    C1_14 a11, a5
    ee.vsmulas.s8.qacc.ld.incp q1, a11, q1, q0, 14
    ee.vsmulas.s8.qacc.ld.incp q0, a9, q2, q0, 15
    C1_LOAD a11
    .endr
.Lcb_last:
    C1_14 a5, a11
    ee.vsmulas.s8.qacc.ld.incp q1, a5, q1, q0, 14
    ee.vsmulas.s8.qacc.ld.incp q0, a9, q2, q0, 15
    C1_LOAD a5
    C1_14 a11, a5
    ee.vsmulas.s8.qacc.ld.incp q1, a11, q1, q0, 14
    ee.vsmulas.s8.qacc.ld.incp q2, a11, q2, q0, 15
    mov     a9, a3
    ee.srcmb.s8.qacc q3, a10, 0
    ee.ld.qacc_l.l.128.ip a6, 16    // the bias of the next group. Two loads into the same half, one after the other, would wait for each other
    ee.vld.128.ip q0, a9, 16
    ee.ld.qacc_l.h.32.ip  a6, 16
    ee.vmax.s8 q3, q3, q6
    ee.ld.qacc_h.l.128.ip a6, 16
    ee.vst.128.ip q3, a2, 16
    ee.ld.qacc_h.h.32.ip  a6, 16
.Lcb_end:
    add     a2, a2, a15
    add     a3, a3, a14
    addi    a12, a12, -1
    bnez    a12, .Lcb_frame
    retw
    .size   mmrt_s3_c1_beat, .-mmrt_s3_c1_beat

// void mmrt_s3_dw_row(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_s3_dw_t *a)
//
// One output frame of a depthwise conv, all channel groups. The C driver clips the
// taps to the clip (zero padding contributes nothing) and passes the first valid ones:
//   x: input row of the first valid tap (+ g*16 per group), rows C bytes apart
//   w: [groups][K][16] weights, pointing at the first valid tap of group 0
//   a: nk (valid taps >= 1), C (row stride), groups, K16 (group stride of w = K*16),
//      shift (>= 0), relu
// Per group: QACC[i] = sum_k x[k][i] * w[k][i] (VMULAS, 16 lanes), rounded as for 1x1.
    .align 4
    .global mmrt_s3_dw_row
    .type   mmrt_s3_dw_row, @function
mmrt_s3_dw_row:
    entry   a1, 32
    l32i    a6, a5, 0           // nk
    l32i    a7, a5, 4           // C (bytes between input rows)
    l32i    a8, a5, 8           // groups
    l32i    a14, a5, 12         // K16
    l32i    a10, a5, 16         // shift
    l32i    a11, a5, 20         // relu
    movi    a12, 0x101
    slli    a13, a12, 16
    or      a12, a12, a13
    ee.movi.32.q q7, a12, 0
    ee.movi.32.q q7, a12, 1
    ee.movi.32.q q7, a12, 2
    ee.movi.32.q q7, a12, 3
    ee.zero.q q6
    addi    a15, a6, -1         // loop count: nk - 1 (the last tap is peeled)

.Ldw_group:
    mov     a9, a3              // x (this group's 16 channels)
    mov     a13, a4             // w (this group)
    ee.zero.qacc
    ee.vld.128.xp q0, a9, a7    // x tap 0
    ee.vld.128.ip q1, a13, 16   // w tap 0
    loopgtz a15, .Ldw_last
    ee.vmulas.s8.qacc.ld.ip q1, a13, 16, q0, q1     // acc += x*w; next w
    ee.vld.128.xp q0, a9, a7                        // next x
.Ldw_last:
    ee.vmulas.s8.qacc q0, q1

    beqz    a10, .Ldw_shift0
    addi    a12, a10, -1
    ee.srcmb.s8.qacc q3, a12, 0
    movi    a12, 1
    ee.movi.32.q q3, a12, 0
    ee.vsmulas.s8.qacc q7, q3, 0
    ee.srcmb.s8.qacc q3, a12, 0
    j       .Ldw_rounded
.Ldw_shift0:
    ee.srcmb.s8.qacc q3, a10, 0
.Ldw_rounded:
    beqz    a11, .Ldw_store
    ee.vmax.s8 q3, q3, q6
.Ldw_store:
    ee.vst.128.ip q3, a2, 16
    addi    a3, a3, 16          // next channel group
    add     a4, a4, a14
    addi    a8, a8, -1
    bnez    a8, .Ldw_group
    retw
    .size   mmrt_s3_dw_row, .-mmrt_s3_dw_row

// void mmrt_s3_dw_tile(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_s3_dwt_t *a)
//
// The same for several frames that all have nk taps (1 to 41), without a loop over them: a jump into a row of 40 taps.
// A tap takes three cycles, for the multiplication waits for the row just loaded. Loading every row one tap earlier would save that cycle, three hundredths of
// the network's time. But such a loop gave the most wrong results of all at the voltage that ESP-IDF sets (see mmrt_s3_voltage).
//   a: nk, C (row stride), groups, K16, shift, frames, x_step (bytes from the end of one frame's rows to the next: (stride - 1) * C),
//      r0, r1 (a byte four times each: r0 * r1 = 2^(shift-1), the rounding)
    .align 4
    .global mmrt_s3_dw_tile
    .type   mmrt_s3_dw_tile, @function
mmrt_s3_dw_tile:
    entry   a1, 48
    l32i    a12, a5, 28         // r0
    l32i    a13, a5, 32         // r1
    ee.movi.32.q q6, a12, 0
    ee.movi.32.q q6, a12, 1
    ee.movi.32.q q6, a12, 2
    ee.movi.32.q q6, a12, 3
    ee.movi.32.q q7, a13, 0
    ee.movi.32.q q7, a13, 1
    ee.movi.32.q q7, a13, 2
    ee.movi.32.q q7, a13, 3
    l32i    a6, a5, 0           // nk
    l32i    a7, a5, 4           // C
    l32i    a14, a5, 12         // K16
    l32i    a10, a5, 16         // shift
    l32i    a12, a5, 20         // frames
    addi    a6, a6, -1          // taps before the last
    movi    a15, .Ldt_end
    slli    a9, a6, 3           // 7 bytes of code for a tap
    sub     a15, a15, a9
    add     a15, a15, a6
    mov     a11, a4             // w
.Ldt_frame:
    l32i    a8, a5, 8           // groups
    mov     a4, a11
.Ldt_group:
    mov     a9, a3              // x of these 16 channels
    mov     a13, a4             // w
    ee.zero.qacc
    ee.vld.128.xp q0, a9, a7
    ee.vld.128.ip q1, a13, 16
    ee.vmulas.s8.qacc q6, q7    // the rounding
    jx      a15
    .rept 40
    ee.vmulas.s8.qacc.ld.ip q1, a13, 16, q0, q1
    ee.vld.128.xp q0, a9, a7
    .endr
.Ldt_end:
    ee.vmulas.s8.qacc q0, q1    // the last tap
    addi    a8, a8, -1
    ee.srcmb.s8.qacc q3, a10, 0
    addi    a3, a3, 16
    ee.vst.128.ip q3, a2, 16
    add     a4, a4, a14
    bnez    a8, .Ldt_group
    l32i    a9, a5, 24          // x_step
    addi    a12, a12, -1
    add     a3, a3, a9
    bnez    a12, .Ldt_frame
    retw
    .size   mmrt_s3_dw_tile, .-mmrt_s3_dw_tile

// void mmrt_s3_tail_row(int8_t *y, const int8_t *a, const int8_t *s, const int8_t *r,
//                       const mmrt_s3_tail_t *t)
//
// Fused Citrinet block tail for one time row (all channel groups):
//   m = s ? sat8(round_half_up(a[i] * s[i] >> shift)) : a[i]     (SE scale, shift >= 1)
//   v = r ? sat8(m + r[i]) : m                                    (residual add)
//   y = relu ? max(v, 0) : v
// t: groups, shift, relu. s/r may be NULL. All pointers 16-byte aligned.
    .align 4
    .global mmrt_s3_tail_row
    .type   mmrt_s3_tail_row, @function
mmrt_s3_tail_row:
    entry   a1, 32
    l32i    a8, a6, 0           // groups   (t: 5th argument, a6)
    l32i    a10, a6, 4          // shift
    l32i    a11, a6, 8          // relu
    movi    a12, 0x101
    slli    a13, a12, 16
    or      a12, a12, a13
    ee.movi.32.q q7, a12, 0
    ee.movi.32.q q7, a12, 1
    ee.movi.32.q q7, a12, 2
    ee.movi.32.q q7, a12, 3
    ee.zero.q q6
    addi    a14, a10, -1        // shift - 1
    movi    a15, 1
.Ltail_group:
    ee.vld.128.ip q3, a3, 16    // a
    beqz    a4, .Ltail_nomul
    ee.vld.128.ip q1, a4, 16    // s
    ee.zero.qacc
    ee.vmulas.s8.qacc q3, q1    // QACC[i] = a[i] * s[i]
    ee.srcmb.s8.qacc q3, a14, 0
    ee.movi.32.q q3, a15, 0
    ee.vsmulas.s8.qacc q7, q3, 0
    ee.srcmb.s8.qacc q3, a15, 0
.Ltail_nomul:
    beqz    a5, .Ltail_noadd
    ee.vld.128.ip q2, a5, 16    // r
    ee.vadds.s8 q3, q3, q2
.Ltail_noadd:
    beqz    a11, .Ltail_store
    ee.vmax.s8 q3, q3, q6
.Ltail_store:
    ee.vst.128.ip q3, a2, 16
    addi    a8, a8, -1
    bnez    a8, .Ltail_group
    retw
    .size   mmrt_s3_tail_row, .-mmrt_s3_tail_row

// void mmrt_s3_colsum16(const int8_t *x, int T, int C, uint8_t *qacc_out)
//
// Column sums of 16 channels over T rows (rows C bytes apart): QACC[i] += x[t][i] * 1.
// Stores QACC as the 64-byte packed form (two halves of 8 x 20-bit lanes, each half
// padded to 32 bytes) for C to unpack. |sum| must stay below 2^19.
    .align 4
    .global mmrt_s3_colsum16
    .type   mmrt_s3_colsum16, @function
mmrt_s3_colsum16:
    entry   a1, 32
    movi    a12, 0x101
    slli    a13, a12, 16
    or      a12, a12, a13
    ee.movi.32.q q5, a12, 0     // q5 = 1 in every byte
    ee.movi.32.q q5, a12, 1
    ee.movi.32.q q5, a12, 2
    ee.movi.32.q q5, a12, 3
    ee.zero.qacc
    loopgtz a3, .Lcs_done
    ee.vld.128.xp q0, a2, a4
    ee.vmulas.s8.qacc q0, q5
.Lcs_done:
    ee.st.qacc_l.l.128.ip a5, 16
    ee.st.qacc_l.h.32.ip  a5, 16
    ee.st.qacc_h.l.128.ip a5, 16
    ee.st.qacc_h.h.32.ip  a5, 16
    retw
    .size   mmrt_s3_colsum16, .-mmrt_s3_colsum16

// void mmrt_s3_colsums(const int8_t *x, int T, int C, uint8_t *qacc)
//
// Adds T rows of C channels to the column sums kept in qacc: 64 bytes for 16 channels, in the form of mmrt_s3_colsum16.
    .align 4
    .global mmrt_s3_colsums
    .type   mmrt_s3_colsums, @function
mmrt_s3_colsums:
    entry   a1, 32
    movi    a12, 0x101
    slli    a13, a12, 16
    or      a12, a12, a13
    ee.movi.32.q q5, a12, 0     // q5 = 1 in every byte
    ee.movi.32.q q5, a12, 1
    ee.movi.32.q q5, a12, 2
    ee.movi.32.q q5, a12, 3
    srli    a7, a4, 4           // groups of 16 channels
.Lcss_group:
    mov     a6, a5
    mov     a9, a2
    ee.ld.qacc_l.l.128.ip a6, 16
    ee.ld.qacc_l.h.32.ip  a6, 16
    ee.ld.qacc_h.l.128.ip a6, 16
    ee.ld.qacc_h.h.32.ip  a6, 16
    loopgtz a3, .Lcss_done
    ee.vld.128.xp q0, a9, a4
    ee.vmulas.s8.qacc q0, q5
.Lcss_done:
    ee.st.qacc_l.l.128.ip a5, 16
    ee.st.qacc_l.h.32.ip  a5, 16
    ee.st.qacc_h.l.128.ip a5, 16
    ee.st.qacc_h.h.32.ip  a5, 16
    addi    a2, a2, 16
    addi    a7, a7, -1
    bnez    a7, .Lcss_group
    retw
    .size   mmrt_s3_colsums, .-mmrt_s3_colsums

// void mmrt_s3_cb4_rows(int8_t *dst, const uint8_t *idx, const uint32_t *tab32, int C)
//
// CB4 decode (mmrt.h) of one output group: C rows of 8 index bytes -> C rows of 16 int8.
// tab32[lane][level] = (uint8_t)level_value << (8 * (lane % 4)) (built by the C driver),
// so each weight is extract nibble, address, load, OR into its output word: ~4.3
// instructions per weight (the portable C decode: ~9.3 cycles). dst, idx 4-byte aligned.
    .align 4
    .global mmrt_s3_cb4_rows
    .type   mmrt_s3_cb4_rows, @function
mmrt_s3_cb4_rows:
    entry   a1, 32
    beqz    a5, .Lcb4_done
.Lcb4_row:
    l32i    a6, a3, 0           // index nibbles of lanes 0..7
    extui   a7, a6, 0, 4
    addx4   a7, a7, a4
    extui   a9, a6, 4, 4
    addx4   a9, a9, a4
    extui   a11, a6, 8, 4
    addx4   a11, a11, a4
    extui   a13, a6, 12, 4
    addx4   a13, a13, a4
    l32i    a8, a7, 0
    l32i    a10, a9, 64
    l32i    a12, a11, 128
    l32i    a14, a13, 192
    or      a8, a8, a10
    or      a12, a12, a14
    or      a8, a8, a12
    s32i    a8, a2, 0
    extui   a7, a6, 16, 4
    addx4   a7, a7, a4
    extui   a9, a6, 20, 4
    addx4   a9, a9, a4
    extui   a11, a6, 24, 4
    addx4   a11, a11, a4
    extui   a13, a6, 28, 4
    addx4   a13, a13, a4
    l32i    a8, a7, 256
    l32i    a10, a9, 320
    l32i    a12, a11, 384
    l32i    a14, a13, 448
    or      a8, a8, a10
    or      a12, a12, a14
    or      a8, a8, a12
    s32i    a8, a2, 4
    l32i    a6, a3, 4           // index nibbles of lanes 8..15
    extui   a7, a6, 0, 4
    addx4   a7, a7, a4
    extui   a9, a6, 4, 4
    addx4   a9, a9, a4
    extui   a11, a6, 8, 4
    addx4   a11, a11, a4
    extui   a13, a6, 12, 4
    addx4   a13, a13, a4
    l32i    a8, a7, 512
    l32i    a10, a9, 576
    l32i    a12, a11, 640
    l32i    a14, a13, 704
    or      a8, a8, a10
    or      a12, a12, a14
    or      a8, a8, a12
    s32i    a8, a2, 8
    extui   a7, a6, 16, 4
    addx4   a7, a7, a4
    extui   a9, a6, 20, 4
    addx4   a9, a9, a4
    extui   a11, a6, 24, 4
    addx4   a11, a11, a4
    extui   a13, a6, 28, 4
    addx4   a13, a13, a4
    l32i    a8, a7, 768
    l32i    a10, a9, 832
    l32i    a12, a11, 896
    l32i    a14, a13, 960
    or      a8, a8, a10
    or      a12, a12, a14
    or      a8, a8, a12
    s32i    a8, a2, 12
    addi    a3, a3, 8
    addi    a2, a2, 16
    addi    a5, a5, -1
    bnez    a5, .Lcb4_row
.Lcb4_done:
    retw
    .size   mmrt_s3_cb4_rows, .-mmrt_s3_cb4_rows

// void mmrt_s3_cb4_pairs(uint32_t *pairs, const int8_t *levels)
//
// First half of the fast CB4 decoder: one group's levels ([16 lanes][16 levels] int8, 16-byte aligned) as four tables, one per
// 32-bit word of a row of weights, looked up with a whole index byte b = high << 4 | low:
//   pairs[q][b], as bytes: lane 4q at level low, lane 4q+1 at high, lane 4q+2 at low, lane 4q+3 at high
// Each entry is one of 16 words that depend on `low` ORed with one of 16 that depend on `high`: 9 instructions per 16 entries.
// pairs: 4 KB, 16-byte aligned, in internal RAM (the lookups have to be quick).
    .align 4
    .global mmrt_s3_cb4_pairs
    .type   mmrt_s3_cb4_pairs, @function
mmrt_s3_cb4_pairs:
    entry   a1, 112             // 64 bytes at a1 for the words that depend on `high`, and room to read past them
    movi    a4, 4
    movi    a6, 16
.Lcp_word:
    ee.vld.128.ip q0, a3, 16    // lane 4q
    ee.vld.128.ip q2, a3, 16    // lane 4q + 1
    ee.vld.128.ip q1, a3, 16    // lane 4q + 2
    ee.vld.128.ip q3, a3, 16    // lane 4q + 3
    ee.zero.q   q4
    ee.zero.q   q5
    ee.zero.q   q6
    ee.zero.q   q7
    ee.vzip.8   q0, q4          // (lane 4q, 0) ...
    ee.vzip.8   q1, q5
    ee.vzip.8   q6, q2          // (0, lane 4q + 1) ...
    ee.vzip.8   q7, q3
    ee.vzip.16  q0, q1          // low 0..3, 4..7
    ee.vzip.16  q4, q5          // low 8..11, 12..15
    ee.vzip.16  q6, q7          // high 0..3, 4..7
    ee.vzip.16  q2, q3          // high 8..11, 12..15
    mov         a5, a1
    ee.vst.128.ip q6, a5, 16
    ee.vst.128.ip q7, a5, 16
    ee.vst.128.ip q2, a5, 16
    ee.vst.128.ip q3, a5, 16
    mov         a5, a1
    ee.vldbc.32.ip q2, a5, 4    // high 0
    loop        a6, .Lcp_high
    ee.orq      q6, q0, q2
    ee.orq      q7, q1, q2
    ee.vst.128.ip q6, a2, 16
    ee.orq      q6, q4, q2
    ee.vst.128.ip q7, a2, 16
    ee.orq      q7, q5, q2
    ee.vldbc.32.ip q2, a5, 4    // the next high
    ee.vst.128.ip q6, a2, 16
    ee.vst.128.ip q7, a2, 16
.Lcp_high:
    addi    a4, a4, -1
    bnez    a4, .Lcp_word
    retw
    .size   mmrt_s3_cb4_pairs, .-mmrt_s3_cb4_pairs

// void mmrt_s3_cb4_rows2(int8_t *dst, const uint8_t *idx, const uint32_t *pairs, int n2)
//
// Second half: 2 * n2 rows of 8 index bytes -> as many rows of 16 int8, with the tables of mmrt_s3_cb4_pairs. EE.LDXQ.32 loads
// one word of a vector from as + 4 * (a 16-bit lane of another): eight of them take a row's eight bytes through the tables,
// the even bytes into one register (their lanes are the low halves of its words), the odd ones into another (the high halves);
// two ANDs and an OR make the row. 27 instructions for 32 weights, and none waits for the one before. dst and idx 16-byte aligned.
    .align 4
    .global mmrt_s3_cb4_rows2
    .type   mmrt_s3_cb4_rows2, @function
mmrt_s3_cb4_rows2:
    entry   a1, 32
    movi    a6, -1
    extui   a6, a6, 0, 16
    ee.movi.32.q q6, a6, 0      // q6: the low half of every word
    ee.movi.32.q q6, a6, 1
    ee.movi.32.q q6, a6, 2
    ee.movi.32.q q6, a6, 3
    ee.notq q7, q6              // q7: the high half
    addmi   a7, a4, 1024        // the tables of words 1, 2 and 3
    addmi   a8, a7, 1024
    addmi   a9, a8, 1024
    loopgtz a5, .Lcr_done
    ee.vld.128.ip q0, a3, 16    // the index bytes of two rows
    ee.zero.q   q1
    ee.vzip.8   q0, q1          // as eight 16-bit numbers each
    ee.ldxq.32  q2, q0, a4, 0, 0
    ee.ldxq.32  q3, q0, a4, 0, 1
    ee.ldxq.32  q2, q0, a7, 1, 2
    ee.ldxq.32  q3, q0, a7, 1, 3
    ee.ldxq.32  q2, q0, a8, 2, 4
    ee.ldxq.32  q3, q0, a8, 2, 5
    ee.ldxq.32  q2, q0, a9, 3, 6
    ee.ldxq.32  q3, q0, a9, 3, 7
    ee.ldxq.32  q4, q1, a4, 0, 0
    ee.andq     q2, q2, q6
    ee.ldxq.32  q5, q1, a4, 0, 1
    ee.andq     q3, q3, q7
    ee.ldxq.32  q4, q1, a7, 1, 2
    ee.orq      q2, q2, q3
    ee.ldxq.32  q5, q1, a7, 1, 3
    ee.vst.128.ip q2, a2, 16
    ee.ldxq.32  q4, q1, a8, 2, 4
    ee.ldxq.32  q5, q1, a8, 2, 5
    ee.ldxq.32  q4, q1, a9, 3, 6
    ee.ldxq.32  q5, q1, a9, 3, 7
    ee.andq     q4, q4, q6
    ee.andq     q5, q5, q7
    ee.orq      q4, q4, q5
    ee.vst.128.ip q4, a2, 16
.Lcr_done:
    retw
    .size   mmrt_s3_cb4_rows2, .-mmrt_s3_cb4_rows2

// void mmrt_s3_cb4_beat(int8_t *a, int8_t *b, const uint8_t *idx, const uint32_t *pairs, int n32)
//
// The same for 32 * n32 rows, laid out in the two streams of mmrt_s3_c1_beat: of 32 rows the first two go to b, 14 to a and b in turn, two to a, 14 to b and a
// in turn.
    .macro ROWS2 one, two
    ee.vld.128.ip q0, a4, 16    // the index bytes of two rows
    ee.zero.q   q1
    ee.vzip.8   q0, q1          // as eight 16-bit numbers each
    ee.ldxq.32  q2, q0, a5, 0, 0
    ee.ldxq.32  q3, q0, a5, 0, 1
    ee.ldxq.32  q2, q0, a7, 1, 2
    ee.ldxq.32  q3, q0, a7, 1, 3
    ee.ldxq.32  q2, q0, a8, 2, 4
    ee.ldxq.32  q3, q0, a8, 2, 5
    ee.ldxq.32  q2, q0, a9, 3, 6
    ee.ldxq.32  q3, q0, a9, 3, 7
    ee.ldxq.32  q4, q1, a5, 0, 0
    ee.andq     q2, q2, q6
    ee.ldxq.32  q5, q1, a5, 0, 1
    ee.andq     q3, q3, q7
    ee.ldxq.32  q4, q1, a7, 1, 2
    ee.orq      q2, q2, q3
    ee.ldxq.32  q5, q1, a7, 1, 3
    ee.vst.128.ip q2, \one, 16
    ee.ldxq.32  q4, q1, a8, 2, 4
    ee.ldxq.32  q5, q1, a8, 2, 5
    ee.ldxq.32  q4, q1, a9, 3, 6
    ee.ldxq.32  q5, q1, a9, 3, 7
    ee.andq     q4, q4, q6
    ee.andq     q5, q5, q7
    ee.orq      q4, q4, q5
    ee.vst.128.ip q4, \two, 16
    .endm
    .align 4
    .global mmrt_s3_cb4_beat
    .type   mmrt_s3_cb4_beat, @function
mmrt_s3_cb4_beat:
    entry   a1, 32
    movi    a7, -1
    extui   a7, a7, 0, 16
    ee.movi.32.q q6, a7, 0      // q6: the low half of every word
    ee.movi.32.q q6, a7, 1
    ee.movi.32.q q6, a7, 2
    ee.movi.32.q q6, a7, 3
    ee.notq q7, q6              // q7: the high half
    addmi   a7, a5, 1024        // the tables of words 1, 2 and 3
    addmi   a8, a7, 1024
    addmi   a9, a8, 1024
    movi    a10, 7
.Lcbt_32:
    ROWS2   a3, a3
    loop    a10, .Lcbt_1
    ROWS2   a2, a3
.Lcbt_1:
    ROWS2   a2, a2
    loop    a10, .Lcbt_2
    ROWS2   a3, a2
.Lcbt_2:
    addi    a6, a6, -1
    bnez    a6, .Lcbt_32
    retw
    .size   mmrt_s3_cb4_beat, .-mmrt_s3_cb4_beat

// void mmrt_s3_int8_beat(int8_t *a, int8_t *b, const int8_t *rows, int n32)
//
// The same for 32 * n32 rows of weights that have 8 bits already.
    .macro COPY2 one, two
    ee.vld.128.ip q0, a4, 16
    ee.vld.128.ip q1, a4, 16
    ee.vst.128.ip q0, \one, 16
    ee.vst.128.ip q1, \two, 16
    .endm
    .align 4
    .global mmrt_s3_int8_beat
    .type   mmrt_s3_int8_beat, @function
mmrt_s3_int8_beat:
    entry   a1, 32
    movi    a10, 7
.Lib_32:
    COPY2   a3, a3
    loop    a10, .Lib_1
    COPY2   a2, a3
.Lib_1:
    COPY2   a2, a2
    loop    a10, .Lib_2
    COPY2   a3, a2
.Lib_2:
    addi    a5, a5, -1
    bnez    a5, .Lib_32
    retw
    .size   mmrt_s3_int8_beat, .-mmrt_s3_int8_beat

// void mmrt_s3_dw2d_px(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_s3_dw2d_t *a)
//
// One output pixel of a 2-D depthwise conv, all channel groups: mmrt_s3_dw_row with an outer
// loop over the kernel's rows. The C driver clips the taps to the image and passes the first
// valid one:
//   x: input pixel of the first valid tap (+ g*16 per group): pixels C bytes apart, rows xrow
//   w: [groups][K*K][16] weights at the first valid tap of group 0: kernel rows wrow (K*16) apart
//   a: +0 nky, +4 nkx (valid tap rows and columns, >= 1), +8 C, +12 xrow, +16 wrow, +20 groups,
//      +24 KK16 (group stride of w: K*K*16), +28 shift (>= 0), +32 relu
// Per group: QACC[i] = sum over the valid taps of x[i] * w[i], rounded as for 1x1.
    .align 4
    .global mmrt_s3_dw2d_px
    .type   mmrt_s3_dw2d_px, @function
mmrt_s3_dw2d_px:
    entry   a1, 32
    l32i    a7, a5, 8           // C (bytes between pixels)
    l32i    a8, a5, 20          // groups
    l32i    a14, a5, 4          // nkx
    addi    a14, a14, -1        // taps looped per row: nkx - 1 (the last is peeled)
    movi    a12, 0x101
    slli    a13, a12, 16
    or      a12, a12, a13
    ee.movi.32.q q7, a12, 0
    ee.movi.32.q q7, a12, 1
    ee.movi.32.q q7, a12, 2
    ee.movi.32.q q7, a12, 3
    ee.zero.q q6

.Ldw2_group:
    mov     a10, a3             // x: this group's first tap row
    mov     a11, a4             // w: this group's first tap row
    l32i    a6, a5, 0           // nky
    ee.zero.qacc
.Ldw2_row:
    mov     a9, a10
    mov     a13, a11
    ee.vld.128.xp q0, a9, a7    // x tap 0 of this row
    ee.vld.128.ip q1, a13, 16   // w tap 0 of this row
    loopgtz a14, .Ldw2_last
    ee.vmulas.s8.qacc.ld.ip q1, a13, 16, q0, q1     // acc += x*w; next w
    ee.vld.128.xp q0, a9, a7                        // next x
.Ldw2_last:
    ee.vmulas.s8.qacc q0, q1
    l32i    a12, a5, 12         // xrow
    add     a10, a10, a12
    l32i    a12, a5, 16         // wrow
    add     a11, a11, a12
    addi    a6, a6, -1
    bnez    a6, .Ldw2_row

    l32i    a10, a5, 28         // shift
    beqz    a10, .Ldw2_shift0
    addi    a12, a10, -1
    ee.srcmb.s8.qacc q3, a12, 0
    movi    a12, 1
    ee.movi.32.q q3, a12, 0
    ee.vsmulas.s8.qacc q7, q3, 0
    ee.srcmb.s8.qacc q3, a12, 0
    j       .Ldw2_rounded
.Ldw2_shift0:
    ee.srcmb.s8.qacc q3, a10, 0
.Ldw2_rounded:
    l32i    a12, a5, 32         // relu
    beqz    a12, .Ldw2_store
    ee.vmax.s8 q3, q3, q6
.Ldw2_store:
    ee.vst.128.ip q3, a2, 16
    addi    a3, a3, 16          // next channel group
    l32i    a12, a5, 24         // KK16
    add     a4, a4, a12
    addi    a8, a8, -1
    bnez    a8, .Ldw2_group
    retw
    .size   mmrt_s3_dw2d_px, .-mmrt_s3_dw2d_px
