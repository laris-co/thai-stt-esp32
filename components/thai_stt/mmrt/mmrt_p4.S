// MMRT's dot product on the ESP32-P4's vector unit (PIE, the Xesppie extension): 16 int8
// multiply-accumulates per esp.vmulas.s8.xacc into the 40-bit XACC, loading the next 16 of `a`
// as it multiplies. Plain branch loops: the zero-overhead loop (esp.lp.setup) gave wrong sums
// here when re-armed with a different count (a depthwise frame after a clipped one), so none
// of these kernels use it.
//
// int32_t mmrt_dot_s8(const int8_t *a, const int8_t *b, int n16)
//   sum of a[i] * b[i], i < 16 * n16; n16 >= 1, a and b 16-byte aligned. Reads exactly
//   16 * n16 bytes of each. (Every sum MMRT asks for fits 32 bits: its reference ops add in int32.)
    .text
    .align  4
    .global mmrt_dot_s8
    .type   mmrt_dot_s8, @function
mmrt_dot_s8:
    esp.zero.xacc
    esp.vld.128.ip      q0, a0, 16              // a[0]
    addi                a2, a2, -1
    beqz                a2, 2f
1:  esp.vld.128.ip      q1, a1, 16              // b[i]
    esp.vmulas.s8.xacc.ld.ip q0, a0, 16, q0, q1 // xacc += a[i] . b[i]; q0 = a[i + 1]
    addi                a2, a2, -1
    bnez                a2, 1b
2:  esp.vld.128.ip      q1, a1, 16              // b[n16 - 1]
    esp.vmulas.s8.xacc  q0, q1
    esp.movx.r.xacc.l   a0
    ret
    .size   mmrt_dot_s8, . - mmrt_dot_s8

// void mmrt_p4_dw_odd(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_p4_dw_t *a), and mmrt_p4_dw_even
//
// Frames of a depthwise conv that all have nk taps (1 to 41, an odd or an even number), all channel groups. The C driver clips the
// taps to the clip and passes the first valid ones:
//   x: input row of the first frame's first valid tap (+ g*16 per group), rows C bytes apart
//   w: [groups][K][16] weights, pointing at the first valid tap of group 0
//   a: nk, C (row stride), groups, K16 (group stride of w = K*16), shift (0..31), frames, x_step (bytes from the end of one frame's
//      rows to the next: (stride - 1) * C), floor (0 for relu, else 0x80808080), then at +32 the rounding: 16 int32 of 2^(shift - 1)
// Per group: QACC[i] = 2^(shift - 1) + sum_k x[k][i] * w[k][i] (16 lanes of 32 bits); then esp.srcmb.s8.qacc with its last operand 1,
// which shifts and saturates to int8 (with 0 it keeps the low byte: the S3's ee.srcmb clamps, the P4's needs asking).
// Two instructions for a tap: a row is loaded one tap before it is needed, and there is no loop but a jump into 20 times two taps.
// (The PIE instructions take only some registers for addresses: a0-a5 and t3-t6.) All pointers 16-byte aligned.
    .macro DW_TILE name, even
    .align  4
    .global \name
    .type   \name, @function
\name:
    lw      t3, 0(a3)               // nk
    lw      a5, 4(a3)               // C
    lw      a7, 12(a3)              // K16
    lw      a4, 16(a3)              // shift
    lw      t2, 20(a3)              // frames
    addi    t6, a3, 28
    esp.vldbc.32.ip q6, t6, 0       // the floor in all lanes
    addi    t3, t3, -1
    srli    t3, t3, 1               // so often two taps
    la      t1, 9f
    slli    t3, t3, 4               // 16 bytes of code for two taps
    sub     t1, t1, t3
1:  lw      a6, 8(a3)               // groups
    mv      t6, a2                  // w
    mv      t0, a1                  // x
2:  mv      t4, t0
    mv      t5, t6
    addi    t3, a3, 32
    esp.vld.128.xp  q0, t4, a5
    esp.vld.128.ip  q1, t5, 16
    esp.ld.qacc.l.l.128.ip t3, 16
    esp.ld.qacc.l.h.128.ip t3, 16
    esp.ld.qacc.h.l.128.ip t3, 16
    esp.ld.qacc.h.h.128.ip t3, 16
    .if \even
    esp.vld.128.xp  q2, t4, a5
    esp.vmulas.s8.qacc.ld.ip q1, t5, 16, q0, q1
    esp.orq         q0, q2, q2
    .endif
    jr      t1
    .rept 20
    esp.vld.128.xp  q2, t4, a5
    esp.vmulas.s8.qacc.ld.ip q1, t5, 16, q0, q1
    esp.vld.128.xp  q0, t4, a5
    esp.vmulas.s8.qacc.ld.ip q1, t5, 16, q2, q1
    .endr
9:  esp.vmulas.s8.qacc q0, q1
    addi    t0, t0, 16              // the next channel group
    add     t6, t6, a7
    addi    a6, a6, -1
    esp.srcmb.s8.qacc q3, a4, 1     // q3 = sat8(QACC >> shift)
    esp.vmax.s8     q3, q3, q6
    esp.vst.128.ip  q3, a0, 16
    bnez    a6, 2b
    lw      t3, 24(a3)              // x_step
    addi    t2, t2, -1
    add     a1, t0, t3
    bnez    t2, 1b
    ret
    .size   \name, . - \name
    .endm
    .text
    .option push
    .option norvc                   // the jump counts on 4 bytes for every instruction
    DW_TILE mmrt_p4_dw_odd, 0
    DW_TILE mmrt_p4_dw_even, 1
    .option pop

// void mmrt_p4_dw_K(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_p4_dw_t *a), K = 5, 7, ... 41
//
// The same for K taps, no more and no fewer, no relu and a shift of 8 at most: 2 * K + 1 cycles for a frame of 16 channels, where the loop above needs
// 2 * K + 22. Here all frames of a channel group come first and then the next group. So four of its weight rows can stay in registers, and the rounding, too.
// Every multiplication but one loads something, that one stores the result of the frame before. What is loaded is used two instructions later at the earliest,
// and there is one between the last multiplication and the end of the accumulation: no cycle is lost.
//   q0: x of the even taps; q1: x of the odd ones; q2: the other weights, and the result; q3, q4, q5, q7: weights of taps 0, 1, 3, 5; q6: the rounding
// The last two loads of a frame are its rows `stride` and `stride` + 1, where the next one begins: nothing is read that is not needed.
    .macro DW_K K
    .align  4
    .global mmrt_p4_dw_\K
    .type   mmrt_p4_dw_\K, @function
mmrt_p4_dw_\K:
    addi    sp, sp, -16
    sw      s0, 0(sp)
    sw      s1, 4(sp)
    lw      a5, 4(a3)               // C
    lw      a6, 8(a3)               // groups
    lw      a7, 12(a3)              // K16
    lw      a4, 16(a3)              // shift
    lw      t0, 20(a3)              // frames
    lw      t1, 24(a3)              // (stride - 1) * C
    addi    t3, a3, 96
    esp.vld.128.ip  q6, t3, 0       // 2^(shift - 1) in bytes
    neg     s1, a5                  // from row stride + 1 back to row stride
    slli    t6, a5, 1               // and on to the next frame's row 2
    li      t2, \K - 1
    mul     t2, t2, a5
    sub     s0, t1, t2
    add     s0, s0, t6              // from the last row to row stride + 1
    li      t5, -16 * (\K - 3)      // from the last weights back to those of tap 2
1:  mv      t3, a2                  // w
    mv      t4, a1                  // x
    esp.vld.128.ip  q3, t3, 16
    esp.vld.128.ip  q4, t3, 32
    esp.vld.128.ip  q5, t3, 32
    .if \K > 5
    esp.vld.128.ip  q7, t3, -48     // now at tap 2
    .else
    addi    t3, t3, -48
    .endif
    add     a1, a1, a5
    esp.vld.128.xp  q1, a1, s1      // row 1. Then a1 is as before
    esp.vld.128.xp  q0, t4, t6      // row 0
    esp.mov.u8.qacc q6
    mv      t2, t0
    mv      t1, a0
    esp.vmulas.s8.qacc q0, q3       // tap 0
2:  esp.vmulas.s8.qacc.ld.ip q2, t3, 32, q1, q4             // tap 1
    esp.vld.128.xp  q0, t4, a5                              // row 2
    esp.vld.128.xp  q1, t4, a5                              // row 3
    .if \K == 5
    esp.vmulas.s8.qacc.ld.xp q0, t4, s0, q0, q2             // tap 2, row 4
    esp.vmulas.s8.qacc.ld.xp q2, t3, t5, q1, q5             // tap 3
    .else
    esp.vmulas.s8.qacc.ld.xp q0, t4, a5, q0, q2             // tap 2
    esp.vmulas.s8.qacc.ld.ip q2, t3, 32, q1, q5             // tap 3
    esp.vld.128.xp  q1, t4, a5                              // row 5
    .if \K == 7
    esp.vmulas.s8.qacc.ld.xp q0, t4, s0, q0, q2             // tap 4, row 6
    esp.vmulas.s8.qacc.ld.xp q2, t3, t5, q1, q7             // tap 5
    .else
    esp.vmulas.s8.qacc.ld.xp q0, t4, a5, q0, q2             // tap 4
    esp.vmulas.s8.qacc.ld.ip q2, t3, 16, q1, q7             // tap 5
    .rept   (\K - 9) / 2
    esp.vld.128.xp  q1, t4, a5
    esp.vmulas.s8.qacc.ld.ip q2, t3, 16, q0, q2             // tap 6, 8, ...
    esp.vld.128.xp  q0, t4, a5
    esp.vmulas.s8.qacc.ld.ip q2, t3, 16, q1, q2             // tap 7, 9, ...
    .endr
    esp.vld.128.xp  q1, t4, a5
    esp.vmulas.s8.qacc.ld.ip q2, t3, 16, q0, q2             // the last but two
    esp.vld.128.xp  q0, t4, s0                              // the last row
    esp.vmulas.s8.qacc.ld.xp q2, t3, t5, q1, q2             // the last but one
    .endif
    .endif
    esp.vld.128.xp  q1, t4, s1                              // the next frame's row 1
    esp.vmulas.s8.qacc.ld.xp q0, t4, t6, q0, q2             // the last tap; the next frame's row 0
    addi    t2, t2, -1
    esp.srcmb.s8.qacc q2, a4, 1
    esp.mov.u8.qacc q6
    esp.vmulas.s8.qacc.st.xp q2, a0, a5, q0, q3             // the next frame's tap 0
    bnez    t2, 2b
    addi    a6, a6, -1
    addi    a0, t1, 16              // the next channel group
    addi    a1, a1, 16
    add     a2, a2, a7
    bnez    a6, 1b
    lw      s0, 0(sp)
    lw      s1, 4(sp)
    addi    sp, sp, 16
    ret
    .size   mmrt_p4_dw_\K, . - mmrt_p4_dw_\K
    .endm
    .irp    K, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41
    DW_K    \K
    .endr

// void mmrt_p4_c1_group(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_p4_c1_t *a)
//
// One group of 16 outputs of a 1x1 conv over T frames, straight from MMRT's packed layout (as the S3's mmrt_s3_conv1x1_row, one group): per
// frame, 16 inputs at a time, each one's 16 weights times it in one esp.vsmulas.s8.qacc (vector x one lane of q0), which also loads
// the weights two steps ahead: one instruction for 16 multiply-adds.
//   x: T rows of C int8, 16-byte aligned, C a multiple of 16; row t at x + t * (C + x_skip)
//   w: [C][16] int8, 16-byte aligned
//   y: T rows of 16, y_stride bytes apart, 16-byte aligned
//   a: T, chunks (C / 16), y_stride, shift (0..31), floor (0 for relu, else 0x80808080), x_skip (bytes between one frame's inputs and the
//      next's: (stride - 1) * C), bias (16 int32, 16-byte aligned, with the rounding 2^(shift - 1) in them)
// The accumulator has 16 lanes of 32 bits: no sum of this kind leaves them. Reads nothing past x and w.
    .macro C1_14                    // 14 of 16 inputs (in q0); their weights are in q1 and q2 in turn
    esp.vsmulas.s8.qacc.ld.incp q1, t5, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp q2, t5, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp q1, t5, q1, q0, 2
    esp.vsmulas.s8.qacc.ld.incp q2, t5, q2, q0, 3
    esp.vsmulas.s8.qacc.ld.incp q1, t5, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp q2, t5, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp q1, t5, q1, q0, 6
    esp.vsmulas.s8.qacc.ld.incp q2, t5, q2, q0, 7
    esp.vsmulas.s8.qacc.ld.incp q1, t5, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp q2, t5, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp q1, t5, q1, q0, 10
    esp.vsmulas.s8.qacc.ld.incp q2, t5, q2, q0, 11
    esp.vsmulas.s8.qacc.ld.incp q1, t5, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp q2, t5, q2, q0, 13
    .endm
    .text
    .align  4
    .global mmrt_p4_c1_group
    .type   mmrt_p4_c1_group, @function
mmrt_p4_c1_group:
    lw      a4, 0(a3)               // T
    lw      t3, 4(a3)               // chunks
    lw      a6, 8(a3)               // y_stride
    lw      t4, 12(a3)              // shift
    lw      a7, 20(a3)              // x_skip
    lw      t2, 24(a3)              // bias
    addi    a5, a3, 16
    esp.vldbc.32.ip q6, a5, 0       // the floor in all lanes
    addi    t3, t3, -1              // chunks before the last
    addi    a6, a6, -16             // (the store advances y by 16 itself)
    mv      t5, a2
    esp.vld.128.ip  q1, t5, 16      // w[0]
    .align  4
1:  mv      a5, t2
    esp.vld.128.ip  q0, a1, 16      // x[0 .. 16)
    esp.ld.qacc.l.l.128.ip a5, 16
    esp.ld.qacc.l.h.128.ip a5, 16
    esp.ld.qacc.h.l.128.ip a5, 16
    esp.ld.qacc.h.h.128.ip a5, 16
    esp.vld.128.ip  q2, t5, 16      // w[1]
    mv      t0, t3
    beqz    t0, 3f
2:  C1_14                           // all 16, and the first weights and the inputs of the next chunk
    esp.vsmulas.s8.qacc.ld.incp q1, t5, q1, q0, 14
    esp.vsmulas.s8.qacc.ld.incp q0, a1, q2, q0, 15
    esp.vld.128.ip  q2, t5, 16
    addi    t0, t0, -1
    bnez    t0, 2b
3:  C1_14
    mv      t5, a2
    add     a1, a1, a7
    esp.vsmulas.s8.qacc.ld.incp q1, t5, q1, q0, 14  // (loads w[0] for the next frame)
    esp.vsmulas.s8.qacc q2, q0, 15
    addi    a4, a4, -1
    esp.srcmb.s8.qacc q3, t4, 1     // sat8(QACC >> shift)
    esp.vmax.s8     q3, q3, q6
    esp.vst.128.ip  q3, a0, 16
    add     a0, a0, a6              // the next output row
    beqz    a4, 4f
    j       1b
4:  ret
    .size   mmrt_p4_c1_group, . - mmrt_p4_c1_group

// void mmrt_p4_c1_two(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_p4_c1_t *a)
//
// The same for 64, 96, ... 256 inputs, without a loop: with fewer inputs a frame starts further down.
//
// The first-level cache has four banks, line by line, and gives 16 bytes a cycle out of each. Two cores that read the same bank in the same cycle hold each other
// up, and if both go through their weights at the same speed, they do so again and again. So the weights come out of two streams in turn, one C * 8 + 128 bytes
// behind the other, that is two banks further (mmrt_c1_pack): if the cores meet, one of them waits a single cycle, and from then on each reads where the other one
// is not. Two things are needed for that:
//  - A load is one cycle late then, not more. So what it brings is used four instructions later. (Two would do if nobody else read.)
//  - No load is out of step. So the load of 16 inputs takes the turn of one stream, and the weights after it lie the other way round.
    .macro C2_12 x, first, second   // 12 of 16 inputs. Each instruction loads the weights of the input after next but two
    esp.vsmulas.s8.qacc.ld.incp q1, \first, q1, \x, 0
    esp.vsmulas.s8.qacc.ld.incp q2, \second, q2, \x, 1
    esp.vsmulas.s8.qacc.ld.incp q4, \first, q4, \x, 2
    esp.vsmulas.s8.qacc.ld.incp q5, \second, q5, \x, 3
    esp.vsmulas.s8.qacc.ld.incp q1, \first, q1, \x, 4
    esp.vsmulas.s8.qacc.ld.incp q2, \second, q2, \x, 5
    esp.vsmulas.s8.qacc.ld.incp q4, \first, q4, \x, 6
    esp.vsmulas.s8.qacc.ld.incp q5, \second, q5, \x, 7
    esp.vsmulas.s8.qacc.ld.incp q1, \first, q1, \x, 8
    esp.vsmulas.s8.qacc.ld.incp q2, \second, q2, \x, 9
    esp.vsmulas.s8.qacc.ld.incp q4, \first, q4, \x, 10
    esp.vsmulas.s8.qacc.ld.incp q5, \second, q5, \x, 11
    .endm
    .macro C2_4 x, first, second    // the other 4
    esp.vsmulas.s8.qacc.ld.incp q1, \first, q1, \x, 12
    esp.vsmulas.s8.qacc.ld.incp q2, \second, q2, \x, 13
    esp.vsmulas.s8.qacc.ld.incp q4, \first, q4, \x, 14
    esp.vsmulas.s8.qacc.ld.incp q5, \second, q5, \x, 15
    .endm
    .macro C2_28                    // 28 of 32 inputs
    C2_12   q0, t5, t6
    esp.vld.128.ip  q7, a1, 16
    C2_4    q0, t6, t5
    C2_12   q7, t6, t5
    .endm
    .macro C2_32                    // all 32, and the 16 inputs that come after them
    C2_28
    esp.vld.128.ip  q0, a1, 16
    C2_4    q7, t5, t6
    .endm
    .macro C2_BEGIN                 // the arguments, and what the first frame begins with
    lw      a4, 0(a3)               // T
    lw      t2, 4(a3)               // inputs / 16
    lw      t3, 8(a3)               // y_stride
    lw      t4, 12(a3)              // shift
    lw      a7, 20(a3)              // x_skip
    lw      a5, 24(a3)              // bias
    lw      t0, 28(a3)              // from the first stream to the second one
    addi    t5, a3, 16
    esp.vldbc.32.ip q6, t5, 0       // the floor in all lanes
    add     t0, a2, t0
    mv      t5, a2
    mv      t6, t0
    esp.vld.128.ip  q1, t5, 16      // w[0]
    esp.vld.128.ip  q2, t6, 16      // w[1]
    esp.vld.128.ip  q4, t5, 16      // w[2]
    esp.vld.128.ip  q5, t6, 16      // w[3]
    esp.ld.qacc.l.l.128.ip a5, 16
    esp.ld.qacc.l.h.128.ip a5, 16
    esp.ld.qacc.h.l.128.ip a5, 16
    esp.ld.qacc.h.h.128.ip a5, -48
    .endm
    .macro C2_END                   // the last 32 inputs of a frame, its result, and what the next one begins with. Then a4 is the number of frames left
    C2_28
    mv      t5, a2
    mv      t6, t0
    C2_4    q7, t5, t6
    add     a1, a1, a7
    esp.srcmb.s8.qacc q3, t4, 1
    esp.ld.qacc.l.l.128.ip a5, 16
    esp.vmax.s8     q3, q3, q6
    esp.ld.qacc.l.h.128.ip a5, 16
    esp.vst.128.xp  q3, a0, t3
    addi    a4, a4, -1
    esp.ld.qacc.h.l.128.ip a5, 16
    esp.ld.qacc.h.h.128.ip a5, -48
    .endm
    .set    C2_ROUND, 17 * 4        // bytes of the instructions for 16 inputs
    .align  4
    .global mmrt_p4_c1_two
    .type   mmrt_p4_c1_two, @function
mmrt_p4_c1_two:
    C2_BEGIN
    li      t1, 16
    sub     t1, t1, t2
    li      t2, C2_ROUND
    mul     t1, t1, t2
    la      t2, .Lc2_all
    add     t1, t1, t2
1:  esp.vld.128.ip  q0, a1, 16      // x[0 .. 16)
    jr      t1                      // past what there is no input for
    .align  2
.Lc2_all:
    .rept 7
    C2_32
    .endr
.Lc2_last:
    C2_END
    bnez    a4, 1b
    ret
    .if (.Lc2_last - .Lc2_all) - 14 * C2_ROUND
    .error "C2_ROUND is wrong"
    .endif
    .size   mmrt_p4_c1_two, . - mmrt_p4_c1_two

// void mmrt_p4_c1_long(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_p4_c1_t *a)
//
// The same for 128 * n inputs, n from 2 on
    .align  4
    .global mmrt_p4_c1_long
    .type   mmrt_p4_c1_long, @function
mmrt_p4_c1_long:
    C2_BEGIN
    srli    t2, t2, 3
    addi    t2, t2, -1              // rounds of 128 before the last
1:  mv      t1, t2
    esp.vld.128.ip  q0, a1, 16      // x[0 .. 16)
2:  .rept 3
    C2_32
    .endr
    addi    t1, t1, -1
    C2_32
    bnez    t1, 2b
    .rept 3
    C2_32
    .endr
    C2_END
    bnez    a4, 1b
    ret
    .size   mmrt_p4_c1_long, . - mmrt_p4_c1_long

// void mmrt_p4_cb4_rows(int8_t *dst, const uint8_t *idx, const int8_t *levels, int C)
//
// A CB4 weight group's index rows -> [C][16] int8 (mmrt.h: row c is 8 index bytes, lane 2j the
// low nibble of byte j and lane 2j + 1 the high one; each lane has its own 16-entry table).
// There's no gather, so per row: the 16 lane indices unpacked (a nibble mask, an arithmetic
// shift by 4, then esp.vzip.8 interleaves low and high), and for each of the 16 levels the
// lanes holding it take that level's values: compare, AND, OR.
//   levels: [16 levels][16 lanes] int8 (the group's table transposed), 16-byte aligned
//   dst 16-byte aligned; idx any alignment
    .section .rodata
    .align  4
mmrt_p4_nibble_mask:
    .byte 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15
    .text
    .align  4
    .global mmrt_p4_cb4_rows
    .type   mmrt_p4_cb4_rows, @function
mmrt_p4_cb4_rows:
    la      t6, mmrt_p4_nibble_mask
    esp.vld.128.ip  q6, t6, 16      // 0x0F in every lane
    li      a5, 4
    esp.movx.w.sar  a5              // shifts by 4
    li      a4, 1
.Lcb4_row:
    esp.zero.q      q0
    esp.vld.l.64.ip q0, a1, 8       // this row's 8 index bytes (the high half stays 0)
    esp.andq        q1, q0, q6      // low nibbles
    esp.vsr.s32     q2, q0          // >> 4 (the byte above's bits land in the masked-off half)
    esp.andq        q2, q2, q6      // high nibbles
    esp.vzip.8      q1, q2          // q1: lo0 hi0 lo1 hi1 ... lo7 hi7 -- lane i's index
    esp.zero.q      q3              // the row
    esp.zero.q      q4              // the level compared against
    mv      t3, a2
    esp.vld.128.ip      q5, t3, 16      // level 0's value for each lane
    esp.vcmp.eq.u8      q2, q1, q4      // lanes whose index is 0
    esp.andq            q2, q2, q5
    esp.orq             q3, q3, q2
    esp.vsadds.s8       q4, q4, a4      // next level
    esp.vld.128.ip      q5, t3, 16      // level 1's value for each lane
    esp.vcmp.eq.u8      q2, q1, q4      // lanes whose index is 1
    esp.andq            q2, q2, q5
    esp.orq             q3, q3, q2
    esp.vsadds.s8       q4, q4, a4      // next level
    esp.vld.128.ip      q5, t3, 16      // level 2's value for each lane
    esp.vcmp.eq.u8      q2, q1, q4      // lanes whose index is 2
    esp.andq            q2, q2, q5
    esp.orq             q3, q3, q2
    esp.vsadds.s8       q4, q4, a4      // next level
    esp.vld.128.ip      q5, t3, 16      // level 3's value for each lane
    esp.vcmp.eq.u8      q2, q1, q4      // lanes whose index is 3
    esp.andq            q2, q2, q5
    esp.orq             q3, q3, q2
    esp.vsadds.s8       q4, q4, a4      // next level
    esp.vld.128.ip      q5, t3, 16      // level 4's value for each lane
    esp.vcmp.eq.u8      q2, q1, q4      // lanes whose index is 4
    esp.andq            q2, q2, q5
    esp.orq             q3, q3, q2
    esp.vsadds.s8       q4, q4, a4      // next level
    esp.vld.128.ip      q5, t3, 16      // level 5's value for each lane
    esp.vcmp.eq.u8      q2, q1, q4      // lanes whose index is 5
    esp.andq            q2, q2, q5
    esp.orq             q3, q3, q2
    esp.vsadds.s8       q4, q4, a4      // next level
    esp.vld.128.ip      q5, t3, 16      // level 6's value for each lane
    esp.vcmp.eq.u8      q2, q1, q4      // lanes whose index is 6
    esp.andq            q2, q2, q5
    esp.orq             q3, q3, q2
    esp.vsadds.s8       q4, q4, a4      // next level
    esp.vld.128.ip      q5, t3, 16      // level 7's value for each lane
    esp.vcmp.eq.u8      q2, q1, q4      // lanes whose index is 7
    esp.andq            q2, q2, q5
    esp.orq             q3, q3, q2
    esp.vsadds.s8       q4, q4, a4      // next level
    esp.vld.128.ip      q5, t3, 16      // level 8's value for each lane
    esp.vcmp.eq.u8      q2, q1, q4      // lanes whose index is 8
    esp.andq            q2, q2, q5
    esp.orq             q3, q3, q2
    esp.vsadds.s8       q4, q4, a4      // next level
    esp.vld.128.ip      q5, t3, 16      // level 9's value for each lane
    esp.vcmp.eq.u8      q2, q1, q4      // lanes whose index is 9
    esp.andq            q2, q2, q5
    esp.orq             q3, q3, q2
    esp.vsadds.s8       q4, q4, a4      // next level
    esp.vld.128.ip      q5, t3, 16      // level 10's value for each lane
    esp.vcmp.eq.u8      q2, q1, q4      // lanes whose index is 10
    esp.andq            q2, q2, q5
    esp.orq             q3, q3, q2
    esp.vsadds.s8       q4, q4, a4      // next level
    esp.vld.128.ip      q5, t3, 16      // level 11's value for each lane
    esp.vcmp.eq.u8      q2, q1, q4      // lanes whose index is 11
    esp.andq            q2, q2, q5
    esp.orq             q3, q3, q2
    esp.vsadds.s8       q4, q4, a4      // next level
    esp.vld.128.ip      q5, t3, 16      // level 12's value for each lane
    esp.vcmp.eq.u8      q2, q1, q4      // lanes whose index is 12
    esp.andq            q2, q2, q5
    esp.orq             q3, q3, q2
    esp.vsadds.s8       q4, q4, a4      // next level
    esp.vld.128.ip      q5, t3, 16      // level 13's value for each lane
    esp.vcmp.eq.u8      q2, q1, q4      // lanes whose index is 13
    esp.andq            q2, q2, q5
    esp.orq             q3, q3, q2
    esp.vsadds.s8       q4, q4, a4      // next level
    esp.vld.128.ip      q5, t3, 16      // level 14's value for each lane
    esp.vcmp.eq.u8      q2, q1, q4      // lanes whose index is 14
    esp.andq            q2, q2, q5
    esp.orq             q3, q3, q2
    esp.vsadds.s8       q4, q4, a4      // next level
    esp.vld.128.ip      q5, t3, 16      // level 15's value for each lane
    esp.vcmp.eq.u8      q2, q1, q4      // lanes whose index is 15
    esp.andq            q2, q2, q5
    esp.orq             q3, q3, q2
    esp.vsadds.s8       q4, q4, a4      // next level
    esp.vst.128.ip  q3, a0, 16
    addi    a3, a3, -1
    bnez    a3, .Lcb4_row
    ret
    .size   mmrt_p4_cb4_rows, . - mmrt_p4_cb4_rows

// void mmrt_p4_tail_row(int8_t *y, const int8_t *a, const int8_t *s, const int8_t *r,
//                       const mmrt_p4_tail_t *t)
//
// A Citrinet block's tail for one time row, all channel groups (the S3's mmrt_s3_tail_row):
//   m = s ? sat8(round_half_up(a[i] * s[i] >> shift)) : a[i]     (SE scale, 1 <= shift <= 13)
//   v = r ? sat8(m + r[i]) : m                                    (residual add)
//   y = relu ? max(v, 0) : v
// t: +0 groups, +4 shift, +8 relu, then at +16 and +32 the rounding term's factors (as
// mmrt_p4_dw_row), at +48 sixteen ones. The residual add goes through the accumulator (m * 1 +
// r * 1, read out by the saturating shift) rather than esp.vadd.s8, whose saturation isn't
// documented. s/r may be NULL. All pointers 16-byte aligned.
    .text
    .align  4
    .global mmrt_p4_tail_row
    .type   mmrt_p4_tail_row, @function
mmrt_p4_tail_row:
    lw      t3, 0(a4)               // groups
    lw      t4, 4(a4)               // shift
    lw      t1, 8(a4)               // relu
    addi    t6, a4, 16
    esp.vld.128.ip  q5, t6, 16      // rnd_a
    esp.vld.128.ip  q4, t6, 16      // rnd_b (lane 0)
    esp.vld.128.ip  q7, t6, 16      // ones
    esp.zero.q      q6
    li      t5, 0                   // (a shift of 0, for the add's read-out)
.Ltail_group:
    esp.vld.128.ip  q3, a1, 16      // a
    beqz    a2, .Ltail_nomul
    esp.vld.128.ip  q1, a2, 16      // s
    esp.zero.qacc
    esp.vmulas.s8.qacc q3, q1       // a * s
    esp.vsmulas.s8.qacc q5, q4, 0   // + 2^(shift - 1)
    esp.srcmb.s8.qacc q3, t4, 1     // m = sat8(... >> shift)
.Ltail_nomul:
    beqz    a3, .Ltail_noadd
    esp.vld.128.ip  q2, a3, 16      // r
    esp.zero.qacc
    esp.vmulas.s8.qacc q3, q7       // m
    esp.vmulas.s8.qacc q2, q7       // + r
    esp.srcmb.s8.qacc q3, t5, 1     // sat8(m + r)
.Ltail_noadd:
    beqz    t1, .Ltail_store
    esp.vmax.s8     q3, q3, q6
.Ltail_store:
    esp.vst.128.ip  q3, a0, 16
    addi    t3, t3, -1
    bnez    t3, .Ltail_group
    ret
    .size   mmrt_p4_tail_row, . - mmrt_p4_tail_row

// void mmrt_p4_dw2d_px(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_p4_dw2d_t *a)
//
// One output pixel of a 2-D depthwise conv, all channel groups: mmrt_p4_dw_row with an outer
// loop over the kernel's rows (the S3's mmrt_s3_dw2d_px). The C driver clips the taps:
//   x: input pixel of the first valid tap (+ g*16 per group): pixels C bytes apart, rows xrow
//   w: [groups][K*K][16] weights at the first valid tap of group 0: kernel rows wrow apart
//   a: +0 nky, +4 nkx (>= 1), +8 C, +12 xrow, +16 wrow, +20 groups, +24 KK16, +28 shift (0..13),
//      +32 relu, then at +48 and +64 the rounding term's factors (as mmrt_p4_dw_row)
    .text
    .align  4
    .global mmrt_p4_dw2d_px
    .type   mmrt_p4_dw2d_px, @function
mmrt_p4_dw2d_px:
    lw      a4, 28(a3)              // shift
    lw      a5, 8(a3)               // C
    lw      a6, 20(a3)              // groups
    lw      t1, 32(a3)              // relu
    addi    t6, a3, 48
    esp.vld.128.ip  q5, t6, 16      // rnd_a
    esp.vld.128.ip  q4, t6, 16      // rnd_b (lane 0)
    esp.zero.q      q6
.Ldw2_group:
    mv      t3, a1                  // x: this group's first tap row
    mv      t2, a2                  // w: this group's first tap row
    lw      a7, 0(a3)               // nky
    esp.zero.qacc
.Ldw2_row:
    mv      t4, t3
    mv      t5, t2
    esp.vld.128.xp  q0, t4, a5      // x tap 0 of this row
    esp.vld.128.ip  q1, t5, 16      // w tap 0 of this row
    lw      t0, 4(a3)               // nkx
    addi    t0, t0, -1
    beqz    t0, .Ldw2_last
.Ldw2_tap:
    esp.vmulas.s8.qacc.ld.ip q1, t5, 16, q0, q1     // acc += x * w; next w
    esp.vld.128.xp  q0, t4, a5                      // next x
    addi    t0, t0, -1
    bnez    t0, .Ldw2_tap
.Ldw2_last:
    esp.vmulas.s8.qacc q0, q1
    lw      t0, 12(a3)              // xrow
    add     t3, t3, t0
    lw      t0, 16(a3)              // wrow
    add     t2, t2, t0
    addi    a7, a7, -1
    bnez    a7, .Ldw2_row
    beqz    a4, .Ldw2_shifted
    esp.vsmulas.s8.qacc q5, q4, 0   // + 2^(shift - 1)
.Ldw2_shifted:
    esp.srcmb.s8.qacc q3, a4, 1     // q3 = sat8(QACC >> shift)
    beqz    t1, .Ldw2_store
    esp.vmax.s8     q3, q3, q6
.Ldw2_store:
    esp.vst.128.ip  q3, a0, 16
    addi    a1, a1, 16              // next channel group
    lw      t0, 24(a3)              // KK16
    add     a2, a2, t0
    addi    a6, a6, -1
    bnez    a6, .Ldw2_group
    ret
    .size   mmrt_p4_dw2d_px, . - mmrt_p4_dw2d_px

// void mmrt_p4_colsum16(int32_t *sums, const int8_t *x, int T, int C)
//
// sums[i] += the sum of channel i over T rows (C bytes apart), for 16 channels: QACC[i] += x[t][i] * 1 in its 16 lanes of 32 bits.
// T >= 1; both pointers 16-byte aligned.
    .text
    .align  4
    .global mmrt_p4_colsum16
    .type   mmrt_p4_colsum16, @function
mmrt_p4_colsum16:
    addi    sp, sp, -32             // sixteen ones
    addi    a5, sp, 15
    andi    a5, a5, -16
    li      a4, 0x01010101
    sw      a4, 0(a5)
    sw      a4, 4(a5)
    sw      a4, 8(a5)
    sw      a4, 12(a5)
    esp.vld.128.ip  q7, a5, 0
    addi    sp, sp, 32
    mv      a5, a0
    esp.ld.qacc.l.l.128.ip a5, 16
    esp.ld.qacc.l.h.128.ip a5, 16
    esp.ld.qacc.h.l.128.ip a5, 16
    esp.ld.qacc.h.h.128.ip a5, 16
    esp.vld.128.xp  q0, a1, a3
    addi    a2, a2, -1              // the last row is peeled
    srli    a4, a2, 2
    andi    a2, a2, 3
    beqz    a4, .Lcs_rest
.Lcs_four:
    esp.vmulas.s8.qacc.ld.xp q0, a1, a3, q0, q7
    esp.vmulas.s8.qacc.ld.xp q0, a1, a3, q0, q7
    esp.vmulas.s8.qacc.ld.xp q0, a1, a3, q0, q7
    esp.vmulas.s8.qacc.ld.xp q0, a1, a3, q0, q7
    addi    a4, a4, -1
    bnez    a4, .Lcs_four
.Lcs_rest:
    beqz    a2, .Lcs_last
.Lcs_one:
    esp.vmulas.s8.qacc.ld.xp q0, a1, a3, q0, q7
    addi    a2, a2, -1
    bnez    a2, .Lcs_one
.Lcs_last:
    esp.vmulas.s8.qacc q0, q7
    esp.st.qacc.l.l.128.ip a0, 16
    esp.st.qacc.l.h.128.ip a0, 16
    esp.st.qacc.h.l.128.ip a0, 16
    esp.st.qacc.h.h.128.ip a0, 16
    ret
    .size   mmrt_p4_colsum16, . - mmrt_p4_colsum16
