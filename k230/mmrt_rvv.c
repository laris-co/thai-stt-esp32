#include "mmrt_rvv.h"

#include <riscv_vector.h>
#include <stdlib.h>
#include <string.h>

// What a C908 needs for each instruction decides how these loops look. In clocks, with its registers of 128 bits, measured by others on a CanMV-K230
// (https://camel-cdr.github.io/rvv-bench-results/canmv_k230/index.html):
//   - 16 products of two bytes, added to sums of 16 bits (vwmacc): 2. Added to sums of 32 bits: 6, in two instructions. So 16 bits, wherever they are enough.
//   - An instruction for 2, 4 or 8 registers at once takes 2, 4 or 8 times as long as for one. It saves instructions, not time.
//   - Reading 16 bytes: about 2. So what has been read should be used several times, and read while something else is being multiplied.
//   - Picking bytes out of registers (vrgather): 4 for one register, 16 for two, 65 for four. Out of memory (vluxei8): 1.5 for each byte.
// Every call says how many numbers it wants (vl) and never more than 128 bits per register hold: longer registers give the same results.

#define V(name) __riscv_##name
#ifdef __riscv_xtheadvector     // The older vectors of a C906 (RVV 0.7.1; LicheeRV Nano, MaixCAM): no half registers, tables only read in order, other names
#define WIDER_U8(p, vl) V(vlmul_trunc_v_u16m2_u16m1)(V(vwcvtu_x_x_v_u16m2)(V(vle8_v_u8m1)(p, vl), vl))
#define WIDER_I8(p, vl) V(vwcvt_x_x_v_i16m4)(V(vle8_v_i8m2)(p, vl), vl)
#define LOOKUP V(vloxei8)
#define OP(name) "th." name
#define LOAD8 "th.vle.v"
#define AS_BEFORE ""
#else
#define WIDER_U8(p, vl) V(vzext_vf2_u16m1)(V(vle8_v_u8mf2)(p, vl), vl)
#define WIDER_I8(p, vl) V(vsext_vf2_i16m4)(V(vle8_v_i8m2)(p, vl), vl)
#define LOOKUP V(vluxei8)
#define OP(name) name
#define LOAD8 "vle8.v"
#define AS_BEFORE ", ta, ma"
#endif
#define UP __RISCV_VXRM_RNU                                    // rounds half up, as the engine does
#define INLINE static inline __attribute__((always_inline))
#define NOT_INLINE static __attribute__((noinline))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

enum {
    F = 4,                     // frames at a time: their sums, 32 outputs of 16 bits each, are 16 of the 32 registers
    W = 32,                    // outputs at a time
    LINE = 64,                 // bytes of a cache line, and channels at a time in depthwise layers
    CACHE = 22000,             // bytes of the first cache (32 KB) for a pass over a 1x1 layer. The fewest misses of seven sizes in QEMU's model of a cache
    MOST_C = 640,              // inputs of a 1x1 layer
    PART = 64,                 // so many of them are looked at together: are 16 bits enough for their sum?
    PARTS = MOST_C / PART,
    TILES = 16,                // so many times F frames in a pass, at most
    LIST = CACHE / 5 + MOST_C,
};

// The 1 in s + 1 * v, the way to add numbers of 8 bits to sums of 16, or of 16 to 32, that leaves the sum in its registers. If gcc saw this 1 it would take
// vwadd and copy the whole sum first, which takes longer than the addition
INLINE int one(void)
{
    int i = 1;
    __asm__("" : "+r"(i));
    return i;
}
#define ADD(s, v, vl) V(vwmacc)(s, one(), v, vl)

// sums of 16 bits -> outputs. least: 0 after a ReLU, or -128
INLINE void put(vint16m4_t s, int shift, int least, int8_t *y, size_t vl)
{
    V(vse8)(y, V(vmax)(V(vnclip)(s, shift, UP, vl), least, vl), vl);
}

#define ALL(one) do { one(0); if (frames > 1) one(1); if (frames > 2) one(2); if (frames > 3) one(3); } while (0)
#define KEEP(f) V(vse16)(first[f], s##f, vl)
#define JOIN(f) s##f = V(vsadd)(s##f, V(vle16_v_i16m4)(first[f], vl), vl)      // stops at 32767: up to a shift of 8 that still becomes 127, as it should

// ---- 1x1 layers. Four frames and 32 outputs at a time: what has been read of the weights is multiplied four times. Inputs that are zero in all four frames,
// three in ten, are left out. Are 16 bits enough for a sum? Neither it nor any part of it is larger than the root of (the squares of its inputs added up) times
// (the squares of its weights added up). The second is known when the weights are unpacked, the first costs little. For two thirds of all sums that is a yes,
// and for most others two sums of 16 bits will do, one for each half of the inputs.

typedef struct {               // a layer's weights, made ready by unpack(). Its arrays follow in the same piece of memory
    int C, N, parts;
    int32_t *bias;             // [N]
    int16_t *bias16;           // [N], where it fits
    uint32_t *limit;           // [N / W][3] the inputs' squares must stay below: for one sum of 16 bits, or for one of each half
    uint32_t *norm;            // [N / W][PARTS] the weights' squares, of that output which has the most
    int8_t *w;                 // [N / W][C][W]
} layer_t;

typedef struct {               // the inputs of some frames, without those that are zero in all four of a group
    uint32_t x[LIST];          // one byte for each frame
    uint16_t at[LIST + 2];     // where the weights of this input begin
} list_t;

typedef struct {               // four frames
    int from[PARTS + 1];       // where the inputs of each part begin in the list
    uint32_t most[PARTS], all, half[2];                        // squares, of that frame which has the most
} few_t;

// One group of 16 outputs with weights of 4 bits, as mmrt.h describes them. From one row of 16 to the next it is W bytes
static void unpack_cb4(int8_t *dst, const uint8_t *src, int C)
{
    const vuint8m1_t lane = V(vsll)(V(vid_v_u8m1)(16), 4, 16);
    const uint8_t *idx = src + 256;
    for (int c = 0; c < C; c++, idx += 8, dst += W) {
        const vuint16m1_t i = WIDER_U8(idx, 8);
        const vuint8m1_t level = V(vreinterpret_v_u16m1_u8m1)(V(vand)(V(vor)(i, V(vsll)(i, 4, 8), 8), 0x0f0f, 8));
        V(vse8)(dst, LOOKUP((const int8_t *)src, V(vor)(level, lane, 16), 16), 16);
    }
}

static uint32_t limit(uint32_t squares, int32_t bias)
{
    const int64_t room = 32767 - (bias < 0 ? -(int64_t)bias : bias);
    return room < 0 ? 0 : squares ? (uint32_t)(room * room / squares) + 1 : UINT32_MAX;
}

static int8_t *unpack(const int8_t *w, int wfmt, int C, int N, const int32_t *bias)     // NULL: no memory, or not a layer for conv1x1()
{
    if (C < 16 || C > MOST_C || C % 16 || N < 16 || N % 16) return NULL;
    const int B = (N + W - 1) / W, P = (C + PART - 1) / PART;
    const size_t head = (sizeof(layer_t) + (size_t)B * (W * 6 + 3 * 4 + PARTS * 4) + 63) & ~(size_t)63;
    int8_t *p = (int8_t *)aligned_alloc(64, head + (size_t)B * C * W);
    if (!p) return NULL;
    memset(p, 0, head);
    layer_t *l = (layer_t *)p;
    l->C = C, l->N = N, l->parts = P;
    l->bias = (int32_t *)(l + 1), l->limit = (uint32_t *)(l->bias + B * W), l->norm = l->limit + 3 * B, l->bias16 = (int16_t *)(l->norm + B * PARTS);
    l->w = p + head;
    for (int i = 0; bias && i < N; i++) l->bias[i] = bias[i], l->bias16[i] = (int16_t)bias[i];
    for (int i = 0; i < 3 * B; i++) l->limit[i] = UINT32_MAX;
    for (int g = 0; g < N / 16; g++) {
        int8_t *to = l->w + ((size_t)(g / 2) * C * 2 + g % 2) * 16;
        const int8_t *from = w + g * mmrt_wgroup_bytes(C, wfmt);
        if (wfmt == MMRT_W_CB4) unpack_cb4(to, (const uint8_t *)from, C);
        else for (int c = 0; c < C; c++) memcpy(to + (size_t)c * W, from + (size_t)c * 16, 16);
        uint32_t of[PARTS][16], half[2][16] = {{0}}, *lim = l->limit + g / 2 * 3, *norm = l->norm + g / 2 * PARTS;
        for (int k = 0; k < P; k++) {
            vint32m4_t s = V(vmv_v_x_i32m4)(0, 16);
            for (int c = k * PART; c < MIN(C, (k + 1) * PART); c++) {
                const vint8m1_t v = V(vle8_v_i8m1)(to + (size_t)c * W, 16);
                s = ADD(s, V(vwmul)(v, v, 16), 16);
            }
            V(vse32)((int32_t *)of[k], s, 16);
        }
        for (int j = 0; j < 16; j++) {
            for (int k = 0; k < P; k++) half[k >= P / 2][j] += of[k][j], norm[k] = MAX(norm[k], of[k][j]);
            lim[0] = MIN(lim[0], limit(half[0][j] + half[1][j], l->bias[g * 16 + j]));
            lim[1] = MIN(lim[1], limit(half[0][j], 0)), lim[2] = MIN(lim[2], limit(half[1][j], l->bias[g * 16 + j]));
        }
    }
    return p;
}

static int gather(few_t *g, list_t *l, int n, const int8_t *x, size_t step, int frames, int C)         // four frames, at the end fewer, into the list
{
    static const int8_t none[MOST_C];
    const int8_t *xa = x, *xb = frames > 1 ? x + step : none, *xc = frames > 2 ? x + 2 * step : none, *xd = frames > 3 ? x + 3 * step : none;
    const vuint8m1_t id = V(vid_v_u8m1)(16);
    const vint32m1_t nil = V(vmv_s_x_i32m1)(0, 1);
    const int P = (C + PART - 1) / PART;
    uint32_t half[2][F] = {{0}};
    for (int k = 0; k < P; k++) {
        vint32m1_t sa = nil, sb = nil, sc = nil, sd = nil;
        g->from[k] = n;
        for (int i = k * PART; i < MIN(C, (k + 1) * PART); i += 16) {
            const vint8m1_t a = V(vle8_v_i8m1)(xa + i, 16), b = V(vle8_v_i8m1)(xb + i, 16), c = V(vle8_v_i8m1)(xc + i, 16), d = V(vle8_v_i8m1)(xd + i, 16);
#define U(v) V(vreinterpret_v_i8m1_u8m1)(v)
            const vbool8_t some = V(vmsne)(V(vmaxu)(V(vmaxu)(U(a), U(b), 16), V(vmaxu)(U(c), U(d), 16), 16), 0, 16);
            const size_t m = V(vcpop)(some, 16);
#define PACK(v) V(vcompress)(U(v), some, 16)
            const vuint8m1_t p = PACK(b), q = PACK(d);         // a + 256 b: a + b + 255 b, two instructions that need no zeros
            const vuint16m2_t ab = V(vwmaccu)(V(vwaddu_vv)(PACK(a), p, m), 255, p, m), cd = V(vwmaccu)(V(vwaddu_vv)(PACK(c), q, m), 255, q, m);
            V(vse32)(l->x + n, V(vwmaccu)(V(vwaddu_vv)(ab, cd, m), 65535, cd, m), m);
            V(vse16)(l->at + n, V(vadd)(V(vwmulu)(V(vcompress)(id, some, 16), W, m), i * W, m), m);
            n += m;
#define SQUARES(s, v) s = V(vwredsum)(V(vwmul)(v, v, 16), s, 16)
            SQUARES(sa, a), SQUARES(sb, b), SQUARES(sc, c), SQUARES(sd, d);
        }
        const uint32_t of[F] = {V(vmv_x)(sa), V(vmv_x)(sb), V(vmv_x)(sc), V(vmv_x)(sd)};
        g->most[k] = MAX(MAX(of[0], of[1]), MAX(of[2], of[3]));
        for (int f = 0; f < F; f++) half[k >= P / 2][f] += of[f];
    }
    g->from[P] = n, l->at[n] = l->at[n + 1] = 0;
    g->all = g->half[0] = g->half[1] = 0;
    for (int f = 0; f < F; f++)
        g->all = MAX(g->all, half[0][f] + half[1][f]), g->half[0] = MAX(g->half[0], half[0][f]), g->half[1] = MAX(g->half[1], half[1][f]);
    return n;
}

// The products of the inputs i ... to - 1 with their weights, added to the sums of each frame. This is where nearly all of the time goes, and the one loop that
// is written by hand: the next weights must arrive in one register while the last multiplications still read the other. gcc loads them into the same one
INLINE void add_up(const int frames, vint16m4_t *s0, vint16m4_t *s1, vint16m4_t *s2, vint16m4_t *s3, const list_t *in, int i, int to, const int8_t *w,
                   size_t vl)
{
    if (i >= to) return;
    const uint32_t *x = in->x + i;
    const uint16_t *at = in->at + i;
    long pairs = (to - i) / 2, one = (to - i) & 1, a, v;
    vint8m2_t p, q;
#define LOAD(n, to) "lhu %[a], 2*" n "(%[at])\n add %[a], %[a], %[w]\n " LOAD8 " %[" to "], (%[a])\n"
#define MUL1(w) OP("vwmacc.vx") " %[s0], %[v], %[" w "]\n"
#define MUL2(w) MUL1(w) "srli %[v], %[v], 8\n " OP("vwmacc.vx") " %[s1], %[v], %[" w "]\n"
#define MUL3(w) MUL2(w) "srli %[v], %[v], 8\n " OP("vwmacc.vx") " %[s2], %[v], %[" w "]\n"
#define MUL4(w) MUL3(w) "srli %[v], %[v], 8\n " OP("vwmacc.vx") " %[s3], %[v], %[" w "]\n"
#define LOOP(MUL) __asm__ volatile( \
        OP("vsetvli") " zero, %[vl], e8, m2" AS_BEFORE "\n" LOAD("0", "p") "beqz %[pairs], 2f\n" \
        "1: lw %[v], 0(%[x])\n" LOAD("1", "q") MUL("p") "lw %[v], 4(%[x])\n" LOAD("2", "p") MUL("q") \
        "addi %[pairs], %[pairs], -1\n addi %[x], %[x], 8\n addi %[at], %[at], 4\n bnez %[pairs], 1b\n" \
        "2: beqz %[one], 3f\n lw %[v], 0(%[x])\n" MUL("p") "3:\n" \
        : [s0] "+&vr"(*s0), [s1] "+&vr"(*s1), [s2] "+&vr"(*s2), [s3] "+&vr"(*s3), [p] "=&vr"(p), [q] "=&vr"(q), [x] "+&r"(x), [at] "+&r"(at), \
          [pairs] "+&r"(pairs), [a] "=&r"(a), [v] "=&r"(v) \
        : [w] "r"(w), [vl] "r"(vl), [one] "r"(one) : "vl", "vtype", "memory")
    if (frames == 4) LOOP(MUL4);
    else if (frames == 3) LOOP(MUL3);
    else if (frames == 2) LOOP(MUL2);
    else LOOP(MUL1);
}

// Neither one sum of 16 bits nor two are surely enough: as many parts of 64 inputs together as go into one, and all of these sums added up in 32 bits. A part
// that is too large by itself is added in 32 bits from the start
NOT_INLINE void in_parts(int frames, const layer_t *l, int b, const list_t *in, const few_t *g, int shift, int least, int8_t *y)
{
    const size_t vl = MIN(W, l->N - b * W);
    const int8_t *w = l->w + (size_t)b * l->C * W;
    const uint32_t *norm = l->norm + b * PARTS;
    int16_t sum[PARTS][F][W];
    int n = 0, large = 0;
    for (int k = 0, e; k < l->parts; k = e) {
        uint64_t p = 0, q = 0;
        for (e = k; e < l->parts && (p + g->most[e]) * (q + norm[e]) <= 32767u * 32767u; e++) p += g->most[e], q += norm[e];
        if (e == k) { large |= 1 << e++; continue; }
        vint16m4_t s0 = V(vmv_v_x_i16m4)(0, vl), s1 = s0, s2 = s0, s3 = s0;
        add_up(4, &s0, &s1, &s2, &s3, in, g->from[k], g->from[e], w, vl);
        V(vse16)(sum[n][0], s0, vl), V(vse16)(sum[n][1], s1, vl), V(vse16)(sum[n][2], s2, vl), V(vse16)(sum[n][3], s3, vl);
        n++;
    }
    for (int f = 0; f < frames; f++) {
        vint32m8_t s = V(vle32_v_i32m8)(l->bias + b * W, vl);
        for (int i = 0; i < n; i++) s = ADD(s, V(vle16_v_i16m4)(sum[i][f], vl), vl);
        for (int k = 0; large >> k; k++)
            for (int i = g->from[k]; (large >> k & 1) && i < g->from[k + 1]; i++)
                s = ADD(s, V(vwmul)(V(vle8_v_i8m2)(w + in->at[i], vl), (int8_t)(in->x[i] >> 8 * f), vl), vl);
        put(V(vnclip)(s, shift, UP, vl), 0, least, y + (size_t)f * l->N, vl);
    }
}

INLINE void block(const int frames, const layer_t *l, int b, const list_t *in, const few_t *g, int shift, int least, int8_t *y)      // 32 outputs, four frames
{
    const uint32_t *limit = l->limit + 3 * b;
    const int once = g->all < limit[0], n = g->from[l->parts], half = once ? g->from[0] : g->from[l->parts / 2];
    y += b * W;
    if (!once && (shift > 8 || g->half[0] >= limit[1] || g->half[1] >= limit[2])) {
        in_parts(frames, l, b, in, g, shift, least, y);
        return;
    }
    const size_t vl = MIN(W, l->N - b * W);
    const int8_t *w = l->w + (size_t)b * l->C * W;
    int16_t first[F][W];
    vint16m4_t s0, s1, s2, s3;
    if (!once) {
        s0 = s1 = s2 = s3 = V(vmv_v_x_i16m4)(0, vl);
        add_up(frames, &s0, &s1, &s2, &s3, in, g->from[0], half, w, vl);
        ALL(KEEP);
    }
    s0 = s1 = s2 = s3 = V(vle16_v_i16m4)(l->bias16 + b * W, vl);
    add_up(frames, &s0, &s1, &s2, &s3, in, half, n, w, vl);
    if (!once) ALL(JOIN);
#define PUT(f) put(s##f, shift, least, y + (size_t)f * l->N, vl)
    ALL(PUT);
}

NOT_INLINE void fewer(int frames, const layer_t *l, int b, const list_t *in, const few_t *g, int shift, int least, int8_t *y)        // the last one to three
{
    if (frames == 1) block(1, l, b, in, g, shift, least, y);
    else if (frames == 2) block(2, l, b, in, g, shift, least, y);
    else block(3, l, b, in, g, shift, least, y);
}

NOT_INLINE int conv1x1(const int8_t *x, const layer_t *l, int stride, int shift, int relu, int8_t *y, int T)
{
    if (shift < 0 || shift > 15) return 0;
    const size_t step = (size_t)stride * l->C;
    const int least = relu ? 0 : -128;
    const int tile = F * MAX(1, MIN(TILES, (CACHE - l->C * W) / (l->C * 5)));
    list_t in;
    few_t g[TILES];
    for (int t0 = 0; t0 < T; t0 += tile) {
        const int n = MIN(tile, T - t0);
        for (int t = 0, i = 0; t < n; t += F) i = gather(&g[t / F], &in, i, x + (t0 + t) * step, step, MIN(F, n - t), l->C);
        for (int b = 0; b * W < l->N; b++)
            for (int t = 0; t < n; t += F) {
                int8_t *to = y + (size_t)(t0 + t) * l->N;
                if (t + F <= n) block(F, l, b, &in, &g[t / F], shift, least, to);
                else fewer(n - t, l, b, &in, &g[t / F], shift, least, to);
            }
    }
    return 1;
}

// ---- depthwise layers. 64 channels at a time go into a buffer of their own, with zeros before and after the recording: there a frame is one cache line. Again
// four frames together: a row of inputs is read once and used by all that need it. The largest and the smallest input of a channel tell if 16 bits are enough.

// K taps of four frames, added to their sums. fresh: the sums begin with the first tap
INLINE void slide(vint16m4_t *s0, vint16m4_t *s1, vint16m4_t *s2, vint16m4_t *s3, int fresh, const int8_t *x, size_t xstep, const int8_t *w, size_t wstep,
                  int K, size_t vl)
{
#define ROW() (x += xstep, V(vle8_v_i8m2)(x - xstep, vl))
#define TAP(a, b, c, d) do { \
        const vint8m2_t v = V(vle8_v_i8m2)(w, vl); \
        w += wstep, *s0 = V(vwmacc)(*s0, a, v, vl), *s1 = V(vwmacc)(*s1, b, v, vl), *s2 = V(vwmacc)(*s2, c, v, vl), *s3 = V(vwmacc)(*s3, d, v, vl); \
    } while (0)
    vint8m2_t a = ROW(), b = ROW(), c = ROW(), d;
    if (fresh) {
        const vint8m2_t v = V(vle8_v_i8m2)(w, vl), o = a;
        a = b, b = c, c = ROW(), w += wstep, K--;
        *s0 = V(vwmul)(o, v, vl), *s1 = V(vwmul)(a, v, vl), *s2 = V(vwmul)(b, v, vl), *s3 = V(vwmul)(c, v, vl);
    }
    for (; K >= 4; K -= 4) {
        d = ROW();
        TAP(a, b, c, d);
        a = ROW();
        TAP(b, c, d, a);
        b = ROW();
        TAP(c, d, a, b);
        c = ROW();
        TAP(d, a, b, c);
    }
    if (K < 1) return;
    d = ROW();
    TAP(a, b, c, d);
    if (K < 2) return;
    a = ROW();
    TAP(b, c, d, a);
    if (K < 3) return;
    b = ROW();
    TAP(c, d, a, b);
}

INLINE void taps(vint16m4_t *s0, vint16m4_t *s1, vint16m4_t *s2, vint16m4_t *s3, const int8_t *x, const int8_t *w, int K, int stride, size_t vl)
{
    for (int p = 0; p < MIN(stride, K); p++)                   // with a stride of 2 every second tap, then the others: so rows still serve several frames
        slide(s0, s1, s2, s3, !p, x + p * LINE, stride * LINE, w + p * LINE, stride * LINE, (K - p + stride - 1) / stride, vl);
}

static int fits(const int8_t *hi, const int8_t *lo, const int8_t *w, int K, size_t vl)
{
    vint16m4_t up = V(vmv_v_x_i16m4)(0, vl), down = up;
    for (int k = 0; k < K; k++) {
        const vint8m2_t v = V(vle8_v_i8m2)(w + k * LINE, vl);
        up = ADD(up, V(vmax)(v, 0, vl), vl), down = ADD(down, V(vmin)(v, 0, vl), vl);
    }
    const vint16m4_t h = WIDER_I8(hi, vl), l = WIDER_I8(lo, vl);
    return !V(vcpop)(V(vmsgt)(V(vwmacc)(V(vwmul)(h, up, vl), l, down, vl), 32767, vl), vl) &&
           !V(vcpop)(V(vmslt)(V(vwmacc)(V(vwmul)(h, down, vl), l, up, vl), -32768, vl), vl);
}

// 32 channels of four frames. pieces: one sum of 16 bits, or one of each half, or 0: sums of 32 bits
static void four(int pieces, const int8_t *x, const int8_t *w, int K, int stride, int shift, int least, int8_t *y, int C, int frames, size_t vl)
{
    if (!pieces) {
        for (int f = 0; f < frames; f++) {
            vint32m8_t s = V(vmv_v_x_i32m8)(0, vl);
            for (int k = 0; k < K; k++) s = ADD(s, V(vwmul)(V(vle8_v_i8m2)(x + (f * stride + k) * LINE, vl), V(vle8_v_i8m2)(w + k * LINE, vl), vl), vl);
            put(V(vnclip)(s, shift, UP, vl), 0, least, y + (size_t)f * C, vl);
        }
        return;
    }
    vint16m4_t s0 = V(vundefined_i16m4)(), s1 = s0, s2 = s0, s3 = s0;
    int16_t first[F][W];
    const int half = pieces == 2 ? K / 2 : 0;
    if (half) {
        taps(&s0, &s1, &s2, &s3, x, w, half, stride, vl);
        ALL(KEEP);
    }
    taps(&s0, &s1, &s2, &s3, x + half * LINE, w + half * LINE, K - half, stride, vl);
    if (half) ALL(JOIN);
#define PUTC(f) put(s##f, shift, least, y + (size_t)f * C, vl)
    ALL(PUTC);
}

static int depthwise(const int8_t *x, int T_in, int C, const int8_t *w, int K, int stride, int pad, int shift, int relu, int8_t *y, int T)
{
    if (T < 1 || C % 16 || K > 255 || shift < 0 || shift > 15) return 0;       // 255 weights of -128 still go into 16 bits
    const int least = relu ? 0 : -128, rows = ((T + F - 1) / F * F - 1) * stride + K;
    int8_t *in = (int8_t *)aligned_alloc(64, ((size_t)rows + K) * LINE);
    if (!in) return 0;
    int8_t *by = in + (size_t)rows * LINE;
    memset(in, 0, (size_t)rows * LINE);
    for (int c = 0; c < C; c += LINE) {
        const int n = MIN(LINE, C - c);
        int8_t hi[LINE], lo[LINE];
        int pieces[LINE / W];
        vint8m4_t most = V(vmv_v_x_i8m4)(0, n), least_in = most;
        for (int r = MAX(pad, 0); r < MIN(rows, pad + T_in); r++) {            // a pad below 0 leaves frames out at both ends
            const vint8m4_t v = V(vle8_v_i8m4)(x + (size_t)(r - pad) * C + c, n);
            most = V(vmax)(most, v, n), least_in = V(vmin)(least_in, v, n);
            V(vse8)(in + (size_t)r * LINE, v, n);
        }
        V(vse8)(hi, most, n), V(vse8)(lo, least_in, n);
        for (int k = 0; k < K; k++)
            for (int j = 0; j < n; j += 16) memcpy(by + k * LINE + j, w + (size_t)(c + j) * K + k * 16, 16);
        for (int j = 0; j < n; j += W) {
            const int8_t *h = hi + j, *l = lo + j, *v = by + j;
            const size_t vl = MIN(W, n - j);
            pieces[j / W] = fits(h, l, v, K, vl) ? 1 : shift <= 8 && fits(h, l, v, K / 2, vl) && fits(h, l, v + K / 2 * LINE, K - K / 2, vl) ? 2 : 0;
        }
        for (int t = 0; t < T; t += F)
            for (int j = 0; j < n; j += W)
                four(pieces[j / W], in + (size_t)t * stride * LINE + j, by + j, K, stride, shift, least, y + (size_t)t * C + c + j, C, MIN(F, T - t),
                     MIN(W, n - j));
    }
    free(in);
    return 1;
}

// ---- the rest

void mmrt_tail_c1(const int8_t *a, const int8_t *s, const int8_t *r, int T, int C, int shift, int relu, int8_t *y)
{
    for (size_t c = 0, vl; c < (size_t)C; c += vl) {
        vl = V(vsetvl_e8m4)(C - c);
        const vint8m4_t by = s && shift < 16 ? V(vle8_v_i8m4)(s + c, vl) : V(vmv_v_x_i8m4)(0, vl);     // from 16 on nothing is left of a product
        for (int t = 0; t < T; t++) {
            const size_t at = (size_t)t * C + c;
            vint8m4_t v = V(vle8_v_i8m4)(a + at, vl);
            if (s) v = V(vnclip)(V(vwmul)(v, by, vl), shift, UP, vl);
            if (r) v = V(vsadd)(v, V(vle8_v_i8m4)(r + at, vl), vl);
            V(vse8)(y + at, relu ? V(vmax)(v, 0, vl) : v, vl);
        }
    }
}

static void mean(const int8_t *x, int T, int C, int e_in, int e_out, int8_t *y)
{
    const int k = e_in - e_out;
    const int64_t den = k >= 0 ? T : (int64_t)T << -k;
    for (int c = 0; c < C; c += LINE) {
        const int n = MIN(LINE, C - c);
        int32_t sum[LINE] = {0};
        for (int t = 0; t < T;) {
            vint16m8_t s = V(vmv_v_x_i16m8)(0, n);
            for (const int e = MIN(T, t + 256); t < e; t++) s = ADD(s, V(vle8_v_i8m4)(x + (size_t)t * C + c, n), n);   // 256 times -128 still go into 16 bits
            int16_t of[LINE];
            V(vse16)(of, s, n);
            for (int i = 0; i < n; i++) sum[i] += of[i];
        }
        for (int i = 0; i < n; i++) {
            const int64_t a = 2 * (k >= 0 ? (int64_t)sum[i] << k : sum[i]) + den, b = 2 * den, v = a >= 0 ? a / b : -((-a + b - 1) / b);
            y[c + i] = v > 127 ? 127 : v < -128 ? -128 : (int8_t)v;
        }
    }
}

static void table(const int8_t *x, int n, const int8_t *lut, int8_t *y)
{
    for (size_t vl; n > 0; n -= vl, x += vl, y += vl) {
        vl = V(vsetvl_e8m8)(n);
        V(vse8)(y, LOOKUP(lut, V(vxor)(V(vle8_v_u8m8)((const uint8_t *)x, vl), 128, vl), vl), vl);
    }
}

int mmrt_layer_rvv(mmrt_model_t *m, int i, const int8_t *x, int T_in, const int8_t *w, int8_t *y, int T_out)
{
    const mmrt_op_t *op = &m->ops[i];
    const int C = m->tensors[op->in0].channels, N = m->tensors[op->out].channels;
    switch (op->kind) {
    case MMRT_DWCONV:
        return depthwise(x, T_in, C, w, op->K, op->stride, op->pad, op->shift, op->relu, y, T_out);
    case MMRT_CONV1X1:
        if (!m->wdec) m->wdec = (int8_t **)calloc(m->hdr->n_ops, sizeof(*m->wdec));
        if (!m->wdec) return 0;
        if (!m->wdec[i]) m->wdec[i] = unpack(w, op->wfmt, C, N, op->b_off != 0xffffffffu ? (const int32_t *)(m->blob + op->b_off) : NULL);
        return m->wdec[i] && conv1x1(x, (const layer_t *)m->wdec[i], op->stride, op->shift, op->relu, y, T_out);
    case MMRT_MEAN:
        return mean(x, T_in, C, op->e_a, op->e_out, y), 1;
    case MMRT_LUT:
        return table(x, T_in * C, w, y), 1;
    }
    return 0;
}
