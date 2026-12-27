// Do the vector kernels compute what the engine's reference computes, bit for bit? Thousands of layers with random sizes, shifts and numbers:
//   qemu-riscv64 -cpu thead-c908v build/riscv64/kernels       registers of 128 bits, as a C908 has them
//   qemu-riscv64 -cpu max,vlen=256 build/riscv64/kernels      longer ones
// The numbers are random, or nearly all zero, or the largest and the smallest that there are, or such that a sum ends just below or just above what 16 bits can
// hold. A buffer begins at any address. Many lie next to memory that nobody may touch, where one byte too far ends the program; what is around the others must
// stay as it was.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/param.h>

#include "mmrt_ref.h"
#include "mmrt_rvv.h"

enum { ROOM = 1 << 20, PAGE = 4096, X = 0, Y, S, R, WEIGHTS, BIAS, OWN, SLOTS };
static int8_t want[ROOM], half[ROOM], *from[SLOTS], *to[SLOTS];
static int bad;

static uint32_t rnd(void)
{
    static uint64_t r = 88172645463325252ull;
    r ^= r << 13, r ^= r >> 7, r ^= r << 17;
    return (uint32_t)(r >> 16);
}
static int upto(int n) { return 1 + rnd() % n; }

static int8_t *place(int slot, size_t n)                       // for n bytes, at the beginning of a slot or at its end, or some bytes away from there
{
    if (!from[slot]) {
        int8_t *p = mmap(NULL, ROOM + 2 * PAGE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED || mprotect(p + PAGE, ROOM, PROT_READ | PROT_WRITE)) perror("no memory"), exit(2);
        from[slot] = p + PAGE, to[slot] = p + PAGE + ROOM;
        memset(from[slot], 0x5a, ROOM);
    }
    const int off = rnd() & 1 ? 0 : rnd() % 64 & (slot == BIAS ? ~3 : ~0);
    return rnd() & 1 ? from[slot] + off : to[slot] - n - off;
}

// The memory that the kernels ask for is such a slot as well, one piece at a time, with what the layers before have left in it. The linker sends them here,
// see build.sh
void __real_free(void *p);
static void *own;
void *__wrap_aligned_alloc(size_t align, size_t n)
{
    if (own) puts("  more than one piece of memory, or one that was not given back"), exit(2);
    return own = (void *)((uintptr_t)place(OWN, n) & -align);
}
void __wrap_free(void *p)
{
    if (p && p == own) own = NULL;
    else __real_free(p);
}

static void fill(int8_t *p, size_t n)
{
    const int how = rnd() % 9;
    for (size_t i = 0; i < n; i++) {
        const int v = (int8_t)rnd(), some = rnd() % 32;
        p[i] = how == 0 ? v : how == 1 ? (v & 1 ? 127 : -128) : how == 2 ? -128 : how == 3 ? 127 : how == 4 ? v / 8 : how == 5 ? v / 32
             : how == 6 ? (v > 0 ? v / 2 : 0) : how == 7 ? (some < 10 ? v : 0) : some ? 0 : v;
    }
}

static void same(const char *what, const int8_t *y, size_t n)  // is y what we want, and is the rest of its slot as it was?
{
    size_t i = 0, other = 0;
    while (i < n && y[i] == want[i]) i++;
    for (const int8_t *p = MAX(from[Y], y - 256); p < MIN(to[Y], y + n + 256); p++) other += (p < y || p >= y + n) && *p != 0x5a;
    if ((i < n || other) && bad++ < 20) printf("  %s: %zu of %zu right, %zu bytes changed around it\n", what, i, n, other);
    memset((void *)y, 0x5a, n);
}

static mmrt_op_t op;                                           // one layer of a model that has no other
static int vectors(int C, int N, const int8_t *x, int T_in, const int8_t *w, const int32_t *bias, int8_t *y, int T)
{
    const mmrt_header_t h = {.n_ops = 1};
    const mmrt_tensor_t t[2] = {{.channels = C}, {.channels = N}};
    mmrt_model_t m = {.hdr = &h, .tensors = t, .ops = &op, .blob = (const uint8_t *)bias};
    op.in0 = 0, op.out = 1, op.b_off = bias ? 0 : 0xffffffffu;
    const int done = mmrt_layer_rvv(&m, 0, x, T_in, w, y, T);
    if (m.wdec) free(m.wdec[0]);
    return free(m.wdec), done;
}

static void squares(int8_t *p, int n, int sum, int largest)    // n numbers whose squares add up to sum, if there is room for it
{
    for (int i = 0; i < n; i++) {
        const int left = n - i, most = MIN(largest, (int)sqrt(sum)), v = left > 12 ? MIN(most, (int)(rnd() % (2 + (int)sqrt(3.0 * sum / left)))) : most;
        sum -= v * v, p[i] = v;
    }
}

static void one_by_one(void)
{
    static int8_t plain[640 * 640];
    const int C = 16 * upto(rnd() % 8 ? 16 : 40), N = 16 * upto(rnd() % 8 ? 6 : 40), stride = 1 + !(rnd() % 4), T = upto(MIN(100, 1 + 400000 / (C * N)));
    const int kind = rnd() % 3;                                // 8 bits, 4 bits, sums at the border
    op = (mmrt_op_t){.kind = MMRT_CONV1X1, .relu = rnd() & 1, .K = 1, .stride = stride, .shift = rnd() % 16, .wfmt = kind == 1 ? MMRT_W_CB4 : MMRT_W_INT8};
    const size_t bytes = mmrt_wgroup_bytes(C, op.wfmt) * (N / 16), wide = (size_t)stride * C, in = (T - 1) * wide + C, out = (size_t)T * N;
    int8_t *x = place(X, in), *y = place(Y, out), *w = place(WEIGHTS, bytes);
    int32_t *bias = (int32_t *)place(BIAS, 4 * N);
    const int big = rnd() % 4;
    for (int j = 0; j < N; j++) {
        const int v = (int)rnd(), edge = (v & 1 ? 32767 : -32768) + (int)(rnd() % 3) - 1;
        bias[j] = big == 0 ? 0 : big == 1 ? v % 30000 : big == 2 ? v >> 12 : edge;
    }
    fill(x, in), fill(w, bytes);
    if (kind == 2) {                                           // all outputs have the same weights but for the signs, and each frame is like one of them, or
        int8_t like[640];                                      // half of it: then that one's sum is as large as the squares of both allow
        const int first = rnd() & 1 ? (C + 63) / 64 / 2 * 64 : 0, sum = 1000 + rnd() % 31768, left = 32767 - sum + (int)(rnd() % 5) - 2, by = upto(2);
        // The sum of the first half of the inputs is at the border by itself, or that of all
        squares(like, first, (32767 + (int)(rnd() % 5) - 2) / by, 127 / by), squares(like + first, C - first, sum / by, 127 / by);
        for (int j = 0; j < N; j++) {
            bias[j] = rnd() & 1 ? left : -left;
            for (int c = 0; c < C; c++) w[((size_t)(j / 16) * C + c) * 16 + j % 16] = rnd() & 1 ? by * like[c] : -by * like[c];
        }
        for (int t = 0; t < T; t++) {
            const int j = rnd() % N, sign = rnd() & 1 ? 1 : -1, turn = rnd() & 1 ? first : 0;
            for (int c = 0; c < C; c++) x[t * wide + c] = (c < turn ? -sign : sign) * w[((size_t)(j / 16) * C + c) * 16 + j % 16] / by;
        }
    }
    mmrt_wload(plain, w, op.wfmt, C, 0, N / 16);
    const int32_t *b = big || kind == 2 ? bias : NULL;
    mmrt_conv1x1_ref(x, T * stride, C, plain, b, N, stride, op.shift, op.relu, want, T);
    char what[120];
    snprintf(what, sizeof(what), "1x1 %d -> %d, %d frames, stride %d, shift %d, relu %d, kind %d, bias %d", C, N, T, stride, op.shift, op.relu, kind, big);
    if (!vectors(C, N, x, T * stride, w, b, y, T)) bad++, printf("  %s: declined\n", what);
    same(what, y, out);
}

static void depthwise(void)
{
    const int C = 16 * upto(rnd() % 8 ? 12 : 40), K = upto(rnd() % 16 ? 45 : 255), stride = upto(3), border = rnd() % 3 == 0;
    const int how = rnd() % 8, pad = how > 2 ? (K - 1) / 2 : how ? (int)(rnd() % MIN(K, 128)) : -(int)(rnd() % 9);
    const int T_in = MAX(K - 2 * pad, 1) + rnd() % MIN(80, 1 + 400000 / (C * K)), T = (T_in + 2 * pad - K) / stride + 1;
    op = (mmrt_op_t){.kind = MMRT_DWCONV, .relu = rnd() & 1, .K = K, .stride = stride, .pad = pad, .shift = rnd() % 16};
    int8_t *x = place(X, (size_t)T_in * C), *y = place(Y, (size_t)T * C), *w = place(WEIGHTS, (size_t)C * K);
    fill(x, (size_t)T_in * C), fill(w, (size_t)C * K);
    const int halves = K >= 6 ? 1 + rnd() % 2 : 1, small = rnd() % 9;
    for (int c = 0; border && c < C; c++) {                    // two weights as large as can be and a small one, once or in each half, and the largest inputs
        const int in = rnd() & 1 ? 127 : -128;
        for (int t = 0; t < T_in; t++) x[(size_t)t * C + c] = in;
        for (int k = 0; k < K; k++) w[(size_t)(c / 16) * K * 16 + k * 16 + c % 16] = 0;
        for (int h = 0; K >= 3 && h < halves; h++) {
            const int sign = rnd() & 1 ? 1 : -1, at = h * (K / 2);
            for (int k = 0; k < 3; k++) w[(size_t)(c / 16) * K * 16 + (at + k) * 16 + c % 16] = sign * (k < 2 ? 127 : small);
        }
    }
    mmrt_dwconv_ref(x, T_in, C, w, K, stride, pad, op.shift, op.relu, want, T);
    char what[120];
    snprintf(what, sizeof(what), "depthwise %d, %d taps, stride %d, pad %d, %d frames, shift %d, relu %d, border %d", C, K, stride, pad, T_in, op.shift,
             op.relu, border);
    if (!vectors(C, C, x, T_in, w, NULL, y, T)) bad++, printf("  %s: declined\n", what);
    same(what, y, (size_t)T * C);
}

static void rest(void)
{
    const int C = upto(640), T = upto(rnd() % 4 ? 60 : 1000), e = (int)(rnd() % 13) - 6, shift = upto(20), relu = rnd() & 1, n = T * C;
    int8_t *x = place(X, n), *y = place(Y, C), *w = place(WEIGHTS, 256), *s = place(S, C), *r = place(R, n);
    fill(x, n), fill(w, 256), fill(s, C), fill(r, n);
    op = (mmrt_op_t){.kind = MMRT_MEAN, .e_a = e};
    mmrt_mean_ref(x, T, C, e, 0, want);
    bad += !vectors(C, C, x, T, NULL, NULL, y, 1);
    same("mean", y, C);
    y = place(Y, n);
    op = (mmrt_op_t){.kind = MMRT_LUT};
    mmrt_lut_ref(x, n, w, want);
    bad += !vectors(C, C, x, T, w, NULL, y, T);
    same("table", y, n);
    const int scale = rnd() % 4, add = !scale || rnd() % 4, over = rnd() & 1;                          // the end of a block, over its own input as well
    if (scale) mmrt_mul_bcast_ref(x, T, C, s, 0, 0, shift, half); else memcpy(half, x, n);
    if (add) mmrt_add_ref(half, r, n, 0, 0, 0, want); else memcpy(want, half, n);
    for (int i = 0; relu && i < n; i++) want[i] = MAX(want[i], 0);
    if (over) memcpy(y, x, n);
    mmrt_tail_c1(over ? y : x, scale ? s : NULL, add ? r : NULL, T, C, shift, relu, y);
    same("end of a block", y, n);
}

static void declined(void)                                     // what has no vectors must say so
{
    static int8_t x[2048], w[2048 * 16], y[2048];
    const struct { int kind, C, N, K, shift, T; } no[] = {{MMRT_CONV1X1, 8, 16, 1, 7, 1}, {MMRT_CONV1X1, 656, 16, 1, 7, 1}, {MMRT_CONV1X1, 16, 16, 1, 16, 1},
        {MMRT_CONV1X1, 16, 16, 1, -1, 1}, {MMRT_CONV1X1, 16, 24, 1, 7, 1}, {MMRT_DWCONV, 24, 24, 3, 7, 1}, {MMRT_DWCONV, 16, 16, 3, 16, 1},
        {MMRT_DWCONV, 16, 16, 3, -1, 1}, {MMRT_DWCONV, 16, 16, 3, 7, 0}, {MMRT_MUL, 16, 16, 1, 0, 1}};
    for (size_t i = 0; i < sizeof(no) / sizeof(no[0]); i++) {
        op = (mmrt_op_t){.kind = no[i].kind, .K = no[i].K, .stride = 1, .shift = no[i].shift};
        if (vectors(no[i].C, no[i].N, x, 3, w, NULL, y, no[i].T)) bad++, printf("  not declined: layer %zu\n", i);
    }
}

int main(void)
{
    enum { N = 3000 };
    long bytes;
    __asm__("csrr %0, 0xc22" : "=r"(bytes));                    // vlenb, the bytes in a register
    mmrt_use_ref = 1;                                          // for mmrt_wload
    for (int i = 0; i < N; i++) one_by_one(), depthwise();
    for (int i = 0; i < N / 3; i++) rest();
    declined();
    printf("registers of %ld bits: %d layers 1x1, %d depthwise, %d of every other kind: %d wrong\n", 8 * bytes, N, N, N / 3, bad);
    return !!bad;
}
