// mmrt executor: walks the op list, sizes each tensor for the input length, frees
// intermediates at their last use. Kernels: the reference ops (mmrt_ref.c); the S3
// build swaps in PIE kernels op by op, each checked against these.
#include "mmrt.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "mmrt_ref.h"
#ifdef MMRT_RVV
#include "mmrt_rvv.h"  // in k230/
#endif
#ifdef MMRT_S3
#include "mmrt_s3.h"
#else
#include "mmrt_port.h"
#endif
#if defined(MMRT_S3) || defined(MMRT_P4)
#include "esp_heap_caps.h"
// Lists with an entry for every tensor or layer. Each layer reads a few of them, so they need none of the fast memory
#define LIST(n, each) heap_caps_calloc_prefer((n), (each), 2, MALLOC_CAP_SPIRAM, MALLOC_CAP_DEFAULT)
#define LIST_NEAR(n, each) heap_caps_calloc_prefer((n), (each), 2, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT, MALLOC_CAP_DEFAULT)
#else
#define LIST(n, each) calloc((n), (each))
#define LIST_NEAR LIST
#endif
#ifdef MMRT_S3
#include "esp_memory_utils.h"
#define FAST(p) esp_ptr_internal(p)
#else
#define FAST(p) 0
#endif
#ifdef MMRT_P4
// The P4's vector unit can't load from its low-power RTC RAM, which ESP-IDF counts as internal
// heap: buffers there take the portable path, and the kept weight rows go to PSRAM.
#include "esp_memory_utils.h"
#define SIMD_REACH(p) (!esp_ptr_in_rtc_dram_fast(p) && !esp_ptr_in_rtc_slow(p))
#define ROWS_ALLOC(n) heap_caps_aligned_alloc(16, (n), MALLOC_CAP_SPIRAM)
#define C1_READY() mmrt_p4_matmul_ok()
#include "esp_cache.h"
#define KEPT(p, n) esp_cache_msync((p), (n), ESP_CACHE_MSYNC_FLAG_DIR_C2M | ESP_CACHE_MSYNC_FLAG_UNALIGNED)  // the DMA reads it: out of the cache with it
#define HEADS 1
#else
#define SIMD_REACH(p) 1
#define ROWS_ALLOC(n) aligned_alloc(16, (n))
#define C1_READY() 1
#define KEPT(p, n) (void)0
#define HEADS 0
#endif

mmrt_trace_fn mmrt_trace;
int mmrt_use_ref;

#define NONE16 0xffff
#if defined(MMRT_S3) || defined(MMRT_P4)
#define ONE_PASS                  // layers that follow each other run together, a few frames at a time (pass_...() below)
#endif

// the 1x1 conv without the S3's kernels: the portable one, or the reference when asked for
#ifdef MMRT_S3
#define CONV1X1 mmrt_conv1x1_ref
#else
#define CONV1X1(...) (mmrt_use_ref ? mmrt_conv1x1_ref(__VA_ARGS__) : mmrt_conv1x1_port(__VA_ARGS__))
#endif

int mmrt_open(mmrt_model_t *m, const void *image, size_t size)
{
    memset(m, 0, sizeof(*m));
    const mmrt_header_t *h = (const mmrt_header_t *)image;
    if (size < sizeof(*h) || h->magic != MMRT_MAGIC || h->version < 1 || h->version > MMRT_VERSION) return -1;
    if (h->blob_off + h->blob_size > size) return -2;
    m->hdr = h;
    m->tensors = (const mmrt_tensor_t *)((const uint8_t *)image + h->tensors_off);
    m->ops = (const mmrt_op_t *)((const uint8_t *)image + h->ops_off);
    m->blob = (const uint8_t *)image + h->blob_off;
    m->T = (int *)LIST(h->n_tensors, sizeof(int));
    m->buf = (int8_t **)LIST(h->n_tensors, sizeof(int8_t *));
    m->at = (int8_t **)LIST(h->n_tensors, sizeof(int8_t *));
    m->room = (uint8_t *)LIST(h->n_tensors, 2);
    m->gap = m->room + h->n_tensors;
    return m->T && m->buf && m->at && m->room ? 0 : -3;
}

size_t mmrt_wgroup_bytes(int C, int wfmt)
{
    return wfmt == MMRT_W_CB4 ? 256 + (size_t)C * 8 : (size_t)C * 16;
}

void mmrt_wload(int8_t *dst, const int8_t *w, int wfmt, int C, int g0, int ng)
{
    const size_t gb = mmrt_wgroup_bytes(C, wfmt);
    const uint8_t *src = (const uint8_t *)w + (size_t)g0 * gb;
    if (wfmt != MMRT_W_CB4) {
        memcpy(dst, src, (size_t)ng * gb);
        return;
    }
#ifdef MMRT_S3
    if (!mmrt_use_ref) {
        for (int g = 0; g < ng; g++, src += gb, dst += (size_t)C * 16) mmrt_s3_cb4_group(dst, src, C);
        return;
    }
#endif
#ifndef MMRT_S3
    if (!mmrt_use_ref) {  // the portable decoder: a pair of weights per lookup
        uint16_t *pt = (uint16_t *)malloc(MMRT_CB4_SCRATCH);
        for (int g = 0; g < ng; g++, src += gb, dst += (size_t)C * 16) mmrt_cb4_group_port(dst, src, C, pt);
        free(pt);
        return;
    }
#endif
    for (int g = 0; g < ng; g++, src += gb) {
        int8_t tab[256];  // [lane][level], local: the source may be slow memory
        memcpy(tab, src, 256);
        const uint8_t *idx = src + 256;
        for (int c = 0; c < C; c++, idx += 8, dst += 16)
            for (int j = 0; j < 8; j++) {
                const uint8_t b = idx[j];
                dst[2 * j] = tab[(2 * j) * 16 + (b & 15)];
                dst[2 * j + 1] = tab[(2 * j + 1) * 16 + (b >> 4)];
            }
    }
}

static const int8_t *op_weights(const mmrt_model_t *m, int i)
{
    if (m->wcache && m->wcache[i]) return m->wcache[i];
    return (const int8_t *)(m->blob + m->ops[i].w_off);
}

size_t mmrt_cache_weights(mmrt_model_t *m, size_t budget, mmrt_alloc_fn alloc, mmrt_free_fn release)
{
    const uint32_t n = m->hdr->n_ops;
    if (m->wcache) {
        for (uint32_t i = 0; i < n; i++)
            if (m->wcache[i]) release((void *)m->wcache[i]);
        free(m->wcache);
        m->wcache = NULL;
        m->wcache_bytes = 0;
    }
    if (!budget) return 0;
    m->wcache = (const int8_t **)LIST(n, sizeof(*m->wcache));
    if (!m->wcache) return 0;
    // depthwise weights first: small (C*K per op, ~120KB in all for Citrinet-256) and read
    // straight from the image for every frame, so while 1x1 weights stream out of flash
    // they compete for the same bus; then 1x1 weights in op order
    for (int pass = 0; pass < 2; pass++)
        for (uint32_t i = 0; i < n; i++) {
            const mmrt_op_t *op = &m->ops[i];
            if (pass ? op->kind != MMRT_CONV1X1 : op->kind != MMRT_DWCONV && op->kind != MMRT_DWCONV2D) continue;
            const int C = m->tensors[op->in0].channels;
            size_t bytes = pass ? mmrt_wgroup_bytes(C, op->wfmt) * (m->tensors[op->out].channels / 16)
                                : (size_t)C * op->K * (op->kind == MMRT_DWCONV2D ? op->K : 1);
            if (m->wcache_bytes + bytes > budget) goto done;
            int8_t *c = (int8_t *)alloc(bytes);
            if (!c) goto done;
            memcpy(c, m->blob + op->w_off, bytes);
            m->wcache[i] = c;
            m->wcache_bytes += bytes;
        }
done:
    return m->wcache_bytes;
}

// Tensor id is in `buf` from now on, its frame 0 lies at `at`
static void keep(mmrt_model_t *m, int id, int8_t *buf, int8_t *at, int T)
{
    m->buf[id] = buf;
    m->at[id] = at;
    m->T[id] = T;
    m->room[id] = m->gap[id] = 0;
}

static const int32_t *op_bias(const mmrt_model_t *m, const mmrt_op_t *op)
{
    return op->b_off != 0xffffffffu ? (const int32_t *)(m->blob + op->b_off) : NULL;
}

#ifdef MMRT_C1
// So many bytes in front of a 1x1's weights are a copy of those of the depthwise layer before it: what the two read then lies together
static size_t c1_head(const mmrt_model_t *m, int i)
{
    const mmrt_op_t *d = &m->ops[i - 1];
    return HEADS && i && d->kind == MMRT_DWCONV && d->out == d[1].in0 ? ((size_t)m->tensors[d->in0].channels * d->K + 63) & ~63u : 0;
}

// Op i's 1x1 as the group kernel wants it (mmrt_c1_pack): the weights as int8, with the bias. Made once and kept (PSRAM). NULL if there's no memory: then
// another path
static const int8_t *op_c1(mmrt_model_t *m, int i)
{
    if (m->wdec && m->wdec[i]) return m->wdec[i];
    const mmrt_op_t *op = &m->ops[i];
    const int C = m->tensors[op->in0].channels, N = m->tensors[op->out].channels;
    const int32_t *bias = op_bias(m, op);
    const size_t gb = MMRT_C1_GROUP(C), head = c1_head(m, i), all = head + gb * (N / 16);
    if (!m->wdec && !(m->wdec = (int8_t **)LIST(m->hdr->n_ops, sizeof(*m->wdec)))) return NULL;
    int8_t *d = (int8_t *)ROWS_ALLOC(all), *rows = d ? (int8_t *)ROWS_ALLOC((size_t)C * 16) : NULL;
    if (!rows) {
        free(d);
        return NULL;
    }
    if (head) memcpy(d, op_weights(m, i - 1), (size_t)C * op[-1].K);
    for (int g = 0; g < N / 16; g++) {
        mmrt_wload(rows, op_weights(m, i), op->wfmt, C, g, 1);
        mmrt_c1_pack(d + head + g * gb, rows, C, bias ? bias + g * 16 : NULL, op->shift);
    }
    free(rows);
    KEPT(d, all);
    m->wdec_bytes += all;
    return m->wdec[i] = d + head;
}
#endif

#ifdef MMRT_ROWDOT
// op i's 1x1 weights as rows ([N][C], 16-byte aligned), decoded and repacked on first use and
// kept (C x N bytes each: ~9.8 MB for all of Citrinet-256 -- a board with PSRAM to spare); NULL
// if there's no memory for them (the op then runs on the portable kernel)
static const int8_t *op_rows(mmrt_model_t *m, int i, const int8_t *w, int wfmt, int C, int N,
                             mmrt_alloc_fn alloc, mmrt_free_fn release)
{
    if (!m->wrows) m->wrows = (int8_t **)LIST(m->hdr->n_ops, sizeof(*m->wrows));
    if (!m->wrows) return NULL;
    if (m->wrows[i]) return m->wrows[i];
    int8_t *r = (int8_t *)ROWS_ALLOC((size_t)C * N), *wd = NULL;
    if (!r) return NULL;
    if (wfmt != MMRT_W_INT8) {
        if (!(wd = (int8_t *)alloc((size_t)C * N))) {
            free(r);
            return NULL;
        }
        mmrt_wload(wd, w, wfmt, C, 0, N / 16);
    }
    mmrt_repack_nc(r, wd ? wd : w, C, N);
    if (wd) release(wd);
    m->wrows[i] = r;
    m->wrows_bytes += (size_t)C * N;
    return r;
}
#endif

void mmrt_close(mmrt_model_t *m, mmrt_free_fn release)
{
#ifdef MMRT_P4
    mmrt_p4_begin(NULL, 0);
    free(m->loads);
    m->loads = NULL;
#endif
#ifdef MMRT_C1
    if (m->wdec) {
        for (uint32_t i = 0; i < m->hdr->n_ops; i++)
            if (m->wdec[i]) free(m->wdec[i] - c1_head(m, i));
        free(m->wdec);
        m->wdec = NULL;
        m->wdec_bytes = 0;
    }
#endif
    if (m->wrows) {
        for (uint32_t i = 0; i < m->hdr->n_ops; i++) free(m->wrows[i]);
        free(m->wrows);
        m->wrows = NULL;
        m->wrows_bytes = 0;
    }
    mmrt_cache_weights(m, 0, NULL, release);
    if (m->buf) {
        for (uint32_t i = 0; i < m->hdr->n_tensors; i++)
            if (m->buf[i] && i != m->hdr->input) release(m->buf[i]);
    }
    free(m->T);
    free(m->buf);
    free(m->at);
    free(m->room);
    free(m->plan);
    memset(m, 0, sizeof(*m));
}

static int conv_out_len(int T, int K, int stride, int pad) { return (T + 2 * pad - K) / stride + 1; }

// An exporter may put the 1x1 conv of a block's shortcut between the scale and the add that end the block. Nothing keeps that conv
// from running before the scale: scale, add and ReLU then follow each other and are one pass over the layer (match_tail). late():
// op i is such a scale. find_op(): the op that runs at place p.
static int late(const mmrt_model_t *m, int i)
{
    if (i < 0 || i + 2 >= (int)m->hdr->n_ops) return 0;
    const mmrt_op_t *o = m->ops + i;
    return o[0].kind == MMRT_MUL && o[1].kind == MMRT_CONV1X1 && o[1].in0 != o[0].out && o[2].kind == MMRT_ADD &&
           (o[2].in0 == o[0].out) != (o[2].in1 == o[0].out);
}
static int find_op(const mmrt_model_t *m, int p) { return late(m, p) ? p + 1 : late(m, p - 1) ? p - 1 : p; }

// What the order of the layers says about them. It is the same for every run, so it is worked out once (make_plan). The model's own tables lie in the PSRAM,
// and the weights push them out of the cache between any two layers: to look all this up there took longer than a small layer.
typedef struct mmrt_place {
    uint16_t op;              // the op that runs at this place
    uint16_t last;            // of the tensor with this number: the last place that reads it, n_ops for the network's output
    uint8_t relu;             // this op is a table that is nothing but a ReLU
    uint8_t q, q2, room, gap; // of a depthwise layer and the 1x1 after it: over_itself() for them and for the two after them, room_after(), gap_from_start()
} mmrt_place_t;
#define op_at(m, p) ((m)->plan[p].op)
#define LAST(m, x) ((m)->plan[x].last)

#if defined(MMRT_S3) || defined(MMRT_C1) || defined(MMRT_RVV)
// A LUT op that is exactly ReLU at an unchanged exponent (vector max instead of a lookup).
static int is_relu_lut(const mmrt_model_t *m, const mmrt_op_t *op)
{
    if (op->kind != MMRT_LUT || m->tensors[op->in0].exp != op->e_out) return 0;
    const int8_t *lut = (const int8_t *)(m->blob + op->w_off);
    for (int v = -128; v < 128; v++)
        if (lut[v + 128] != (v > 0 ? v : 0)) return 0;
    return 1;
}

// Fused block tail starting at place i: [MUL] -> [ADD] -> ReLU LUT (at least two of them),
// each intermediate used only by the next op, ADD at equal exponents. Returns the number
// of ops covered (0 = not fusable) and the kernel's operands (other: the tensor that r is).
static int match_tail(const mmrt_model_t *m, int i, int n_ops, const int8_t **a,
                      const int8_t **s, const int8_t **r, int *shift, uint16_t *out, uint16_t *other)
{
    const mmrt_op_t *op = &m->ops[op_at(m, i)];
    int j = i;
    *s = NULL;
    *r = NULL;
    *shift = 1;  // of the scale; without one no kernel looks at it, but the P4's want one that they know
    *other = NONE16;
    *a = m->at[op->in0];
    if (op->kind == MMRT_MUL) {
        *s = m->at[op->in1];
        *shift = op->e_out - op->e_a - op->e_b;
        if (*shift < 1) return 0;
        j++;
    }
    if (j < n_ops && m->ops[op_at(m, j)].kind == MMRT_ADD) {
        const mmrt_op_t *ad = &m->ops[op_at(m, j)];
        uint16_t prev = j > i ? op->out : NONE16;
        if (prev != NONE16) {
            if ((ad->in0 == prev) == (ad->in1 == prev)) return 0;                       // not this scale's, or twice this scale's: one by one
            if (LAST(m, prev) != j) return 0;
            *other = ad->in0 == prev ? ad->in1 : ad->in0;
        } else {
            *other = ad->in1;
        }
        *r = m->at[*other];
        if (ad->e_a != ad->e_b || ad->e_a != ad->e_out) return 0;
        j++;
    }
    if (j == i || j >= n_ops) return 0;
    const mmrt_op_t *lu = &m->ops[op_at(m, j)];
    const uint16_t sum = m->ops[op_at(m, j - 1)].out;
    if (!m->plan[j].relu || lu->in0 != sum || LAST(m, sum) != j) return 0;
    *out = lu->out;
    return j - i + 1;
}
#endif

#ifdef ONE_PASS
// ---- the layers that run together, with this chip's kernels. 0: these don't fit, then one by one
#ifdef MMRT_S3
// depthwise layer i and the 1x1 after it (sums: and what the mean that follows needs, for pass_mean; gap: that of y)
static int pass_dw_pw(mmrt_model_t *m, int i, int8_t *y, int gap, int T, int sums)
{
    const mmrt_op_t *d = &m->ops[i], *p = d + 1;
    return mmrt_s3_dw_pw(m->at[d->in0], m->gap[d->in0], m->T[d->in0], m->tensors[d->in0].channels, op_weights(m, i), d->K, d->stride, d->pad, d->shift, d->relu,
                         op_weights(m, i + 1), p->wfmt, op_bias(m, p), m->tensors[p->out].channels, p->shift, p->relu, y, gap, T, sums);
}
// 1x1 layer i, a block's shortcut, and the block's end: y = relu(a * s + the 1x1)
static int pass_pw_tail(mmrt_model_t *m, int i, const int8_t *a, const int8_t *s, int shift, int T, int8_t *y)
{
    const mmrt_op_t *p = &m->ops[i];
    return mmrt_s3_pw_tail(m->at[p->in0], m->tensors[p->in0].channels, p->stride, op_weights(m, i), p->wfmt, op_bias(m, p),
                           m->tensors[p->out].channels, p->shift, p->relu, a, s, shift, T, y);
}
static int pass_sums(int T, int N) { return N <= 640 && T * 128 < 1 << 19; }
#define pass_mean mmrt_s3_mean_of_sums
#else
static int pass_dw_pw(mmrt_model_t *m, int i, int8_t *y, int gap, int T, int sums)
{
    const mmrt_op_t *d = &m->ops[i], *p = d + 1;
    const int8_t *x = m->at[d->in0], *w;
    return SIMD_REACH(x) && SIMD_REACH(y) && (w = op_c1(m, i + 1)) &&
           mmrt_p4_dw_pw(x, m->gap[d->in0], m->T[d->in0], m->tensors[d->in0].channels, op_weights(m, i), d->K, d->stride, d->pad, d->shift, d->relu,
                         w, m->tensors[p->out].channels, p->shift, p->relu, y, gap, T, sums);
}
static int pass_pw_tail(mmrt_model_t *m, int i, const int8_t *a, const int8_t *s, int shift, int T, int8_t *y)
{
    const mmrt_op_t *p = &m->ops[i];
    const int8_t *x = m->at[p->in0], *w;
    return SIMD_REACH(x) && SIMD_REACH(y) && SIMD_REACH(a) && (!s || SIMD_REACH(s)) && (w = op_c1(m, i)) &&
           mmrt_p4_pw_tail(x, m->tensors[p->in0].channels, p->stride, w, m->tensors[p->out].channels, p->shift, p->relu, a, s, shift, T, y);
}
static int pass_sums(int T, int N) { return N <= 640; }
#define pass_mean mmrt_p4_mean_of_sums

#endif

// ---- layers that write over their own input
// Frame t of a layer whose kernel reaches q frames to either side needs frames t - q to t + q. In one buffer that works in pairs of
// layers. The first goes from both ends to the middle and puts every frame q places further out than it was: there nobody needs the
// old ones any more. That leaves a gap of 2 q frames in the middle (m->gap). The second goes from the middle to both ends and puts
// every frame back into its place; before it starts, q frames from beyond the gap are copied to either side of it. So each core has
// its half for itself, nothing is moved and no second buffer comes and goes through the cache, and a layer starts where the one before
// ended: what it needs first is still there.

// Can the depthwise layer at place p and the 1x1 after it do that with tensor x, which they have to read? q, or 0
static int over_itself(const mmrt_model_t *m, int p, int n_ops, int x)
{
    if (p + 1 >= n_ops) return 0;
    const int i = op_at(m, p);
    const mmrt_op_t *d = &m->ops[i], *w = d + 1;
    return d->kind == MMRT_DWCONV && op_at(m, p + 1) == i + 1 && w->kind == MMRT_CONV1X1 && w->in0 == d->out && LAST(m, d->out) == p + 1 &&
           d->in0 == x && x != (int)m->hdr->input && LAST(m, x) == p && d->stride == 1 && w->stride == 1 && d->K % 2 && d->pad == d->K / 2 &&
           m->tensors[x].channels == m->tensors[w->out].channels ? d->pad : 0;
}

// Frames to leave free on both sides of a tensor that is made at place p, for all the layers up to the next stride: with the same size
// for all of them the same few buffers are used again and again.
static int room_after(const mmrt_model_t *m, int p, int n_ops)
{
    int q = 0;
    for (; p < n_ops; p++) {
        const mmrt_op_t *op = &m->ops[op_at(m, p)];
        if (op->kind != MMRT_DWCONV) continue;
        if (op->stride != 1) break;
        if (op->K / 2 > q) q = op->K / 2;
    }
    return q;
}

// A layer whose input somebody else still wants makes a new buffer. If an odd number of layers then work over themselves in it, the last one would have no
// partner and need a third buffer. So the new one, x, gets its gap from the start: as wide as the first of them, at place p, needs it, or 0
static int gap_from_start(const mmrt_model_t *m, int p, int n_ops, int x)
{
    int n = 0;
    const int q = over_itself(m, p, n_ops, x);
    for (; over_itself(m, p, n_ops, x); p += 2, n++) x = m->ops[op_at(m, p + 1)].out;
    return n % 2 ? q : 0;
}

// Closes a tensor's gap, for a layer that cannot read it as it is
static void close_gap(mmrt_model_t *m, int id)
{
    const int g = m->gap[id], T = m->T[id], h = T / 2;
    const size_t C = m->tensors[id].channels;
    int8_t *at = m->at[id];
    memmove(at, at - g * C, h * C);
    memmove(at + h * C, at + (h + g) * C, (T - h) * C);
    m->gap[id] = 0;
}

#ifdef MMRT_S3
// What 1x1 layer i will read: its weights, with the depthwise ones before and the bias behind them, as they lie in the file
static const int8_t *layer_weights(const mmrt_model_t *m, int i, size_t *n)
{
    const mmrt_op_t *op = &m->ops[i];
    const int N = m->tensors[op->out].channels;
    const int8_t *w = op_weights(m, i), *end = w + mmrt_wgroup_bytes(m->tensors[op->in0].channels, op->wfmt) * (N / 16);
    if ((const int8_t *)op_bias(m, op) == end) end += N * 4;
    if (i && op[-1].kind == MMRT_DWCONV) {
        const int8_t *d = op_weights(m, i - 1);
        if (d < w && w - d <= 12 * 1024) w = d;
    }
    *n = end - w;
    return w;
}

// Tells the cache what comes next: the weights of the first big 1x1 layer from place p on, and those of the small ones before it (a volume knob), which lie
// in front of them in the file
static void look_ahead(const mmrt_model_t *m, int p, int n_ops)
{
    const int8_t *from = NULL, *to = NULL;
    for (; p < n_ops; p++) {
        const int i = op_at(m, p);
        if (m->ops[i].kind != MMRT_CONV1X1) continue;
        size_t n;
        const int8_t *w = layer_weights(m, i, &n);
        if (!from || w < to || w - to > 1024) from = w;
        to = w + n;
        if (n >= 16 * 1024) break;
    }
    mmrt_s3_ahead(from, to - from);
}
#else
static void look_ahead(const mmrt_model_t *m, int p, int n_ops) { (void)m, (void)p, (void)n_ops; }  // (the P4 has a list of all of them: list_loads())
#endif
#endif

static int make_plan(mmrt_model_t *m)
{
    const mmrt_header_t *h = m->hdr;
    const int n = (int)h->n_ops;
    if (h->n_ops > 0xfff0 || h->n_tensors > 0xfff0) return 0;
    if (!(m->plan = (mmrt_place_t *)LIST_NEAR(h->n_ops > h->n_tensors ? h->n_ops : h->n_tensors, sizeof(*m->plan)))) return 0;
    for (int p = 0; p < n; p++) {
        const mmrt_op_t *op = &m->ops[m->plan[p].op = find_op(m, p)];
        LAST(m, op->in0) = p;
        if (op->in1 != NONE16) LAST(m, op->in1) = p;
#if defined(MMRT_S3) || defined(MMRT_C1) || defined(MMRT_RVV)
        m->plan[p].relu = is_relu_lut(m, op);
#endif
    }
    LAST(m, h->output) = n;  // survives the run
#ifdef ONE_PASS
    for (int p = 0; p + 2 < n; p++) {
        const mmrt_op_t *op = &m->ops[op_at(m, p)], *pw = &m->ops[op_at(m, p + 1)];
        mmrt_place_t *t = m->plan + p;
        if (op->kind != MMRT_DWCONV || pw->kind != MMRT_CONV1X1) continue;
        t->q = over_itself(m, p, n, op->in0);
        t->q2 = over_itself(m, p + 2, n, pw->out);
        t->room = room_after(m, p + 2, n);
        t->gap = gap_from_start(m, p + 2, n, pw->out);
    }
#endif
    return 1;
}

#ifdef MMRT_P4
// What the 1x1 layers of a run read, in their order
static void list_loads(mmrt_model_t *m)
{
    const int n = (int)m->hdr->n_ops;
    mmrt_p4_load_t *l = (mmrt_p4_load_t *)LIST_NEAR(n, sizeof(*l));
    int k = 0;
    m->loads = l;
    for (int p = 0; l && p < n; p++) {
        const int i = op_at(m, p);
        const mmrt_op_t *op = &m->ops[i];
        if (op->kind != MMRT_CONV1X1) continue;
        const int C = m->tensors[op->in0].channels, N = m->tensors[op->out].channels, head = c1_head(m, i);
        const int8_t *w = C % 16 || N % 16 ? NULL : op_c1(m, i);
        if (!w) return;                                  // one that goes another way: then none does
        l[k++] = (mmrt_p4_load_t){w - head, head, MMRT_C1_GROUP(C), N / 16};
    }
    m->n_loads = l ? k : 0;
}
#endif

const int8_t *mmrt_run(mmrt_model_t *m, const int8_t *input, int T_in, int *T_out,
                       mmrt_alloc_fn alloc, mmrt_free_fn release)
{
    const mmrt_header_t *h = m->hdr;
    const int n_ops = (int)h->n_ops;
    if (!m->plan && !make_plan(m)) return NULL;
#ifdef MMRT_P4
    if (!mmrt_use_ref && !m->loads) list_loads(m);
    mmrt_p4_begin((const mmrt_p4_load_t *)m->loads, mmrt_use_ref ? 0 : m->n_loads);
#endif
    for (uint32_t i = 0; i < h->n_tensors; i++) {  // drop anything left from a previous run
        if (m->buf[i] && i != h->input) release(m->buf[i]);
        m->buf[i] = NULL;
    }
    keep(m, h->input, (int8_t *)input, (int8_t *)input, T_in);
    for (int p = 0; p < n_ops; p++) {
        const int i = op_at(m, p);
        const mmrt_op_t *op = &m->ops[i];
#if defined(MMRT_S3) || defined(MMRT_C1) || defined(MMRT_RVV)
        // a block's tail (scale, residual add, ReLU) in one pass, and the shortcut's 1x1 that comes before it
#ifdef ONE_PASS
        const int join = op->kind == MMRT_CONV1X1 && p + 1 < n_ops;
#else
        const int join = 0;
#endif
        const mmrt_op_t *first = join ? &m->ops[op_at(m, p + 1)] : op;
        if (!mmrt_use_ref && (first->kind == MMRT_MUL || first->kind == MMRT_ADD)) {
            const int8_t *a, *s, *r;
            int shift;
            uint16_t out, other;
            int span = match_tail(m, p + join, n_ops, &a, &s, &r, &shift, &out, &other);
            // the 1x1 is not there yet: only the sum may need it
            if (join && (span < 2 || other != op->out || LAST(m, op->out) != p + span - 1 || first->in0 == op->out ||
                         (first->kind == MMRT_MUL && first->in1 == op->out))) span = 0;
            if (span) {
                const int T = m->T[first->in0], C = m->tensors[first->in0].channels;
                // In place, where nobody else wants what goes in: one buffer less to fetch and to write back. But often the S3's fast memory has room for only
                // one of these buffers, and the layers of a block, which work in it again and again, need it most. So a block that had it gives it to the next
                // one: its result, which that one reads at its beginning and once more at its end, goes elsewhere. Not so for short sounds: when what went into
                // the block lies in the fast memory, too, the next one gets that place.
                const int only = FAST(m->at[first->in0]) && !(join && FAST(m->at[op->in0]));
                const int same = LAST(m, first->in0) < p + join + span && first->in0 != h->input && !(only && LAST(m, out) > p + join + span);
                int8_t *mem = same ? m->buf[first->in0] : (int8_t *)alloc((size_t)T * C), *y = same ? m->at[first->in0] : mem;
                if (!mem) return NULL;
#ifdef ONE_PASS
                if (join) {
                    look_ahead(m, p + 1 + span, n_ops);
                    if (conv_out_len(m->T[op->in0], op->K, op->stride, op->pad) != T || !pass_pw_tail(m, i, a, s, shift, T, y)) span = 0;
                } else
#endif
#ifdef MMRT_S3
                    mmrt_s3_tail(a, s, r, T, C, shift, 1, y);
#else
                    mmrt_tail_c1(a, s, r, T, C, shift, 1, y);
#endif
                if (span) {
                    span += join;
                    if (same) m->buf[first->in0] = NULL;
                    keep(m, out, mem, y, T);
                    if (mmrt_trace) mmrt_trace(op_at(m, p + span - 1), &m->ops[op_at(m, p + span - 1)], y, T, C);
                    for (int j = p; j < p + span; j++) {  // free inputs whose last use was in the span
                        uint16_t ins[2] = {m->ops[op_at(m, j)].in0, m->ops[op_at(m, j)].in1};
                        for (int k = 0; k < 2; k++) {
                            if (ins[k] != NONE16 && LAST(m, ins[k]) >= p && LAST(m, ins[k]) < p + span &&
                                ins[k] != h->input && m->buf[ins[k]]) {
                                release(m->buf[ins[k]]);
                                m->buf[ins[k]] = NULL;
                            }
                        }
                    }
                    p += span - 1;
                    continue;
                }
                if (!same) release(mem);
            }
        }
#endif
#ifdef ONE_PASS
        // depthwise -> 1x1 whose only consumer it is: together, what goes from one to the other stays in fast memory
        if (!mmrt_use_ref && op->kind == MMRT_DWCONV && i + 1 < n_ops && m->ops[i + 1].kind == MMRT_CONV1X1 &&
            m->ops[i + 1].in0 == op->out && LAST(m, op->out) == p + 1 && m->ops[i + 1].stride == 1) {
            const mmrt_op_t *pw = &m->ops[i + 1];
            const int N = m->tensors[pw->out].channels, T = conv_out_len(m->T[op->in0], op->K, op->stride, op->pad);
            // over its own input, if the layer after it can do so too; that one then puts the frames right again
            const int back = m->gap[op->in0], q = m->plan[p].q, q2 = m->plan[p].q2;
            const int out = !back && T >= 4 && q && q <= m->room[op->in0] && q2 && q2 <= q ? q : 0;
            int room = back || out ? m->room[op->in0] : m->plan[p].room;
            int gap = back || out || T < 4 ? out : m->plan[p].gap;
            if (gap > room) gap = 0;
            int8_t *mem = back || out ? m->buf[op->in0] : (int8_t *)alloc((size_t)(T + 2 * room) * N);
            if (!mem) return NULL;
            int8_t *y = mem + (size_t)room * N;
            // the mean over time that follows comes out of the same pass
            const mmrt_op_t *mean = p + 2 < n_ops ? &m->ops[op_at(m, p + 2)] : NULL;
            if (mean && (mean->kind != MMRT_MEAN || mean->in0 != pw->out || !pass_sums(T, N))) mean = NULL;
            int8_t *avg = mean ? (int8_t *)alloc((size_t)N) : NULL;
            look_ahead(m, p + 2, n_ops);
            if (pass_dw_pw(m, i, y, gap, T, avg != NULL)) {
                if (back || out) m->buf[op->in0] = NULL;
                keep(m, pw->out, mem, y, T);
                m->room[pw->out] = room;
                m->gap[pw->out] = gap;
                if (mmrt_trace) mmrt_trace(i + 1, pw, gap ? NULL : y, T, N);
                if (LAST(m, op->in0) <= p + 1 && op->in0 != h->input && m->buf[op->in0]) {
                    release(m->buf[op->in0]);
                    m->buf[op->in0] = NULL;
                }
                p += 1;
                if (avg) {
                    pass_mean(T, N, mean->e_a, mean->e_out, avg);
                    keep(m, mean->out, avg, avg, 1);
                    if (mmrt_trace) mmrt_trace(op_at(m, p + 1), mean, avg, 1, N);
                    p += 1;
                    if (LAST(m, pw->out) <= p && m->buf[pw->out]) {
                        release(m->buf[pw->out]);
                        m->buf[pw->out] = NULL;
                    }
                }
                continue;
            }
            if (avg) release(avg);
            if (!back && !out) release(mem);
            if (back) close_gap(m, op->in0);
        }
#endif
        const int8_t *x = m->at[op->in0];
        const int Tx = m->T[op->in0], Cx = m->tensors[op->in0].channels, Cy = m->tensors[op->out].channels;
        int Ty = Tx;
        if (op->kind == MMRT_DWCONV || op->kind == MMRT_CONV1X1) Ty = conv_out_len(Tx, op->K, op->stride, op->pad);
        if (op->kind == MMRT_MEAN) Ty = 1;
        // 2-D ops: the input is H rows of W pixels
        const int is2d = op->kind == MMRT_DWCONV2D || op->kind == MMRT_IM2COL;
        const int W2 = op->W, H2 = W2 ? Tx / W2 : 0;
        const int Ho = is2d ? conv_out_len(H2, op->K, op->stride, op->pad) : 0;
        const int Wo = is2d ? conv_out_len(W2, op->K, op->stride, op->pad) : 0;
        if (is2d) {
            if (!W2 || H2 * W2 != Tx || Ho < 1 || Wo < 1) return NULL;
            Ty = Ho * Wo;
        }
        int8_t *y = (int8_t *)alloc((size_t)Ty * Cy);
        if (!y) return NULL;
        const int8_t *w = op->kind == MMRT_CONV1X1 || op->kind == MMRT_DWCONV || op->kind == MMRT_DWCONV2D
                              ? op_weights(m, i) : (const int8_t *)(m->blob + op->w_off);
#ifdef MMRT_RVV  // the vector kernels, unless they decline (then what follows)
        if (mmrt_use_ref || !mmrt_layer_rvv(m, i, x, Tx, w, y, Ty))
#endif
        switch (op->kind) {
        case MMRT_DWCONV:
#ifdef MMRT_S3
            if (!mmrt_use_ref)
                mmrt_s3_dwconv(x, Tx, Cx, w, op->K, op->stride, op->pad, op->shift, op->relu, y, Ty);
            else
                mmrt_dwconv_ref(x, Tx, Cx, w, op->K, op->stride, op->pad, op->shift, op->relu, y, Ty);
#else
            if (mmrt_use_ref || Cx % 16)
                mmrt_dwconv_ref(x, Tx, Cx, w, op->K, op->stride, op->pad, op->shift, op->relu, y, Ty);
#ifdef MMRT_P4  // the vector kernel, unless it declines (then the portable one)
            else if (!SIMD_REACH(x) || !SIMD_REACH(y)
                     || mmrt_dwconv_p4(x, Tx, Cx, w, op->K, op->stride, op->pad, op->shift, op->relu, y, Ty))
                mmrt_dwconv_port(x, Tx, Cx, w, op->K, op->stride, op->pad, op->shift, op->relu, y, Ty);
#else
            else
                mmrt_dwconv_port(x, Tx, Cx, w, op->K, op->stride, op->pad, op->shift, op->relu, y, Ty);
#endif
#endif
            break;
        case MMRT_DWCONV2D:
#ifdef MMRT_S3
            if (!mmrt_use_ref && Cx % 16 == 0)
                mmrt_s3_dwconv2d(x, H2, W2, Cx, w, op->K, op->stride, op->pad, op->shift, op->relu, y, Ho, Wo);
            else
                mmrt_dwconv2d_ref(x, H2, W2, Cx, w, op->K, op->stride, op->pad, op->shift, op->relu, y, Ho, Wo);
#else
            if (mmrt_use_ref || Cx % 16)
                mmrt_dwconv2d_ref(x, H2, W2, Cx, w, op->K, op->stride, op->pad, op->shift, op->relu, y, Ho, Wo);
#ifdef MMRT_P4
            else if (!SIMD_REACH(x) || !SIMD_REACH(y)
                     || mmrt_dwconv2d_p4(x, H2, W2, Cx, w, op->K, op->stride, op->pad, op->shift, op->relu, y, Ho, Wo))
                mmrt_dwconv2d_port(x, H2, W2, Cx, w, op->K, op->stride, op->pad, op->shift, op->relu, y, Ho, Wo);
#else
            else
                mmrt_dwconv2d_port(x, H2, W2, Cx, w, op->K, op->stride, op->pad, op->shift, op->relu, y, Ho, Wo);
#endif
#endif
            break;
        case MMRT_IM2COL:
            mmrt_im2col_ref(x, H2, W2, Cx, op->K, op->stride, op->pad, y, Ho, Wo, Cy);
            break;
        case MMRT_CONV1X1:
        {
            const int32_t *b = op_bias(m, op);
#ifdef ONE_PASS
            look_ahead(m, p + 1, n_ops);
#endif
#ifdef MMRT_S3
            if (!mmrt_use_ref)
                mmrt_s3_conv1x1(x, Tx, Cx, w, op->wfmt, b, Cy, op->stride, op->shift, op->relu, y, Ty);
            else
#endif
#ifdef MMRT_C1
            // the P4's group kernel on the packed layout
            const int8_t *wc = NULL;
            if (!mmrt_use_ref && Cx % 16 == 0 && Cy % 16 == 0 && !((uintptr_t)x & 15) && !((uintptr_t)y & 15)
                && op->shift >= 0 && op->shift <= 13 && SIMD_REACH(x) && SIMD_REACH(y) && C1_READY()
                && (wc = op_c1(m, i))) {
                mmrt_conv1x1_c1(x, Cx, wc, Cy, op->stride, op->shift, op->relu, y, Ty);
                break;
            }
#endif
#ifdef MMRT_ROWDOT
            // a vector dot product (the P4's): each output's weights as one contiguous row
#ifdef MMRT_P4
            static int dot_ok = -1;
            if (dot_ok < 0) dot_ok = mmrt_dot_p4_check();
#else
            const int dot_ok = 1;
#endif
            const int8_t *wr = !mmrt_use_ref && dot_ok && Cx % 16 == 0 && !((uintptr_t)x & 15) && Cy % 16 == 0 && SIMD_REACH(x)
                                   ? op_rows(m, i, w, op->wfmt, Cx, Cy, alloc, release) : NULL;
            if (wr)
                mmrt_conv1x1_nc(x, Cx, wr, b, Cy, op->stride, op->shift, op->relu, y, Ty);
            else
#endif
            if (op->wfmt == MMRT_W_INT8) {
                CONV1X1(x, Tx, Cx, w, b, Cy, op->stride, op->shift, op->relu, y, Ty);
            } else {  // reference and portable paths: decode the whole op first
                int8_t *wd = (int8_t *)alloc((size_t)Cx * Cy);
                if (!wd) {
                    release(y);
                    return NULL;
                }
                mmrt_wload(wd, w, op->wfmt, Cx, 0, Cy / 16);
                CONV1X1(x, Tx, Cx, wd, b, Cy, op->stride, op->shift, op->relu, y, Ty);
                release(wd);
            }
        }
            break;
        case MMRT_MEAN:
#ifdef MMRT_S3
            if (!mmrt_use_ref && Tx * 128 < (1 << 19))
                mmrt_s3_mean(x, Tx, Cx, op->e_a, op->e_out, y);
            else
#endif
#ifdef MMRT_P4
            if (mmrt_use_ref || !SIMD_REACH(x) || mmrt_mean_p4(x, Tx, Cx, op->e_a, op->e_out, y))
#endif
                mmrt_mean_ref(x, Tx, Cx, op->e_a, op->e_out, y);
            break;
        case MMRT_LUT:
            mmrt_lut_ref(x, Tx * Cx, w, y);
            break;
        case MMRT_MUL:
            mmrt_mul_bcast_ref(x, Tx, Cx, m->at[op->in1], op->e_a, op->e_b, op->e_out, y);
            break;
        case MMRT_ADD:
            mmrt_add_ref(x, m->at[op->in1], Tx * Cx, op->e_a, op->e_b, op->e_out, y);
            break;
        default:
            return NULL;
        }
        keep(m, op->out, y, y, Ty);
        if (mmrt_trace) mmrt_trace(i, op, y, Ty, Cy);
        // free inputs whose last use was this op
        uint16_t ins[2] = {op->in0, op->in1};
        for (int k = 0; k < 2; k++) {
            if (ins[k] != NONE16 && LAST(m, ins[k]) == p && ins[k] != h->input && m->buf[ins[k]]) {
                release(m->buf[ins[k]]);
                m->buf[ins[k]] = NULL;
            }
        }
    }
    *T_out = m->T[h->output];
    return m->at[h->output];
}
