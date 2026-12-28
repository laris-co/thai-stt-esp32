// mmrt ESP32-S3 kernels: C drivers around the PIE assembly in mmrt_s3.S.
#include "mmrt_s3.h"

#include "mmrt.h"
#include "mmrt_ref.h"

#include <string.h>

#include "esp_attr.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "esp_memory_utils.h"
#include "esp_heap_caps.h"
#include "esp_cpu.h"
#include "esp_private/esp_clk.h"
#include "esp_private/regi2c_ctrl.h"
#include "esp_rom_sys.h"
#include "esp32s3/rom/cache.h"
#include "hal/efuse_ll.h"
#include "soc/extmem_reg.h"
#include "soc/regi2c_dig_reg.h"
#include "soc/rtc.h"
#include "soc/soc.h"

// the second core's helper: near the top, unless speech is to yield to the VM (a screen board:
// CONFIG_BABYTALK_YIELD -- the AtomVM schedulers' priority, taking turns with them)
#ifdef CONFIG_BABYTALK_YIELD
#define MMRT_HELPER_PRIORITY 1
#else
#define MMRT_HELPER_PRIORITY (configMAX_PRIORITIES - 2)
#endif

typedef struct {
    const uint8_t *bias_q;
    int c16m1;
    int groups;
    int shift;
    int relu;
} mmrt_s3_c1_t;

void mmrt_s3_conv1x1_row(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_s3_c1_t *a);

typedef struct {
    int nk;
    int C;
    int groups;
    int K16;
    int shift;
    int relu;
} mmrt_s3_dw_t;

void mmrt_s3_dw_row(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_s3_dw_t *a);

typedef struct {
    int nk, C, groups, K16, shift, frames, x_step;
    uint32_t r0, r1;
} mmrt_s3_dwt_t;
void mmrt_s3_dw_tile(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_s3_dwt_t *a);

typedef struct {
    const uint8_t *bias_q;   // QACC load format, the rounding in it
    int groups, shift;
    uint32_t floor;          // 0 for relu, else 0x80808080
    int frames, x_step, y_step;
    const int8_t *a, *b;     // the two streams of weights
    int n32;                 // inputs / 32 - 1, not 0
} mmrt_s3_c1b_t;
void mmrt_s3_c1_beat(int8_t *y, const int8_t *x, const mmrt_s3_c1b_t *a);
void mmrt_s3_cb4_beat(int8_t *a, int8_t *b, const uint8_t *idx, const uint32_t *pairs, int n32);
void mmrt_s3_int8_beat(int8_t *a, int8_t *b, const int8_t *rows, int n32);

typedef struct {
    int groups;
    int shift;
    int relu;
} mmrt_s3_tail_t;

void mmrt_s3_tail_row(int8_t *y, const int8_t *a, const int8_t *s, const int8_t *r, const mmrt_s3_tail_t *t);
void mmrt_s3_colsum16(const int8_t *x, int T, int C, uint8_t *qacc_out);
void mmrt_s3_colsums(const int8_t *x, int T, int C, uint8_t *qacc);

// Internal-SRAM staging. 1x1 weights are re-read for every output frame, so each op
// copies them out of flash once. Each core gets its own 32KB buffer, in separate SRAM
// regions (a static one and a heap one): two cores streaming weights out of the same
// SRAM bank stall each other (measured: 1.17x -> 1.51x dual-core speedup when split).
#define W_STAGE_BYTES (32 * 1024)
// Fused dw -> 1x1 tiles, one per core (see "fused depthwise -> 1x1" below).
#define TILE 16
#define TILE_C 256
#ifdef MMRT_S3_HEAP_BUFFERS
static int8_t (*s_tile)[TILE * TILE_C];
#else
static DRAM_ATTR int8_t s_tile[2][TILE * TILE_C] __attribute__((aligned(16)));
#endif
#ifdef MMRT_S3_HEAP_BUFFERS  // allocated by mmrt_s3_init(), freed by mmrt_s3_deinit()
static int8_t *s_wstage0;
#else
static DRAM_ATTR int8_t s_wstage0[W_STAGE_BYTES] __attribute__((aligned(16)));
#endif
static int8_t *s_wstage1;  // heap: mmrt_s3_init(), else on first use
#define BIAS_GROUPS 48        // 768 outputs at a time
static DRAM_ATTR uint8_t s_bias_q[64 * BIAS_GROUPS] __attribute__((aligned(16)));

int mmrt_s3_stage = 1;
int mmrt_s3_cores = 2;

// ---------------------------------------------------------------- two-core split
// A persistent worker pinned to core 0 runs half of each kernel while the caller (the
// inference task on core 1) runs the other half. Work is split by output frames only,
// so results are identical to one core.
typedef void (*part_fn)(void *arg, int part);
static part_fn s_fn;
static void *s_arg;
static SemaphoreHandle_t s_go, s_done;
// Half h of a fused op's weights is in SRAM (see "fused depthwise -> 1x1" below)
static SemaphoreHandle_t s_half[2];

int64_t mmrt_s3_part_us[2];  // wall time of each core's part in the last split call
// Profiling counters (cumulative, reset by the caller): 1x1 weight staging and compute
// per core (index 0 = worker / single-core, 1 = caller's half).
int64_t mmrt_s3_stage_us[2], mmrt_s3_c1_us[2];

static void timed(part_fn fn, void *arg, int part)
{
    int64_t t0 = esp_timer_get_time();
    fn(arg, part);
    mmrt_s3_part_us[part] = esp_timer_get_time() - t0;
}

static void worker(void *unused)
{
    (void)unused;
    for (;;) {
        xSemaphoreTake(s_go, portMAX_DELAY);
        timed(s_fn, s_arg, 0);
        xSemaphoreGive(s_done);
    }
}

// 0: no memory for it. Then the caller's core does it all, and the next layer tries again
static int ensure_worker(void)
{
    if (s_go) return 1;
    SemaphoreHandle_t *const all[] = {&s_go, &s_done, &s_half[0], &s_half[1]};
    int ok = 1;
    for (int i = 0; i < 4; i++) ok &= (*all[i] = xSemaphoreCreateBinary()) != NULL;
    if (ok && xTaskCreatePinnedToCore(worker, "mmrt_w0", 4096, NULL, MMRT_HELPER_PRIORITY, NULL, 0) == pdPASS) return 1;
    for (int i = 0; i < 4; i++) {
        if (*all[i]) vSemaphoreDelete(*all[i]);
        *all[i] = NULL;
    }
    return 0;
}

static int buffers_ready(void)
{
#ifdef MMRT_S3_HEAP_BUFFERS
    return s_wstage0 && s_wstage1 && s_tile;
#else
    return s_wstage1 != NULL;
#endif
}

#ifdef MMRT_S3_HEAP_BUFFERS
// All three buffers as one block from the app's provider (e.g. an SRAM pool shared with
// another engine), else three heap allocations.
static void *(*s_buf_get)(size_t);
static void (*s_buf_put)(void);
static int s_buf_provided;

void mmrt_s3_set_buffer_provider(void *(*get)(size_t bytes), void (*put)(void))
{
    s_buf_get = get;
    s_buf_put = put;
}
#endif

#ifdef MMRT_S3_HEAP_BUFFERS
// A place for the tiles in neither of the two 64 KB blocks that the weights are read from, if the heap has one
static int same_block(const int8_t *p, size_t n, const int8_t *w)
{
    return (uintptr_t)(p + n - 1) >> 16 >= (uintptr_t)w >> 16 && (uintptr_t)p >> 16 <= (uintptr_t)(w + W_STAGE_BYTES - 1) >> 16;
}
static void *elsewhere(size_t n)
{
    int8_t *no[8], *p;
    int k = 0;
    while ((p = heap_caps_aligned_alloc(16, n, MALLOC_CAP_INTERNAL)) && k < 8 && (same_block(p, n, s_wstage0) || same_block(p, n, s_wstage1))) no[k++] = p;
    if (!p && k) p = no[--k];
    while (k) heap_caps_free(no[--k]);
    return p;
}
#endif

int mmrt_s3_init(void)
{
#ifdef MMRT_S3_HEAP_BUFFERS
    if (!s_wstage0 && s_buf_get) {
        int8_t *m = (int8_t *)s_buf_get(MMRT_S3_BUFFER_BYTES);
        if (m) {
            s_wstage0 = m;
            s_wstage1 = m + W_STAGE_BYTES;
            s_buf_provided = 1;
        }
    }
    if (!s_wstage0) s_wstage0 = (int8_t *)heap_caps_aligned_alloc(16, W_STAGE_BYTES, MALLOC_CAP_INTERNAL);
#endif
    if (!s_wstage1) s_wstage1 = (int8_t *)heap_caps_aligned_alloc(16, W_STAGE_BYTES, MALLOC_CAP_INTERNAL);
#ifdef MMRT_S3_HEAP_BUFFERS
    if (!s_tile && s_wstage0 && s_wstage1) s_tile = elsewhere(2 * TILE * TILE_C);
#endif
    const int two = ensure_worker();
    return buffers_ready() && two ? 0 : -1;
}

void mmrt_s3_deinit(void)
{
#ifdef MMRT_S3_HEAP_BUFFERS
    if (s_buf_provided) {
        s_buf_provided = 0;
        s_wstage0 = s_wstage1 = NULL;
        heap_caps_free(s_tile);
        s_tile = NULL;
        if (s_buf_put) s_buf_put();
        return;
    }
    heap_caps_free(s_wstage0);
    heap_caps_free(s_tile);
    s_wstage0 = NULL;
    s_tile = NULL;
#endif
    heap_caps_free(s_wstage1);
    s_wstage1 = NULL;
}

// ---------------------------------------------------------------- the core's voltage
// ESP-IDF sets the voltage of the chip's digital part at 240 MHz chip by chip: three steps of about 21 mV over what the factory measured, up to 1.3 V. These
// loops ask for more now and then: with both cores in them and their data in the PSRAM, so that they stop and go on all the time, a layer comes out with a
// wrong word once in a while, and with one step more it does not (bench/README.md, with numbers).
// This adds steps to what ESP-IDF chose, up to the same 1.3 V. Nobody has measured how large the steps of a chip without calibration are: it stays at
// ESP-IDF's step 28 of 31, and 0 is returned.
extern uint32_t g_dig_dbias_pvt_240m, g_rtc_dbias_pvt_240m;  // rtc_init.c. ESP-IDF sets them again whenever the clock goes back to 240 MHz

static int with_sign(uint32_t v, int bits) { return v >> (bits - 1) & 1 ? -(int)(v & ((1u << (bits - 1)) - 1)) : (int)v; }

int mmrt_s3_voltage(int steps)
{
    static int idf;  // its choice
    const uint32_t major = efuse_ll_get_blk_version_major(), minor = efuse_ll_get_blk_version_minor();
    if (!(major > 1 || minor == 1 || (major == 1 && minor >= 2)) || !efuse_ll_get_dig_dbias_hvt()) return 0;
    if (!idf) idf = g_dig_dbias_pvt_240m;
    // Espressif's formulas (rtc_init.c), in tenths of a millivolt
    const int dig20 = V_DIG_MID_MUL10000 + with_sign(efuse_ll_get_v_dig_dbias20(), 8) * 20, dig1 = K_DIG_MID_MUL10000 + with_sign(efuse_ll_get_k_dig_ldo(), 7);
    const int rtc20 = V_RTC_MID_MUL10000 + with_sign(efuse_ll_get_v_rtc_dbias20(), 8) * 20, rtc1 = K_RTC_MID_MUL10000 + with_sign(efuse_ll_get_k_rtc_ldo(), 7);
    int dig = idf, rtc = 15;
    while (dig < idf + steps && dig < 31 && dig20 + dig1 * (dig - 20) < 13000) dig++;
    while (rtc < 31 && rtc20 + rtc1 * (rtc - 20) < dig20 + dig1 * (dig - 20) - 250) rtc++;  // the part that never sleeps goes along
    g_dig_dbias_pvt_240m = dig;
    g_rtc_dbias_pvt_240m = rtc;
    if (esp_clk_cpu_freq() == 240000000) {
        REGI2C_WRITE_MASK(I2C_DIG_REG, I2C_DIG_REG_EXT_RTC_DREG, rtc);
        REGI2C_WRITE_MASK(I2C_DIG_REG, I2C_DIG_REG_EXT_DIG_DREG, dig);
        esp_rom_delay_us(40);
    }
    return dig - idf;
}

// ---------------------------------------------------------------- weights into SRAM
void mmrt_s3_cb4_pairs(uint32_t *pairs, const int8_t *levels);
void mmrt_s3_cb4_rows2(int8_t *dst, const uint8_t *idx, const uint32_t *pairs, int n2);

// As mmrt_wload, with a tile's 4 KB of SRAM for the tables of the fast CB4 decoder (a tile is free while weights are
// loaded): about one cycle per weight, against nearly five for mmrt_s3_cb4_group, which needs no such place.
#define PAIRS_BYTES (4 * 256 * 4)
_Static_assert(TILE * TILE_C >= PAIRS_BYTES, "the decoder's tables do not fit a tile");
static void wload(int8_t *dst, const int8_t *w, int wfmt, int C, int g0, int ng, int core)
{
    const size_t gb = mmrt_wgroup_bytes(C, wfmt);
    const uint8_t *src = (const uint8_t *)w + (size_t)g0 * gb;
#ifdef MMRT_S3_HEAP_BUFFERS
    const int tiles = s_tile != NULL;                        // the heap may have had no place for them
#else
    const int tiles = 1;
#endif
    if (wfmt != MMRT_W_CB4 || C % 2 || !tiles || (((uintptr_t)src | (uintptr_t)dst) & 15)) {
        mmrt_wload(dst, w, wfmt, C, g0, ng);
        return;
    }
    uint32_t *pairs = (uint32_t *)s_tile[core];
    for (int g = 0; g < ng; g++, src += gb, dst += (size_t)C * 16) {
        mmrt_s3_cb4_pairs(pairs, (const int8_t *)src);
        mmrt_s3_cb4_rows2(dst, src + 256, pairs, C / 2);
    }
}

// ---------------------------------------------------------------- what is needed next
// A core that misses the cache waits 43 cycles for every 16 bytes. But the cache can fetch by itself while both cores compute out of the fast memory: the rows
// for a core's next tile and, when a layer comes to its end, the weights of the next one: early enough to be there in time, late enough not to be pushed out
// again. It takes one order at a time. So the orders lie here, and whenever a core has done a few frames it looks whether the cache is free for the next one.
#define FETCH_BYTES 16384     // of the weights in one order: a core's rows shall not have to wait for long
#define AHEAD 3               // cycles for a byte, a little more than it takes
typedef struct { uint32_t at, n; } order_t;
static DRAM_ATTR volatile order_t s_orders[5];           // two for each core, and the weights
static DRAM_ATTR uint32_t s_ordering;

static void order(int k, const int8_t *from, const int8_t *to)
{
    s_orders[k].at = (uint32_t)from & ~63u;
    s_orders[k].n = to > from && esp_ptr_external_ram(from) ? (((uint32_t)to + 63) & ~63u) - ((uint32_t)from & ~63u) : 0;
}

#define AHEAD_BYTES (48 * 1024)       // of the next layer's weights, at most: the cache has 64 KB, and this layer still needs some of them
void mmrt_s3_ahead(const void *w, size_t n) { order(4, w, (const int8_t *)w + (n < AHEAD_BYTES ? n : AHEAD_BYTES)); }

static inline int cache_is_free(void) { return REG_READ(EXTMEM_DCACHE_PRELOAD_CTRL_REG) & EXTMEM_DCACHE_PRELOAD_DONE; }

// left: the cycles that this layer still needs
static inline void fetch(int core, uint32_t left)
{
    volatile order_t *o = s_orders + 2 * core;
    if (!o->n) o++;
    if (!o->n) {
        o = s_orders + 4;
        if (!o->n || left > o->n * AHEAD) return;
    }
    if (!cache_is_free() || __atomic_exchange_n(&s_ordering, 1, __ATOMIC_ACQUIRE)) return;
    const uint32_t n = o->n < FETCH_BYTES ? o->n : FETCH_BYTES;
    if (n && cache_is_free()) {                          // still: the other core did not come first
        Cache_Start_DCache_Preload(o->at, n, 0);
        o->at += n, o->n -= n;
    }
    __atomic_store_n(&s_ordering, 0, __ATOMIC_RELEASE);
}

static void run_parts(part_fn fn, void *arg)
{
    if (mmrt_s3_cores < 2 || !ensure_worker()) {
        fn(arg, -1);  // whole range
        return;
    }
    s_fn = fn;
    s_arg = arg;
    xSemaphoreGive(s_go);
    timed(fn, arg, 1);
    xSemaphoreTake(s_done, portMAX_DELAY);
}

// [begin, end) of n items for a part (-1 = all, 0 = first half, 1 = second half)
static void part_range(int n, int part, int *b, int *e)
{
    int h = n / 2;
    *b = part == 1 ? h : 0;
    *e = part == 0 ? h : n;
}

typedef struct { void (*fn)(void *arg, int from, int to); void *arg; int n; } split_t;

static void split_part(void *arg, int part)
{
    const split_t *s = (const split_t *)arg;
    int b, e;
    part_range(s->n, part, &b, &e);
    if (e > b) s->fn(s->arg, b, e);
}

void mmrt_split(void (*fn)(void *arg, int from, int to), void *arg, int n)
{
    split_t s = {fn, arg, n};
    run_parts(split_part, &s);
}

// int32 bias -> QACC load format: per 16-output group, two halves of 8 lanes x 20 bits
// packed little-endian (20 bytes), each half padded to 32 bytes.
// round: added to every one (mmrt_s3_c1_beat wants the rounding in the bias)
static void pack_bias(const int32_t *bias, int N, uint8_t *dst, int round)
{
    for (int n = 0; n < N; n += 8, dst += 32) {
        uint32_t v[8];
        for (int i = 0; i < 8; i++) {
            const int32_t b = (bias ? bias[n + i] : 0) + round;
            v[i] = (uint32_t)(b < 1 << 19 ? b : (1 << 19) - 1) & 0xfffff;    // (the exporter's largest one has no room for the rounding)
        }
        const uint32_t half[8] = {v[0] | v[1] << 20, v[1] >> 12 | v[2] << 8 | v[3] << 28, v[3] >> 4 | v[4] << 16,
                                  v[4] >> 16 | v[5] << 4 | v[6] << 24, v[6] >> 8 | v[7] << 12};
        memcpy(dst, half, 32);
    }
}

typedef struct {
    const int8_t *x, *w;
    int8_t *y;
    int T_in, C, K, stride, pad, shift, relu, T_out;
} dw_job_t;

// Depthwise output frames [b, e) written to ydst (frame b first, rows C bytes apart):
// the tensor itself, or a fused op's SRAM tile.
//
// (BabyTalk tried a loop with two taps under way at a time and gave it up: on two cores it rarely produced one wrong 32-bit word.
// So do other loops, this one included, at the core voltage that ESP-IDF sets: see mmrt_s3_voltage.)
static void dw_frames(const dw_job_t *j, int b, int e, int8_t *ydst)
{
    const int s1 = j->shift - 1;
    if (j->K > 41 || j->relu || s1 < 0 || s1 > 12) {
        mmrt_s3_dw_t a = {0, j->C, j->C / 16, j->K * 16, j->shift, j->relu};
        for (int t = b; t < e; t++) {
            int start = t * j->stride - j->pad;  // input frame of tap 0
            int k0 = start < 0 ? -start : 0;
            int k1 = start + j->K > j->T_in ? j->T_in - start : j->K;
            a.nk = k1 - k0;
            mmrt_s3_dw_row(ydst + (size_t)(t - b) * j->C, j->x + (size_t)(start + k0) * j->C, j->w + k0 * 16, &a);
        }
        return;
    }
    mmrt_s3_dwt_t a = {0, j->C, j->C / 16, j->K * 16, j->shift, 1, (j->stride - 1) * j->C, 0x01010101u << (s1 / 2), 0x01010101u << (s1 - s1 / 2)};
    for (int t = b; t < e; t += a.frames) {
        int start = t * j->stride - j->pad;
        int k0 = start < 0 ? -start : 0;
        int k1 = start + j->K > j->T_in ? j->T_in - start : j->K;
        a.nk = k1 - k0;
        a.frames = 1;
        if (a.nk == j->K) {  // and all that follow without a border
            const int last = (j->T_in - j->K + j->pad) / j->stride;
            a.frames = (last < e - 1 ? last : e - 1) - t + 1;
        }
        mmrt_s3_dw_tile(ydst + (size_t)(t - b) * j->C, j->x + (size_t)(start + k0) * j->C, j->w + k0 * 16, &a);
    }
}

static void dw_part(void *arg, int part)
{
    dw_job_t *j = (dw_job_t *)arg;
    int b, e;
    part_range(j->T_out, part, &b, &e);
    dw_frames(j, b, e, j->y + (size_t)b * j->C);
}

// Unpack one 64-byte QACC dump (see pack_bias) into 16 sign-extended int32 lanes.
static void unpack_qacc(const uint8_t *q, int32_t *out)
{
    const uint32_t *w = (const uint32_t *)q;
    for (int h = 0; h < 2; h++, w += 8, out += 8) {
        const uint32_t v[8] = {w[0], w[0] >> 20 | w[1] << 12, w[1] >> 8, w[1] >> 28 | w[2] << 4,
                               w[2] >> 16 | w[3] << 16, w[3] >> 4, w[3] >> 24 | w[4] << 8, w[4] >> 12};
        for (int i = 0; i < 8; i++) out[i] = (int32_t)(v[i] << 12) >> 12;
    }
}

// Column sums of a layer's output, for the mean that follows: QACC as it is stored, for each core, or (in_pieces) one number for each output
#define SUMS_N 640
static DRAM_ATTR union { uint8_t of[2][TILE_C / 16 * 64]; int32_t all[SUMS_N]; } s_sums __attribute__((aligned(16)));

// ---------------------------------------------------------------- 1x1 layers whose weights do not fit into the buffers at once
// The last layers: 256 -> 640, 640 -> 512. Their weights come in pieces of some groups. A core loads the next piece that nobody has taken into its own buffer
// and does all frames with it. So all inputs are read again for every piece. In the PSRAM they would have to stay in the cache for that, beside the weights that
// it fetches meanwhile, and they don't: it drops what has not been read for the longest time, which is an input that will be needed soon and not a weight that
// nobody needs any more. So the inputs come into the rest of the two buffers first. If there are too many for that, the frames are done in two or more goes, each
// one with all the weights. A depthwise layer before writes its frames there right away.
typedef struct {
    const dw_job_t *dw;      // not NULL: the inputs are what this depthwise layer gives
    const int8_t *x;
    int step;                // bytes from one frame's inputs to the next one's
    int8_t *near[2];         // where the inputs of the first and of the second half of these frames come to lie, NULL: they are read from x
    const int8_t *w;
    int wfmt, C, N, groups, shift, relu, bias, sums;
    int8_t *y;
    int from, T;             // the frames of this go
    int again;               // another one follows
    int pieces, taken;
} c1_job_t;

static const int8_t *piece(const c1_job_t *j, int k) { return j->w + j->groups * k / j->pieces * mmrt_wgroup_bytes(j->C, j->wfmt); }

static void near_part(void *arg, int part)
{
    const c1_job_t *j = (const c1_job_t *)arg;
    const int core = part == 1;
    int b, e;
    part_range(j->T, part, &b, &e);
    if (core < j->pieces) order(2 * core, piece(j, core), piece(j, core + 1));
    int8_t *to = j->near[core];
    for (int t = b, n; t < e; t += n, to += (size_t)n * j->C) {
        n = e - t < 8 ? e - t : 8;
        fetch(core, UINT32_MAX);
        if (j->dw) dw_frames(j->dw, j->from + t, j->from + t + n, to);
        else for (int i = 0; i < n; i++) memcpy(to + (size_t)i * j->C, j->x + (size_t)(j->from + t + i) * j->step, j->C);
    }
}

static void c1_part(void *arg, int part)
{
    c1_job_t *j = (c1_job_t *)arg;
    const int core = part == 1, C = j->C, half = j->T / 2;
    int k;
    while ((k = __atomic_fetch_add(&j->taken, 1, __ATOMIC_RELAXED)) < j->pieces) {
        const int g = j->groups * k / j->pieces, n = j->groups * (k + 1) / j->pieces - g;
        if (!n) continue;
        const int64_t t0 = esp_timer_get_time();
        const int8_t *w = piece(j, k);
        // (weights that one or two frames meet are read where they are: copying them takes as long)
        if (j->wfmt != MMRT_W_INT8 || (mmrt_s3_stage && !esp_ptr_internal(w) && (j->T > 2 || (uintptr_t)w & 15))) {
            int8_t *buf = core ? s_wstage1 : s_wstage0;
            wload(buf, j->w, j->wfmt, C, g, n, core);
            w = buf;
        }
        // the other core has the next piece, so this one's next is the one after that
        const int next = k + 2 < j->pieces ? k + 2 : j->again ? (k + 2) % j->pieces : j->pieces;
        if (j->T > 2) order(2 * core, piece(j, next), piece(j, next < j->pieces ? next + 1 : next));
        const int64_t t1 = esp_timer_get_time();
        const mmrt_s3_c1_t a = {j->bias ? s_bias_q + g * 64 : NULL, C / 16 - 1, n, j->shift, j->relu};
        const uint32_t each = n * (C + C / 16 + 40);     // cycles for a frame, about
        int8_t *y = j->y + (size_t)j->from * j->N + g * 16;
        for (int t = 0; t < j->T; t++) {
            if (!(t & 3)) fetch(core, j->again ? UINT32_MAX : ((j->pieces - 1 - k) / 2 * j->T + j->T - t) * each);
            const int8_t *x = !j->near[0] ? j->x + (size_t)(j->from + t) * j->step : t < half ? j->near[0] + t * C : j->near[1] + (t - half) * C;
            mmrt_s3_conv1x1_row(y + (size_t)t * j->N, x, w, &a);
        }
        if (j->sums)
            for (int i = 0; i < n; i++) {
                uint8_t q[64] __attribute__((aligned(16)));
                int32_t sums[16];
                mmrt_s3_colsum16(y + i * 16, j->T, j->N, q);
                unpack_qacc(q, sums);
                for (int o = 0; o < 16; o++) s_sums.all[(g + i) * 16 + o] += sums[o];
            }
        mmrt_s3_stage_us[core] += t1 - t0;
        mmrt_s3_c1_us[core] += esp_timer_get_time() - t1;
    }
}

// j: all but near, from, T, again, pieces and taken
static void in_pieces(c1_job_t *j, const int32_t *bias, int N, int T)
{
    const int two = mmrt_s3_cores == 2 && s_wstage1 && s_go, C = j->C, all = N / 16;
    const size_t group = (size_t)C * 16;                 // bytes of 16 outputs' weights in the buffer
    const int8_t *w = j->w;
    int8_t *y = j->y;
    int goes = 1, near = 0;
    if (two && T > 2 && (j->dw || (esp_ptr_external_ram(j->x) && all * group > 2 * W_STAGE_BYTES))) {
        const int most = (int)((W_STAGE_BYTES - group) / C) * 2;     // frames in both buffers beside a group of weights in each
        near = most > 0;
        if (near) goes = (T + most - 1) / most;
    }
    if (j->sums) memset(&s_sums, 0, sizeof(s_sums));
    for (int go = 0; go < goes; go++) {
        j->from = T * go / goes;
        j->T = T * (go + 1) / goes - j->from;
        const int room = near ? (j->T + 1) / 2 * C : 0, per = (int)((W_STAGE_BYTES - room) / group);
        for (int g0 = 0; g0 < all; g0 += BIAS_GROUPS) {
            const int n = all - g0 < BIAS_GROUPS ? all - g0 : BIAS_GROUPS;
            j->w = w + g0 * mmrt_wgroup_bytes(C, j->wfmt);
            j->y = y + g0 * 16;
            j->groups = n;
            j->bias = bias != NULL;
            j->again = go < goes - 1;
            j->pieces = two ? (n + 2 * per - 1) / (2 * per) * 2 : (n + per - 1) / per;
            j->taken = 0;
            if (bias && (!go || all > BIAS_GROUPS)) pack_bias(bias + g0 * 16, n * 16, s_bias_q, 0);
            if (near && !g0) {
                j->near[0] = s_wstage0 + W_STAGE_BYTES - room;
                j->near[1] = s_wstage1 + W_STAGE_BYTES - room;
                run_parts(near_part, j);
            }
            if (two && n > 1) run_parts(c1_part, j);
            else c1_part(j, -1);
        }
    }
    s_orders[0].n = s_orders[2].n = 0;
}

void mmrt_s3_conv1x1(const int8_t *x, int T_in, int C, const int8_t *w, int wfmt, const int32_t *bias, int N,
                     int stride, int shift, int relu, int8_t *y, int T_out)
{
    (void)T_in;
    mmrt_s3_init();
#ifdef MMRT_S3_HEAP_BUFFERS
    if (!s_wstage0) abort();  // no staging buffer: mmrt_s3_init() could not allocate it
#endif
    c1_job_t j = {.x = x, .step = stride * C, .w = w, .wfmt = wfmt, .C = C, .N = N, .shift = shift, .relu = relu, .y = y};
    in_pieces(&j, bias, N, T_out);
}

// ---------------------------------------------------------------- fused depthwise -> 1x1
// The depthwise output never touches PSRAM: each core computes it 16 frames at a time
// into its own SRAM tile and runs the 1x1 over the tile straight away. Short inputs are
// bus-bound, and this removes a write + read of a [T][C] tensor per pair of ops.
// The 1x1 weights are staged as two halves in the two separate-bank buffers; core 0
// runs half A then B per tile, core 1 B then A, so they tend to read different banks.

typedef struct {
    dw_job_t dw;         // dw.y unused; dw.w NULL: no depthwise layer before, the 1x1 reads dw.x itself (a block's shortcut)
    int8_t *y;           // output [T][N]
    int N, T;
    const int8_t *w;     // the 1x1 weights as the model has them
    int wfmt;
    int8_t *wA, *wB;     // where their two halves go
    mmrt_s3_c1_t aA, aB;  // groups [0, aA.groups) in wA, the rest in wB
    const int8_t *end_a, *end_s;  // not NULL: the end of a block in the same go, y = relu(a * s + what the 1x1 gives)
    mmrt_s3_tail_t end;
    int sums;            // add up every output channel for the mean that follows
    int gap_x, gap_y;    // frames: the first half lies so much further up, the second half so much further down
    int back;            // the tiles from the middle to both ends, else from the ends to the middle
    int beat;            // the weights lie row by row in both buffers, not half of the groups in each
} fused_job_t;

// One layer goes one way, the next one the other way: it begins with what the one before wrote last, and that is still in the cache.
static int s_back;

// Two cores that read out of the same 64 KB block of the SRAM hold each other up (a load takes 1.96 cycles instead of 1.04). The two buffers for the weights
// lie in two such blocks. When every group of weights is spread over both of them, row by row, both cores can read all of them at any time (see mmrt_s3_c1_beat).
#define BEAT_ROWS(C) ((C) * 16 / 2)   // bytes of a group in each buffer

// Each core loads one half of the weights (A core 0, B core 1). A tile's first pass uses a core's own half, so it is only
// before its first second pass that it may have to wait for the other half.
static void fused_load(const fused_job_t *j, int half)
{
    const int64_t t0 = esp_timer_get_time();
    const int g0 = half ? j->aA.groups : 0, ng = half ? j->aB.groups : j->aA.groups;
    if (j->beat) {
        uint32_t *pairs = (uint32_t *)s_tile[half];
        const int C = j->dw.C;
        const size_t gb = mmrt_wgroup_bytes(C, j->wfmt);
        for (int g = g0; g < g0 + ng; g++) {
            const uint8_t *src = (const uint8_t *)j->w + g * gb;
            int8_t *a = j->wA + g * BEAT_ROWS(C), *b = j->wB + g * BEAT_ROWS(C);
            if (j->wfmt == MMRT_W_INT8) {
                mmrt_s3_int8_beat(a, b, (const int8_t *)src, C / 32);
                continue;
            }
            mmrt_s3_cb4_pairs(pairs, (const int8_t *)src);
            mmrt_s3_cb4_beat(a, b, src + 256, pairs, C / 32);
        }
    } else {
        wload(half ? j->wB : j->wA, j->w, j->wfmt, j->dw.C, g0, ng, half);
    }
    mmrt_s3_stage_us[half] += esp_timer_get_time() - t0;
}

static void fused_part(void *arg, int part)
{
    fused_job_t *j = (fused_job_t *)arg;
    const int core = part == 1, side = core ? 1 : -1, C = j->dw.C, N = j->N, dw = j->dw.w != NULL;
    dw_job_t d = j->dw;
    d.x += side * j->gap_x * C;
    int b, e, both = 0;
    fused_load(j, core);
    if (part < 0) fused_load(j, 1), both = 1;
    else xSemaphoreGive(s_half[core]);
    part_range(j->T, part, &b, &e);
    int8_t *tile = s_tile[core];
    const uint32_t each_dw = dw ? C / 16 * (30 + 3 * j->dw.K) : 0, each_c1 = N / 16 * (C + C / 16 + 40);  // cycles for a frame, about
    const int F = e - b, tiles = (F + TILE - 1) / TILE, down = j->back != core;      // tiles of the same size, for both cores: they shall begin each one together
#define TILE_AT(k) (b + F * (k) / tiles)
    int todo = e - b;
    for (int i = 0; i < tiles; i++) {
        const int k = down ? tiles - 1 - i : i, t0 = TILE_AT(k), t1 = TILE_AT(k + 1);
        uint32_t left = todo * (each_dw + each_c1);
        todo -= t1 - t0;
        fetch(core, left);
        if (dw) dw_frames(&d, t0, t1, tile);
        left -= (t1 - t0) * each_dw;
        if (i < tiles - 1) {                             // what the next tile needs and this one has not read
            const int s = d.stride, K = d.K, n0 = down ? TILE_AT(k - 1) : t1, n1 = down ? t0 : TILE_AT(k + 2);
            int r0 = n0 * s - d.pad, r1 = (n1 - 1) * s - d.pad + K;
            if (down && r1 > t0 * s - d.pad) r1 = t0 * s - d.pad;
            if (!down && r0 < (t1 - 1) * s - d.pad + K) r0 = (t1 - 1) * s - d.pad + K;
            if (r0 < 0) r0 = 0;
            if (r1 > d.T_in) r1 = d.T_in;
            order(2 * core + 1, d.x + (size_t)r0 * C, d.x + (size_t)(r1 > r0 ? r1 : r0) * C);
        }
        if (j->end_a) order(2 * core, j->end_a + (size_t)t0 * N, j->end_a + (size_t)t1 * N);
        const int8_t *in = dw ? tile : d.x + (size_t)t0 * d.stride * C;
        const size_t in_step = dw ? C : j->dw.stride * C;
        int8_t *y = j->y + (t0 + side * j->gap_y) * N, *out = j->end_a ? tile : y;
        const int n = t1 - t0, all = both && j->beat;        // all outputs in one go, or a core's own half first: the other one may not be there yet
        for (int k = 0; k < (all ? 1 : 2); k++) {
            const int half = k ? !core : core, g0 = half && !all ? j->aA.groups : 0, ng = all ? N / 16 : half ? j->aB.groups : j->aA.groups;
            if (k && !both) xSemaphoreTake(s_half[!core], portMAX_DELAY), both = 1;
            if (!ng) continue;                               // 16 outputs: one half has none
            const int some = all ? 1 : 2;                    // frames between two looks at what the cache could fetch
            mmrt_s3_c1b_t a = {s_bias_q + g0 * 64, ng, j->aA.shift, j->aA.relu ? 0 : 0x80808080u, some, in_step, N - ng * 16,
                               j->wA + g0 * BEAT_ROWS(C), j->wB + g0 * BEAT_ROWS(C), C / 32 - 1};
            for (int f = 0; f < n; f += some) {
                fetch(core, left - (k * n + f) * (all ? each_c1 : each_c1 / 2));
                int8_t *to = out + (size_t)f * N + g0 * 16;
                const int8_t *from = in + f * in_step;
                if (a.frames > n - f) a.frames = n - f;
                if (j->beat) mmrt_s3_c1_beat(to, from, &a);
                else for (int q = 0; q < a.frames; q++) mmrt_s3_conv1x1_row(to + (size_t)q * N, from + q * in_step, half ? j->wB : j->wA, half ? &j->aB : &j->aA);
            }
        }
        if (j->end_a)
            for (int t = 0; t < t1 - t0; t++)
                mmrt_s3_tail_row(y + (size_t)t * N, j->end_a + (size_t)(t0 + t) * N, j->end_s, tile + (size_t)t * N, &j->end);
        if (j->sums) mmrt_s3_colsums(y, t1 - t0, N, s_sums.of[core]);
    }
    s_orders[2 * core].n = s_orders[2 * core + 1].n = 0;     // too late now
    if (!both) xSemaphoreTake(s_half[!core], portMAX_DELAY);  // a part without frames: the count must be even again
}

int mmrt_s3_fuse = 1;

static int in_beat(int C, int N, const int8_t *w) { return C % 32 == 0 && C >= 64 && C <= 256 && N <= 256 && !((uintptr_t)w & 15); }

static int fused_fits(int C, int N)
{
    const int G = N / 16, gA = G / 2;
    const size_t gb = (size_t)C * 16;
    return mmrt_s3_fuse && C <= TILE_C && G <= BIAS_GROUPS && (size_t)(G - gA) * gb <= W_STAGE_BYTES && !mmrt_s3_init();
}

static int s_wide;  // the last sums are one number for each output

int mmrt_s3_dw_pw(const int8_t *x, int gap_x, int T_in, int C, const int8_t *dw_w, int K, int stride, int pad, int dw_shift,
                  int dw_relu, const int8_t *pw_w, int pw_wfmt, const int32_t *bias, int N, int pw_shift, int pw_relu, int8_t *y,
                  int gap_y, int T, int sums)
{
    const int gA = N / 32;
    if (K < 3 || ((gap_x || gap_y) && mmrt_s3_cores < 2) || (sums && N > SUMS_N)) return 0;  // falls back to the unfused ops
    s_wide = !fused_fits(C, N) || (sums && N > TILE_C);
    if (s_wide) {                                        // more weights than the two buffers hold
        if (gap_x || gap_y || !mmrt_s3_fuse || mmrt_s3_init() || mmrt_s3_cores < 2 || (size_t)C * 17 > W_STAGE_BYTES || T < 3) return 0;
        const dw_job_t d = {x, dw_w, NULL, T_in, C, K, stride, pad, dw_shift, dw_relu, T};
        c1_job_t j = {.dw = &d, .w = pw_w, .wfmt = pw_wfmt, .C = C, .N = N, .shift = pw_shift, .relu = pw_relu, .y = y, .sums = sums};
        in_pieces(&j, bias, N, T);
        return 1;
    }
    if (gap_x) {                                         // each half's first frames beyond the gap, to its own side of it
        const int h = T / 2, left = h < pad ? h : pad, right = T - h < pad ? T - h : pad;
        int8_t *at = (int8_t *)x + (size_t)h * C;
        memcpy(at - gap_x * C, at + gap_x * C, (size_t)right * C);
        memcpy(at + (gap_x - left) * C, at - (gap_x + left) * C, (size_t)left * C);
    }
    const int beat = in_beat(C, N, pw_w);
    if (bias || beat) pack_bias(bias, N, s_bias_q, beat && pw_shift ? 1 << (pw_shift - 1) : 0);
    if (sums) memset(&s_sums, 0, sizeof(s_sums));
    fused_job_t j = {{x, dw_w, NULL, T_in, C, K, stride, pad, dw_shift, dw_relu, T},
                     y, N, T, pw_w, pw_wfmt, s_wstage0, s_wstage1,
                     {bias ? s_bias_q : NULL, C / 16 - 1, gA, pw_shift, pw_relu},
                     {bias ? s_bias_q + (size_t)gA * 64 : NULL, C / 16 - 1, N / 16 - gA, pw_shift, pw_relu},
                     .beat = beat, .sums = sums, .gap_x = gap_x, .gap_y = gap_y, .back = s_back = gap_x ? 1 : gap_y ? 0 : !s_back};
    run_parts(fused_part, &j);
    return 1;
}

int mmrt_s3_pw_tail(const int8_t *x, int C, int stride, const int8_t *w, int wfmt, const int32_t *bias, int N, int shift, int relu,
                    const int8_t *a, const int8_t *s, int s_shift, int T, int8_t *y)
{
    const int gA = N / 32;
    if (N > TILE_C || !fused_fits(C, N)) return 0;
    const int beat = in_beat(C, N, w);
    if (bias || beat) pack_bias(bias, N, s_bias_q, beat && shift ? 1 << (shift - 1) : 0);
    fused_job_t j = {{x, NULL, NULL, T * stride, C, 1, stride, 0, 0, 0, T},
                     y, N, T, w, wfmt, s_wstage0, s_wstage1,
                     {bias ? s_bias_q : NULL, C / 16 - 1, gA, shift, relu},
                     {bias ? s_bias_q + (size_t)gA * 64 : NULL, C / 16 - 1, N / 16 - gA, shift, relu},
                     a, s, {N / 16, s_shift, 1}, .beat = beat, .back = s_back = !s_back};
    run_parts(fused_part, &j);
    return 1;
}

void mmrt_s3_dwconv(const int8_t *x, int T_in, int C, const int8_t *w, int K, int stride, int pad,
                    int shift, int relu, int8_t *y, int T_out)
{
    dw_job_t job = {x, w, y, T_in, C, K, stride, pad, shift, relu, T_out};
    run_parts(dw_part, &job);
}

// ---------------------------------------------------------------- 2-D depthwise
typedef struct {
    int nky, nkx, C, xrow, wrow, groups, KK16, shift, relu;
} mmrt_s3_dw2d_t;
void mmrt_s3_dw2d_px(int8_t *y, const int8_t *x, const int8_t *w, const mmrt_s3_dw2d_t *a);

typedef struct {
    const int8_t *x, *w;
    int8_t *y;
    int H, W, C, K, stride, pad, shift, relu, Ho, Wo;
} dw2d_job_t;

// output rows [b, e): one kernel call per pixel, its taps clipped to the image (padding adds
// nothing, as in the 1-D driver)
static void dw2d_rows(const dw2d_job_t *j, int b, int e)
{
    mmrt_s3_dw2d_t a = {0, 0, j->C, j->W * j->C, j->K * 16, j->C / 16, j->K * j->K * 16, j->shift, j->relu};
    for (int oy = b; oy < e; oy++) {
        const int iy0 = oy * j->stride - j->pad;
        const int ky0 = iy0 < 0 ? -iy0 : 0, ky1 = iy0 + j->K > j->H ? j->H - iy0 : j->K;
        a.nky = ky1 - ky0;
        for (int ox = 0; ox < j->Wo; ox++) {
            const int ix0 = ox * j->stride - j->pad;
            const int kx0 = ix0 < 0 ? -ix0 : 0, kx1 = ix0 + j->K > j->W ? j->W - ix0 : j->K;
            int8_t *yp = j->y + ((size_t)oy * j->Wo + ox) * j->C;
            a.nkx = kx1 - kx0;
            if (a.nky <= 0 || a.nkx <= 0) {  // every tap in the padding: round(0) = 0
                memset(yp, 0, (size_t)j->C);
                continue;
            }
            mmrt_s3_dw2d_px(yp, j->x + ((size_t)(iy0 + ky0) * j->W + ix0 + kx0) * j->C, j->w + (ky0 * j->K + kx0) * 16, &a);
        }
    }
}

static void dw2d_part(void *arg, int part)
{
    dw2d_job_t *j = (dw2d_job_t *)arg;
    int b, e;
    part_range(j->Ho, part, &b, &e);
    dw2d_rows(j, b, e);
}

void mmrt_s3_dwconv2d(const int8_t *x, int H, int W, int C, const int8_t *w, int K, int stride, int pad,
                      int shift, int relu, int8_t *y, int Ho, int Wo)
{
    dw2d_job_t job = {x, w, y, H, W, C, K, stride, pad, shift, relu, Ho, Wo};
    run_parts(dw2d_part, &job);
}

typedef struct {
    const int8_t *a, *s, *r;
    int8_t *y;
    int T, C;
    mmrt_s3_tail_t t;
} tail_job_t;

static void tail_part(void *arg, int part)
{
    const tail_job_t *j = (const tail_job_t *)arg;
    int b, e;
    part_range(j->T, part, &b, &e);
    for (int i = b; i < e; i++) {
        const size_t off = (size_t)i * j->C;
        mmrt_s3_tail_row(j->y + off, j->a + off, j->s, j->r ? j->r + off : NULL, &j->t);
    }
}

void mmrt_s3_tail(const int8_t *a, const int8_t *s, const int8_t *r, int T, int C, int shift, int relu, int8_t *y)
{
    tail_job_t j = {a, s, r, y, T, C, {C / 16, shift, relu}};
    run_parts(tail_part, &j);
}

void mmrt_s3_mean(const int8_t *x, int T, int C, int e_in, int e_out, int8_t *y)
{
    static DRAM_ATTR uint8_t q[64] __attribute__((aligned(16)));
    const mmrt_mean_t m = mmrt_mean_of(T, e_in - e_out);
    int32_t sums[16];
    for (int g = 0; g < C / 16; g++) {
        mmrt_s3_colsum16(x + g * 16, T, C, q);
        unpack_qacc(q, sums);
        for (int i = 0; i < 16; i++) y[g * 16 + i] = mmrt_mean8(sums[i], &m);
    }
}

// The same out of the sums that mmrt_s3_dw_pw() kept
void mmrt_s3_mean_of_sums(int T, int C, int e_in, int e_out, int8_t *y)
{
    const mmrt_mean_t m = mmrt_mean_of(T, e_in - e_out);
    int32_t a[16], b[16];
    if (s_wide) {
        for (int i = 0; i < C; i++) y[i] = mmrt_mean8(s_sums.all[i], &m);
        return;
    }
    for (int g = 0; g < C / 16; g++) {
        unpack_qacc(s_sums.of[0] + g * 64, a);
        unpack_qacc(s_sums.of[1] + g * 64, b);
        for (int i = 0; i < 16; i++) y[g * 16 + i] = mmrt_mean8(a[i] + b[i], &m);
    }
}

// ---------------------------------------------------------------- matmul for other callers
void mmrt_s3_matmul_group(const int8_t *x, int T, int C, const int8_t *w, int shift, int relu, int8_t *y,
                          int y_stride)
{
    mmrt_s3_c1_t a = {NULL, C / 16 - 1, 1, shift, relu};
    for (int t = 0; t < T; t++) mmrt_s3_conv1x1_row(y + (size_t)t * y_stride, x + (size_t)t * C, w, &a);
}

// ---------------------------------------------------------------- CB4 decode
void mmrt_s3_cb4_rows(int8_t *dst, const uint8_t *idx, const uint32_t *tab32, int C);

// One CB4 group (256-byte table + C*8 index bytes) -> [C][16] int8, via the asm row decoder.
void mmrt_s3_cb4_group(int8_t *dst, const uint8_t *src, int C)
{
    uint32_t tab32[256];  // [lane][level], each value pre-shifted to its byte of the output word
    for (int i = 0; i < 256; i++) tab32[i] = (uint32_t)src[i] << (8 * ((i >> 4) & 3));
    mmrt_s3_cb4_rows(dst, src + 256, tab32, C);
}

// ---------------------------------------------------------------- kernel microbenchmark
// CPU cycles per VSMULAS (16 MACs) of the 1x1 row kernel on this core: groups x C
// weights and `frames` input rows, each either in internal SRAM or PSRAM (bit 0: x in
// PSRAM, bit 1: w in PSRAM). The ideal is 1.0.
float mmrt_s3_c1_bench(int groups, int C, int frames, int where)
{
    int8_t *x = heap_caps_aligned_alloc(16, (size_t)frames * C, (where & 1) ? MALLOC_CAP_SPIRAM : MALLOC_CAP_INTERNAL);
    int8_t *w = heap_caps_aligned_alloc(16, (size_t)groups * C * 16, (where & 2) ? MALLOC_CAP_SPIRAM : MALLOC_CAP_INTERNAL);
    int8_t *y = heap_caps_aligned_alloc(16, (size_t)groups * 16, MALLOC_CAP_INTERNAL);
    float r = -1;
    if (x && w && y) {
        memset(x, 3, (size_t)frames * C);
        memset(w, 5, (size_t)groups * C * 16);
        mmrt_s3_c1_t a = {NULL, C / 16 - 1, groups, 8, 0};
        mmrt_s3_conv1x1_row(y, x, w, &a);  // warm up
        uint32_t c0 = esp_cpu_get_cycle_count();
        for (int t = 0; t < frames; t++) mmrt_s3_conv1x1_row(y, x + (size_t)t * C, w, &a);
        uint32_t c1 = esp_cpu_get_cycle_count();
        r = (float)(c1 - c0) / ((float)frames * groups * C);
    }
    heap_caps_free(x);
    heap_caps_free(w);
    heap_caps_free(y);
    return r;
}

// CB4 decode check + speed, SRAM to SRAM (4 groups, C inputs): cycles per weight of the
// asm decoder (*asm) and the portable C one (*ref); returns the number of differing bytes.
int mmrt_s3_cb4_bench(int C, float *asm_cyc, float *ref_cyc)
{
    const size_t gb = mmrt_wgroup_bytes(C, MMRT_W_CB4), n = (size_t)C * 16 * 4;
    uint8_t *src = heap_caps_aligned_alloc(16, gb * 4, MALLOC_CAP_INTERNAL);
    int8_t *d0 = heap_caps_aligned_alloc(16, n, MALLOC_CAP_INTERNAL);
    int8_t *d1 = heap_caps_aligned_alloc(16, n, MALLOC_CAP_INTERNAL);
    int bad = -1;
    if (src && d0 && d1) {
        for (size_t i = 0; i < gb * 4; i++) src[i] = (uint8_t)(i * 37 + (i >> 7) * 11);
        extern int mmrt_use_ref;
        int save = mmrt_use_ref;
        mmrt_use_ref = 0;
        mmrt_wload(d0, (const int8_t *)src, MMRT_W_CB4, C, 0, 1);  // warm
        uint32_t c0 = esp_cpu_get_cycle_count();
        mmrt_wload(d0, (const int8_t *)src, MMRT_W_CB4, C, 0, 4);
        *asm_cyc = (float)(esp_cpu_get_cycle_count() - c0) / n;
        mmrt_use_ref = 1;
        c0 = esp_cpu_get_cycle_count();
        mmrt_wload(d1, (const int8_t *)src, MMRT_W_CB4, C, 0, 4);
        *ref_cyc = (float)(esp_cpu_get_cycle_count() - c0) / n;
        mmrt_use_ref = save;
        bad = 0;
        for (size_t i = 0; i < n; i++) bad += d0[i] != d1[i];
    }
    heap_caps_free(src);
    heap_caps_free(d0);
    heap_caps_free(d1);
    return bad;
}
