// Does this chip compute right? Layers of the size that the network has, with random numbers, again and again on both cores. Sound and results lie in the
// PSRAM, so the cores stop for it and go on all the time, and every result is compared with that of the plain C code. On the S3 it does so with several
// voltages of the core. Built with idf.py -DSOAK=60 (seconds for each line) instead of the benchmark; -DWIDTH=96: layers with so many channels.
#include <stdio.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "mmrt.h"
#include "mmrt_ref.h"
#ifdef CONFIG_IDF_TARGET_ESP32S3
#include "mmrt_s3.h"
#else
#include "mmrt_port.h"
#include "esp_cache.h"
#endif

#ifndef WIDTH
#define WIDTH 256                                                              // a multiple of 32, from 64 to 256
#endif
enum { C = WIDTH, WIDE = 640, LABELS = 512, T = 64, K = 21, SETS = 8, GROUP = 256 + 8 * C, DW_SHIFT = 8, PW_SHIFT = 10 };
enum { BOTH, DEPTHWISE, RELU, POINTWISE, WIDER, LAST, KINDS };
// Depthwise with a ReLU: this network has no such layer. The S3 has an older loop for it that finds a voltage which is too low sooner than the others.
static const struct { const char *name; int in, out; } kinds[KINDS] = {{"depthwise and 1x1 in one pass", C, C}, {"depthwise by itself", C, C},
    {"depthwise with a ReLU", C, C}, {"1x1 by itself", C, C}, {"the same as the first, 640 outputs", C, WIDE}, {"1x1, 640 inputs", WIDE, LABELS}};
static int8_t *x, *y, *want[KINDS], *dw, *cb4, *rows, *wide;                   // cb4: the 1x1's weights with 4 bits, as the model has them. rows: with 8 bits
static int32_t bias[WIDE];

static void *far(size_t n) { return heap_caps_aligned_alloc(64, n, MALLOC_CAP_SPIRAM); }

#ifndef CONFIG_IDF_TARGET_ESP32S3
enum { ROUND = 64 };                                                           // so many layers in one run
static mmrt_p4_load_t loads[KINDS][ROUND];

// The weights as the P4's kernel wants them: with the bias, and behind those of the depthwise layer. The engine's DMA brings them
static int packed(int kind, int head, const int8_t *w)
{
    const int in = kinds[kind].in, out = kinds[kind].out, gb = MMRT_C1_GROUP(in), all = head + gb * (out / 16);
    int8_t *p = far(all);
    if (!p) return 0;
    if (head) memcpy(p, dw, K * C);
    for (int g = 0; g < out / 16; g++) mmrt_c1_pack(p + head + g * gb, w + g * in * 16, in, bias + g * 16, PW_SHIFT);
    esp_cache_msync(p, all, ESP_CACHE_MSYNC_FLAG_DIR_C2M | ESP_CACHE_MSYNC_FLAG_UNALIGNED);
    for (int i = 0; i < ROUND; i++) loads[kind][i] = (mmrt_p4_load_t){p, head, gb, out / 16};
    return 1;
}
#endif

static int layer(int kind, unsigned n, const int8_t *in, int8_t *out)          // 0: this kernel does not take it
{
#ifdef CONFIG_IDF_TARGET_ESP32S3
    if (kind == BOTH) return mmrt_s3_dw_pw(in, 0, T, C, dw, K, 1, K / 2, DW_SHIFT, 0, cb4, MMRT_W_CB4, bias, C, PW_SHIFT, 0, out, 0, T, 0);
    if (kind == WIDER) return mmrt_s3_dw_pw(in, 0, T, C, dw, K, 1, K / 2, DW_SHIFT, 0, wide, MMRT_W_INT8, bias, WIDE, PW_SHIFT, 0, out, 0, T, 0);
    if (kind == LAST) mmrt_s3_conv1x1(in, T, WIDE, wide, MMRT_W_INT8, bias, LABELS, 1, PW_SHIFT, 0, out, T);
    else if (kind == POINTWISE) mmrt_s3_conv1x1(in, T, C, cb4, MMRT_W_CB4, bias, C, 1, PW_SHIFT, 1, out, T);
    else mmrt_s3_dwconv(in, T, C, dw, K, 1, K / 2, DW_SHIFT, kind == RELU, out, T);
    return 1;
#else
    const mmrt_p4_load_t *l = loads[kind];
    if (kind == DEPTHWISE || kind == RELU) return !mmrt_dwconv_p4(in, T, C, dw, K, 1, K / 2, DW_SHIFT, kind == RELU, out, T);
    if (!l->from && !packed(kind, kind == POINTWISE || kind == LAST ? 0 : (K * C + 63) & ~63, kind == BOTH || kind == POINTWISE ? rows : wide)) return 0;
    if (n % ROUND == 0) mmrt_p4_begin(l, ROUND);
    if (l->head) return mmrt_p4_dw_pw(in, 0, T, C, dw, K, 1, K / 2, DW_SHIFT, 0, l->from + l->head, kinds[kind].out, PW_SHIFT, 0, out, 0, T, 0);
    mmrt_conv1x1_c1(in, kinds[kind].in, l->from, kinds[kind].out, 1, PW_SHIFT, kind == POINTWISE, out, T);
    return 1;
#endif
}

static void test(int kind)
{
    unsigned n = 0, wrong = 0, words = 0;
    uint32_t r = 7;
    const int bytes = T * kinds[kind].out;
    for (const int64_t end = esp_timer_get_time() + SOAK * 1000000LL; esp_timer_get_time() < end; n++) {
        const int set = (r = r * 1103515245 + 12345) >> 16 & (SETS - 1);
        int8_t *out = y + (n & (SETS - 1)) * bytes, *right = want[kind] + set * bytes;
        if (!layer(kind, n, x + set * T * kinds[kind].in, out)) { printf("SOAK %s: not taken\n", kinds[kind].name); return; }
        if (memcmp(out, right, bytes)) {
            wrong++;
            for (int i = 0; i < bytes; i += 4) words += memcmp(out + i, right + i, 4) != 0;
        }
        if (n % 64 == 0) vTaskDelay(1);
    }
    printf("SOAK %-34s %7u layers, %u wrong (%u words of 32 bits)\n", kinds[kind].name, n, wrong, words);
}

static void soak(void *unused)
{
    int8_t *between = far(T * C);
    x = far(SETS * T * WIDE), y = far(SETS * T * WIDE), dw = far(K * C), cb4 = far(GROUP * C / 16), rows = far(C * C), wide = far(WIDE * LABELS);
    int all = x && y && dw && cb4 && rows && wide && between;
    for (int k = 0; k < KINDS; k++) all &= (want[k] = far(SETS * T * kinds[k].out)) != NULL;
    if (!all) { printf("BENCH FAILED: no memory\n"); vTaskDelete(NULL); }
    uint32_t r = 1;
    for (int i = 0; i < SETS * T * WIDE; i++) x[i] = (int8_t) ((r = r * 1103515245 + 12345) >> 16) >> 1;
    for (int i = 0; i < K * C; i++) dw[i] = (r = r * 1103515245 + 12345) >> 16;
    for (int i = 0; i < GROUP * C / 16; i++) cb4[i] = (r = r * 1103515245 + 12345) >> 16;
    for (int i = 0; i < WIDE * LABELS; i++) wide[i] = (r = r * 1103515245 + 12345) >> 16;
    for (int i = 0; i < WIDE; i++) bias[i] = (int) ((r = r * 1103515245 + 12345) >> 16 & 4095) - 2048;
    mmrt_wload(rows, cb4, MMRT_W_CB4, C, 0, C / 16);
    for (int s = 0; s < SETS; s++) {
        const int8_t *in = x + s * T * C;
        mmrt_dwconv_ref(in, T, C, dw, K, 1, K / 2, DW_SHIFT, 0, between, T);
        memcpy(want[DEPTHWISE] + s * T * C, between, T * C);
        mmrt_conv1x1_ref(between, T, C, rows, bias, C, 1, PW_SHIFT, 0, want[BOTH] + s * T * C, T);
        mmrt_conv1x1_ref(between, T, C, wide, bias, WIDE, 1, PW_SHIFT, 0, want[WIDER] + s * T * WIDE, T);
        mmrt_dwconv_ref(in, T, C, dw, K, 1, K / 2, DW_SHIFT, 1, want[RELU] + s * T * C, T);
        mmrt_conv1x1_ref(in, T, C, rows, bias, C, 1, PW_SHIFT, 1, want[POINTWISE] + s * T * C, T);
        mmrt_conv1x1_ref(x + s * T * WIDE, T, WIDE, wide, bias, LABELS, 1, PW_SHIFT, 0, want[LAST] + s * T * LABELS, T);
        vTaskDelay(1);
    }
#ifdef CONFIG_IDF_TARGET_ESP32S3
    for (int steps = 0; steps < 3; steps++) {
        const int up = mmrt_s3_voltage(steps);
        printf("SOAK core voltage %d step%s over ESP-IDF's\n", up, up == 1 ? "" : "s");
        if (up < steps) break;                                                 // as high as it goes, or a chip without calibration
        for (int k = 0; k < KINDS; k++) test(k);
    }
#else
    for (int k = 0; k < KINDS; k++) test(k);
#endif
    printf("BENCH DONE\n");
    vTaskDelete(NULL);
}

void soak_start(void) { xTaskCreatePinnedToCore(soak, "soak", 8192, NULL, 1, NULL, 1); }
