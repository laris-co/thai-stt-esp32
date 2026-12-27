// Does this chip compute right? Layers of the size that the network has, with random numbers, again and again on both cores. Sound and results lie in the
// PSRAM, so the cores stop for it and go on all the time, and every result is compared with that of the plain C code. On the S3 it does so with several
// voltages of the core. Built with idf.py -DSOAK=60 (seconds for each line) instead of the benchmark.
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
#endif

enum { C = 256, T = 64, K = 21, SETS = 8, BYTES = T * C, GROUP = 256 + 8 * C, DW_SHIFT = 8, PW_SHIFT = 10 };
enum { BOTH, DEPTHWISE, RELU, POINTWISE, KINDS };
// Depthwise with a ReLU: this network has no such layer. The S3 has an older loop for it that finds a voltage which is too low sooner than the others.
static const char *const name[KINDS] = {"depthwise and 1x1 in one pass", "depthwise by itself", "depthwise with a ReLU", "1x1 by itself"};
static int8_t *x, *y, *want[KINDS], *dw, *cb4, *rows;                          // cb4: the 1x1's weights with 4 bits, as the model has them. rows: with 8 bits
static int32_t bias[C];

static void *far(size_t n) { return heap_caps_aligned_alloc(64, n, MALLOC_CAP_SPIRAM); }

static int layer(int kind, const int8_t *in, int8_t *out)                      // 0: this kernel does not take it
{
#ifdef CONFIG_IDF_TARGET_ESP32S3
    if (kind == BOTH) return mmrt_s3_dw_pw(in, 0, T, C, dw, K, 1, K / 2, DW_SHIFT, 0, cb4, MMRT_W_CB4, bias, C, PW_SHIFT, 0, out, 0, T, 0);
    if (kind != POINTWISE) mmrt_s3_dwconv(in, T, C, dw, K, 1, K / 2, DW_SHIFT, kind == RELU, out, T);
    else mmrt_s3_conv1x1(in, T, C, cb4, MMRT_W_CB4, bias, C, 1, PW_SHIFT, 1, out, T);
    return 1;
#else
    static int8_t *two;                                                        // the weights as the P4's kernel wants them, and the bias with the rounding
    static int32_t round[C] __attribute__((aligned(16)));
    if (!two && (two = far(MMRT_C1_GROUP(C) * C / 16))) {
        for (int g = 0; g < C / 16; g++) mmrt_c1_two(two + g * MMRT_C1_GROUP(C), rows + g * C * 16);
        for (int i = 0; i < C; i++) round[i] = bias[i] + (1 << (PW_SHIFT - 1));
    }
    if (kind == BOTH) return mmrt_p4_dw_pw(in, 0, T, C, dw, K, 1, K / 2, DW_SHIFT, 0, two, round, C, PW_SHIFT, 0, out, 0, T, 0);
    if (kind != POINTWISE) return !mmrt_dwconv_p4(in, T, C, dw, K, 1, K / 2, DW_SHIFT, kind == RELU, out, T);
    mmrt_conv1x1_c1(in, C, two, round, C, 1, PW_SHIFT, 1, out, T);
    return 1;
#endif
}

static void test(int kind)
{
    unsigned n = 0, wrong = 0, words = 0;
    uint32_t r = 7;
    for (const int64_t end = esp_timer_get_time() + SOAK * 1000000LL; esp_timer_get_time() < end; n++) {
        const int set = (r = r * 1103515245 + 12345) >> 16 & (SETS - 1);
        int8_t *out = y + (n & (SETS - 1)) * BYTES;
        if (!layer(kind, x + set * BYTES, out)) { printf("SOAK %s: not taken\n", name[kind]); return; }
        if (memcmp(out, want[kind] + set * BYTES, BYTES)) {
            wrong++;
            for (int i = 0; i < BYTES; i += 4) words += memcmp(out + i, want[kind] + set * BYTES + i, 4) != 0;
        }
        if (n % 64 == 0) vTaskDelay(1);
    }
    printf("SOAK %-31s %7u layers, %u wrong (%u words of 32 bits)\n", name[kind], n, wrong, words);
}

static void soak(void *unused)
{
    x = far(SETS * BYTES), y = far(SETS * BYTES), dw = far(K * C), cb4 = far(GROUP * C / 16), rows = far(C * C);
    for (int k = 0; k < KINDS; k++) want[k] = far(SETS * BYTES);
    int8_t *between = far(BYTES);
    if (!x || !y || !dw || !cb4 || !rows || !want[KINDS - 1] || !between) { printf("BENCH FAILED: no memory\n"); vTaskDelete(NULL); }
    uint32_t r = 1;
    for (int i = 0; i < SETS * BYTES; i++) x[i] = (int8_t) ((r = r * 1103515245 + 12345) >> 16) >> 1;
    for (int i = 0; i < K * C; i++) dw[i] = (r = r * 1103515245 + 12345) >> 16;
    for (int i = 0; i < GROUP * C / 16; i++) cb4[i] = (r = r * 1103515245 + 12345) >> 16;
    for (int i = 0; i < C; i++) bias[i] = (int) ((r = r * 1103515245 + 12345) >> 16 & 4095) - 2048;
    mmrt_wload(rows, cb4, MMRT_W_CB4, C, 0, C / 16);
    for (int s = 0; s < SETS; s++) {
        const int8_t *in = x + s * BYTES;
        mmrt_dwconv_ref(in, T, C, dw, K, 1, K / 2, DW_SHIFT, 0, between, T);
        mmrt_conv1x1_ref(between, T, C, rows, bias, C, 1, PW_SHIFT, 0, want[BOTH] + s * BYTES, T);
        memcpy(want[DEPTHWISE] + s * BYTES, between, BYTES);
        mmrt_dwconv_ref(in, T, C, dw, K, 1, K / 2, DW_SHIFT, 1, want[RELU] + s * BYTES, T);
        mmrt_conv1x1_ref(in, T, C, rows, bias, C, 1, PW_SHIFT, 1, want[POINTWISE] + s * BYTES, T);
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
