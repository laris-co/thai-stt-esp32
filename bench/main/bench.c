// The same recordings again and again through the recogniser of the finished boards, on a chip that has nothing else to do. One line for every run, for
// bench.py. Memory is taken in the order and the places of the finished app, and only as much of the fast one stays free as beside that app.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp_chip_info.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_private/esp_clk.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "mmrt.h"
#ifdef CONFIG_IDF_TARGET_ESP32S3
#include "mmrt_s3.h"
#ifndef KEEP
#define KEEP 74                                              // KB free beside the ES3C28P's app: the middle of 320 texts
#endif
#else
#ifndef KEEP
#define KEEP 168                                             // beside the P4-EYE's: the middle of 300 texts
#endif
#endif
#include "stt.h"

#ifndef RUNS
#define RUNS 7
#endif
#ifndef VOLTAGE
#define VOLTAGE 0                                            // steps more than ESP-IDF gives the core (S3; see mmrt_s3_voltage)
#endif
#define MOST (103 * 1600)                                    // 10.3 s, the longest that a board takes in one go
#define FREE(what) ((unsigned) (heap_caps_get_free_size(what) / 1024))

typedef struct { char name[16]; uint32_t samples, at; } clip_t;

static const void *map(const char *name, size_t *size)
{
    const esp_partition_t *p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, name);
    const void *m = NULL;
    esp_partition_mmap_handle_t h;
    if (!p || esp_partition_mmap(p, 0, p->size, ESP_PARTITION_MMAP_DATA, &m, &h) != ESP_OK) return NULL;
    *size = p->size;
    return m;
}

static void *copy(const char *name, size_t *size)            // a whole partition into PSRAM
{
    const esp_partition_t *p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, name);
    void *m = p ? heap_caps_aligned_alloc(64, p->size, MALLOC_CAP_SPIRAM) : NULL;
    if (!m || esp_partition_read(p, 0, m, p->size) != ESP_OK) return NULL;
    *size = p->size;
    return m;
}

#if WRITES
// A finished app writes its settings into the flash now and then. The chip stops both cores and their cache for that, wherever they are, also while the cache
// fetches something ahead. Here it happens all the time: 64 bytes, then the next ones, right away or a little later
static volatile unsigned s_writes, s_lost;
static void writes(void *unused)
{
    const esp_partition_t *p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_DATA_NVS, NULL);
    uint32_t r = 1, in[16], out[16];
    for (uint32_t at = 0;; at = (at + sizeof(in)) % p->size) {
        if (at % 4096 == 0) esp_partition_erase_range(p, at, 4096);
        for (int i = 0; i < 16; i++) in[i] = r = r * 1103515245 + 12345;
        esp_partition_write(p, at, in, sizeof(in));
        esp_partition_read(p, at, out, sizeof(out));
        s_writes++, s_lost += memcmp(in, out, sizeof(in)) != 0;
        if (r >> 16 & 1) vTaskDelay(1);
    }
}
#endif

#ifdef CONFIG_IDF_TARGET_ESP32S3
// The two halves of the weights in two blocks of the chip's memory, as thai_stt.cpp does it
static const uint8_t *weights;
static uint8_t *take(size_t align, size_t size) { return heap_caps_aligned_alloc(align, size, MALLOC_CAP_INTERNAL); }
static void *two_blocks(size_t n)
{
    uint8_t *p = take(16, n);
    const size_t further = (0x8000 - (uintptr_t) p) & 0xFFFF;
    if (p && further) {
        heap_caps_free(p);
        uint8_t *before = further > 2100 ? take(16, further + n) : NULL;
        if (before) before = heap_caps_realloc(before, further - 2048, MALLOC_CAP_INTERNAL);
        p = take(4096, n);
        heap_caps_free(before);
        if (!p) p = take(16, n);
    }
    weights = p;
    return p;
}
#endif

#ifdef STT_TIMES
extern uint32_t stt_times[512];
#endif

#if LENGTHS
// Not the benchmark: does a recording of any length give the scores that the plain C code gives on a computer? (bench.py lengths)
static void every_length(void)
{
    extern const uint32_t lengths[] asm("_binary_lengths_bin_start");                   // the first and the last number of frames, the features, the checksums
    const int first = lengths[0], last = lengths[1];
    const uint32_t *want = lengths + 2 + last * 20;
    static stt_out_t o;
    int8_t *q = heap_caps_aligned_alloc(64, last * 80, MALLOC_CAP_SPIRAM);
    if (!q) { printf("BENCH FAILED: no memory\n"); vTaskDelete(NULL); }
    memcpy(q, lengths + 2, last * 80);
    stt_lm("", 0);                                                                      // no search for the text
    for (int round = 1; round <= LENGTHS; round++) {
        int wrong = 0;
        for (int T = first; T <= last; T++) {
            const int bad = stt_feat(q, T, &o);
            if (bad || o.crc != want[T - first]) wrong++, printf("LENGTH %d frames: %08x, not %08x%s\n", T, (unsigned) o.crc, (unsigned) want[T - first], bad ? " FAILED" : "");
            vTaskDelay(1);
        }
        printf("LENGTHS round %d: %d of %d wrong\n", round, wrong, last - first + 1);
    }
}
#endif

static void bench(void *unused)
{
    size_t size = 0, lm_size = 0, clips_size = 0;
#ifdef CONFIG_IDF_TARGET_ESP32S3
    const void *lm = map("words", &lm_size);                  // stays in the flash there: PSRAM has no room for both
#else
    const void *lm = copy("words", &lm_size);
#endif
    const void *model = copy("model", &size);
    const uint32_t *clips = map("clips", &clips_size);
    if (!model || !lm || !clips || clips[0] != 0x50494C43) { printf("BENCH FAILED: model %p, words %p, clips %p\n", model, lm, clips); vTaskDelete(NULL); }
    const int n = clips[1];
    const clip_t *c = (const clip_t *) (clips + 2);
    int16_t *pcm = heap_caps_aligned_alloc(64, MOST * 2, MALLOC_CAP_SPIRAM);
    const int room = stt_room(MOST), e = stt_open(model, size), l = stt_lm(lm, lm_size);
    if (!pcm || room < 0 || e || l) { printf("BENCH FAILED: room %d, model %d, words %d\n", room, e, l); vTaskDelete(NULL); }
    esp_chip_info_t chip;
    esp_chip_info(&chip);
    printf("BENCH START %s v%d.%d %d MHz, flash %s, words %s, weights %s, free %u KB inside", CONFIG_IDF_TARGET, chip.revision / 100, chip.revision % 100, esp_clk_cpu_freq() / 1000000,
#if CONFIG_ESPTOOLPY_FLASHMODE_QIO
           "qio",
#else
           "dio",
#endif
#ifdef CONFIG_IDF_TARGET_ESP32S3
           "in flash", ((uintptr_t) weights & 0xFFFF) == 0x8000 ? "in two blocks" : "in one block",
#else
           "in PSRAM", "in PSRAM",
#endif
           FREE(MALLOC_CAP_INTERNAL));
    while (KEEP && heap_caps_get_free_size(MALLOC_CAP_INTERNAL) > KEEP * 1024 + 2048) {                 // take what other parts of an app would have
        const size_t much = heap_caps_get_free_size(MALLOC_CAP_INTERNAL) - KEEP * 1024, piece = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL);
        if (!heap_caps_malloc(much < piece ? much : piece / 2, MALLOC_CAP_INTERNAL)) break;
    }
    printf(", then %u KB (largest piece %u KB), %u KB PSRAM, %d clips, %d runs\n", FREE(MALLOC_CAP_INTERNAL), (unsigned) heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL) / 1024, FREE(MALLOC_CAP_SPIRAM), n, RUNS);
    heap_caps_monitor_local_minimum_free_size_start();                                  // from here on: what is taken for a moment at the start does not count
#if LENGTHS
    every_length();
#else
    static stt_out_t o;
    uint32_t *first = calloc(n, sizeof(*first));                                        // a checksum of every recording's first run
    int runs = 0, unlike = 0;                                                           // counted here as well: a line may get lost on its way to the computer
#if WRITES
    xTaskCreatePinnedToCore(writes, "writes", 3072, NULL, 5, NULL, 0);
#endif
    for (int run = -1; run < RUNS; run++) for (int i = 0; i < n; i++) {                 // run -1 warms up: the P4 unpacks its weights then
        memcpy(pcm, (const uint8_t *) clips + c[i].at, c[i].samples * 2);
        vTaskDelay(2);
        const int64_t t = esp_timer_get_time();
        stt_begin(), stt_hear(pcm, c[i].samples);                                       // what is ready when somebody stops speaking
        const int64_t u = esp_timer_get_time();
        const int bad = stt_pcm(pcm, c[i].samples, &o);
        const int64_t v = esp_timer_get_time();
        const uint32_t sum = esp_rom_crc32_le(o.crc, (const uint8_t *) o.text, strlen(o.text));
        if (run < 0) first[i] = sum;
        else runs++, unlike += bad || sum != first[i];
        if (run < 0) {
            if (!i) printf("FIRST %s %u ms\n", c[i].name, (unsigned) (v - u) / 1000);
            printf("TEXT %s %s\n", c[i].name, bad ? "FAILED" : o.text);
#ifdef STT_TIMES
            memset(stt_times, 0, sizeof(stt_times));
#endif
            continue;
        }
        printf("BENCH %s run %d samples %u ahead %u left %.1f net %.1f text %.1f all %.1f ms crc %08x words %08x%s\n", c[i].name, run, (unsigned) c[i].samples, (unsigned) (u - t) / 1000, o.mel_ms, o.net_ms,
               o.text_ms, (v - u) / 1000.0f, (unsigned) o.crc, (unsigned) esp_rom_crc32_le(0, (const uint8_t *) o.text, strlen(o.text)), bad ? " FAILED" : "");
#ifdef STT_TIMES
        printf("STEPS %s run %d", c[i].name, run);
        for (int k = 0; k < 512; k++) if (stt_times[k]) printf(" %d:%u", k, (unsigned) stt_times[k]), stt_times[k] = 0;
        printf("\n");
#endif
    }
    printf("BENCH %d runs, %d of them unlike the first of their recording\n", runs, unlike);
#if WRITES
    printf("BENCH %u times 64 bytes went into the flash meanwhile, %u of them came back wrong\n", s_writes, s_lost);
#endif
#endif
    printf("BENCH DONE, least free %u KB inside, %u KB PSRAM, stack left %u\n", (unsigned) heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL) / 1024,
           (unsigned) heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM) / 1024, (unsigned) uxTaskGetStackHighWaterMark(NULL));
    vTaskDelete(NULL);
}

void app_main(void)
{
#ifdef CONFIG_IDF_TARGET_ESP32S3
    mmrt_s3_set_buffer_provider(two_blocks, NULL);
    printf("BENCH core voltage %d steps up\n", VOLTAGE ? mmrt_s3_voltage(VOLTAGE) : 0);
    const int prio = 1;
#else
    const int prio = 2;
#endif
#if SOAK
    void soak_start(void);
    soak_start();
    return;
#endif
    xTaskCreatePinnedToCore(bench, "bench", 12 * 1024, NULL, prio, NULL, 1);            // the core and the rank that it has in the finished app
}
