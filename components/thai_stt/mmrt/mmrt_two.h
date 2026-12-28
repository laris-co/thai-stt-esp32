// The second core, for the kernels of both chips: a task on core 0 that does one half of the work while the caller does the other one.
//
// To fall asleep and be woken up takes a core some 10 us, and a run has a hundred layers. But the next layer comes within some 30 us, and the two halves of
// one end within a few of each other. So whoever waits looks out for a while, and only then falls asleep.
#pragma once
#include "esp_cpu.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "sdkconfig.h"

// the helper's priority: near the top, unless speech is to yield to the VM (a screen board: CONFIG_BABYTALK_YIELD -- the AtomVM schedulers' priority, taking
// turns with them)
#ifdef CONFIG_BABYTALK_YIELD
#define MMRT_HELPER_PRIORITY 1
#else
#define MMRT_HELPER_PRIORITY (configMAX_PRIORITIES - 2)
#endif
#define MMRT_LOOK_OUT (50 * CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ)  // cycles: 50 us

// One core tells the other one something, once, and that one waits for it, once
typedef struct {
    uint32_t state;          // 0: not yet, 1: not yet, and the other one sleeps, 2: told
    SemaphoreHandle_t bell;
} mmrt_word_t;

static inline void tell(mmrt_word_t *w)
{
    if (__atomic_exchange_n(&w->state, 2, __ATOMIC_ACQ_REL) == 1) xSemaphoreGive(w->bell);
}

static inline void await(mmrt_word_t *w)
{
    const uint32_t since = esp_cpu_get_cycle_count();
    while (__atomic_load_n(&w->state, __ATOMIC_ACQUIRE) != 2) {
        uint32_t not_yet = 0;
        if (esp_cpu_get_cycle_count() - since > MMRT_LOOK_OUT && __atomic_compare_exchange_n(&w->state, &not_yet, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            xSemaphoreTake(w->bell, portMAX_DELAY);
    }
    __atomic_store_n(&w->state, 0, __ATOMIC_RELEASE);
}

static struct {
    mmrt_word_t go, done, half[2];   // half: for what else the two have to tell each other (mmrt_s3.c)
    void (*fn)(void *arg, int part);
    void *arg;
    int there;
} s_two;

static void helper(void *unused)
{
    (void)unused;
    for (;;) {
        await(&s_two.go);
        s_two.fn(s_two.arg, 0);
        tell(&s_two.done);
    }
}

// 0: no memory for it. Then the caller's core does it all, and the next layer tries again
static int helper_there(void)
{
    if (s_two.there) return 1;
    mmrt_word_t *const all[] = {&s_two.go, &s_two.done, &s_two.half[0], &s_two.half[1]};
    int ok = 1;
    for (int i = 0; i < 4; i++) ok &= (all[i]->bell = xSemaphoreCreateBinary()) != NULL;
    if (ok && xTaskCreatePinnedToCore(helper, "mmrt_w0", 4096, NULL, MMRT_HELPER_PRIORITY, NULL, 0) == pdPASS) return s_two.there = 1;
    for (int i = 0; i < 4; i++) {
        if (all[i]->bell) vSemaphoreDelete(all[i]->bell);
        all[i]->bell = NULL;
    }
    return 0;
}

// fn(arg, 0) on core 0 and fn(arg, 1) here, at the same time
static void together(void (*fn)(void *arg, int part), void *arg)
{
    s_two.fn = fn;
    s_two.arg = arg;
    tell(&s_two.go);
    fn(arg, 1);
    await(&s_two.done);
}
