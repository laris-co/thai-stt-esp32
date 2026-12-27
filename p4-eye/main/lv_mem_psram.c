// LVGL's memory (CONFIG_LV_USE_CUSTOM_MALLOC): from PSRAM. The pictures of the Thai letters need several times the 64 KB that LVGL otherwise keeps for
// itself in the fast RAM, and the recogniser wants that RAM. The buffers that go to the display are not taken here but by its driver.
#include "esp_heap_caps.h"
#include "lvgl.h"

void lv_mem_init(void) {}
void lv_mem_deinit(void) {}
lv_mem_pool_t lv_mem_add_pool(void *mem, size_t bytes) { return NULL; }
void lv_mem_remove_pool(lv_mem_pool_t pool) {}
void *lv_malloc_core(size_t size) { return heap_caps_malloc_prefer(size, 2, MALLOC_CAP_SPIRAM, MALLOC_CAP_DEFAULT); }
void *lv_realloc_core(void *p, size_t size) { return heap_caps_realloc_prefer(p, size, 2, MALLOC_CAP_SPIRAM, MALLOC_CAP_DEFAULT); }
void lv_free_core(void *p) { heap_caps_free(p); }
void lv_mem_monitor_core(lv_mem_monitor_t *m) {}
lv_result_t lv_mem_test_core(void) { return LV_RESULT_OK; }
