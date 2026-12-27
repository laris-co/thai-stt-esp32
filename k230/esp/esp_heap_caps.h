// What the engine asks ESP-IDF for, answered for Linux: here all memory is of one kind, and there is enough.
#pragma once
#include <stdlib.h>
enum { MALLOC_CAP_INTERNAL = 1, MALLOC_CAP_SPIRAM = 2 };
static inline void *heap_caps_aligned_alloc(size_t a, size_t n, int c) { (void)a, (void)c; return aligned_alloc(64, (n + 63) & ~(size_t)63); }
static inline void *heap_caps_malloc(size_t n, int c) { (void)c; return malloc(n); }
static inline void heap_caps_free(void *p) { free(p); }
static inline size_t heap_caps_get_free_size(int c) { (void)c; return 1u << 30; }
