// The recogniser of the ESP32 boards as a program for Linux: for the big processor of a K230 (riscv64), and for others. The engine in ../components/thai_stt is
// the same, not a copy. README.md says how to build it, and how to run it without a board.
//
//   thai-stt [-t | -i | -c] [-f FOLDER] MODEL LM sound ...
//
// sound: a WAV file with 16 kHz, mono, 16 bit, or bare samples of that kind (/dev/stdin, too), at most 10.3 s as on the boards. Or NAME.features, from -f.
// Prints the length of every sound, a checksum of the network's scores, which is the one that the boards give, and the text.
//   -t   milliseconds of every part, by the clock of this machine. In QEMU that is the PC's clock: it says nothing about any board
//   -i   instructions of every part. Only QEMU with count.so can tell them
//   -c   a checksum of the sound features and one of every layer's output: of two processors that do not agree, the first line that differs says where
//   -f   writes what goes into the network to FOLDER/NAME.features: 80 signed bytes for every 10 ms
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "mmrt.h"
#include "stt.h"

#define RATE 16000
#define MOST (103 * 1600)                                      // samples
#define BANDS 80
#define COUNT 0x4b323330                                       // a system call that Linux does not have. count.so answers it

static int how;                                                // 't', 'i', 'c' or nothing

int64_t esp_timer_get_time(void)                               // stt.c asks at the borders of its parts, takes the answer for microseconds and makes ms of it
{
    struct timespec t;
    if (how == 'i') return syscall(COUNT);
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000000ll + t.tv_nsec / 1000;
}

// as mmrt_kind_t. 0: the layers for a single frame, between the mean over a whole sound and the scale (squeeze-excite)
static const char *const KINDS[] = {"one frame", "depthwise", "1x1", "mean", "table", "scale", "add", "depthwise 2-D", "patches"};
static int64_t took[9], before;

static void layer(int i, const mmrt_op_t *op, const int8_t *y, int T, int C)            // the engine has done one more step of the network
{
    took[T == 1 && op->kind != MMRT_MEAN ? 0 : op->kind] += esp_timer_get_time() - before;
    if (how == 'c') printf("  layer %3d %-9s %4d x %3d %08x\n", i, KINDS[op->kind], T, C, (unsigned)esp_rom_crc32_le(0, (const uint8_t *)y, T * C));
    before = esp_timer_get_time();
}

static const void *map(const char *file, size_t *n)            // read at once, not when the first sound needs it
{
    struct stat s;
    const int f = open(file, O_RDONLY);
    if (f < 0 || fstat(f, &s)) perror(file), exit(2);
    const void *p = mmap(NULL, *n = s.st_size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, f, 0);
    if (p == MAP_FAILED) perror(file), exit(2);
    return close(f), p;
}

static uint32_t le(const uint8_t *p, int n) { uint32_t v = 0; while (n--) v = v << 8 | p[n]; return v; }

static uint8_t *samples(uint8_t *b, size_t *n)                 // where they are in a file of n bytes, and how many bytes; NULL: another kind of WAV file
{
    if (*n < 12 || memcmp(b, "RIFF", 4)) return b;
    int good = 0;
    for (size_t at = 12, size; at + 8 <= *n; at += 8 + size + (size & 1)) {
        size = le(b + at + 4, 4);
        const uint8_t *in = b + at + 8;
        if (!memcmp(b + at, "fmt ", 4) && at + 24 <= *n) good = le(in, 2) == 1 && le(in + 2, 2) == 1 && le(in + 4, 4) == RATE && le(in + 14, 2) == 16;
        if (memcmp(b + at, "data", 4)) continue;
        *n = size < *n - at - 8 ? size : *n - at - 8;          // a recorder that writes into a pipe does not know the size yet, and says a huge one
        return good ? b + at + 8 : NULL;
    }
    return NULL;
}

static int hear(const char *file, const char *folder)
{
    static uint8_t b[2 * MOST + 65536] __attribute__((aligned(64)));                    // room for what else may stand in a WAV file
    static stt_out_t o;
    size_t n;
    FILE *f = fopen(file, "rb");
    if (!f) return perror(file), 1;
    n = fread(b, 1, sizeof(b), f), fclose(f);
    const char *name = strrchr(file, '/') ? strrchr(file, '/') + 1 : file, *dot = strrchr(name, '.');
    const int len = dot ? (int)(dot - name) : (int)strlen(name), ready = dot && !strcmp(dot, ".features");
    int8_t *q = (int8_t *)b;
    const uint8_t *x = ready ? b : samples(b, &n);
    if (!x) return fprintf(stderr, "%s: must be 16 kHz, mono, 16 bit\n", file), 1;
    if (n > (ready ? (MOST / 160 + 1) * BANDS : 2 * MOST)) return fprintf(stderr, "%s: longer than %.1f s\n", file, MOST / (float)RATE), 1;
    const float seconds = ready ? n / BANDS / 100.0f : n / 2 / (float)RATE;
    memset(took, 0, sizeof(took)), o.mel_ms = 0;
    const int T = ready ? (int)(n / BANDS) : stt_mel((const int16_t *)x, n / 2, &q, &o.mel_ms);
    if (T < 1) return fprintf(stderr, "%s: no memory, or nothing in it\n", file), 1;
    if (how == 'c') printf("%s\n  features            %4d x  %d %08x\n", name, T, BANDS, (unsigned)esp_rom_crc32_le(0, (const uint8_t *)q, T * BANDS));
    if (folder) {
        char to[4096];
        snprintf(to, sizeof(to), "%s/%.*s.features", folder, len, name);
        if (!(f = fopen(to, "wb")) || fwrite(q, BANDS, T, f) != (size_t)T || fclose(f)) return perror(to), 1;
    }
    before = esp_timer_get_time();
    const int e = stt_feat(q, T, &o);
    if (!ready) stt_free(q);
    if (e) return fprintf(stderr, "%s: no memory\n", file), 1;
    printf("%s %.1f s %08x %s\n", name, seconds, (unsigned)o.crc, o.text);
    if (how != 't' && how != 'i') return 0;
    const float by = how == 't' ? 1 : 1000;                    // from thousands of instructions to millions
    printf("  %s: features %.1f, network %.1f, search %.1f, all %.1f\n  the network:", how == 't' ? "milliseconds" : "million instructions",
           o.mel_ms / by, o.net_ms / by, o.text_ms / by, (o.mel_ms + o.net_ms + o.text_ms) / by);
    for (int k = 1; k < 10; k++) if (took[k % 9]) printf(" %s %.1f", KINDS[k % 9], took[k % 9] / 1000.0 / by);
    return printf("\n"), 0;
}

int main(int c, char **v)
{
    const char *folder = NULL;
    size_t n;
    int bad = 0;
    for (int o; (o = getopt(c, v, "ticf:")) != -1;) {
        if (o == '?') return 2;
        if (o == 'f') folder = optarg; else how = o;
    }
    if (c - optind < 3) return fprintf(stderr, "thai-stt [-t | -i | -c] [-f FOLDER] MODEL LM sound ...\n"), 2;
    if (how == 'i' && esp_timer_get_time() < 0) return fprintf(stderr, "-i: nobody counts instructions here. QEMU does, with count.so\n"), 2;
    const char *model = v[optind], *words = v[optind + 1];
    const void *p = map(model, &n);
    if (stt_open(p, n)) return fprintf(stderr, "%s: not a model for this version\n", model), 2;
    p = map(words, &n);
    if (stt_lm(p, n)) return fprintf(stderr, "%s: not a language model for this version\n", words), 2;
    if (how) mmrt_trace = layer;
    for (int i = optind + 2; i < c; i++) bad |= hear(v[i], folder);
    return bad;
}
