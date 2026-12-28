#!/usr/bin/env python3
"""The last step of the sound features and the memory of long looks, before and now, on this PC. Counts and bytes, no times.

  ch14.py bytes            the five recordings of the benchmark: values, how many take the old formula, how many bytes differ in the end, and how many would without the old formula
  ch14.py many N           the same for N copies of each recording, each with a little other noise added
  ch14.py looks            the S3's memory: up to which length a look at the sound so far works, before and now
  ch14.py map SECONDS      what lies where at the moment when most is taken"""
import os, pathlib, re, struct, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), "tools"]
sys.dont_write_bytecode = True
REPO = os.environ.get("REPO", str(HERE.parent))        # the history
OLD, NEW = "43202d4", "62a88d2"                               # before: the state in which long looks failed; now: with both changes
FREE, SPARE = 376, 160                                        # KB of PSRAM free beside the finished app on the S3; KB that always stay for others (stt.c)


def tree(commit, to):
    p = subprocess.run(["git", "-C", REPO, "archive", commit, "components/thai_stt"], capture_output=True, check=True).stdout
    to.mkdir(parents=True)
    subprocess.run(["tar", "-x", "-C", str(to)], input=p, check=True)
    return to / "components/thai_stt"


def sub(s, a, b):
    assert s.count(a) == 1, (s.count(a), a)
    return s.replace(a, b)


BYTES = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "stt_core.h"
void stt_normalize(float *, const stt_sums_t *); void stt_fill_quant(const float *, int, int16_t *, int, int); size_t stt_scratch_floats(void);
long long seen_again, seen_out; int plain;
#define N 80
int main(int c, char **v) {     // sounds.bin exponent copies noise near.txt
    static int16_t x[200000], y[200000]; int32_t s; FILE *in = fopen(v[1], "rb"), *near = c > 5 ? fopen(v[5], "w") : 0; const int e = atoi(v[2]), copies = atoi(v[3]), loud = atoi(v[4]);
    srand(1);
    for (int k = 0; fread(&s, 4, 1, in) == 1; k++) {
        if (fread(x, 2, s, in) != (size_t) s) return 3;
        long long all = 0, differ = 0, without = 0, before = seen_again;
        double most = 0;
        for (int i = 0; i < copies; i++) {
            for (int j = 0; j < s; j++) { int a = x[j] + (loud ? rand() % (2 * loud + 1) - loud : 0); y[j] = a > 32767 ? 32767 : a < -32768 ? -32768 : a; }
            const int T = stt_num_frames(s);
            float *f = malloc(4 * T * N), *g = malloc(4 * T * N), *w = malloc(4 * stt_scratch_floats()); int16_t *q = malloc(2 * T * N); int8_t *a = malloc(T * N), *b = malloc(T * N);
            stt_sums_t u = {0};
            stt_frames(y, s, T, f, w, &u);
            memcpy(g, f, 4 * T * N), stt_normalize(g, &u), stt_fill_quant(g, T, q, T, e);
            plain = 0, stt_quantize(f, &u, e, a);
            const long long keep = seen_again;
            plain = 1, stt_quantize(f, &u, e, b), seen_again = keep;
            const float scale = ldexpf(1, -e);
            for (int t = 0; t < T; t++) for (int m = 0; m < N; m++) {
                const int j = t * N + m, old = q[j] > 127 ? 127 : q[j] < -128 ? -128 : q[j];
                all++, differ += a[j] != old, without += b[j] != old;
                const double mu = u.sum[m] / T, var = (u.sumsq[m] - u.sum[m] * mu) / (T - 1); const float mean = mu, std = (float) sqrt(var > 0 ? var : 0) + 1e-5f, by = 2048 * scale / std;
                const double one = (double) (g[j] * scale + 0.5f), two = ((f[j] - mean) * by + 1024.0f) / 2048.0, d = fabs(one - two), from = one - floor(one + .5);
                if (fabs(one) < 128 && d > most) most = d;
                const int z = (int) ((f[j] - mean) * by + 1026.0f);
                if (near && i == 0 && fabs(from) < 6 / 2048.) fprintf(near, "%d %d %d %.3f %.4f %d %d\n", k, t, m, from * 2048, (two - one) * 2048, !(z & 0x7FC), one > 0);
            }
            free(f), free(g), free(w), free(q), free(a), free(b);
        }
        printf("%d %lld %lld %lld %lld %.3g\n", k, all, seen_again - before, differ, without, most);
    }
}
"""


def quantize(copies=1, noise=0, near=False):
    """[(recording, values, by the old formula, bytes that differ, bytes that would differ without the old formula, widest distance of both ways in steps of a byte)], and what lies beside a border"""
    import ch13
    x = ch13.sounds()
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        old, new = tree(OLD, d / "old"), tree(NEW, d / "new")
        o, n = (old / "stt_core.c").read_text(), (new / "stt_core.c").read_text()
        a = o.index("void stt_normalize(")                      # the old step: two functions, and the loop of stt.c that cuts to a byte (done in BYTES)
        o = o[a:o.index("\n}\n", o.index("void stt_fill_quant(")) + 3]
        n = sub(n, "            if (!(b & 0x7FC) || (unsigned)(c + 128) > 255) *a++ = m;", "            if (plain) { const float v = floorf(((feats[m] - mean[m]) * k[m] + 1024.0f) / 2048); q[m] = v > 127 ? 127 : v < -128 ? -128 : (int) v; } else\n            if (!(b & 0x7FC) || (unsigned)(c + 128) > 255) *a++ = m, seen_again++;")
        n = sub(n, "void stt_quantize(", "extern long long seen_again; extern int plain;\nvoid stt_quantize(")
        (d / "new.c").write_text(n), (d / "main.c").write_text(BYTES)
        (d / "old.c").write_text('#include <math.h>\n#include <string.h>\n#include "stt_core.h"\n#define MEL_N 80\n#define STT_FILL_GAP 16\n' + o)
        (d / "sounds.bin").write_bytes(b"".join(struct.pack("<i", len(v) // 2) + v for v in x.values()))
        subprocess.run(["cc", "-w", "-O2", "-I", str(new), "-o", str(d / "q"), str(d / "main.c"), str(d / "new.c"), str(d / "old.c"), "-lm"], check=True)
        e = exponent()
        said = subprocess.run([str(d / "q"), str(d / "sounds.bin"), str(e), str(copies), str(noise)] + ([str(d / "near.txt")] if near else []), capture_output=True, text=True, check=True).stdout
        rows = [(k, *map(int, l.split()[1:5]), float(l.split()[5])) for k, l in zip(x, said.strip().split("\n"))]
        return (rows, [tuple(map(float, l.split())) for l in (d / "near.txt").read_text().split("\n") if l]) if near else rows


LOOKS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
// a heap with as much memory as the chip has left: 0 = the fast memory inside, 1 = PSRAM
static struct { void *p; size_t n; int far; } block[256];
static int blocks; static size_t used[2], limit[2] = {(size_t) 1 << 40, (size_t) 1 << 40};
size_t heap_caps_get_free_size(int c) { const int k = c & 2 ? 1 : 0; return limit[k] - used[k]; }
void *heap_caps_aligned_alloc(size_t a, size_t n, int c)
{
    const int k = c & 2 ? 1 : 0; void *p = NULL;
    if (used[k] + n > limit[k]) return NULL;
    if (blocks == 256 || posix_memalign(&p, a, n)) abort();
    block[blocks].p = p, block[blocks].n = n, block[blocks++].far = k, used[k] += n;
    return p;
}
void *heap_caps_malloc(size_t n, int c) { return heap_caps_aligned_alloc(16, n, c); }
void heap_caps_free(void *p) { if (p) for (int i = 0; ; i++) if (block[i].p == p) { used[block[i].far] -= block[i].n, block[i] = block[--blocks], free(p); return; } }
static void seen(size_t n, int ok);
#define CONFIG_IDF_TARGET_ESP32S3 1
#include STT_C
static size_t most; static int show; static struct { size_t at, n; int out; } best[64]; static int bests; static size_t wanted;
static void seen(size_t n, int ok)                             // after every request for PSRAM: is that the most so far?
{
    size_t sum = 0;
    for (int i = 0; i < A.k; i++) sum += A.b[i].n;
    for (int i = 0; i < blocks; i++) if (block[i].far && block[i].p != A.mem) sum += block[i].n;
    if (!ok) { wanted = n; }
    if (sum <= most && ok) return;
    most = sum, bests = 0;
    for (int i = 0; i < A.k; i++) best[bests].at = A.b[i].at, best[bests].n = A.b[i].n, best[bests++].out = 0;
    for (int i = 0; i < blocks; i++) if (block[i].far && block[i].p != A.mem) best[bests].at = 0, best[bests].n = block[i].n, best[bests++].out = 1;
}
// the S3's vector loops, here without any work: only the memory counts
int mmrt_s3_stage = 1, mmrt_s3_cores = 2, mmrt_s3_fuse = 1;
int mmrt_s3_init(void) { return 0; }
void mmrt_s3_cb4_group(int8_t *d, const uint8_t *s, int C) { memset(d, 0, 16 * C); }
void mmrt_s3_conv1x1(const int8_t *x, int T_in, int C, const int8_t *w, int wfmt, const int32_t *bias, int N, int stride, int shift, int relu, int8_t *y, int T_out) { memset(y, 0, (size_t) T_out * N); }
void mmrt_s3_dwconv(const int8_t *x, int T_in, int C, const int8_t *w, int K, int stride, int pad, int shift, int relu, int8_t *y, int T_out) { memset(y, 0, (size_t) T_out * C); }
void mmrt_s3_dwconv2d(const int8_t *x, int H, int W, int C, const int8_t *w, int K, int stride, int pad, int shift, int relu, int8_t *y, int Ho, int Wo) {}
void mmrt_s3_tail(const int8_t *a, const int8_t *s, const int8_t *r, int T, int C, int shift, int relu, int8_t *y) { memset(y, 0, (size_t) T * C); }
void mmrt_s3_mean(const int8_t *x, int T, int C, int e_in, int e_out, int8_t *y) { memset(y, 0, C); }
#ifdef BEFORE
int mmrt_s3_stream_max_T = 0;
int mmrt_s3_stream_begin(const mmrt_s3_stream_op_t *ops, int n, int T) { return 0; }
void mmrt_s3_stream_end(void) {}
int mmrt_s3_dw_pw(const int8_t *x, int T_in, int C, const int8_t *dw_w, int K, int stride, int pad, int dw_shift, int dw_relu, const int8_t *pw_w, int pw_wfmt, const int32_t *bias, int N, int pw_shift, int pw_relu, int8_t *y, int T)
{
    if (C > 256 || (size_t) (N / 16 - N / 32) * C * 16 > 32768 || K < 3) return 0;       // as mmrt_s3.c declines
    return memset(y, 0, (size_t) T * N), 1;
}
#else
int mmrt_s3_voltage(int steps) { return 0; }
void mmrt_s3_ahead(const void *w, size_t n) {}
void mmrt_s3_mean_of_sums(int T, int C, int e_in, int e_out, int8_t *y) { memset(y, 0, C); }
int mmrt_s3_pw_tail(const int8_t *x, int C, int stride, const int8_t *w, int wfmt, const int32_t *bias, int N, int shift, int relu, const int8_t *a, const int8_t *s, int s_shift, int T, int8_t *y) { return N > 256 || C > 256 ? 0 : (memset(y, 0, (size_t) T * N), 1); }
int mmrt_s3_dw_pw(const int8_t *x, int gap_x, int T_in, int C, const int8_t *dw_w, int K, int stride, int pad, int dw_shift, int dw_relu, const int8_t *pw_w, int pw_wfmt, const int32_t *bias, int N, int pw_shift, int pw_relu, int8_t *y, int gap_y, int T, int sums)
{
    if (C > 256 || (size_t) (N / 16 - N / 32) * C * 16 > 32768 || K < 3 || (sums && N > 256)) return 0;               // as mmrt_s3.c declines
    const int h = T / 2;
    memset(y - (size_t) gap_y * N, 0, (size_t) h * N), memset(y + (size_t) (h + gap_y) * N, 0, (size_t) (T - h) * N);
    return 1;
}
#endif
static void *all(const char *f, size_t *n) { FILE *h = fopen(f, "rb"); if (!h) exit(2); fseek(h, 0, SEEK_END), *n = ftell(h), rewind(h); void *p; if (posix_memalign(&p, 64, *n + 64) || fread(p, 1, *n, h) != *n) exit(2); fclose(h); return p; }
int main(int c, char **v)                                      // MODEL free KB outside of the block, from, to, step in ms, end(0/1)
{
    enum { MOST = 164800 }; size_t n; static int16_t x[MOST]; static stt_out_t o;
    void *m = all(v[1], &n);
    if (stt_open(m, n) || stt_room(MOST) < 0) return 3;
    printf("ROOM %zu\n", A.size);
    limit[1] = used[1] + atol(v[2]) * 1024, limit[0] = 73 * 1024;
    for (int i = 0; i < MOST; i++) x[i] = rand() % 2000 - 1000;
    for (int ms = atoi(v[3]); ms <= atoi(v[4]); ms += atoi(v[5])) {
        const int s = ms * 16;
        most = 0, wanted = 0;
        int e;
        if (atoi(v[6])) stt_begin(), stt_hear(x, s), most = 0, e = stt_pcm(x, s, &o);
        else stt_begin(), stt_hear(x, s), most = 0, e = stt_so_far(x, s, &o, NULL), stt_pcm(x, 3200, &o);
        printf("L %d %d %zu %zu", ms, e, most, wanted);
        for (int i = 0; i < bests; i++) printf(" %c%zu+%zu", best[i].out ? 'o' : 'r', best[i].at, best[i].n);
        printf("\n");
    }
    return 0;
}
"""


def looks(new, free=None, first=200, last=10300, step=10, end=0):
    """(bytes of the block, [(ms, works, most bytes in use, bytes that were not to be had, [(where, at, bytes)])]) for a look at the first so many ms of sound (end=1: for the end of the recording)"""
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        t = tree(NEW if new else OLD, d / "t")
        import pc
        inc = pc.stand_ins(str(d))
        (d / "esp_heap_caps.h").write_text("#pragma once\n#include <stddef.h>\n#include <stdlib.h>\nenum { MALLOC_CAP_INTERNAL = 1, MALLOC_CAP_SPIRAM = 2, MALLOC_CAP_DMA = 4, MALLOC_CAP_DEFAULT = 8 };\n#define heap_caps_calloc_prefer(n, each, ...) calloc(n, each)      // lists of a few KB, not counted here\nvoid *heap_caps_aligned_alloc(size_t, size_t, int); void *heap_caps_malloc(size_t, int); void heap_caps_free(void *); size_t heap_caps_get_free_size(int);\n")
        s = (t / "stt.c").read_text()
        s = sub(s, "static void *far_get(size_t n)\n{", "static void *far_get_(size_t n)\n{")
        s = sub(s, "static void put(void *p)\n{", "static void *far_get(size_t n) { void *p = far_get_(n); seen(n, p != NULL); return p; }\nstatic void put(void *p)\n{")
        (d / "stt_seen.c").write_text(s), (d / "looks.c").write_text(LOOKS)
        subprocess.run(["cc", "-w", "-O2", "-DMMRT_S3", *([] if new else ["-DBEFORE"]), f'-DSTT_C="{d}/stt_seen.c"', "-I", str(d), "-I", str(t), "-I", str(t / "mmrt"), "-o", str(d / "looks"), str(d / "looks.c"),
                        *[str(t / f) for f in ("stt_core.c", "beam.c", "mmrt/mmrt.c", "mmrt/mmrt_ref.c")], "-lm"], check=True)
        said = subprocess.run([str(d / "looks"), "model/thai-stt.mmrt", str(FREE if free is None else free), str(first), str(last), str(step), str(end)], capture_output=True, text=True, check=True).stdout.split("\n")
    rows = []
    for l in said[1:]:
        if l.startswith("L "):
            ms, e, most, wanted, *b = l.split()[1:]
            rows.append((int(ms), e == "0", int(most), int(wanted), [(x[0], *map(int, x[1:].split("+"))) for x in b]))
    return int(said[0].split()[1]), rows


def exponent():
    """steps of the network's input: 2^exponent of a standard deviation"""
    d = open("model/thai-stt.mmrt", "rb").read()
    head = struct.unpack_from("<11I", d)
    return struct.unpack_from("<b", d, head[6] + 4 * head[4] + 2)[0]


def main():
    what, args = (sys.argv + [""])[1], sys.argv[2:]
    if what in ("bytes", "many"):
        copies = int(args[0]) if args else 1
        rows = quantize(copies, 20 if copies > 1 else 0)
        if copies > 1:
            print(f"every recording {copies:,} times, each time with a little other noise added")
        print(f"{'':14}{'values':>12}{'old formula decides':>22}{'bytes unlike before':>22}{'without the old formula':>26}")
        rows.append(("all five", *(sum(r[i] for r in rows) for i in range(1, 5)), max(r[5] for r in rows)))
        for name, n, again, differ, without, most in rows:
            print(f"{name:14}{n:12,}{again:13,} = {100 * again / n:.2f} %{differ:22}{without:26}")
        print(f"the two ways are never further apart than 1/{1 / rows[-1][5]:,.0f} of a step of the byte")
    elif what == "looks":
        print("a look at the first 0.2 to 10.3 s of sound, all 1,011 lengths, S3")
        print(f"{'':8}{'block taken at the start':>26}{'free outside of it':>21}{'looks that work':>18}{'longest':>10}")
        for name, new, free in (("before", 0, FREE), ("now", 1, FREE), ("now", 1, 0)):
            room, r = looks(new, free)
            ok = [ms for ms, works, *_ in r if works]
            print(f"{name:8}{room:20,} bytes{free:18} KB{len(ok):10,} of {len(r):,}{max(ok) / 1000:8.2f} s")
    elif what == "map":
        for name, new, end in (("before, a look", 0, 0), ("before, the end", 0, 1), ("now, a look", 1, 0), ("now, the end", 1, 1)):
            for free in (FREE, 9999):
                ms = int(float(args[0]) * 1000)
                room, r = looks(new, free, ms, ms, 10, end)
                print(name, "block", room, "free outside", free, *r)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
