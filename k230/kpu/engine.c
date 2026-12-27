// The recogniser of the boards on a PC, opened up for comparisons: what goes into the network, what every layer gives, and the text that our search makes of
// scores from somewhere else. kpu.py builds it with the stand-ins for ESP-IDF of tools/pc.py.
//
//   engine MODEL.mmrt thai-stt.lm FILE...
//     x.pcm    16 kHz, 16 bit:                writes x.feat  int8 [frames][80], what the network gets (steps of 2^-3), then goes on as with x.feat
//     x.feat   int8 [frames][80]:             writes x.scores int8 [n][513] (steps of 2^-1), with STEPS=1 also x.steps: for every layer, in the order in which
//                                             they run, int32 number, T, C and then int8 [T][C], what it gives
//     x.f32    float [n][513], any scores:    the texts only
//   One line for each: name, frames, checksum of the scores as on the boards (0 for f32), the text of the search, and the text without it: the likeliest piece
//   of every frame
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "beam.h"
#include "esp_heap_caps.h"
#include "mmrt.h"
#include "pieces.h"
#include "stt.h"

enum { MEL = 80, LONGEST = 1031 };                             // frames of 10 ms: 10.3 s, as on the boards
static FILE *scores, *steps;
static float last[(LONGEST / 8 + 1) * (PIECES + 1)];
static int ops;

static void *all(const char *f, size_t *n)
{
    FILE *h = fopen(f, "rb");
    if (!h) perror(f), exit(2);
    fseek(h, 0, SEEK_END), *n = ftell(h), rewind(h);
    void *p = heap_caps_aligned_alloc(64, *n + 1, 0);
    if (fread(p, 1, *n, h) != *n) exit(2);
    fclose(h);
    return p;
}

static FILE *beside(const char *f, const char *end)          // x.pcm -> x.feat
{
    char s[1024];
    snprintf(s, sizeof s, "%.*s%s", (int)(strrchr(f, '.') - f), f, end);
    FILE *h = fopen(s, "wb");
    if (!h) perror(s), exit(2);
    return h;
}

static void look(int i, const mmrt_op_t *op, const int8_t *y, int T, int C)
{
    (void)op;
    if (steps) fwrite((int[]){i, T, C}, sizeof(int), 3, steps), fwrite(y, C, T, steps);
    if (i != ops - 1) return;
    for (int t = 0; t < T; t++) {
        fwrite(y + t * C, 1, PIECES + 1, scores);
        for (int k = 0; k <= PIECES; k++) last[t * (PIECES + 1) + k] = y[t * C + k];
    }
}

static void likeliest(const float *y, int n)                 // as loudest() in stt.c: "nothing said" wins when scores are equal
{
    for (int i = 0, before = PIECES, b; i < n; i++, y += PIECES + 1, before = b) {
        b = PIECES;
        for (int k = 0; k < PIECES; k++) if (y[k] > y[b]) b = k;
        if (b != before && b != PIECES) printf("%s", PIECE[b]);
    }
    printf("\n");
}

static void features(const char *f, const int8_t *q, int T)
{
    static stt_out_t o;
    scores = beside(f, ".scores"), steps = getenv("STEPS") ? beside(f, ".steps") : NULL;
    if (T > LONGEST || stt_feat(q, T, &o)) fprintf(stderr, "%s: too long, or no memory\n", f), exit(3);
    fclose(scores);
    if (steps) fclose(steps);
    printf("%s\t%d\t%08x\t%s\t", f, T, o.crc, o.text), likeliest(last, o.frames);
}

static void text(const char *f, const lm_t *lm, const float *all, int n)
{
    uint16_t best[256];
    float p[PIECES + 1];
    const float *y = all;
    beam_t *b = beam_new(lm, PIECES, n, STT_WEIGHT, STT_BONUS, malloc);
    for (int i = 0; i < n; i++, y += PIECES + 1) {
        float top = y[0], sum = 0;                           // away from the largest one, so that no exponent runs over
        for (int k = 0; k <= PIECES; k++) if (y[k] > top) top = y[k];
        for (int k = 0; k <= PIECES; k++) sum += expf(y[k] - top);
        for (int k = 0; k <= PIECES; k++) p[k] = y[k] - top - logf(sum);
        beam_step(b, p);
    }
    const int k = beam_text(b, best, 256, NULL);
    printf("%s\t%d\t%08x\t", f, n, 0);
    for (int i = 0; i < k; i++) printf("%s", PIECE[best[i]]);
    printf("\t"), likeliest(all, n), free(b);
}

int main(int c, char **v)
{
    size_t n;
    lm_t lm;
    if (c < 4) return fprintf(stderr, "engine MODEL.mmrt thai-stt.lm FILE.pcm|.feat|.f32 ...\n"), 2;
    const void *m = all(v[1], &n);
    ops = ((const mmrt_header_t *)m)->n_ops, mmrt_trace = look;
    if (stt_open(m, n)) return fprintf(stderr, "%s: not a model for this version\n", v[1]), 1;
    m = all(v[2], &n);
    if (stt_lm(m, n) || lm_open(&lm, m, n)) return fprintf(stderr, "%s: not a language model for this version\n", v[2]), 1;
    for (int i = 3; i < c; i++) {
        const char *end = strrchr(v[i], '.');
        void *x = all(v[i], &n);
        if (end && !strcmp(end, ".pcm")) {
            int8_t *q;
            float ms;
            const int T = stt_mel(x, n / 2, &q, &ms);
            if (T < 0) return 3;
            FILE *h = beside(v[i], ".feat");
            fwrite(q, MEL, T, h), fclose(h);
            features(v[i], q, T), stt_free(q);
        } else if (end && !strcmp(end, ".feat")) {
            features(v[i], x, n / MEL);
        } else if (end && !strcmp(end, ".f32")) {
            text(v[i], &lm, x, n / sizeof(float) / (PIECES + 1));
        } else {
            return fprintf(stderr, "%s: .pcm, .feat or .f32\n", v[i]), 2;
        }
        free(x);
    }
}
