#pragma GCC optimize("O2")     // ESPHome builds for size
#include "stt.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "beam.h"
#include "esp_heap_caps.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "mmrt.h"
#ifdef CONFIG_IDF_TARGET_ESP32S3
#include "mmrt_s3.h"
#endif
#include "pieces.h"        // PIECE[]: what each output adds to the text (made by tables.py)
#include "stt_core.h"

#define MEL 80
static mmrt_model_t M;
static lm_t L;

#ifdef CONFIG_IDF_TARGET_ESP32P4
#define NEAR (MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA)   // without the P4's low-power RAM, which its vector unit cannot read
#define NEAR_MAX (96 * 1024)
#else
#define NEAR MALLOC_CAP_INTERNAL
#define NEAR_MAX (34 * 1024)   // 10.5 s of sound are 132 frames in the last layers, 256 bytes each
#endif

// One block of PSRAM for all the big buffers, taken at the start (stt_room). The first layers need more than half a megabyte at the same time, and a heap
// that others use as well may have no such holes any more when somebody speaks.
static struct { uint8_t *mem; size_t size; int k, frames; struct { size_t at, n; } b[24]; } A;

static void *room_get(size_t n)                        // the first gap that is wide enough
{
    size_t at = 0;
    int i = 0;
    n = (n + 15) & ~(size_t)15;
    while (i < A.k && A.b[i].at - at < n) at = A.b[i].at + A.b[i].n, i++;
    if (A.k == 24 || at + n > A.size) return NULL;
    memmove(A.b + i + 1, A.b + i, (A.k++ - i) * sizeof(A.b[0]));
    A.b[i].at = at, A.b[i].n = n;
    return A.mem + at;
}

#define SPARE (160 * 1024)                             // others live in the PSRAM too: the screen needs a little all the time, a picture of it 153 KB

static void *far_get(size_t n)
{
    void *p = A.mem ? room_get(n ? n : 1) : NULL;
    if (p || (A.mem && heap_caps_get_free_size(MALLOC_CAP_SPIRAM) < n + SPARE)) return p;
    return heap_caps_aligned_alloc(16, n ? n : 1, MALLOC_CAP_SPIRAM);
}

static void put(void *p)
{
    for (int i = 0; i < A.k; i++) if (A.mem + A.b[i].at == p) {
        memmove(A.b + i, A.b + i + 1, (--A.k - i) * sizeof(A.b[0]));
        return;
    }
    heap_caps_free(p);
}
void stt_free(void *p) { put(p); }

int stt_room(int samples)
{
    // The sound features, as bytes and as floats. Then the most that the network has at a time, in its second block: what goes into the block, what its layers
    // work on, and half as much for its result; each with a few frames of room at both ends (mmrt.c)
    const size_t T = stt_num_frames(samples), n = T * MEL * 5 + (T + 16) * 256 * 5 / 2 + 8 * 1024;
    if (!A.mem && (A.mem = heap_caps_aligned_alloc(16, n, MALLOC_CAP_SPIRAM))) A.size = n, A.frames = T;
    return A.mem ? (int)A.size : -1;
}

static int (*over)(void);                              // set while stt_so_far() runs: is its text still wanted?

static void *get(size_t n)                             // small layers in the fast memory while 40 KB stay free there
{
    if (over && over()) return NULL;                   // the engine takes that for "no memory", frees what it has and ends
    void *p = n && n <= NEAR_MAX && heap_caps_get_free_size(NEAR) > n + 40 * 1024 ? heap_caps_aligned_alloc(16, n, NEAR) : NULL;
    return p ? p : far_get(n);
}

int stt_open(const void *model, size_t size)
{
    int e = mmrt_open(&M, model, size);
#ifdef CONFIG_IDF_TARGET_ESP32S3
    if (!e) e = mmrt_s3_init();
#endif
    if (!e && M.hdr->out_valid != PIECES + 1) e = 1;   // made for other pieces
    if (e && M.hdr) mmrt_close(&M, put);
    return e;
}

int stt_lm(const void *file, size_t size)
{
    int e = lm_open(&L, file, size);
    if (e) L.file = NULL;
    return e;
}

static size_t say(stt_out_t *o, size_t len, int piece)
{
    const size_t l = strlen(PIECE[piece]);
    if (len + l >= sizeof(o->text)) return len;
    memcpy(o->text + len, PIECE[piece], l + 1);
    return len + l;
}

// the likeliest piece of every frame; "nothing said" wins when scores are equal
static void loudest(const int8_t *y, int C, int n, stt_out_t *o)
{
    size_t len = 0;
    int over = 0;
    for (int i = 0, last = PIECES; i < n; i++, y += C) {
        int b = PIECES;
        for (int k = 0; k < PIECES; k++) if (y[k] > y[b]) b = k;
        if (b != last && b != PIECES) len = say(o, len, b);
        last = b, over += y[b] - y[PIECES];
    }
    o->sure = ldexpf(over, M.tensors[M.hdr->output].exp);                 // the loudest way through the scores against that of silence
}

// from where to where somebody speaks, and the longest rest between two pieces of words in the later part: there a long recording may be cut in two
static void rests(const int8_t *y, int C, int n, stt_out_t *o)
{
    o->first = o->said = o->rest = o->rest_at = 0;
    for (int i = 0; i < n; i++) {
        const int8_t *f = y + i * C;
        int k = 0;
        while (k < PIECES && f[k] <= f[PIECES]) k++;
        if (k == PIECES) continue;
        if (!o->said) o->first = i;
        if (o->said && i > n / 2 && i - o->said >= o->rest) o->rest = i - o->said, o->rest_at = o->said;
        o->said = i + 1;
    }
}

// the best text for the language model and the scores together
static int search(beam_in_t *in, stt_out_t *o)
{
    static uint16_t best[256];
    const int k = beam_run(&L, in, STT_WEIGHT, STT_BONUS, best, 256, get, put, &o->sure);
    size_t len = 0;
    for (int i = 0; i < k; i++) len = say(o, len, best[i]);
    return k;
}

#ifdef STT_TIMES                                        // for tests on a board: how long every step of the network takes, all sounds together
uint32_t stt_times[512];                                // us; what the engine does in one go stands at its last step
static int64_t before;
static void step(int i, const mmrt_op_t *op, const int8_t *y, int T, int C)
{
    const int64_t now = esp_timer_get_time();
    stt_times[i & 511] += now - before, before = now;
}
#endif

typedef struct { const int8_t *y; int C, n, found; stt_out_t *o; beam_in_t in; } last_t;

static void last(void *arg, int from, int to)          // 0: what the scores say by themselves, 1: the search. One core for each
{
    last_t *l = arg;
    for (int i = from; i < to; i++) {
        if (i) l->found = l->in.frame && search(&l->in, l->o) >= 0;
        else {
            if (l->in.frame) beam_hear(&l->in);
            rests(l->y, l->C, l->n, l->o);
            uint32_t crc = 0;
            for (int k = 0; k < l->n; k++) crc = esp_rom_crc32_le(crc, (const uint8_t *)l->y + k * l->C, PIECES + 1);
            l->o->crc = crc;
        }
    }
}

int stt_feat(const int8_t *q, int T, stt_out_t *o)
{
    if ((uintptr_t)q & 15) {                           // the vector unit drops the low 4 bits of an address without a word
        int8_t *a = far_get(T * MEL);
        if (!a) return -3;
        memcpy(a, q, T * MEL);
        int e = stt_feat(a, T, o);
        put(a);
        return e;
    }
    int64_t t = esp_timer_get_time();
    int n = 0;
#ifdef STT_TIMES
    before = t, mmrt_trace = step;
#endif
    const int8_t *y = mmrt_run(&M, q, T, &n, get, put);
    if (!y) {                                           // the engine leaves what it has made for its next run to free
        for (uint32_t i = 0; i < M.hdr->n_tensors; i++) if (M.buf[i] && i != M.hdr->input) put(M.buf[i]), M.buf[i] = NULL;
        return -1;
    }
    const int C = M.tensors[M.hdr->output].channels;
    int64_t u = esp_timer_get_time();
    o->net_ms = (u - t) / 1000.0f, o->frames = n, o->text[0] = 0;
    last_t l = {y, C, n, 0, o, {y, C, n, PIECES, ldexpf(1, M.tensors[M.hdr->output].exp), L.file ? get(n * sizeof(beam_frame_t)) : NULL, 0}};
    mmrt_split(last, &l, 2);
    put(l.in.frame);
    if (!l.found) loudest(y, C, n, o);
    o->text_ms = (esp_timer_get_time() - u) / 1000.0f;
    put(M.buf[M.hdr->output]), M.buf[M.hdr->output] = NULL;                  // the engine would keep it until the next sentence
    return 0;
}

// The sound features of the one recording that is being made or was just made. They take a quarter of the network's time, but most of them can be
// ready when the recording ends.
// q: the bytes that the network gets, of a look at what there is so far, and in the end those of the whole recording.
static struct { int8_t *q; float *f; int room; stt_sums_t s; } E;       // room for so many frames, 0: none taken

void stt_begin(void) { memset(&E.s, 0, sizeof(E.s)); }

static void drop(void) { put(E.f), put(E.q), E.f = NULL, E.q = NULL, E.room = 0; }

static int frames(const int16_t *pcm, int n, int to)
{
    if (to <= E.s.t) return 0;
    if (to > E.room) {                                  // the first piece, or more than was planned: then all of it once more
        const int room = to > A.frames ? to : A.frames;
        drop(), stt_begin();
        E.q = far_get(room * MEL);                      // first: it stays while the network runs
        E.f = far_get(sizeof(float) * room * MEL);
        if (E.q && E.f) E.room = room;
    }
    float *s = E.room ? heap_caps_malloc(sizeof(float) * stt_scratch_floats(), MALLOC_CAP_INTERNAL) : NULL;
    if (!s) return -2;
    stt_frames(pcm, n, to, E.f, s, &E.s);
    heap_caps_free(s);
    return 0;
}

void stt_hear(const int16_t *pcm, int n) { frames(pcm, n, stt_final_frames(n)); }

// Speaking is changing: from one sound to the next the bands of a voice rise and fall against each other. A grunt, a chair, a hum have a pitch too, but keep
// their colour. So: the sound in eight bands, each now and 80 ms later, without what all eight have in common, which is only louder or softer. In logarithms,
// so that neither the gain of a microphone nor its own colour counts. The liveliest stretch says it for all: a word may come right after a noise.
static int near(const uint8_t *voice, int pieces, int p)              // a voice in this piece, or up to 80 ms before or after it: consonants have none
{
    for (int i = p - 4; i <= p + 4; i++) if (i >= 0 && i < pieces && voice[i]) return 1;
    return 0;
}

float stt_moves(const uint8_t *voice, int pieces)
{
    enum { LATER = 8, WIDE = 10, BANDS = MEL / WIDE };                 // frames of 10 ms; so many of the 80 bands make one here
    float sum = 0, most = 0;
    for (int t = 0, pairs = 0; t < E.s.t; t++) {
        if (t + LATER >= E.s.t || !near(voice, pieces, t / 2) || !near(voice, pieces, (t + LATER) / 2)) {               // the end of a stretch
            if (pairs >= 5 && sum / pairs > most) most = sum / pairs;
            sum = pairs = 0;
            continue;
        }
        const float *f = E.f + t * MEL, *g = f + LATER * MEL;
        float d[BANDS] = {0}, all = 0;
        for (int i = 0; i < MEL; i++) d[i / WIDE] += g[i] - f[i];
        for (int k = 0; k < BANDS; k++) all += d[k] / BANDS;
        for (int k = 0; k < BANDS; k++) sum += fabsf(d[k] - all);
        pairs++;
    }
    return most > 0 ? 4.343f * most / MEL : 99;                        // 99: too short to say anything against it
}

#ifdef STT_CHECK                                        // for tests: what was made in pieces must be what one go gives, bit for bit
#include <stdio.h>
int stt_checked, stt_unlike;
static void check(const int16_t *pcm, int n, int T)
{
    float *f = far_get(sizeof(float) * T * MEL), *s = heap_caps_malloc(sizeof(float) * stt_scratch_floats(), MALLOC_CAP_INTERNAL);
    if (!f || !s) abort();
    stt_sums_t all = {0};
    stt_frames(pcm, n, T, f, s, &all);
    stt_checked++;
    if (memcmp(f, E.f, sizeof(float) * T * MEL)) {
        int a = 0, b = T * MEL - 1;
        while (f[a] == E.f[a]) a++;
        while (f[b] == E.f[b]) b--;
        printf("STT_CHECK: features of frames %d to %d (of %d) are not what one go gives: %g, not %g\n", a / MEL, b / MEL, T, E.f[a], f[a]);
        stt_unlike++;
    } else if (memcmp(all.sum, E.s.sum, sizeof(all.sum)) || memcmp(all.sumsq, E.s.sumsq, sizeof(all.sumsq))) {
        printf("STT_CHECK: the sums over %d frames are not what one go gives\n", T);
        stt_unlike++;
    }
    put(f), heap_caps_free(s);
}
#else
#define check(pcm, n, T)
#endif

int stt_mel(const int16_t *pcm, int n, int8_t **q, float *ms)
{
    int T = stt_num_frames(n);
    int64_t t = esp_timer_get_time();
    *q = NULL;
    if (!frames(pcm, n, T)) {
        stt_quantize(E.f, &E.s, M.tensors[M.hdr->input].exp, E.q);
        *q = E.q, E.q = NULL;
        *ms = (esp_timer_get_time() - t) / 1000.0f;
        check(pcm, n, T);
    } else {
        T = -2;
    }
    drop(), stt_begin();
    return T;
}

int stt_so_far(const int16_t *pcm, int n, stt_out_t *o, int (*enough)(void))
{
    const int T = stt_final_frames(n);
    const int64_t t = esp_timer_get_time();
    if (T < 16 || frames(pcm, n, T)) return -2;
    stt_quantize(E.f, &E.s, M.tensors[M.hdr->input].exp, E.q);        // the recording goes on with E.f and E.s as they are, and needs E.q only when it ends
    o->mel_ms = (esp_timer_get_time() - t) / 1000.0f;
    over = enough;
    const int e = stt_feat(E.q, T, o);
    over = NULL;
    return enough && enough() ? -4 : e;                 // the search may have been cut short
}

int stt_pcm(const int16_t *pcm, int n, stt_out_t *o)
{
    int8_t *q;
    int T = stt_mel(pcm, n, &q, &o->mel_ms), e = T < 0 ? T : stt_feat(q, T, o);
    put(q);
    return e;
}
