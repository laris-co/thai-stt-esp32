#pragma GCC optimize("O2")     // ESPHome builds for size
#include "beam.h"

#include <math.h>
#include <string.h>

// ---- the language model: an n-gram table. An entry is found by a hash of its pieces: fingerprint 19 bits | probability 7 bits | back-off 6 bits,
// both in steps of -1/8. A sequence that was never seen falls back to its shorter form and pays the back-off of the longer context.
static inline uint64_t mix(uint64_t x) { x ^= x >> 30, x *= 0xbf58476d1ce4e5b9ull, x ^= x >> 27, x *= 0x94d049bb133111ebull; return x ^ x >> 31; }

static uint32_t find(const lm_t *m, uint64_t key, int n)          // key: n pieces of 10 bits
{
    const uint64_t h = mix(key | (uint64_t)n << 60);
    const uint32_t mark = (h & 0x7ffff) ? (h & 0x7ffff) : 1;
    for (uint32_t i = (h >> 32) * m->n >> 32;; i = i + 1 == m->n ? 0 : i + 1) {
        const uint32_t e = m->tab[i];
        if (!e || e >> 13 == mark) return e;
    }
}

int lm_open(lm_t *m, const void *file, size_t size)
{
    const uint32_t *h = file;
    if (size < 32 || h[0] != 0x324d4c54 || 32 + (size_t)h[1] * 4 > size) return -1;
    m->n = h[1], m->order = h[2], m->start = h[3], m->end = h[4], m->tab = h + 8;
    return 0;
}

float lm_score(const lm_t *m, uint64_t context, int length, int piece)
{
    int cost = 0;
    if (length > m->order - 1) length = m->order - 1;
    for (int n = length; n; n--) {
        const uint64_t c = context & ((1ull << 10 * n) - 1);
        const uint32_t e = find(m, c, n), f = e ? find(m, c << 10 | piece, n + 1) : 0;      // nothing can follow a context that is not there
        if (f) return (cost + (int)(f >> 6 & 127)) / -8.0f;
        cost += e & 63;
    }
    const uint32_t f = find(m, piece, 1);
    return (cost + (f ? (int)(f >> 6 & 127) : 127)) / -8.0f;
}

// ---- the search
typedef struct { uint64_t id, context; float b, nb, lm, sum; int32_t node; int16_t last; uint8_t length; } text_t;   // b, nb: log probability of ending in silence, in a piece
struct beam_s { const lm_t *m; int blank, n, nodes; float weight, bonus; text_t now[BEAMS], next[BEAMS * 24]; struct { int32_t up; int16_t piece; } node[]; };
#define NONE -1e30f

static inline float add(float a, float b) { const float d = a > b ? b - a : a - b; return d < -12 ? (a > b ? a : b) : (a > b ? a : b) + log1pf(expf(d)); }

beam_t *beam_new(const lm_t *m, int blank, int frames, float weight, float bonus, void *(*get)(size_t))
{
    beam_t *s = get(sizeof *s + sizeof s->node[0] * (frames * BEAMS + 1));
    if (!s) return s;
    s->m = m, s->blank = blank, s->n = s->nodes = 1, s->weight = weight, s->bonus = bonus;
    s->now[0] = (text_t){.id = 1, .context = m ? m->start : 0, .b = 0, .nb = NONE, .node = 0, .last = -1, .length = m ? 1 : 0};
    s->node[0].up = -1;
    return s;
}

void beam_step(beam_t *s, const float *p)
{
    // the pieces worth a try in this frame
    int pick[20], k = 0;
    const int blank = s->blank;
    float top = p[blank];
    for (int i = 0; i < blank; i++) if (p[i] > top) top = p[i];
    for (int i = 0; i < blank; i++) if (p[i] > top - 7) {
        int j = k < 20 ? k++ : p[i] > p[pick[19]] ? 19 : -1;
        if (j < 0) continue;
        for (; j && p[pick[j - 1]] < p[i]; j--) pick[j] = pick[j - 1];
        pick[j] = i;
    }
    int n = 0;
    float best = NONE;
    for (int a = 0; a < s->n; a++) {                              // the same text goes on: silence, or the last piece held
        text_t *t = &s->now[a], *u = &s->next[n++];
        *u = *t, u->b = add(t->b, t->nb) + p[blank], u->nb = t->last >= 0 ? t->nb + p[t->last] : NONE;
        const float v = add(u->b, u->nb) + t->lm;
        if (v > best) best = v;
    }
    const int kept = n;
    for (int a = 0; a < s->n; a++) {                              // one more piece
        const text_t *t = &s->now[a];
        const float all = add(t->b, t->nb);
        for (int i = 0; i < k; i++) {
            const int c = pick[i];
            const float v = (c == t->last ? t->b : all) + p[c];
            if (v + t->lm < best - 12) { if (c != t->last) break; continue; }
            const uint64_t id = mix(t->id * 1031 + c + 1);
            int j = 0;
            while (j < kept && s->next[j].id != id) j++;
            if (j < kept) { s->next[j].nb = add(s->next[j].nb, v); continue; }      // it is one of the texts already kept
            if (n == BEAMS * 24) break;
            text_t *u = &s->next[n++];
            u->id = id, u->b = NONE, u->nb = v, u->last = c, u->node = ~t->node;     // ~: its node comes when it survives
            u->lm = t->lm + s->bonus + (s->m ? s->weight * lm_score(s->m, t->context, t->length, c) : 0);
            u->context = t->context << 10 | c, u->length = t->length < 5 ? t->length + 1 : 5;
        }
    }
    for (int i = 0; i < n; i++) s->next[i].sum = add(s->next[i].b, s->next[i].nb) + s->next[i].lm;
    s->n = 0;
    while (s->n < BEAMS && s->n < n) {                            // the best ones go on
        int j = 0;
        for (int i = 1; i < n; i++) if (s->next[i].sum > s->next[j].sum) j = i;
        if (s->next[j].sum <= NONE / 2 || (s->n && s->next[j].sum < s->now[0].sum - 14)) break;
        text_t *u = &s->now[s->n++];
        *u = s->next[j], s->next[j].sum = 2 * NONE;
        if (u->node < 0) s->node[s->nodes].up = ~u->node, s->node[s->nodes].piece = u->last, u->node = s->nodes++;
    }
}

int beam_text(beam_t *s, uint16_t *out, int cap, float *own)
{
    int j = 0, n = 0;
    float best = 3 * NONE;
    for (int i = 0; i < s->n; i++) {
        const float v = s->now[i].sum + (s->m ? s->weight * lm_score(s->m, s->now[i].context, s->now[i].length, s->m->end) : 0);
        if (v > best) best = v, j = i;
    }
    if (own) *own = add(s->now[j].b, s->now[j].nb);
    for (int i = s->now[j].node; i > 0; i = s->node[i].up) n++;
    int k = n;
    for (int i = s->now[j].node; i > 0; i = s->node[i].up) if (--k < cap) out[k] = s->node[i].piece;
    return n < cap ? n : cap;
}

int beam_run(const lm_t *m, const int8_t *y, int stride, int frames, int blank, int e, float weight, float bonus, uint16_t *out, int cap, void *(*get)(size_t), void (*put)(void *), float *sure)
{
    float *p = get(sizeof(float) * (blank + 1 + 256)), *ex = p + blank + 1;
    beam_t *b = p ? beam_new(m, blank, frames, weight, bonus, get) : NULL;
    int n = -1;
    if (b) {
        const float s = ldexpf(1, e);
        float quiet = 0, own;                                     // log probability of silence from the first frame to the last
        for (int v = -128; v < 128; v++) ex[v + 128] = expf(v * s);
        for (int i = 0; i < frames; i++, y += stride) {
            float sum = 0;
            for (int k = 0; k <= blank; k++) sum += ex[y[k] + 128];
            sum = logf(sum);
            for (int k = 0; k <= blank; k++) p[k] = y[k] * s - sum;
            quiet += p[blank];
            beam_step(b, p);
        }
        n = beam_text(b, out, cap, &own);
        if (sure) *sure = own - quiet;
    }
    put(b), put(p);
    return n;
}
