#pragma GCC optimize("O2,fp-contract=off")     // ESPHome builds for size. And the chips can do a * b + c in one step, with another last bit than a PC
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
    for (const uint32_t *e = m->tab + ((h >> 32) * m->n >> 32);; e = e + 1 == m->tab + m->n ? m->tab : e + 1)
        if (!*e || *e >> 13 == mark) return *e;
}

int lm_open(lm_t *m, const void *file, size_t size)
{
    const uint32_t *h = file;
    if (size < 32 || h[0] != 0x324d4c54 || 32 + (size_t)h[1] * 4 > size) return -1;
    m->n = h[1], m->order = h[2], m->start = h[3], m->end = h[4], m->tab = h + 8;
    return 0;
}

// Every look into the table waits for flash or PSRAM. But what it says about the last n pieces of a text is the same for all that may follow: the
// text keeps it, a byte for every n.
enum { NOT_THERE = 64, ASK = 255 };                               // less than 64: what it costs to go on with n - 1 pieces
static inline uint8_t back_off(uint32_t e) { return e ? e & 63 : NOT_THERE; }

// The entry of `piece` after the last n pieces, 0: never seen. Adds to the cost. known: the byte of these n pieces, longer: that of the n + 1 which
// end with `piece`.
static uint32_t after(const lm_t *m, uint64_t context, int n, int piece, uint8_t *known, uint8_t *longer, int *cost)
{
    const uint64_t c = context & ((1ull << 10 * n) - 1);
    uint32_t f = 0;
    if (n && *known == ASK) *known = back_off(find(m, c, n));
    if (!n || *known != NOT_THERE) f = find(m, c << 10 | piece, n + 1), *longer = back_off(f);      // nothing can follow a context that is not there
    *cost += f ? (int)(f >> 6 & 127) : n ? *known & 63 : 127;
    return f;
}

float lm_score(const lm_t *m, uint64_t context, int length, int piece)
{
    int cost = 0, n = length < m->order ? length : m->order - 1;
    uint8_t known, longer;
    do known = ASK; while (!after(m, context, n, piece, &known, &longer, &cost) && n--);
    return cost / -8.0f;
}

// ---- the search
typedef struct {
    uint64_t id, from, context, known;                            // from: the id without the last piece; known: see after(), a byte for every n
    float b, nb, own, lm;                                         // log probability of ending in silence, in a piece, of both; by the language model
    int32_t node;                                                 // below 0: new in this frame, ~node is that of the text it came from
    int16_t last;
    uint8_t length;
} text_t;
struct beam_s {
    const lm_t *m;
    struct { int32_t up; int16_t piece; } *node;                  // how every text was made, piece by piece
    int blank, n, nodes;
    float weight, bonus;
    int16_t at[2 * BEAMS];                                        // places in text[]: those of the n best, the best one first, then the free ones
    text_t text[2 * BEAMS];                                       // the texts of the last frame, and as many new ones
};
#define NONE -1e30f

// log(exp(a) + exp(b)); of two impossible ones (-inf) as well
static inline float add(float a, float b) { const float m = a > b ? a : b, d = a > b ? b - a : a - b; return d >= -12 ? m + log1pf(expf(d)) : m; }

beam_t *beam_new(const lm_t *m, int blank, int frames, float weight, float bonus, void *(*get)(size_t))
{
    beam_t *s = get(sizeof *s + sizeof s->node[0] * (frames * BEAMS + 1));
    if (!s) return s;
    s->m = m, s->blank = blank, s->n = s->nodes = 1, s->weight = weight, s->bonus = bonus;
    s->node = (void *)(s + 1);
    for (int i = 0; i < 2 * BEAMS; i++) s->at[i] = i;
    s->text[0] = (text_t){.id = 1, .context = m ? m->start : 0, .known = ~0ull, .b = 0, .nb = NONE, .node = 0, .last = -1, .length = m ? 1 : 0};
    return s;
}

typedef struct { float value; int what; } best_t;                 // for a list of the best so far, the best one first; of equal ones the earlier

static inline void insert(best_t *list, int i, float value, int what)               // at place i or before it; who is there falls out
{
    for (; i && list[i - 1].value < value; i--) list[i] = list[i - 1];
    list[i] = (best_t){value, what};
}

static inline int fits(const best_t *list, int n, float sum) { return sum >= list[0].value - 14 && (n < BEAMS || sum > list[n - 1].value); }

#define PICKS 20
static inline int choose(best_t *pick, int k, float p, int piece) // the pieces worth a try in one frame; returns how many
{
    if (k < PICKS) insert(pick, k++, p, piece);
    else if (p > pick[PICKS - 1].value) insert(pick, PICKS - 1, p, piece);
    return k;
}

// One frame, as log probabilities: of the picked pieces, for every text of its last piece once more (held), and of silence
static void step(beam_t *s, const best_t *pick, int k, const float *held, float silence)
{
    const int before = s->n;
    struct { float b, own; uint32_t done; } was[BEAMS];           // the texts as they came; done: a bit for every picked piece that is dealt with
    best_t list[BEAMS];
    float best = NONE;
    int n = 0, used = before;
    for (int a = 0; a < before; a++) {                            // the same text goes on: silence, or the last piece held
        text_t *t = &s->text[s->at[a]];
        was[a].b = t->b, was[a].own = t->own, was[a].done = 0;
        t->b = t->own + silence, t->nb += held[a], t->own = add(t->b, t->nb);
        const float v = t->own + t->lm;
        if (v > best) best = v;
    }
    for (int j = 0; j < before; j++) {                            // or it comes once more, from the text without its last piece: the only way to it
        text_t *u = &s->text[s->at[j]];
        int i = 0, a = 0;
        while (i < k && pick[i].what != u->last) i++;
        while (i < k && a < before && s->text[s->at[a]].id != u->from) a++;
        if (i < k && a < before) {
            const text_t *t = &s->text[s->at[a]];
            const float v = (u->last == t->last ? was[a].b : was[a].own) + pick[i].value;
            if (!(v + t->lm < best - 12)) u->nb = add(u->nb, v), u->own = add(u->b, u->nb);
            was[a].done |= 1u << i;
        }
        insert(list, n++, u->own + u->lm, s->at[j]);
    }
    for (int a = 0; a < before; a++) {                            // one more piece
        text_t *t = &s->text[s->at[a]];
        for (int i = 0; i < k; i++) {
            const int c = pick[i].what;
            const float v = (c == t->last ? was[a].b : was[a].own) + pick[i].value;
            float lm = t->lm + s->bonus, sum = v + lm;            // the most that it can become: the language model only takes away
            if (v + t->lm < best - 12 || !fits(list, n, sum)) { if (c != t->last) break; continue; }
            if (was[a].done >> i & 1) continue;
            uint64_t known = ~0ull;
            if (s->m) {                                           // not one look more than it takes to see that it does not fit
                int cost = 0, l = t->length < s->m->order ? t->length : s->m->order - 1;
                uint32_t f;
                do {
                    f = after(s->m, t->context, l, c, (uint8_t *)&t->known + l, (uint8_t *)&known + l + 1, &cost);
                    const float less = s->weight * (cost / -8.0f);
                    lm = t->lm + s->bonus + less, sum = v + lm;
                } while (!f && l-- && fits(list, n, sum));
                if (!fits(list, n, sum)) continue;
            }
            int at = list[n - 1].what;                            // the place of a new one that falls out, or a free one
            if (n < BEAMS || s->text[at].node >= 0) at = s->at[used++];
            insert(list, n < BEAMS ? n++ : n - 1, sum, at);
            s->text[at] = (text_t){.id = mix(t->id * 1031 + c + 1), .from = t->id, .context = t->context << 10 | c, .known = known, .node = ~t->node,
                                   .b = NONE, .nb = v, .own = v, .lm = lm, .last = c, .length = t->length < 5 ? t->length + 1 : 5};
        }
    }
    while (n && (list[n - 1].value <= NONE / 2 || list[n - 1].value < list[0].value - 14)) n--;
    for (int i = 0, j; i < n; i++) {                              // the best ones go on
        for (j = i; s->at[j] != list[i].what; j++);
        s->at[j] = s->at[i], s->at[i] = list[i].what;
        text_t *u = &s->text[s->at[i]];
        if (u->node < 0) s->node[s->nodes].up = ~u->node, s->node[s->nodes].piece = u->last, u->node = s->nodes++;
    }
    s->n = n;
}

void beam_step(beam_t *s, const float *p)
{
    best_t pick[PICKS];
    float held[BEAMS], top = p[s->blank];
    int k = 0;
    for (int c = 0; c < s->blank; c++) if (p[c] > top) top = p[c];
    for (int c = 0; c < s->blank; c++) if (p[c] > top - 7) k = choose(pick, k, p[c], c);
    for (int a = 0, c; a < s->n; a++) c = s->text[s->at[a]].last, held[a] = c < 0 ? 0 : p[c];
    step(s, pick, k, held, p[s->blank]);
}

int beam_text(beam_t *s, uint16_t *out, int cap, float *own)
{
    int j = 0, n = 0;
    float best = 3 * NONE;
    for (int i = 0; i < s->n; i++) {
        const text_t *t = &s->text[s->at[i]];
        if (t->own + t->lm <= best) break;                        // neither it nor one behind it
        const float v = t->own + t->lm + (s->m ? s->weight * lm_score(s->m, t->context, t->length, s->m->end) : 0);
        if (v > best) best = v, j = i;
    }
    const text_t *t = &s->text[s->at[j]];
    if (own) *own = t->own;
    for (int i = t->node; i > 0; i = s->node[i].up) n++;
    int k = n;
    for (int i = t->node; i > 0; i = s->node[i].up) if (--k < cap) out[k] = s->node[i].piece;
    return n < cap ? n : cap;
}

int beam_run(const lm_t *m, const int8_t *y, int stride, int frames, int blank, int e, float weight, float bonus, uint16_t *out, int cap, void *(*get)(size_t), void (*put)(void *), float *sure)
{
    float *ex = get(sizeof(float) * 256);
    beam_t *b = ex ? beam_new(m, blank, 0, weight, bonus, get) : NULL;                   // the lists alone: under 3 KB, which fit into fast memory
    void *node = b ? get(sizeof b->node[0] * (frames * BEAMS + 1)) : NULL;               // up to 25 KB, and nobody reads them before the end
    int n = -1;
    if (node) {
        const float s = ldexpf(1, e);
        b->node = node;
        float quiet = 0, own;                                     // log probability of silence from the first frame to the last
        int wide = 0;                                             // so many steps of the scores are 7 or more
        while (wide < 255 && wide * s < 7) wide++;
        for (int v = -128; v < 128; v++) ex[v + 128] = expf(v * s);
        for (int i = 0; i < frames; i++, y += stride) {           // y * s - sum is a log probability. Few of the 513 are needed
            best_t pick[PICKS];
            float held[BEAMS], sum = 0;
            int high = -128, k = 0;
            for (int c = 0; c <= blank; c++) {
                sum += ex[y[c] + 128];
                if (y[c] > high) high = y[c];
            }
            sum = logf(sum);
            const float top = high * s - sum, silence = y[blank] * s - sum;
            for (int c = 0; c < blank; c++) if (y[c] >= high - wide && y[c] * s - sum > top - 7) k = choose(pick, k, y[c] * s - sum, c);
            for (int a = 0, c; a < b->n; a++) c = b->text[b->at[a]].last, held[a] = c < 0 ? 0 : y[c] * s - sum;
            quiet += silence;
            step(b, pick, k, held, silence);
        }
        n = beam_text(b, out, cap, &own);
        if (sure) *sure = own - quiet;
    }
    put(node), put(b), put(ex);
    return n;
}
