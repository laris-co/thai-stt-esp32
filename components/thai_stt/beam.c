#pragma GCC optimize("O2,fp-contract=off")     // ESPHome builds for size. And the chips can do a * b + c in one step, with another last bit than a PC
#include "beam.h"

#include <math.h>
#include <string.h>

enum { PIECES = 512, ORDER = 5 };                                 // of words, at most; and in the longest sequence of the language model

// ---- the language model: a tree. Every look into the file waits for flash or PSRAM, so everything that may follow a sequence of pieces lies in one list: one
// look there answers for all the pieces that a frame offers. The file, made by lm.py: 8 words (mark, size, pieces in the longest sequence, the pieces for the
// beginning and the end of a text), then for every piece by itself an entry and the place of its list.
//   an entry, 3 bytes:  piece 10 bits | probability 7 | back-off 6 | something follows it 1      both in steps of -1/8
//   a place, 3 bytes:   where the list begins 22 bits | kind 2
// Kind 1 and 2: a list of so many entries, 0: its first byte says how many. The entries stand in the order of their pieces. Then the places of those lists that
// follow them. Kind 3, for a long list: a bit for each of the pieces 0 to 511, which are 64 bytes and one line of the cache; the entry of the end of a text, 0:
// it cannot end here; the entries. They have, instead of the piece, the number of their place, and the places lie before the bits, the first one last.
// A sequence that was never seen falls back to its shorter form and pays the back-off of the longer context.
enum { LIST = 0xffffff, ASK = 1 << 30 };                          // what a text knows of its last n pieces: place of their list, 0: nothing | their back-off << 24
                                                                  // ASK: not looked up yet; it stands in this list, 0: nobody knows in which one
static inline uint32_t three(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16; }

static inline int ones(uint32_t x)
{
    x -= x >> 1 & 0x55555555, x = (x & 0x33333333) + (x >> 2 & 0x33333333);
    return ((x + (x >> 4)) & 0x0f0f0f0f) * 0x01010101 >> 24;
}

// What `piece` costs in a list, below 0: it is not there. on: what is to be known of the sequence with this piece
static int look(const lm_t *m, uint32_t list, int piece, uint32_t *on)
{
    const uint8_t *p = m->file + (list & 0x3fffff), *place;
    const int kind = list >> 22 & 3;
    uint32_t e;
    *on = 0;
    if (kind == 3) {
        const uint32_t *is = (const uint32_t *)p;
        int k = 0;
        if (piece < 512) {
            const uint32_t bit = 1u << (piece & 31);
            if (!(is[piece >> 5] & bit)) return -1;
            for (int i = 0; i < piece >> 5; i++) k += ones(is[i]);
            k += 1 + ones(is[piece >> 5] & (bit - 1));
        }
        e = three(p + 64 + 3 * k);
        if (!k && (piece != m->end || !e)) return -1;
        place = p - 3 * (e & 1023) - 3;
    } else {
        const int n = kind ? kind : *p++;
        int i = 0, k = 0, x;
        while ((x = p[0] | (p[1] & 3) << 8) < piece) {
            if (++i == n) return -1;
            k += p[2] >> 7, p += 3;
        }
        if (x > piece) return -1;
        e = three(p), place = p + 3 * (n - i + k);
    }
    *on = (e >> 23 ? three(place) : 0) | (e >> 17 & 63) << 24;
    return e >> 10 & 127;
}

static int first(const lm_t *m, int piece, uint32_t *on)          // the same for a piece by itself
{
    const uint8_t *p = m->file + 32 + 6 * piece;
    const uint32_t e = three(p);
    *on = three(p + 3) | (e >> 17 & 63) << 24;
    return e >> 10 & 127;
}

int lm_open(lm_t *m, const void *file, size_t size)
{
    const uint32_t *h = file;
    if (size < 32 || h[0] != 0x334d4c54 || h[1] > size || h[2] < 2 || h[2] > ORDER || h[4] != 513) return -1;
    m->file = file, m->order = h[2], m->start = h[3], m->end = h[4];
    return 0;
}

// The cost of `piece` after the last n pieces, or at least that of falling back to fewer. 1: there is an entry. at: what is known of the last 1, 2, ... pieces;
// on: as in look()
static int after(const lm_t *m, uint64_t context, uint32_t *at, int n, int piece, uint32_t *on, int *cost)
{
    int p = -1;
    *on = 0;
    if (!n) return *cost += first(m, piece, on), 1;
    uint32_t *a = &at[n - 1];
    if (*a & ASK) {
        int k = *a & LIST ? 1 : n;                                // so many pieces to go: the last one, or all of them
        *a &= LIST;
        if (k == n) first(m, context >> 10 * --k & 1023, a);
        while (k && *a & LIST) look(m, *a, context >> 10 * --k & 1023, a);
        if (k) *a = 0;
    }
    if (*a & LIST) p = look(m, *a, piece, on);
    *cost += p < 0 ? (int)(*a >> 24) : p;
    return p >= 0;
}

static float price(const lm_t *m, uint64_t context, uint32_t *at, int length, int piece)
{
    int c = 0, n = length < m->order ? length : m->order - 1;
    uint32_t on;
    while (!after(m, context, at, n, piece, &on, &c)) n--;
    return c / -8.0f;
}

float lm_score(const lm_t *m, uint64_t context, int length, int piece)
{
    uint32_t at[ORDER - 1];
    for (int i = 0; i < ORDER - 1; i++) at[i] = ASK;
    return price(m, context, at, length, piece);
}

// ---- the search
static inline uint64_t mix(uint64_t x) { x ^= x >> 30, x *= 0xbf58476d1ce4e5b9ull, x ^= x >> 27, x *= 0x94d049bb133111ebull; return x ^ x >> 31; }

typedef struct {
    uint64_t id, from, context;                                   // from: the id without the last piece
    uint32_t at[ORDER - 1];                                       // what the language model knows of the last 1, 2, ... pieces: see after()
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
    uint8_t picked[PIECES];                                       // for every piece: the how manieth of the picked ones of this frame it is, from 1 on; 0: none
    int16_t at[2 * BEAMS];                                        // places in text[]: those of the n best, the best one first, then the free ones
    text_t text[2 * BEAMS];                                       // the texts of the last frame, and as many new ones
};
#define NONE -1e30f

// log(exp(a) + exp(b)); of two impossible ones (-inf) as well. That is the larger one and log(1 + exp(-d)), where d is what lies between them: from a table, in
// straight lines, as the chips take ten times as long for expf() and log1pf(). The curve bends up, so the lines go through it, not over it: 0.0001 off at most
enum { FINE = 16, FAR = 12 * FINE };
static float more[FAR + 1];
__attribute__((constructor)) static void make_more(void)
{
    for (int i = 0; i < FAR; i++) {
        const float x = expf(i / (float)-FINE);
        more[i] = log1pf(x) - x / ((1 + x) * (1 + x)) / (12 * FINE * FINE);
    }
}

static inline float add(float a, float b)
{
    const float m = a > b ? a : b, d = (a > b ? a - b : b - a) * FINE;
    if (!(d < FAR)) return m;
    const int i = d;
    return m + (more[i] + (d - i) * (more[i + 1] - more[i]));
}

beam_t *beam_new(const lm_t *m, int blank, int frames, float weight, float bonus, void *(*get)(size_t))
{
    beam_t *s = blank > PIECES ? NULL : get(sizeof *s + sizeof s->node[0] * (frames * BEAMS + 1));
    if (!s) return s;
    s->m = m, s->blank = blank, s->n = s->nodes = 1, s->weight = weight, s->bonus = bonus;
    s->node = (void *)(s + 1);
    memset(s->picked, 0, sizeof(s->picked));
    for (int i = 0; i < 2 * BEAMS; i++) s->at[i] = i;
    s->text[0] = (text_t){.id = 1, .context = m ? m->start : 0, .at = {ASK}, .b = 0, .nb = NONE, .node = 0, .last = -1, .length = m ? 1 : 0};
    return s;
}

typedef struct { float value; int what; } best_t;                 // for a list of the best so far, the best one first; of equal ones the earlier

static inline void insert(best_t *list, int i, float value, int what)               // at place i or before it; who is there falls out
{
    for (; i && list[i - 1].value < value; i--) list[i] = list[i - 1];
    list[i] = (best_t){value, what};
}

static inline int fits(const best_t *list, int n, float sum) { return sum >= list[0].value - 14 && (n < BEAMS || sum > list[n - 1].value); }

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
    uint32_t id[BEAMS];
    struct { float b, own; uint32_t done; } was[BEAMS];           // the texts as they came; done: a bit for every picked piece that is dealt with
    best_t list[BEAMS];
    float best = NONE;
    int n = 0, used = before;
    for (int a = 0; a < before; a++) {                            // the same text goes on: silence, or the last piece held
        text_t *t = &s->text[s->at[a]];
        was[a].b = t->b, was[a].own = t->own, was[a].done = 0, id[a] = t->id;
        t->b = t->own + silence, t->nb += held[a], t->own = add(t->b, t->nb);
        const float v = t->own + t->lm;
        if (v > best) best = v;
    }
    for (int i = 0; i < k; i++) s->picked[pick[i].what] = i + 1;
    for (int j = 0; j < before; j++) {                            // or it comes once more, from the text without its last piece: the only way to it
        text_t *u = &s->text[s->at[j]];
        const int i = u->last < 0 ? -1 : s->picked[u->last] - 1;
        int a = i < 0 ? before : 0;
        while (a < before && (id[a] != (uint32_t)u->from || s->text[s->at[a]].id != u->from)) a++;
        if (a < before) {
            const text_t *t = &s->text[s->at[a]];
            const float v = (u->last == t->last ? was[a].b : was[a].own) + pick[i].value;
            if (!(v + t->lm < best - 12)) u->nb = add(u->nb, v), u->own = add(u->b, u->nb);
            was[a].done |= 1u << i;
        }
        insert(list, n++, u->own + u->lm, s->at[j]);
    }
    for (int i = 0; i < k; i++) s->picked[pick[i].what] = 0;
    for (int a = 0; a < before; a++) {                            // one more piece
        text_t *t = &s->text[s->at[a]];
        for (int i = 0; i < k; i++) {
            const int c = pick[i].what;
            const float v = (c == t->last ? was[a].b : was[a].own) + pick[i].value;
            float lm = t->lm + s->bonus, sum = v + lm;            // the most that it can become: the language model only takes away
            if (v + t->lm < best - 12 || !fits(list, n, sum)) { if (c != t->last) break; continue; }
            if (was[a].done >> i & 1) continue;
            uint32_t on[ORDER] = {0};
            int l = 0;
            if (s->m) {                                           // not one look more than it takes to see that it does not fit
                int cost = 0, there;
                l = t->length < s->m->order ? t->length : s->m->order - 1;
                do {
                    there = after(s->m, t->context, t->at, l, c, on + l, &cost);
                    const float less = s->weight * (cost / -8.0f);
                    lm = t->lm + s->bonus + less, sum = v + lm;
                } while (!there && l-- && fits(list, n, sum));
                if (!fits(list, n, sum)) continue;
            }
            int at = list[n - 1].what;                            // the place of a new one that falls out, or a free one
            if (n < BEAMS || s->text[at].node >= 0) at = s->at[used++];
            insert(list, n < BEAMS ? n++ : n - 1, sum, at);
            s->text[at] = (text_t){.id = mix(t->id * 1031 + c + 1), .from = t->id, .context = t->context << 10 | c, .at = {l ? ASK : on[0]}, .node = ~t->node,
                                   .b = NONE, .nb = v, .own = v, .lm = lm, .last = c, .length = t->length < ORDER ? t->length + 1 : ORDER};
            for (int i = 1; i < ORDER - 1; i++) {                 // of its last i + 1 pieces: what was seen on the way, else only where to look
                const uint32_t in = t->at[i - 1];
                s->text[at].at[i] = i >= l ? on[i] : in & ASK ? ASK : in & LIST ? ASK | (in & LIST) : 0;
            }
        }
    }
    while (n && (list[n - 1].value <= NONE / 2 || list[n - 1].value < list[0].value - 14)) n--;
    uint8_t on[2 * BEAMS] = {0};
    for (int i = 0; i < n; i++) {                                 // the best ones go on
        text_t *u = &s->text[s->at[i] = list[i].what];
        on[list[i].what] = 1;
        if (u->node < 0) s->node[s->nodes].up = ~u->node, s->node[s->nodes].piece = u->last, u->node = s->nodes++;
    }
    s->n = n;
    for (int i = 0; i < 2 * BEAMS; i++) if (!on[i]) s->at[n++] = i;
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
        text_t *t = &s->text[s->at[i]];
        if (t->own + t->lm <= best) break;                        // neither it nor one behind it
        const float v = t->own + t->lm + (s->m ? s->weight * price(s->m, t->context, t->at, t->length, s->m->end) : 0);
        if (v > best) best = v, j = i;
    }
    const text_t *t = &s->text[s->at[j]];
    if (own) *own = t->own;
    for (int i = t->node; i > 0; i = s->node[i].up) n++;
    int k = n;
    for (int i = t->node; i > 0; i = s->node[i].up) if (--k < cap) out[k] = s->node[i].piece;
    return n < cap ? n : cap;
}

void beam_hear(beam_in_t *in)
{
    float ex[256];
    int wide = 0;                                                 // so many steps of the scores are 7 or more
    while (wide < 255 && wide * in->step < 7) wide++;
    for (int v = -128; v < 128; v++) ex[v + 128] = expf(v * in->step);
    for (int i = 0; i < in->frames; i++) {                        // y * step - sum is a log probability. Few of the 513 are needed
        const int8_t *y = in->y + i * in->stride;
        beam_frame_t *f = &in->frame[i];
        best_t pick[PICKS];
        float sum = 0;
        int high = -128, k = 0;
        for (int c = 0; c <= in->blank; c++) {
            sum += ex[y[c] + 128];
            if (y[c] > high) high = y[c];
        }
        f->sum = sum = logf(sum);
        const float top = high * in->step - sum;
        for (int c = 0; c < in->blank; c++) if (y[c] >= high - wide && y[c] * in->step - sum > top - 7) k = choose(pick, k, y[c], c);
        f->n = k;
        while (k--) f->piece[k] = pick[k].what, f->y[k] = pick[k].value;
        atomic_store_explicit(&in->ready, i + 1, memory_order_release);
    }
}

int beam_run(const lm_t *m, beam_in_t *in, float weight, float bonus, uint16_t *out, int cap, void *(*get)(size_t), void (*put)(void *), float *sure)
{
    beam_t *b = beam_new(m, in->blank, 0, weight, bonus, get);                           // the lists alone: under 4 KB, which fit into fast memory
    void *node = b ? get(sizeof b->node[0] * (in->frames * BEAMS + 1)) : NULL;           // up to 25 KB, and nobody reads them before the end
    int n = -1;
    if (node) {
        const float s = in->step;
        b->node = node;
        float quiet = 0, own;                                     // log probability of silence from the first frame to the last
        for (int i = 0; i < in->frames; i++) {
            while (atomic_load_explicit(&in->ready, memory_order_acquire) <= i);         // the other core is at it
            const beam_frame_t *f = &in->frame[i];
            const int8_t *y = in->y + i * in->stride;
            const float sum = f->sum, silence = y[in->blank] * s - sum;
            best_t pick[PICKS];
            float held[BEAMS];
            for (int j = 0; j < f->n; j++) pick[j] = (best_t){f->y[j] * s - sum, f->piece[j]};
            for (int a = 0, c; a < b->n; a++) c = b->text[b->at[a]].last, held[a] = c < 0 ? 0 : y[c] * s - sum;
            quiet += silence;
            step(b, pick, f->n, held, silence);
        }
        n = beam_text(b, out, cap, &own);
        if (sure) *sure = own - quiet;
    }
    put(node), put(b);
    return n;
}
