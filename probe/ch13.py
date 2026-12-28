#!/usr/bin/env python3
"""The search for the text, as it was (before #24) and as it is, side by side on this PC, with the network's real scores of the five recordings of the benchmark. Counts, no times.

  ch13.py count          a frame = 80 ms: extensions of the kept texts that the language model is asked about, look-ups in its table, entries read, bytes of the lists
  ch13.py ideas          the same with parts of the new search switched off: what each idea brings
  ch13.py boards NAME... milliseconds of the search on the boards (data/NAME.log), the middle of seven runs
  ch13.py frame CLIP N   one frame: what every extension could reach at best, and what it reached"""
import collections, json, os, pathlib, re, statistics, struct, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), "tools"]
sys.dont_write_bytecode = True
REPO = os.environ.get("REPO", str(HERE.parent))        # the history
CLIPS = ("short", "middle", "long", "middle-noise", "long-noise")
CRC = {"long": "bcc78cc6", "long-noise": "e53b9cf4", "middle": "30db36cb", "middle-noise": "e2569f49", "short": "64acf06f"}

MAIN = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "beam.h"
typedef unsigned long long U;
U c_ask, c_find, c_look, c_pick, c_fresh; int c_frame, c_bytes, which; static int each; static FILE *out_;
void frame_begins(void) { c_frame++; if (each) fprintf(out_, "F %d %d %llu %llu %llu %llu %llu\n", which, c_frame, c_ask, c_find, c_look, c_pick, c_fresh); }
int dump; void candidate(float v, float lm, float bonus, float after, int piece) { if (c_frame == dump) fprintf(out_, "C %d %.4f %.4f %d\n", which, v + lm + bonus, v + after, piece); }
void survivor(float sum, int fresh) { c_fresh += fresh; if (c_frame == dump) fprintf(out_, "S %d %.4f %d\n", which, sum, fresh); }
static void *get(size_t n) { c_bytes = c_bytes ? c_bytes : (int) n; return malloc(n); }
static size_t most, now_; static size_t size_[64]; static void *at_[64];
static void *count_get(size_t n) { void *p = malloc(n); for (int i = 0; i < 64; i++) if (!at_[i]) { at_[i] = p, size_[i] = n; break; } now_ += n; if (now_ > most) most = now_; if (each) fprintf(out_, "M %d %zu\n", which, n); return p; }
static void count_put(void *p) { for (int i = 0; i < 64; i++) if (p && at_[i] == p) { now_ -= size_[i], at_[i] = 0; break; } free(p); }
int old_lm_open(lm_t *, const void *, size_t); int old_beam_run(const lm_t *, const int8_t *, int, int, int, int, float, float, uint16_t *, int, void *(*)(size_t), void (*)(void *), float *);
static void *all(const char *f, size_t *n) { FILE *h = fopen(f, "rb"); if (!h) exit(2); fseek(h, 0, SEEK_END), *n = ftell(h), rewind(h); void *p = aligned_alloc(64, (*n + 64) & ~63ul); if (fread(p, 1, *n, h) != *n) exit(2); fclose(h); return p; }
int main(int c, char **v) {      // LM scores.bin dump-frame
    size_t n; void *f = all(v[1], &n); lm_t m; if (lm_open(&m, f, n)) return 1;
    out_ = stdout, each = 1, dump = atoi(v[3]);
    char *q = all(v[2], &n), *end = q + n; int k = 0;
    for (char *w = q; w < end; k++) {
        const int32_t *h = (const int32_t *) w; const int8_t *y = (const int8_t *) (h + 4);
        uint16_t a[256] = {0}, b[256] = {0}; float s, t; int i, j;
        printf("R %d frames %d\n", k, h[1]);
        which = 0, c_ask = c_find = c_look = c_pick = c_fresh = 0, c_frame = 0, most = 0, i = old_beam_run(&m, y, h[0], h[1], 512, h[2], .4f, 1.6f, a, 256, count_get, count_put, &s);
        printf("E 0 %llu %llu %llu %zu %llu %llu\n", c_ask, c_find, c_look, most, c_pick, c_fresh);
        which = 1, c_ask = c_find = c_look = c_pick = c_fresh = 0, c_frame = 0, most = 0, j = beam_run(&m, y, h[0], h[1], 512, h[2], .4f, 1.6f, b, 256, count_get, count_put, &t);
        printf("E 1 %llu %llu %llu %zu %llu %llu\n", c_ask, c_find, c_look, most, c_pick, c_fresh);
        printf("SAME %d %d\n", i == j && !memcmp(a, b, sizeof a) && !memcmp(&s, &t, 4), i);
        w += 16 + (size_t) h[0] * h[1];
    }
}
"""
COUNT = "extern unsigned long long c_ask, c_find, c_look, c_pick; void frame_begins(void); void candidate(float, float, float, float, int); void survivor(float, int);\n"


def sub(s, a, b):
    assert s.count(a) == 1, (s.count(a), a)
    return s.replace(a, b)


def beams():
    """the two versions with counters in them: (before, now)"""
    show = lambda c: subprocess.run(["git", "-C", REPO, "show", f"{c}:components/thai_stt/beam.c"], capture_output=True, text=True, check=True).stdout
    old, new = show("4714e1d^"), show("4714e1d")
    find = "    const uint64_t h = mix(key | (uint64_t)n << 60);\n"
    old, new = COUNT + sub(old, find, "    c_find++;\n" + find), COUNT + sub(new, find, "    c_find++;\n" + find)
    old = sub(old, "const uint32_t e = m->tab[i];", "const uint32_t e = (c_look++, m->tab[i]);")
    new = sub(new, "if (!*e || *e >> 13 == mark) return *e;", "if (c_look++, !*e || *e >> 13 == mark) return *e;")
    old = sub(old, "    int pick[20], k = 0;\n", "    int pick[20], k = 0;\n    frame_begins();\n")
    new = sub(new, "    const int before = s->n;\n", "    const int before = s->n;\n    frame_begins();\n")
    old = sub(old, "            u->context = t->context << 10 | c,", "            c_ask++, candidate(v, t->lm, s->bonus, u->lm, c);\n            u->context = t->context << 10 | c,")
    old = sub(old, "    const int kept = n;\n", "    const int kept = n;\n    c_pick += k;\n")
    old = sub(old, "        text_t *u = &s->now[s->n++];\n", "        survivor(s->next[j].sum, s->next[j].node < 0);\n        text_t *u = &s->now[s->n++];\n")
    new = sub(new, "                int cost = 0, l = t->length", "                c_ask++;\n                int cost = 0, l = t->length")
    new = sub(new, "                if (!fits(list, n, sum)) continue;\n", "                candidate(v, t->lm, s->bonus, lm, c);\n                if (!fits(list, n, sum)) continue;\n")
    new = sub(new, "    const int before = s->n;\n    frame_begins();\n", "    const int before = s->n;\n    frame_begins();\n    c_pick += k;\n")
    new = sub(new, "        text_t *u = &s->text[s->at[i]];\n        if (u->node < 0)", "        text_t *u = &s->text[s->at[i]];\n        survivor(list[i].value, u->node < 0);\n        if (u->node < 0)")
    return old, new


SCORES = r"""
#include <stdio.h>
#include <stdlib.h>
#include "stt.h"
FILE *scores_to;
int main(int c, char **v) {      // MODEL sounds.bin scores.bin
    static int16_t x[200000]; static stt_out_t o; int32_t s; FILE *h = fopen(v[1], "rb"); fseek(h, 0, SEEK_END); size_t n = ftell(h); rewind(h); void *m = aligned_alloc(64, (n + 64) & ~63ul); if (fread(m, 1, n, h) != n || stt_open(m, n)) return 1;
    FILE *in = fopen(v[2], "rb"); scores_to = fopen(v[3], "wb");
    while (fread(&s, 4, 1, in) == 1) { if (fread(x, 2, s, in) != (size_t) s || stt_pcm(x, s, &o)) return 3; printf("%08x\n", o.crc); }
    return fclose(scores_to);
}
"""


def sounds():
    """the five recordings, as bench/bench.py makes them"""
    file = pathlib.Path("bench/clips.bin")
    if not file.exists():
        subprocess.run([sys.executable, "bench/bench.py", "clips"], check=True, stdout=subprocess.DEVNULL)
    d = file.read_bytes()
    r = {}
    for i in range(struct.unpack_from("<I", d, 4)[0]):
        name, samples, at = struct.unpack_from("<16sII", d, 8 + 24 * i)
        r[name.rstrip(b"\0").decode()] = d[at:at + 2 * samples]
    return r


def without(new, bound=1, memory=1, early=1):
    """the new search with ideas switched off. bound: who cannot get into the list any more is not asked about; memory: a text keeps what the table said about its last pieces; early: a question ends when its cost is too high already"""
    if not bound:
        new = sub(new, "if (v + t->lm < best - 12 || !fits(list, n, sum)) { if (c != t->last) break; continue; }", "if (v + t->lm < best - 12) { if (c != t->last) break; continue; }")
    if not early:
        new = sub(new, "} while (!f && l-- && fits(list, n, sum));", "} while (!f && l--);")
    if not memory:
        new = sub(new, "    if (n && *known == ASK) *known = back_off(find(m, c, n));", "    if (n) *known = back_off(find(m, c, n));")
    return new


def work(dump=0, only=None, **ideas):
    """{clip: {'frames', 'same', 'pieces', 'old'/'new': {'ask','find','look','bytes','blocks','frame': [(ask, find, look), ...], 'c': [(best that it could reach, what it reached, piece)], 's': [(sum, new)]}}}"""
    import pc
    x = {k: v for k, v in sounds().items() if not only or k == only}
    with tempfile.TemporaryDirectory() as t:
        inc = pc.stand_ins(t)
        src = open(f"{pc.STT}/stt.c").read()
        one = "const int C = M.tensors[M.hdr->output].channels;"
        src = sub(src, one, one + " scores(y, C, n, M.tensors[M.hdr->output].exp);").replace("#define MEL 80", "#include <stdio.h>\nextern FILE *scores_to; static void scores(const int8_t *y, int C, int n, int e) { int32_t h[4] = {C, n, e, 0}; fwrite(h, 4, 4, scores_to), fwrite(y, 1, (size_t) C * n, scores_to); }\n#define MEL 80", 1)
        w = lambda n, s: (pathlib.Path(t, n).write_text(s), f"{t}/{n}")[1]
        rest = [os.path.join(pc.STT, f) for f in pc.SOURCES if f != "stt.c"]
        subprocess.run(["cc", "-w", "-O3", *inc, "-o", f"{t}/scores", w("a.c", SCORES), w("stt_scores.c", src), *rest, "-lm"], check=True)
        pathlib.Path(t, "sounds.bin").write_bytes(b"".join(struct.pack("<i", len(v) // 2) + v for v in x.values()))
        crc = subprocess.run([f"{t}/scores", "model/thai-stt.mmrt", f"{t}/sounds.bin", f"{t}/scores.bin"], capture_output=True, text=True, check=True).stdout.split()
        assert crc == [CRC[k] for k in x], "not the scores of the boards"
        old, new = beams()
        new = without(new, **ideas)
        names = [f"-D{n}=old_{n}" for n in ("lm_open", "lm_score", "beam_new", "beam_step", "beam_text", "beam_run")]
        subprocess.run(["cc", "-w", "-O2", *inc, *names, "-c", "-o", f"{t}/old.o", w("old.c", old)], check=True)
        subprocess.run(["cc", "-w", "-O2", *inc, "-o", f"{t}/both", w("main.c", MAIN), w("new.c", new), f"{t}/old.o", "-lm"], check=True)
        said = subprocess.run([f"{t}/both", "model/thai-stt.lm", f"{t}/scores.bin", str(dump)], capture_output=True, text=True, check=True).stdout
    r, cur, names = {}, None, list(x)
    for l in said.split("\n"):
        p = l.split()
        if not p:
            continue
        side = lambda: cur[("old", "new")[int(p[1])]]
        if p[0] == "R":
            cur = r[names[int(p[1])]] = {"frames": int(p[3]), "old": {"frame": [], "c": [], "s": [], "blocks": []}, "new": {"frame": [], "c": [], "s": [], "blocks": []}}
        elif p[0] == "F":
            side()["frame"].append(tuple(map(int, p[3:])))
        elif p[0] == "M":
            side()["blocks"].append(int(p[2]))
        elif p[0] == "C":
            side()["c"].append((float(p[2]), float(p[3]), int(p[4])))
        elif p[0] == "S":
            side()["s"].append((float(p[2]), int(p[3])))
        elif p[0] == "E":
            side().update(ask=int(p[2]), find=int(p[3]), look=int(p[4]), bytes=int(p[5]), pick=int(p[6]), fresh=int(p[7]))
        elif p[0] == "SAME":
            cur["same"], cur["pieces"] = p[1] == "1", int(p[2])
    for c in r.values():                                      # counters at the start of every frame -> what the frame took
        for s in ("old", "new"):
            f = c[s]["frame"]
            c[s]["last"] = tuple(c[s][k] for k in ("ask", "find", "look", "pick", "fresh"))
            f = f + [None]
            c[s]["frame"] = [tuple(b - a for a, b in zip(f[i], f[i + 1])) if f[i + 1] else tuple(b - a for a, b in zip(f[i], c[s]["last"])) for i in range(len(f) - 1)]
    return r


def main():
    what, args = (sys.argv + [""])[1], sys.argv[2:]
    if what == "count":
        r = work()
        print("80 ms of sound = one frame; before -> now, on average for a frame (counted on this PC)")
        print(f"{'':14}{'frames':>7}{'texts asked about':>21}{'looked up':>16}{'entries read':>17}   same text")
        tot = collections.Counter()
        for k, c in r.items():
            n, o, w = c["frames"], c["old"], c["new"]
            tot["n"] += n
            for q in ("ask", "find", "look"):
                tot["o" + q] += o[q]
                tot["w" + q] += w[q]
            cell = lambda q, d: f"{o[q] / n:.0f} -> {w[q] / n:.0f}".rjust(d)
            print(f"{k:14}{n:7}{cell('ask', 21)}{cell('find', 16)}{cell('look', 17)}   {'yes' if c['same'] else 'NO'}")
        cell = lambda q, d: f"{tot['o' + q] / tot['n']:.0f} -> {tot['w' + q] / tot['n']:.0f}".rjust(d)
        print(f"{'all five':14}{tot['n']:7}{cell('ask', 21)}{cell('find', 16)}{cell('look', 17)}")
        b = r["long"]
        print("bytes of the lists: %s -> %s; memory for 10.3 s: %s -> %s" % (f"{b['old']['blocks'][1] - 8 * (b['frames'] * 24 + 1):,}", f"{b['new']['blocks'][1]:,}", f"{b['old']['bytes']:,}", f"{b['new']['bytes']:,}"))
    elif what == "ideas":
        print(f"for a frame of 80 ms, all five recordings{'':8}texts asked about   looked up in the table")
        a = work(bound=0, memory=0, early=0)
        n = sum(c["frames"] for c in a.values())
        row = lambda name, r, s="new": print(f"{name:49}{sum(c[s]['ask'] for c in r.values()) / n:10.0f}{sum(c[s]['find'] for c in r.values()) / n:21.0f}   {'same text' if all(c['same'] for c in r.values()) else 'NOT THE SAME'}")
        row("before", a, "old")
        row("ask only when the best answer could matter", work(memory=0, early=0))
        row("a text remembers what the table said", work(bound=0, early=0))
        row("both", work(early=0))
        row("both, and stop when it costs too much already", work())
    elif what == "boards":
        import lab
        print(f"{'ms for the search':20}{'the table lies in':20}" + "".join(f"{c:>{len(c) + 2}}" for c in CLIPS))
        for n in args:
            start = next(l for l in lab.text(n) if l.startswith("BENCH START"))
            where = "PSRAM" if "words in PSRAM" in start else "flash, %d lines" % {"dio": 2, "qio": 4}[re.search(r"flash (\w+),", start)[1]]
            print(f"{n:20}{where:20}" + "".join(f"{lab.mid(n, c, 'text'):{len(c) + 2}.0f}" for c in CLIPS))
    elif what == "frame":
        c = work(int(args[1]), args[0])[args[0]]
        for s in ("old", "new"):
            print(s, len(c[s]["c"]), "asked,", len(c[s]["s"]), "go on,", sum(f for _, f in c[s]["s"]), "of them new")
            print("  best possible -> reached:", " ".join(f"{a:.1f}->{b:.1f}" for a, b, _ in sorted(c[s]["c"], reverse=True)[:30]))
            print("  go on:", " ".join(f"{a:.1f}{'*' if f else ''}" for a, f in c[s]["s"]))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
