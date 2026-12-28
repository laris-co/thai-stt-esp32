#!/usr/bin/env python3
"""Looks inside the recogniser on a PC, with the same C code that the boards run. Made for this book; it is not in the repository of the project.

  look.py plain FILE...      the text without a language model and with it
  look.py frames FILE [N]    every 80 ms: the pieces that the network finds likeliest, in per cent
  look.py next TEXT          what the language model expects after these words
  look.py layers             the network, as it stands in the model file
  look.py room FILE...       how much memory the network and the search hold at most
  look.py voice FILE...      what the ear for voices hears, before any network runs
  look.py sure FILE...       how many times likelier than silence the network finds its own text"""
import ctypes, math, os, struct, subprocess, sys, tempfile
from collections import Counter

sys.path.insert(0, "tools")
from pc import SOURCES, STT, read_wav, stand_ins  # noqa: E402

MODEL, LM = "model/thai-stt.mmrt", "model/thai-stt.lm"
C = r"""
#include "stt.c"
static size_t now_, most_; static struct { void *p; size_t n; } H_[256];
static void *count_get(size_t n) { void *p = aligned_alloc(64, (n + 127) & ~(size_t)63); for (int i = 0; i < 256; i++) if (!H_[i].p) { H_[i].p = p, H_[i].n = n; break; } now_ += n; if (now_ > most_) most_ = now_; return p; }
static void count_put(void *p) { for (int i = 0; i < 256; i++) if (p && H_[i].p == p) { now_ -= H_[i].n, H_[i].p = 0; break; } free(p); }
int look_scores(const int16_t *pcm, int n, int8_t *out, int cap, size_t *net, size_t *text) {
    int8_t *q; float ms; int T = stt_mel(pcm, n, &q, &ms), k = 0; now_ = most_ = 0;
    const int8_t *y = mmrt_run(&M, q, T, &k, count_get, count_put); const int C = M.tensors[M.hdr->output].channels; *net = most_;
    for (int i = 0; i < k && i < cap; i++) memcpy(out + i * (PIECES + 1), y + i * C, PIECES + 1);
    uint16_t best[256]; float s; now_ = most_ = 0;
    if (L.tab) beam_run(&L, y, C, k, PIECES, M.tensors[M.hdr->output].exp, STT_WEIGHT, STT_BONUS, best, 256, count_get, count_put, &s);
    *text = most_; count_put(M.buf[M.hdr->output]); M.buf[M.hdr->output] = NULL; put(q); return k; }
int look_mel(const int16_t *pcm, int n, float *out) { float *s = malloc(4 * stt_scratch_floats()); stt_features(pcm, n, out, s); free(s); return stt_num_frames(n); }
int look_exp(void) { return M.tensors[M.hdr->output].exp; }
const char *look_piece(int i) { return i < PIECES ? PIECE[i] : "-"; }
float look_lm(uint64_t c, int len, int p) { return lm_score(&L, c, len, p); }
int look_start(void) { return L.start; }
"""
V = r"""
#include "voice.h"
extern "C" int look_voice(const int16_t *x, int n, float *like, float *level, float *room, int *on) { Voice v; int k = 0; for (int i = 0; i + 320 <= n; i += 320, k++) on[k] = v.hear(x + i, 320), like[k] = v.like, level[k] = v.level, room[k] = v.room; return k; }
"""


class Out(ctypes.Structure):
    _fields_ = [("text", ctypes.c_char * 768), ("frames", ctypes.c_int), ("first", ctypes.c_int), ("said", ctypes.c_int), ("rest_at", ctypes.c_int),
                ("rest", ctypes.c_int), ("sure", ctypes.c_float), ("crc", ctypes.c_uint32), ("mel_ms", ctypes.c_float), ("net_ms", ctypes.c_float), ("text_ms", ctypes.c_float)]


def library(with_lm=True):
    t = tempfile.mkdtemp(dir=".")
    inc = stand_ins(t)
    open(f"{t}/look.c", "w").write(C), open(f"{t}/voice.cpp", "w").write(V)
    rest = [os.path.join(STT, f) for f in SOURCES if f != "stt.c"]
    subprocess.run(["cc", "-w", "-O3", "-fPIC", "-shared", *inc, "-o", f"{t}/look.so", f"{t}/look.c", *rest, "-lm"], check=True)
    subprocess.run(["c++", "-w", "-O2", "-fPIC", "-shared", *inc, "-o", f"{t}/voice.so", f"{t}/voice.cpp"], check=True)
    so, vo = ctypes.CDLL(f"{t}/look.so"), ctypes.CDLL(f"{t}/voice.so")
    for f in os.listdir(t):
        os.unlink(f"{t}/{f}")
    os.rmdir(t)
    so.look_piece.restype, so.look_lm.restype, so.look_lm.argtypes = ctypes.c_char_p, ctypes.c_float, [ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
    keep = []
    for file, call in ((MODEL, so.stt_open), (LM, so.stt_lm))[: 2 if with_lm else 1]:
        data = open(file, "rb").read()
        raw = ctypes.create_string_buffer(len(data) + 64)
        at = (ctypes.addressof(raw) + 63) & ~63
        ctypes.memmove(at, data, len(data)), keep.append(raw)
        assert call(ctypes.c_void_p(at), ctypes.c_size_t(len(data))) == 0, file
    so.keep = keep
    return so, vo


def text(so, sound):
    o = Out()
    so.stt_pcm(sound, len(sound) // 2, ctypes.byref(o))
    return o


def scores(so, sound):
    out, net, search = (ctypes.c_int8 * (513 * 300))(), ctypes.c_size_t(), ctypes.c_size_t()
    k = so.look_scores(sound, len(sound) // 2, out, 300, ctypes.byref(net), ctypes.byref(search))
    step, rows = 2.0 ** so.look_exp(), []
    for i in range(k):
        row = [math.exp(v * step) for v in out[i * 513:(i + 1) * 513]]
        rows.append([v / sum(row) for v in row])
    return rows, net.value, search.value


def mel(so, sound):
    n = len(sound) // 2 // 160 + 1
    out = (ctypes.c_float * (n * 80))()
    so.look_mel(sound, len(sound) // 2, out)
    return [out[i * 80:(i + 1) * 80] for i in range(n)]


def voice(vo, sound):
    k = len(sound) // 640
    a = [(ctypes.c_float * k)() for _ in range(3)] + [(ctypes.c_int * k)()]
    vo.look_voice(sound, len(sound) // 2, *a)
    return [list(x) for x in a]


def split(so, words):
    """a text as pieces, with as few of them as possible"""
    best = {0: []}
    pieces = {so.look_piece(i).decode("utf-8", "ignore"): i for i in range(511, -1, -1)}
    for end in range(1, len(words) + 1):
        ways = [best[a] + [pieces[words[a:end]]] for a in range(end) if a in best and words[a:end] in pieces]
        if ways:
            best[end] = min(ways, key=len)
    return best[len(words)]


def layers():
    d = open(MODEL, "rb").read()
    _, _, nt, no, _, _, t_off, o_off, _, _, valid = struct.unpack_from("<11I", d)
    channels = [struct.unpack_from("<H", d, t_off + 4 * i)[0] for i in range(nt)]
    count, size, weights, kernels = Counter(), Counter(), Counter(), []
    for i in range(no):
        kind, relu, K, stride, pad, shift, ea, eb, eo, wf, *_ , i0, i1, out, W, w, b = struct.unpack_from("<4B5b3B4H2I", d, o_off + 28 * i)
        a, z = channels[i0], channels[out]
        if kind == 1:
            name, n, s = "along time, one channel at a time (depthwise)", a * K, a * K
            kernels.append(f"{K}/{stride}" if stride > 1 else str(K))
        elif kind == 2:
            n = a * z
            name, s = ("across the channels (1x1), 4 bits", z // 16 * (256 + 8 * a)) if wf else ("across the channels (1x1), 8 bits", n)
        else:
            name, n, s = {3: "mean over time", 4: "table of 256 answers", 5: "times a factor per channel", 6: "sum of two ways"}[kind], 0, 256 if kind == 4 else 0
        count[name] += 1; size[name] += s; weights[name] += n
    print(f"{'kind of step':46} {'steps':>5} {'weights':>10} {'bytes':>10}")
    for name in sorted(count, key=lambda k: -size[k]):
        print(f"{name:46} {count[name]:5} {weights[name]:10,} {size[name]:10,}")
    print(f"{'together':46} {no:5} {sum(weights.values()):10,} {sum(size.values()):10,}")
    print(f"answers per 80 ms: {valid}; kernels along time (/2: only every second step):")
    line = ""
    for k in kernels + [None]:
        if k is None or len(line) + len(k) > 88:
            print("  " + line.strip()); line = ""
        line += f"{k} "


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("plain", "frames", "next", "layers", "room", "voice", "sure"):
        sys.exit(__doc__)
    what, *args = sys.argv[1:]
    if what == "layers":
        return layers()
    so, vo = library()
    if what == "plain":
        bare, _ = library(with_lm=False)
        for f in args:
            s = read_wav(f)
            print(f"{os.path.basename(f)}\n  without  {text(bare, s).text.decode()}\n  with     {text(so, s).text.decode()}")
    elif what == "sure":
        for f in args:
            o = text(so, read_wav(f))
            x = math.exp(min(o.sure, 700))
            print(f"{os.path.basename(f):14} sure {o.sure:6.1f}   {x:9.1f} times   {o.text.decode()}" if x < 1e6 else f"{os.path.basename(f):14} sure {o.sure:6.1f}   > million times   {o.text.decode()}")
    elif what == "frames":
        rows, *_ = scores(so, read_wav(args[0]))
        many = int(args[1]) if len(args) > 1 else len(rows)
        for i, row in enumerate(rows[:many]):
            top = sorted(range(513), key=lambda k: -row[k])[:3]
            print(f"{i * 0.08:5.2f} s  " + "   ".join(f"{so.look_piece(k).decode() or '?'} {100 * row[k]:.0f}%" for k in top if row[k] > 0.005))
    elif what == "next":
        for words in args:
            p = split(so, words)
            context = so.look_start()
            for k in p:
                context = context << 10 | k
            context &= (1 << 60) - 1
            s = sorted(((so.look_lm(context, min(len(p) + 1, 4), k), k) for k in range(512)), reverse=True)[:6]
            print(f"{words} |  " + "   ".join(f"{so.look_piece(k).decode() or '?'} {100 * math.exp(v):.0f}%" for v, k in s))
    elif what == "room":
        for f in args:
            s = read_wav(f)
            _, net, search = scores(so, s)
            print(f"{os.path.basename(f):14} {len(s) / 32000:4.1f} s   network {net / 1024:5.0f} KB   search {search / 1024:4.0f} KB")
    elif what == "voice":
        for f in args:
            like, level, room, on = voice(vo, read_wav(f))
            spans, start = [], None
            for i, o in enumerate(on + [0]):
                if o and start is None:
                    start = i
                if not o and start is not None:
                    spans.append(f"{start * 0.02:.2f} to {i * 0.02:.2f} s"); start = None
            print(f"{os.path.basename(f):14} voice: {', '.join(spans) or 'none'}")


if __name__ == "__main__":
    main()
