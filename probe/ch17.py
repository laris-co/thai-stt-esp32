#!/usr/bin/env python3
"""How much does one wrong number show? The same C code as on the boards, on this PC, with one byte changed on purpose in one layer. Counts, no times.

  ch17.py wrong N        every recording of the benchmark N times, each time with one other byte wrong: does the checksum of the scores notice it, does the text?
  ch17.py same           the checksum of all scores of every recording: computed here with the C code, and what the two boards said before and after the work
  ch17.py kinds          the layers that the boards compute with their vector loops, and how many numbers come out of them per recording"""
import collections, contextlib, ctypes, io, os, pathlib, random, struct, subprocess, sys, tempfile, zlib

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), "tools", "bench"]
sys.dont_write_bytecode = True
from pc import SOURCES, STT, stand_ins  # noqa: E402

MODEL, LM = "model/thai-stt.mmrt", "model/thai-stt.lm"
CRC = {"long": 0xBCC78CC6, "long-noise": 0xE53B9CF4, "middle": 0x30DB36CB, "middle-noise": 0xE2569F49, "short": 0x64ACF06F}
# How far the first wrong byte of a line was off in the soak tests s3-soak1 and s3-soak2: "byte 42 is -17, not -14" is -3, and so on
OFF = (-3, 4, -1, 8, 12, 4, -1, -2, 4, 6)
C = r"""
#include "stt.c"
static int op_, at_, off_, was_, is_; static int n_, kind_[512]; static long long bytes_[512];
static void look(int i, const mmrt_op_t *op, const int8_t *y, int T, int C)
{
    if (i < 512) kind_[i] = op->kind, bytes_[i] = (long long) T * C, n_ = i + 1 > n_ ? i + 1 : n_;
    if (i != op_ || at_ >= T * C) return;
    int8_t *p = (int8_t *) y + at_; int v = *p + off_; if (v > 127 || v < -128) v = *p - off_;
    was_ = *p, *p = is_ = v;
}
int wrong(const int16_t *pcm, int n, int op, int at, int off, stt_out_t *o) { op_ = op, at_ = at, off_ = off, was_ = is_ = 0; mmrt_trace = look; int r = stt_pcm(pcm, n, o); return r ? -1 : was_ != is_; }
int layers(void) { return n_; }
int kind(int i) { return kind_[i]; }
long long bytes(int i) { return bytes_[i]; }
"""


class Out(ctypes.Structure):
    _fields_ = [("text", ctypes.c_char * 768), ("frames", ctypes.c_int), ("first", ctypes.c_int), ("said", ctypes.c_int), ("rest_at", ctypes.c_int),
                ("rest", ctypes.c_int), ("sure", ctypes.c_float), ("crc", ctypes.c_uint32), ("mel_ms", ctypes.c_float), ("net_ms", ctypes.c_float), ("text_ms", ctypes.c_float)]


def library():
    with tempfile.TemporaryDirectory(dir=".") as t:
        open(f"{t}/wrong.c", "w").write(C)
        rest = [os.path.join(STT, f) for f in SOURCES if f != "stt.c"]
        subprocess.run(["cc", "-w", "-O3", "-march=native", "-ffp-contract=off", "-fPIC", "-shared", *stand_ins(t), "-o", f"{t}/wrong.so", f"{t}/wrong.c", *rest, "-lm"], check=True)
        so = ctypes.CDLL(f"{t}/wrong.so")
    so.bytes.restype, so.keep = ctypes.c_longlong, []
    for file, call in (MODEL, so.stt_open), (LM, so.stt_lm):
        data = open(file, "rb").read()
        raw = ctypes.create_string_buffer(len(data) + 64)
        at = (ctypes.addressof(raw) + 63) & ~63
        ctypes.memmove(at, data, len(data)), so.keep.append(raw)
        assert call(ctypes.c_void_p(at), ctypes.c_size_t(len(data))) == 0, file
    return so


def clips():
    import bench
    if not (bench.HERE / "clips.bin").exists():
        with contextlib.redirect_stdout(io.StringIO()):
            bench.clips()
    d, r = (bench.HERE / "clips.bin").read_bytes(), {}
    for i in range(struct.unpack_from("<I", d, 4)[0]):
        name, n, at = struct.unpack_from("<16sII", d, 8 + 24 * i)
        r[name.rstrip(b"\0").decode()] = d[at:at + 2 * n]
    return r


def run(so, pcm, op=-1, at=0, off=0):
    """-> was a byte changed, checksum of the scores, checksum of the text"""
    o = Out()
    hit = so.wrong(pcm, len(pcm) // 2, op, at, off, ctypes.byref(o))
    assert hit >= 0
    return hit, o.crc, zlib.crc32(o.text)


def vector_layers(so, kinds=(1, 2)):
    """the layers that the boards compute with their vector loops, 1 = depthwise, 2 = 1x1: [(number, bytes of the result)]"""
    return [(i, so.bytes(i)) for i in range(so.layers()) if so.kind(i) in kinds and so.bytes(i)]


def tries(so, name, pcm, n, r, kinds=(1, 2)):
    """n runs with one wrong byte each: (checksum of the scores, checksum of the text). Every number of all these layers is as likely as any other"""
    _, crc, said = run(so, pcm)
    assert crc == CRC[name], name
    todo, back = vector_layers(so, kinds), []
    for _ in range(n):
        op, size = r.choices(todo, [b for _, b in todo])[0]
        hit, crc2, said2 = run(so, pcm, op, r.randrange(size), r.choice(OFF))
        assert hit == 1
        back.append((crc2, said2))
    return crc, said, back


def wrong(n):
    so, r, sum_ = library(), random.Random(17), [0] * 4
    print(f"one number wrong in one layer of the network, {n} times for every recording\n{'':14}{'runs':>6}{'scores the same':>17}{'other scores':>14}{'other text':>12}")
    for name, pcm in clips().items():
        crc, said, back = tries(so, name, pcm, n, r)
        row = [n, sum(c == crc for c, _ in back), sum(c != crc for c, _ in back), sum(w != said for _, w in back)]
        print(f"{name:14}{row[0]:6}{row[1]:17}{row[2]:14}{row[3]:12}", flush=True)
        sum_ = [a + b for a, b in zip(sum_, row)]
    print(f"{'together':14}{sum_[0]:6}{sum_[1]:17}{sum_[2]:14}{sum_[3]:12}")


def same():
    import lab
    so, logs = library(), (("S3 before", "s3-base"), ("S3 now", "s3-fin"), ("P4 before", "p4-base"), ("P4 now", "p4-fin"))
    seen = {title: lab.runs(name) for title, name in logs}
    print(f"checksum of all scores\n{'':14}{'this PC, plain C':>18}" + "".join(f"{title:>12}" for title, _ in logs))
    for name, pcm in clips().items():
        row = ["/".join(sorted({x["crc"] for x in r[name]})) for r in seen.values()]
        print(f"{name:14}{run(so, pcm)[1]:18x}" + "".join(f"{c:>12}" for c in row))
    print(f"{'runs':14}{1:>18}" + "".join(f"{sum(map(len, r.values())):12}" for r in seen.values()))


def kinds():
    so = library()
    for name, pcm in clips().items():
        run(so, pcm)
        a, b = vector_layers(so, (1,)), vector_layers(so, (2,))
        print(f"{name:14}{len(a)} depthwise layers with {sum(x for _, x in a):,} results, {len(b)} 1x1 layers with {sum(x for _, x in b):,}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["wrong"]:
        wrong(int(sys.argv[2]))
    elif sys.argv[1:2] in (["kinds"], ["same"]):
        globals()[sys.argv[1]]()
    else:
        print(__doc__)
