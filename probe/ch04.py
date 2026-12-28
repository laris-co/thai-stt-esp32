#!/usr/bin/env python3
"""Unpacks the 4-bit weights of the model file on this PC, in the two ways of the ESP32-S3 (made for this book; not in the repository of the project).

  ch04.py row      one real row of 16 weights: what the bytes find in the tables; and all rows of the network, both ways
  ch04.py count    how many instructions the two loops have, counted in the project's assembler file
  ch04.py sizes    how large the weights are, packed and unpacked"""
import re, struct, sys

MODEL, LOOPS = "model/thai-stt.mmrt", "components/thai_stt/mmrt/mmrt_s3.S"
b = open(MODEL, "rb").read()
H = struct.unpack_from("<11I", b)
CH = [struct.unpack_from("<H", b, H[6] + 4 * i)[0] for i in range(H[2])]


def layers():
    """(kind, inputs, outputs, taps, 4 bit?, where the weights begin) of every layer that has weights"""
    for i in range(H[3]):
        kind, _, K, _, _, _, _, _, _, wf, _, _, i0, _, out, _, w, _ = struct.unpack_from("<4B5b3B4H2I", b, H[7] + 28 * i)
        if kind in (1, 2):
            yield kind, CH[i0], CH[out], K, wf, H[8] + w


def groups():
    """(levels, index bytes) of every 16 outputs whose weights are packed"""
    for kind, C, N, _, wf, at in layers():
        for g in range(N // 16 if kind == 2 and wf else 0):
            p = at + g * (256 + 8 * C)
            yield b[p:p + 256], b[p + 256:p + 256 + 8 * C]


def one_by_one(levels, index):
    """each half of a byte finds one weight in the 16 levels of its output"""
    out = bytearray(2 * len(index))
    for j in range(8):
        lo, hi = levels[32 * j:32 * j + 16], levels[32 * j + 16:32 * j + 32]
        out[2 * j::16] = index[j::8].translate(bytes(lo[x & 15] for x in range(256)))
        out[2 * j + 1::16] = index[j::8].translate(bytes(hi[x >> 4] for x in range(256)))
    return bytes(out)


def tables(levels):
    """four tables of 256 words: the byte (high, low) finds the levels of four outputs, as low, high, low, high"""
    lane = [levels[16 * i:16 * i + 16] for i in range(16)]
    return [[bytes((lane[4 * q][x & 15], lane[4 * q + 1][x >> 4], lane[4 * q + 2][x & 15], lane[4 * q + 3][x >> 4])) for x in range(256)] for q in range(4)]


def by_bytes(levels, index):
    """an even byte's word gives its first two weights, an odd byte's word its last two"""
    t, out = tables(levels), bytearray(2 * len(index))
    for q in range(4):
        for k in range(4):
            out[4 * q + k::16] = index[2 * q + k // 2::8].translate(bytes(w[k] for w in t[q]))
    return bytes(out)


signed = lambda s: " ".join(f"{x - 256 if x > 127 else x:3d}" for x in s)


def row(which=2):
    for n, (levels, index) in enumerate(groups()):
        if n == which:
            r, t = index[:8], tables(levels)
            print(f"{'a row of the file, 8 bytes':34}{r.hex(' ')}")
            print(f"{'4 bits at a time, 16 look-ups':34}{signed(one_by_one(levels, r))}")
            print(f"{'a whole byte at a time, 8':34}{signed(by_bytes(levels, r))}")
            print(f"{f'  byte {r[0]:02x} finds four':34}{signed(t[0][r[0]])}   the first two count")
            print(f"{f'  byte {r[1]:02x} finds four':34}{signed(t[0][r[1]])}   the last two count")
    rows = same = 0
    for levels, index in groups():
        a, c = one_by_one(levels, index), by_bytes(levels, index)
        rows += len(index) // 8
        same += sum(a[i:i + 16] == c[i:i + 16] for i in range(0, len(a), 16))
    print(f"all rows of the network: {rows:,}, the same both ways: {same:,}")


def count():
    s = open(LOOPS).read()
    print(f"{'the inner loop':32}{'instructions':>13}{'weights':>9}{'for 16 weights':>16}")
    for name, a, z, weights in (("4 bits at a time", ".Lcb4_row:", ".Lcb4_done:", 16), ("a whole byte at a time", "loopgtz a5, .Lcr_done", ".Lcr_done:", 32)):
        body = s[s.index(a) + len(a):s.index(z, s.index(a) + len(a))]
        n = sum(bool(re.match(r"\s+[a-z]", l)) for l in body.split("\n")[1:])
        print(f"{name:32}{n:13}{weights:9}{16 * n / weights:16.1f}")


def sizes():
    packed = whole = four = 0
    for kind, C, N, K, wf, _ in layers():
        n = C * K if kind == 1 else C * N
        size = N // 16 * (256 + 8 * C) if wf else n
        packed, whole, four = packed + size, whole + n, four + (n if wf else 0)
    print(f"weights of the network            {whole:12,}\nof them packed as 4 bits          {four:12,}\nbytes in the file                 {packed:12,}\nbytes with 8 bits for each        {whole:12,}\n8 MB of PSRAM                     {8 << 20:12,}")


{"row": row, "count": count, "sizes": sizes}.get((sys.argv + [""])[1], lambda: sys.exit(__doc__))()
