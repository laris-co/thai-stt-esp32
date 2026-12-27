#!/usr/bin/env python3
"""emulator.py MODEL.mmrt FILE.lm OUT PORT      the PC's side of emulator.sh: gives the board the sentences of speech/ and what the same C code writes down here,
and turns what its panel shows into pictures."""

import pathlib
import struct
import sys
import urllib.parse
import wave
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from pc import write_down  # noqa: E402

W, H = 240, 320  # the panel, upright
FILES = {}
STARTS = []


def png(path, w, h, rows):
    def part(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    head = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + part(b"IHDR", head) + part(b"IDAT", zlib.compress(b"".join(b"\0" + r for r in rows))) + part(b"IEND", b""))


def rgb(v):
    return bytes(((v >> 11) * 255 // 31, (v >> 5 & 63) * 255 // 63, (v & 31) * 255 // 31))


class Board(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def answer(self, data=b""):
        self.send_response(200 if data is not None else 404)
        self.send_header("Content-Length", str(len(data or b"")))
        self.end_headers()
        self.wfile.write(data or b"")

    def do_GET(self):
        if self.path == "/start":  # which start of the board is it?
            STARTS.append(self.path)
            return self.answer(str(len(STARTS)).encode())
        self.answer(FILES.get(self.path))

    def do_POST(self):  # the panel, turned back to how a person sees it
        u = urllib.parse.urlparse(self.path)
        angle = int(urllib.parse.parse_qs(u.query)["angle"][0])
        px = struct.unpack(f">{W * H}H", self.rfile.read(W * H * 2))
        w, h = (H, W) if angle % 180 else (W, H)
        at = {0: lambda x, y: (x, y), 90: lambda x, y: (W - 1 - y, x), 180: lambda x, y: (W - 1 - x, H - 1 - y), 270: lambda x, y: (y, H - 1 - x)}[angle]
        rows = [b"".join(rgb(px[j * W + i]) for i, j in (at(x, y) for x in range(w))) for y in range(h)]
        png(out / (pathlib.PurePath(u.path).name + ".png"), w, h, rows)
        self.answer()


model, lm, out, port = sys.argv[1:]
out = pathlib.Path(out)
sounds = []
for f in sorted((HERE / "speech").glob("*.wav")):
    with wave.open(str(f)) as w:
        sounds.append(w.readframes(w.getnframes()))
for i, (sound, (_, text)) in enumerate(zip(sounds, write_down(model, lm, sounds)), 1):
    FILES[f"/{i}.raw"], FILES[f"/{i}.txt"] = sound, text.encode()
FILES["/count"] = str(len(sounds)).encode()
print("ready", flush=True)
ThreadingHTTPServer(("127.0.0.1", int(port)), Board).serve_forever()
