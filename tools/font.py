#!/usr/bin/env python3
"""Makes the font of the screens: components/thai_stt/font/SarabunForms-Medium.ttf.

LVGL draws one glyph per character and knows nothing about Thai, where a tone mark stands further left over a tall letter and
higher over an upper vowel. The Sarabun font has glyphs for all these cases, but no characters that lead to them. This script
gives them characters in the private area of Unicode, from which components/thai_stt/thai_text.h then picks the right ones. It
also draws three icons: a microphone, a closed microphone and the three bars of a menu.

    font.py make Sarabun-Medium.ttf OUT.ttf     the whole font, from the original
    font.py icons FONT.ttf                      only the icons, once more
    font.py check FONT.ttf TEXT.txt             does thai_text.h choose what HarfBuzz would choose, for every syllable of a text?

Needs fonttools and skia-pathops, for the check also uharfbuzz and a C++ compiler:
    uv run --with fonttools --with skia-pathops --with uharfbuzz python tools/font.py ...
"""

import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import pathops
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

THAI_TEXT = Path(__file__).resolve().parent.parent / "components" / "thai_stt" / "thai_text.h"
TONES = range(0xE48, 0xE4C)
LEFT = 190  # thousandths of the letter size: so far left a raised mark stands over a tall letter


# ---- Thai: characters for the glyphs that have none ----


def forms(font):
    """{character: name of a glyph that is already in the font}, as thai_text.h expects them"""
    glyphs = set(font.getGlyphOrder())
    found = {}
    for code in range(0xE31, 0xE4F):
        for ending, first in ((".narrow", 0xF700), (".small", 0xF780)):  # further left; higher
            if f"uni{code:04X}{ending}" in glyphs:
                found[code - 0xE00 + first] = f"uni{code:04X}{ending}"
    for tone in TONES:  # together with the ring of sara am
        found[tone - 0xE00 + 0xF6C0] = f"uni0E4D{tone:04X}"
        found[tone - 0xE00 + 0xF6D0] = f"uni0E4D{tone:04X}.narrow"
    found |= {  # consonants without their lower part, when a vowel stands there
        0xF70D: "yoYingthai.less",
        0xF710: "thoThanthai.less",
        0xF70E: "doChadathai.short",
        0xF70F: "toPatakthai.short",
        0xF72C: "loChulathai.short",
    }
    return found


def add_raised_and_left(font):
    """Marks that are both raised and further left: the font has none, HarfBuzz places them by an anchor."""
    glyphs = font.getGlyphSet()
    added = {}
    for code in range(0xE48, 0xE4D):
        name = f"uni{code:04X}.small.narrow"
        outline, pen = DecomposingRecordingPen(glyphs), TTGlyphPen(None)
        glyphs[f"uni{code:04X}.small"].draw(outline)
        outline.replay(TransformPen(pen, (1, 0, 0, 1, -LEFT, 0)))
        font["glyf"][name] = pen.glyph()
        font["hmtx"][name] = (0, 0)  # no width: it stands over the letter before it
        font["hmtx"][name] = (0, getattr(font["glyf"][name], "xMin", 0))
        added[code - 0xE00 + 0xF790] = name
    return added


def rename(font):
    """A changed font must not carry the original's name (SIL Open Font License)."""
    for entry in font["name"].names:
        if entry.nameID in (1, 3, 4, 6, 16):
            new = "SarabunForms" if entry.nameID == 6 else "Sarabun Forms"
            entry.string = entry.toUnicode().replace("Sarabun", new)


# ---- the icons, on a square of 1000 units ----


def toward(start, end, distance):
    """The point so far from start on a horizontal or vertical line to end."""
    length = abs(end[0] - start[0]) + abs(end[1] - start[1])
    return tuple(a + (b - a) * distance / length for a, b in zip(start, end))


def path(*shapes):
    """Closed shapes of straight lines. A corner (x, y, r) is rounded with the radius r."""
    curve = 0.5523  # the handles of a Bézier curve that looks like a quarter of a circle
    result = pathops.Path()
    pen = result.getPen()
    for shape in shapes:
        corners = []
        for i, (x, y, *radius) in enumerate(shape):
            here, before, after = (x, y), shape[i - 1][:2], shape[(i + 1) % len(shape)][:2]
            if radius and radius[0]:
                r = radius[0]
                handle = r * (1 - curve)
                corners.append((toward(here, before, r), toward(here, before, handle), toward(here, after, handle), toward(here, after, r)))
            else:
                corners.append((here,) * 4)
        pen.moveTo(corners[0][3])
        for start, handle_1, handle_2, end in corners[1:] + corners[:1]:
            pen.lineTo(start)
            if start != end:
                pen.curveTo(handle_1, handle_2, end)
        pen.closePath()
    return result


def box(left, bottom, right, top, radius=0):
    return [(left, bottom, radius), (right, bottom, radius), (right, top, radius), (left, top, radius)]


def stroke(start, end, w):
    """A thick line up to the right."""
    (x, y), (X, Y) = start, end
    return [(x - w, y - w), (x + w, y - w), (X + w, Y - w), (X + w, Y + w), (X - w, Y + w), (x - w, y + w)]


def microphone():
    ring = pathops.op(path(box(130, 190, 630, 690, 250)), path(box(205, 265, 555, 690, 175), box(100, 440, 660, 720)), pathops.PathOp.DIFFERENCE)
    shape = path(box(270, 330, 490, 780, 110))
    for part in (ring, path(box(342, 60, 418, 230)), path(box(240, 40, 520, 110, 20))):  # what holds it, the stand, the foot
        shape = pathops.op(shape, part, pathops.PathOp.UNION)
    return shape


def closed_microphone():
    """Crossed out, with a gap on both sides of the line."""
    gap, line = path(stroke((60, 60), (700, 740), 75)), path(stroke((60, 60), (700, 740), 32))
    return pathops.op(pathops.op(microphone(), gap, pathops.PathOp.DIFFERENCE), line, pathops.PathOp.UNION)


def bars():
    return path(*(box(110, y, 650, y + 80, 20) for y in (120, 330, 540)))


def add_icons(font):
    for code, name, shape in ((0xF130, "mic", microphone()), (0xF131, "mic.shut", closed_microphone()), (0xF0C9, "bars", bars())):
        shape.simplify(fix_winding=True)
        pen = TTGlyphPen(None)
        shape.draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
        glyph = pen.glyph()
        if name not in font.getGlyphOrder():
            font.setGlyphOrder(font.getGlyphOrder() + [name])
        font["glyf"][name] = glyph
        glyph.recalcBounds(font["glyf"])
        font["hmtx"][name] = (760, glyph.xMin)
        for table in font["cmap"].tables:
            if table.isUnicode():
                table.cmap[code] = name


# ---- the check against HarfBuzz ----


def our_choice(syllables):
    """What thai_text.h makes of each syllable: lists of characters."""
    program = f"""
        #include "{THAI_TEXT}"
        #include <cstdio>
        #include <iostream>
        using namespace esphome::thai_stt;
        int main() {{
          for (std::string line; std::getline(std::cin, line); puts(""))
            for (auto c : shape(codes(line))) printf("%x ", (unsigned) c);
        }}"""
    with tempfile.TemporaryDirectory() as folder:
        source, binary = Path(folder, "shape.cpp"), Path(folder, "shape")
        source.write_text(program)
        subprocess.run(["c++", "-std=c++20", "-O1", "-Wall", "-o", binary, source], check=True)
        done = subprocess.run([binary], input="\n".join(syllables) + "\n", capture_output=True, text=True, check=True)
    return [[int(c, 16) for c in line.split()] for line in done.stdout.splitlines()]


def check(font_file, text_file):
    import uharfbuzz as hb

    font = TTFont(font_file)
    names, order, widths = font.getBestCmap(), font.getGlyphOrder(), font["hmtx"]
    shaper = hb.Font(hb.Face(hb.Blob.from_file_path(font_file)))
    text = Path(text_file).read_text(encoding="utf-8")
    syllables = [s for s, _ in Counter(re.findall("[ก-ฮ][ัิ-ฺ็-๎]*ำ?", text)).most_common()]
    plain = lambda name: name.replace(".small.narrow", ".small")  # ours; HarfBuzz moves the other one
    other = moved = 0
    for syllable, codes in zip(syllables, our_choice(syllables)):
        ours, x = {}, 0
        for name in (names.get(code, "?") for code in codes):
            ours[plain(name)] = x - LEFT * (name != plain(name))
            x += widths[name][0] if name in widths.metrics else 0
        buffer = hb.Buffer()
        buffer.add_str(syllable)
        buffer.guess_segment_properties()
        hb.shape(shaper, buffer)
        theirs, x = {}, 0
        for info, position in zip(buffer.glyph_infos, buffer.glyph_positions):
            theirs[order[info.codepoint]] = (x + position.x_offset, position.y_offset)
            x += position.x_advance
        if set(ours) != set(theirs):
            other += 1
            print(f"other glyphs: {syllable}  here {sorted(ours)}, HarfBuzz {sorted(theirs)}")
            continue
        distance = max(max(abs(x - ours[name]), abs(y)) for name, (x, y) in theirs.items())
        if distance > 60:
            moved += 1
            print(f"moved by {distance}/1000: {syllable}")
    print(f"{len(syllables)} different syllables: {other} with other glyphs, {moved} with a glyph more than 0.06 of the letter size away")
    return other == 0


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "make":
        font = TTFont(sys.argv[2])
        characters = forms(font)
        characters |= add_raised_and_left(font)
        for table in font["cmap"].tables:
            if table.isUnicode():
                table.cmap.update(characters)
        rename(font)
        add_icons(font)
        font.save(sys.argv[3])
        print(f"{sys.argv[3]}: {len(characters)} forms of Thai letters and marks, 3 icons")
    elif len(sys.argv) == 3 and sys.argv[1] == "icons":
        font = TTFont(sys.argv[2])
        add_icons(font)
        font.save(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "check":
        sys.exit(not check(sys.argv[2], sys.argv[3]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
