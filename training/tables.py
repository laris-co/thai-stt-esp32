"""tables.py writes components/thai_stt/pieces.h: what every output of the network adds to the text"""

from sets import C_CODE, units


def in_c(text):
    """a string for C; everything but plain ASCII as octal numbers"""
    plain = [char.isascii() and char.isprintable() and char not in '"\\' for char in text]
    return "".join(c if ok else "".join(f"\\{byte:03o}" for byte in c.encode()) for c, ok in zip(text, plain))


def main():
    pieces = units()[0]
    names = ["" if i == pieces.unk_id() else pieces.id_to_piece(i) for i in range(len(pieces))]
    lines = [f'    "{in_c(name)}",  // {i} {name}\n' for i, name in enumerate(names)]
    head = f"// made by tables.py thai\n#pragma once\n#define PIECES {len(names)}\n"
    head += "static const char *const PIECE[PIECES] = {\n"
    with open(f"{C_CODE}/pieces.h", "w", encoding="utf8") as f:
        f.write(head + "".join(lines) + "};\n")
    print(len(names), "pieces")


if __name__ == "__main__":
    main()
