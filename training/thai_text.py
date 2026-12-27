"""Thai text for a small speech network: one spelling for one sound, no spaces, numbers as words.

clean(text)         what the network learns to write: marks in one fixed order, digits read out, no punctuation
clean_words(words)  the same for a text that is cut into words already (Porjai): "X X" becomes "Xๆ", as usual in Thai
OK                  what a label may hold once it is clean

Another language needs another clean() and another OK here, and other characters in units.py.
"""

import re
import unicodedata

DIGITS = "ศูนย์ หนึ่ง สอง สาม สี่ ห้า หก เจ็ด แปด เก้า".split()
PLACES = ["", "สิบ", "ร้อย", "พัน", "หมื่น", "แสน"]
THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
OK = re.compile("^[\u0e01-\u0e3a\u0e40-\u0e4ea-z]+$")


def integer(n: int) -> str:
    """a whole number in Thai words"""
    if n == 0:
        return DIGITS[0]
    if n >= 1_000_000:
        rest = n % 1_000_000
        return integer(n // 1_000_000) + "ล้าน" + (integer(rest) if rest else "")
    text, out = str(n), ""
    for i, char in enumerate(text):
        place, digit = len(text) - 1 - i, int(char)
        if not digit:
            continue
        if place == 1:  # ten is สิบ, not one ten; twenty has a word of its own for two
            out += {1: "สิบ", 2: "ยี่สิบ"}.get(digit, DIGITS[digit] + "สิบ")
        elif place == 0:  # a one after a ten is เอ็ด
            out += "เอ็ด" if digit == 1 and len(text) > 1 and text[-2] != "0" else DIGITS[digit]
        else:
            out += DIGITS[digit] + PLACES[place]
    return out


def number(match: re.Match) -> str:
    """a number as it is read aloud; phone numbers and codes digit by digit"""
    whole, _, fraction = match.group(0).replace(",", "").partition(".")
    if (len(whole) > 1 and whole[0] == "0") or len(whole) > 13:
        words = "".join(DIGITS[int(char)] for char in whole)
    else:
        words = integer(int(whole))
    return words + ("จุด" + "".join(DIGITS[int(char)] for char in fraction) if fraction else "")


def repair(text: str) -> str:
    """marks in their usual order, digits as 0-9, lower case, nothing invisible"""
    text = unicodedata.normalize("NFC", text).translate(THAI_DIGITS).lower()
    text = re.sub("[\u200b-\u200f\u2060\ufeff\u00ad]", "", text)
    text = re.sub("\u0e4d([\u0e48-\u0e4b]?)\u0e32", "\\1\u0e33", text)  # nikhahit (+ tone) + sara aa = (tone +) sara am
    text = re.sub("([\u0e48-\u0e4b])\u0e4d\u0e32", "\\1\u0e33", text)
    text = text.replace("\u0e40\u0e40", "\u0e41")  # two sara e, typed for one sara ae
    text = re.sub("([\u0e48-\u0e4b])([\u0e31\u0e34-\u0e3a\u0e47])", "\\2\\1", text)  # the vowel stands before the tone
    return re.sub("([\u0e31\u0e33-\u0e3a\u0e47-\u0e4e])\\1+", "\\1", text)  # a mark typed twice


def keep(text: str) -> str:
    """only letters, marks and numbers"""
    return "".join(char for char in text if unicodedata.category(char)[0] in "LMN")


def clean(text: str) -> str:
    text = repair(text).replace("%", "เปอร์เซ็นต์").replace("ฯลฯ", "และอื่นๆ")
    return keep(re.sub(r"\d[\d,]*(?:\.\d+)?", number, text))


def clean_words(words) -> str:
    out, before = [], None
    for word in map(clean, words):
        out.append("ๆ" if len(word) > 1 and word == before else word)
        before = word
    return "".join(out)


if __name__ == "__main__":
    CHECKS = {
        "1767": "หนึ่งพันเจ็ดร้อยหกสิบเจ็ด",
        "21": "ยี่สิบเอ็ด",
        "101": "หนึ่งร้อยหนึ่ง",
        "11": "สิบเอ็ด",
        "1": "หนึ่ง",
        "10": "สิบ",
        "3.14": "สามจุดหนึ่งสี่",
        "2,500,000": "สองล้านห้าแสน",
        "0812": "ศูนย์แปดหนึ่งสอง",
        "๕๐%": "ห้าสิบเปอร์เซ็นต์",
        "1000000": "หนึ่งล้าน",
        "นํ้า": "น้ำ",
        "น้ํา": "น้ำ",
        "เเมว": "แมว",
        "Go Pro ดี!": "goproดี",
        "ที่ี": "ที่",
    }
    for text, expected in CHECKS.items():
        assert clean(text) == expected, (text, clean(text), expected)
    assert clean_words("ไป เรื่อย เรื่อย เพื่อ".split()) == "ไปเรื่อยๆเพื่อ"
    print(f"thai_text: {len(CHECKS) + 1} checks ok")
