#pragma once
// Thai on a display without a text shaper. The marks above and below a consonant have several forms: raised over a vowel sign, moved to the
// left next to a tall consonant, lowered or cut where there is a tail. test/font.py gives those forms codes of their own (below), shape() picks them.
#include <cstdint>
#include <string>
#include <vector>

namespace esphome::thai_stt {

constexpr uint32_t LEFT = 0xF700 - 0xE00;     // U+F731..: the mark moved left, for ป ฝ ฟ
constexpr uint32_t FAR = 0xF780 - 0xE00;      // U+F7B8..: tone marks raised, lower vowels lowered
constexpr uint32_t FAR_LEFT = 0xF790 - 0xE00; // U+F7D8..: tone marks raised and moved left
constexpr uint32_t RING = 0xF6C0 - 0xE00;     // U+F708..: the ring of ำ together with a tone mark; +0x10 = moved left
constexpr uint32_t CUT = 0xF700 - 0xE00;      // U+F70D..: ญ ฐ without their tail, ฎ ฏ with a short one; U+F72C: ฬ with a short head
constexpr uint32_t WORD = 0x200B;             // zero-width space: here a word ends and a line may end

inline std::vector<uint32_t> codes(const std::string &s) {
  std::vector<uint32_t> r;
  for (size_t i = 0; i < s.size();) {
    const uint8_t c = s[i];
    const int n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    uint32_t v = n == 1 ? c : c & (0x7F >> n);
    for (int k = 1; k < n && i + k < s.size(); k++) v = v << 6 | (s[i + k] & 0x3F);
    r.push_back(v), i += n;
  }
  return r;
}

inline void put(std::string &s, uint32_t c) {
  if (c < 0x80) s += char(c);
  else if (c < 0x800) s += char(0xC0 | c >> 6), s += char(0x80 | (c & 63));
  else s += char(0xE0 | c >> 12), s += char(0x80 | (c >> 6 & 63)), s += char(0x80 | (c & 63));
}

// the network hears no spaces; between Thai and Latin letters people write one
inline std::string spaced(const std::string &s) {
  std::string r;
  uint32_t was = 0;
  for (uint32_t c : codes(s)) {
    if (was && was != ' ' && c != ' ' && (was < 0x80) != (c < 0x80)) r += ' ';
    put(r, was = c);
  }
  return r;
}

inline bool is_upper(uint32_t c) { return c == 0xE31 || (c >= 0xE34 && c <= 0xE37) || c == 0xE47 || c == 0xE4D; }
inline bool is_tone(uint32_t c) { return c >= 0xE48 && c <= 0xE4C; }
inline bool is_lower(uint32_t c) { return c >= 0xE38 && c <= 0xE3A; }
inline bool is_mark(uint32_t c) { return is_upper(c) || is_tone(c) || is_lower(c) || c == 0xE4E; }

// Thai writes no spaces between words. `table` (font/breaks.bin, learned from texts that a program had cut into words) holds for groups of three and
// four letters around a gap how much they speak for the end of a word; WORD goes where the sum is high: 96 of 100 of these are right.
inline std::vector<uint32_t> words(const std::vector<uint32_t> &s, const int8_t *table) {
  static constexpr int8_t FROM[8] = {-2, -1, 0, -4, -3, -2, -1, 0}, MANY[8] = {3, 3, 3, 4, 4, 4, 4, 4};
  const int n = s.size();
  const auto kind = [&](int i) -> uint32_t { return i >= 0 && i < n && s[i] >= 0xE01 && s[i] <= 0xE4E ? s[i] - 0xE00 : 0; };
  std::vector<uint32_t> out;
  for (int i = 0; i < n; i++) {
    if (i && ((s[i] >= 0xE01 && s[i] <= 0xE2E) || (s[i] >= 0xE40 && s[i] <= 0xE44))) {
      int sum = 0;
      for (int g = 0; g < 8; g++) {
        uint32_t v = 0;
        for (int k = 0; k < MANY[g]; k++) v = (v ^ kind(i + FROM[g] + k)) * 16777619u, v ^= v >> 13;
        sum += table[g * 8192 + (v >> 19)];
      }
      if (sum > 20) out.push_back(WORD);
    }
    out.push_back(s[i]);
  }
  return out;
}

inline std::vector<uint32_t> shape(const std::vector<uint32_t> &in) {
  std::vector<uint32_t> out;
  for (size_t i = 0; i < in.size();) {
    const uint32_t base = in[i];
    if (base < 0xE01 || base > 0xE2E) { out.push_back(base), i++; continue; }
    size_t j = i + 1;
    bool up = false, low = false;
    while (j < in.size() && is_mark(in[j])) up |= is_upper(in[j]), low |= is_lower(in[j]), j++;
    const bool tall = base == 0xE1B || base == 0xE1D || base == 0xE1F, am = j < in.size() && in[j] == 0xE33;
    out.push_back((low && base >= 0xE0D && base <= 0xE10) || (up && base == 0xE2C) ? base + CUT : base);
    bool ring = false;
    for (size_t k = i + 1; k < j; k++) {
      const uint32_t m = in[k];
      if (is_tone(m) && up) out.push_back(m + (tall ? FAR_LEFT : FAR));
      else if (is_tone(m) && am && m != 0xE4C) out.push_back(m + RING + (tall ? 0x10 : 0)), ring = true;
      else out.push_back(tall && !is_lower(m) && m != 0xE4E ? m + LEFT : m);
    }
    if (am) {
      if (!ring) out.push_back(0xE4D + (tall ? LEFT : 0));
      out.push_back(0xE32), j++;
    }
    i = j;
  }
  return out;
}

// Line breaks: at a space or a WORD. Where a line has neither, before a consonant or a leading vowel (เแโใไ): never before a mark or a vowel that belongs
// to the consonant in front, never right after a leading vowel. advance(code, next) = width in pixels.
template<typename F> std::string wrap(const std::vector<uint32_t> &in, int width, F advance) {
  std::string out;
  std::vector<uint32_t> s, line;
  std::vector<bool> ends;                                                    // a word ends before s[i]
  for (size_t i = 0; i < in.size(); i++)
    if (in[i] != WORD) s.push_back(in[i]), ends.push_back(i && in[i - 1] == WORD);
  int w = 0, ok = 0, word = 0;                                               // the last places in `line` where it may end
  auto flush = [&](size_t n) { for (size_t i = 0; i < n; i++) put(out, line[i]); };
  for (size_t i = 0; i < s.size(); i++) {
    const uint32_t c = s[i], before = line.empty() ? 0 : line.back();
    const bool starts = (c >= 0xE01 && c <= 0xE2E) || (c >= 0xE40 && c <= 0xE44) || (c >= 0xF70D && c <= 0xF710) || c == 0xF72C, leads = before >= 0xE40 && before <= 0xE44;
    if (!line.empty() && !leads && starts) ok = line.size();
    if (!line.empty() && (ends[i] || before == ' ')) word = line.size();
    const int a = advance(c, i + 1 < s.size() ? s[i + 1] : 0);
    if (c == '\n') { flush(line.size()), out += '\n', line.clear(), w = ok = word = 0; continue; }
    if (w + a > width && !line.empty()) {
      const size_t cut = word * 3 > (int) line.size() ? word : ok ? ok : line.size();   // a word end near the start would leave a stub
      flush(cut), out += '\n', line.erase(line.begin(), line.begin() + cut), w = ok = word = 0;
      while (!line.empty() && line.front() == ' ') line.erase(line.begin());
      for (size_t k = 0; k < line.size(); k++) w += advance(line[k], k + 1 < line.size() ? line[k + 1] : c);
      if (line.empty() && c == ' ') continue;
    }
    line.push_back(c), w += a;
  }
  flush(line.size());
  return out;
}

inline std::string text(const std::vector<uint32_t> &v) { std::string s; for (uint32_t c : v) put(s, c); return s; }

}  // namespace esphome::thai_stt
