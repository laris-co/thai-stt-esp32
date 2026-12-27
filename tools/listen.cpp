// listen.h on a PC, with the real recogniser and the time that it takes on a chip. listen.py builds and starts this.
//   listen MODEL LM sound.raw [press release]...      16 kHz mono; the knob is held between these seconds. MUTE="from to": the microphone is closed.
//                                                     SINGLE=1: one sentence at a time on the screen
// Prints what the screen would show and when. Every text is computed once more in one go, from the same sound: the checksums must be the same.
#define THAI_STT_APP
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "esp_heap_caps.h"
extern "C" {
#include "mmrt.h"
}
#include "listen.h"

static std::vector<int16_t> sound;
static std::vector<std::pair<double, double>> knob;
static std::pair<double, double> shut{1e9, 0};
static size_t at = 0;
static bool woken = false;
static double busy = 0;                                      // seconds that the recogniser has worked and the microphone has not heard yet
static double per_step = 0;

bool screen_off() { return false; }
static void wake() { woken = true; }
static void hurry(bool) {}
static double now() { return at / (double) RATE; }

static bool mic() {                                          // 20 ms more
  if (at + CHUNK > sound.size()) return false;
  bool held = false;
  for (auto [a, b] : knob) held |= now() >= a && now() < b;
  static bool was = false;
  if (held != was) s_want = was = held;                      // as input.cpp: at the press and at the release only
  s_mute = now() >= shut.first && now() < shut.second;
  static State before = LOADING;
  feed(sound.data() + at, CHUNK), at += CHUNK;
  if (s_state != before) {
    static const char *const names[] = {"loading", "ready", "listening", "thinking", "failed"};
    if (getenv("STATES")) printf("%7.2f   %s%s\n", now(), names[s_state], s_state == LISTENING && s_by_voice ? " (a voice)" : "");
    before = s_state;
  }
  return true;
}

static void step(int, const mmrt_op_t *, const int8_t *, int, int) {   // the engine has done one more step of the network
  for (busy += per_step; busy >= 0.02; busy -= 0.02) mic();
}

static std::vector<char> all(const char *f) {
  FILE *h = fopen(f, "rb");
  if (!h) perror(f), exit(2);
  std::vector<char> v;
  char b[65536];
  for (size_t n; (n = fread(b, 1, sizeof(b), h));) v.insert(v.end(), b, b + n);
  fclose(h);
  return v;
}

static double first(const std::vector<int16_t> &x, int n) {   // seconds up to where the first word begins, by looks at more and more of it
  stt_out_t o;
  for (int k = 8 * FRAME; k < n + 2 * FRAME; k += 2 * FRAME)
    if (stt_begin(), !stt_so_far(x.data(), std::min(k, n), &o, nullptr) && o.said) return o.first * FRAME / (double) RATE;
  return 1e9;
}

static int steps = 0;
static void count(int, const mmrt_op_t *, const int8_t *, int, int) { steps++; }

int main(int c, char **v) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const auto model = all(v[1]), words = all(v[2]), raw = all(v[3]);
  char *m = (char *) heap_caps_aligned_alloc(64, model.size(), 0), *w = (char *) heap_caps_aligned_alloc(64, words.size(), 0);
  memcpy(m, model.data(), model.size()), memcpy(w, words.data(), words.size());
  if (stt_open(m, model.size()) || stt_lm(w, words.size())) return fprintf(stderr, "not the files for this version\n"), 1;
  sound.assign((const int16_t *) raw.data(), (const int16_t *) (raw.data() + raw.size() / 2 * 2));
  for (int i = 4; i + 1 < c; i += 2) knob.push_back({atof(v[i]), atof(v[i + 1])});
  s_pcm = (int16_t *) calloc(MOST, 2), s_ring = (int16_t *) calloc(KEPT, 2);
  mmrt_trace = count, stt_pcm(s_pcm, RATE, &s_out), mmrt_trace = step;
  const char *const force = getenv("VOICE");
  if (force) s_auto = *force != '0';
  if (getenv("MUTE")) sscanf(getenv("MUTE"), "%lf %lf", &shut.first, &shut.second);
  s_single = getenv("SINGLE");
  if (getenv("PATIENCE")) s_patience = atoi(getenv("PATIENCE"));
  double pace = 0.07, each = 0.03;                           // seconds of computing: for every second of sound, and for every look besides
  if (getenv("PACE")) each = 0, sscanf(getenv("PACE"), "%lf %lf", &pace, &each);
  s_state = READY;
  int bad = 0, texts = 0, taken = 0;
  int64_t spoken = -1;                                       // the end of the last recording with words
  double last = -1e9;                                        // the end of its last word, in seconds
  while (mic()) {
    if (!woken) continue;
    woken = false;
    per_step = (s_fill / (double) RATE * pace + each) / steps;
    int error = 0;
    const bool done = turn(&error);
    if (s_part) printf("%7.2f   ... %s%s\n", now(), follows() ? "+ " : "", s_sofar.text), s_part = false;
    if (!done) continue;
    const auto out = s_out;
    const int n = s_fill, look = s_taken;                    // look: this text was there before the recording ended
    std::vector<int16_t> copy(s_pcm, s_pcm + std::max(n, look));
    mmrt_trace = nullptr, stt_begin();
    const int again = look ? stt_so_far(copy.data(), look, &s_out, nullptr) : stt_pcm(copy.data(), n, &s_out);
    if (nobody(s_out)) s_out.text[0] = 0;
    mmrt_trace = step, stt_begin(), taken += look != 0;
    if (error || again || out.crc != s_out.crc || strcmp(out.text, s_out.text)) bad++, printf("%7.2f   DIFFERENT in one go: %08x %s\n", now(), (unsigned) s_out.crc, s_out.text);
    if (out.text[0]) {                                       // the words before it must stay on the screen when the rest between the two was short, and only then
      const int64_t rest = (int64_t) s_began - spoken;
      mmrt_trace = nullptr;
      const double from = s_began / (double) RATE, words = s_single ? from + first(copy, look ? look : n) - last : 0;      // seconds without a word
      mmrt_trace = step, stt_begin();
      const bool wrong = s_single ? (words < 0.6 && !s_follows) || (words > 1 && s_follows) : spoken >= 0 && (rest < SAME) != s_follows;
      if (wrong) bad++, printf("%7.2f   WRONG: it %s the text before it, which ended %.2f s before\n", now(), s_follows ? "goes on with" : "wipes", s_single ? words : rest / (double) RATE);
      if (s_single && getenv("STATES")) printf("%7.2f   words from %.2f to %.2f, the last one before them at %.2f (first word by looks %.2f)\n", now(), from + out.first * FRAME / (double) RATE, from + out.said * FRAME / (double) RATE, last, words + last);
      spoken = s_ended, last = from + out.said * FRAME / (double) RATE, texts++;
    }
    printf("%7.2f %s %4.1f s  [%s]%s%s\n", now(), s_by_voice ? "voice" : "knob ", n / (double) RATE, out.text, s_follows ? " goes on" : "", s_due ? " and was cut" : look ? " at once" : "");
    s_state = READY;
  }
  printf("%s: %d texts, %d recordings, %d wrong, %d at once\n", bad ? "FAIL" : "ok", texts, (int) s_number, bad, taken);
  return bad != 0;
}
