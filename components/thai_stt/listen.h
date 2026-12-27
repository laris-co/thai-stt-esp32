// When a recording begins and ends, and what the recogniser does meanwhile: the same for every board. Nothing of a
// chip in here: listen.cpp runs this file on a PC, against recordings, at the speed of either chip. The two sides: feed() belongs to the microphone's
// task, turn() to the recogniser's.
//
// A recording begins with the key (a knob, a finger on the screen), or with a voice (voice.h). While it grows, the recogniser writes down again and again
// what is there so far: that is the text people see while they speak, and it tells noise from speech better than any measurement of loudness. In a
// recording that a voice began
//   - nothing was said so far: the beginning moves along, so that no word is cut when somebody does speak
//   - nothing more was said for 0.8 s: it has ended, however loud the room is; where something hums, after 1.6 s
// When somebody stops speaking, a look begins at once at all that was said. If nobody goes on, its text is the final one, and nobody has to wait for the
// whole recording to be computed once more: on an ESP32-S3 that would take a second for every five.
// People may speak for as long as they like. After 6 s a recording is cut in two as soon as the speaker rests, at 10 s in any case, there where it is
// quietest; with the key held also where nothing was said for 0.8 s and somebody then goes on, because the recogniser makes the loudest voice of a
// recording the measure of all: a soft sentence behind a loud one would get lost. What comes after the cut is the beginning of the next recording: the
// ring keeps it, and what is said while the first part is written down.
//
// s_mute closes the microphone, and closed means closed: the key does not open it, and nothing of that time gets anywhere, also not into what begins
// right after it. What was said before is still written down.
#pragma once
#ifdef THAI_STT_APP                                          // ESPHome puts every header of a component into its main.cpp: this one is for the app's own file only
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "state.h"
#include "stt.h"
#include "voice.h"

using namespace esphome::thai_stt;

enum Verdict : uint8_t { NONE, NOTHING, OVER, SILENT, SPLIT };
static constexpr int RATE = 16000, CHUNK = 320;                            // samples: 20 ms at a time
static constexpr int BEFORE = 4800, AFTER = 3200, MOST = BEFORE + 10 * RATE;   // 0.3 s from before the press, 0.2 s after the release, at most 10.3 s
static constexpr int KEPT = 8 * RATE;                                      // in the ring
static constexpr int LEAD = RATE * 6 / 10;                                 // a voice is noticed by its vowels: the consonants before the first one belong to it
static constexpr int STEP = RATE / 4, DOUBT = RATE * 3 / 2;                // new sound for the next look; this long without a word is noise
static constexpr int LATE = RATE * 8 / 10;                                 // but not its end: a word that began there may not be in the look's text yet
static constexpr float PAUSE = 0.8f;                                       // seconds without a word: OVER; twice as long: SILENT
static constexpr int MUTE = 15;                                            // and so many pieces of 20 ms without a voice: quick or soft words come late to the recogniser
static constexpr int TAIL = 10;                                            // pieces of the silence after the last word that belong to what comes next
static constexpr int TAP = 15, SOUNDS = 5, SENTENCE = 10;                  // pieces: held for less is a tap, a voice for less is a noise; with so many it is worth a text
static constexpr int FRAME = RATE * 8 / 100;                               // the network gives one answer for so many samples
static constexpr int LONG = 6 * RATE, REST = 5;                            // from here on a rest of so many frames (80 ms) is the place for a cut
static constexpr float SURE = 0.8f;                                        // a text less than e^0.8 = 2.2 times likelier than silence is nothing that anybody said
static constexpr float CERTAIN = 5;                                        // and one that is e^5 = 150 times likelier was said: nobody has to wait for a second look at it
static constexpr int STRONG = 14;                                          // if the voice is so many dB above the room: with a softer one the last word is now and then found by the second look only
static constexpr float STEADY = 3.0f;                                      // dB: a voice whose colour changes less than that in 80 ms hardly says a word (stt_moves),
static constexpr int CLEAR = 12;                                           // if it is so many dB above the room: a softer one loses its colour in the noise
static constexpr int SAME = 3 * RATE;                                      // a text that begins so soon after the last one goes on with it

static std::atomic<State> s_state{LOADING};
static std::atomic<bool> s_want{false}, s_all{false};                      // the key is held; the recording has ended
static std::atomic<int> s_early{0};                                        // samples: so long it has been held already when s_want says so
static std::atomic<bool> s_held{false};                                    // and so long that it is no tap any more
static std::atomic<bool> s_auto{true}, s_by_voice{false};                  // a voice alone begins a recording too; it began this one
static std::atomic<bool> s_mute{false};                                    // the microphone is closed
static std::atomic<int> s_fill{0}, s_number{0}, s_peak{0}, s_verdict{0};   // samples; which recording it is; 8 * number + Verdict
static std::atomic<int> s_empty{0}, s_known{0};                            // samples: a look at so many found NOTHING; so many of them are the beginning of this recording, too
static std::atomic<int> s_voiced{0}, s_loud{0};                            // samples of this recording: up to where a voice was heard last, or anything louder than the room
static std::atomic<bool> s_somebody{false};                                // a voice was heard in this recording
static std::atomic<bool> s_in_one{false};                                  // for tests: the key alone says where a recording ends, and all of it is computed in one go
static std::atomic<int> s_due{0};                                          // samples that wait for the next recording: somebody goes on speaking
static std::atomic<uint32_t> s_cut{0};                                     // 2048 * number + the piece before which this recording may be cut
static std::atomic<uint32_t> s_began{0}, s_ended{0}, s_spoken{0};           // in samples since the start: this recording, the end of it, the end of the last one with words
static std::atomic<bool> s_single{false};                                  // one sentence at a time on the screen, instead of what was said within 3 s as one text
static std::atomic<int> s_patience{900};                                   // ms, 600 to 900: after so long a silence what a voice began has ended, if its text is there by then
static std::atomic<uint32_t> s_first{0}, s_word{0};                        // the same clock: the first word of this recording (its beginning, until there is one), the end of the last word before it
static std::atomic<bool> s_part{false}, s_follows{false};                  // s_sofar has something new for the screen, which then sets this to false; s_out goes on with the text before
static std::atomic<int> s_turn{0}, s_told{0};                              // from the recogniser: the recording it works on; how much of it the last finished look went over, if its text is CERTAIN and the voice STRONG; otherwise 0
static std::atomic<bool> s_speaks{false};                                  // somebody is speaking, whether there is a recording or not
static std::atomic<float> s_level{0};
static uint8_t s_above[MOST / CHUNK];                                      // of every piece in s_pcm: how many dB a voice was above the room, 0: no voice
static int16_t *s_pcm, *s_ring;                                            // MOST and KEPT samples
static stt_out_t s_out, s_sofar;

static void wake();                                                        // the recogniser's task
static void hurry(bool on);                                                // it calls this around the work that somebody waits for: ahead of the screen, which is on the same core
static bool whole(int n);
bool screen_off();
// For a board that knows of its key only when it goes down and up. Letting go: was it a tap?
[[maybe_unused]] static void press() { s_held = false, s_want = true; }
[[maybe_unused]] static bool let_go() { return s_want = false, !s_held; }
// This recording goes on with the text of the last one. It may even begin before the end of that: the silence there belongs to both. Unsigned: the clock
// starts again after 74 hours. One sentence at a time: only when less than 0.8 s lie between the words, then it is the rest of a sentence that had to be cut
static bool follows() { return s_spoken && (s_single ? s_first - s_word + KEPT < uint32_t(KEPT + PAUSE * RATE) : s_began - s_spoken + KEPT < uint32_t(KEPT + SAME)); }

static int quietest(int from, int to) {                      // between these two samples: the piece in the middle of the quietest 0.1 s
  float five[5] = {}, sum = 0, least = 1e30f;
  int best = (from + to) / 2 / CHUNK;
  for (int p = from / CHUNK, i = 0; (p + 1) * CHUNK <= to; p++, i++) {
    float e = 0;
    for (int j = 0; j < CHUNK; j++) e += (float) s_pcm[p * CHUNK + j] * s_pcm[p * CHUNK + j];
    sum += e - five[i % 5], five[i % 5] = e;
    if (i >= 4 && sum < least) least = sum, best = p - 1;    // cut before the piece in the middle, p - 2, or right after it: the same
  }
  return best;
}

// ---- from the microphone's task only ----
static Voice s_voice;
static void feed(const int16_t *x, int n) {
  static uint32_t clock = 0;
  static int head = 0, fresh = 0, left = 0;                  // of the ring: where it goes on, how much of it is in no recording yet; how long this recording lasts if nothing happens
  static int held = 0, said = 0, heard = 0;                  // pieces with the key held, pieces with a voice: in this recording or, while the last one is being written down, for the next
  static bool was_held = false;
  static const int16_t none[CHUNK] = {};
  static uint8_t above[KEPT / CHUNK];                        // s_above for the ring
  Voice &voice = s_voice;
  const bool closed = s_mute;
  if (closed) x = none, voice.on = false, voice.voiced = voice.heard = 0;
  int top = 0;
  for (int i = 0; i < n; i++) top = std::max(top, std::abs((int) x[i]));
  const float now = std::sqrt(top / 32768.0f), was = s_level;
  s_level = was + (now - was) * (now > was ? 0.6f : 0.15f);

  const bool speaks = !closed && voice.hear(x, n) && s_auto && !screen_off();       // a dark board looks switched off
  static int down = 0;                                       // samples since s_want
  down = s_want ? down + n : 0;
  const int early = down ? s_early + down - n : 0;           // so long the key has been held
  const bool key = early >= TAP * CHUNK, want = key && !closed;      // less may be a tap, which begins nothing and cuts nothing
  if (key) s_held = true;
  if (want && !was_held) held = std::max(held, early / CHUNK);
  held += want, was_held = want;
  said += speaks ? std::max(0, voice.heard - heard) : 0, heard = speaks ? voice.heard : 0;
  s_speaks = speaks;
  const uint8_t loud = closed || voice.mute ? 0 : (uint8_t) std::min(99.0f, voice.level - voice.room + 0.5f);        // at least LOUD
  State state = s_state;
  const int v = s_verdict.exchange(0);
  const Verdict verdict = state == LISTENING && v >> 3 == s_number ? Verdict(v & 7) : NONE;
  int known = 0;
  if (verdict == NOTHING && s_by_voice) {                    // the beginning moves along
    const int since = s_fill - s_empty;                      // so much has come while the recogniser was at work
    state = s_state = READY, said = speaks ? said : 0;
    if (speaks && !want) s_due = std::min({KEPT, (int) s_fill, since + LATE}), known = std::max(0, s_due - since);
  }
  if (want && state == LISTENING && s_by_voice) {            // the key takes over from a voice
    const int before = s_fill - early;                       // so much of this recording is from before the press
    if (before < 2 * LEAD) {                                 // somebody pressed it to say just this
      s_by_voice = false, held += said >= SOUNDS ? TAP : 0;
    } else if (said >= SENTENCE) {                           // what was said before the press is a text of its own. The 0.3 s before it belong to both: a word
      const int end = before;                                // that stands there twice is better than one that is cut in the middle (14.8 letters wrong of 100
      fresh = s_fill - end + BEFORE, said = 0;               // against 16.1, 24 sentences with the key held from their middle on)
      s_voiced = std::min((int) s_voiced, end), s_loud = std::min((int) s_loud, end), s_fill = end, s_ended = s_began + end;
      state = s_state = THINKING, s_all = true, wake();
    } else {                                                 // or nothing
      state = s_state = READY, said = 0;
    }
  }

  if (!want && (state == LOADING || state == FAILED)) {      // no model yet, and the key has been let go: nobody could tell later what was said with it held
    held = 0;
    if (!s_auto) s_due = said = 0;
    static int ago = 0;                                      // samples since anybody spoke: what is nearly out of the ring is forgotten, or at "ready" the empty room would be written down
    if ((ago = speaks ? 0 : ago + n) > KEPT - RATE) ago = KEPT, s_due = said = 0;
  }
  const bool asks = want || (speaks && said);                // a voice counts as on for 0.7 s after its last sound: that alone begins nothing
  if (state != LISTENING && asks && !s_due) s_due = std::min(fresh, want ? std::min(KEPT - n, BEFORE + early) : LEAD);
  if (state == READY) {
    const bool by_key = want || held >= TAP;
    if (by_key || asks || (s_due && said >= SOUNDS)) {
      const int back = s_due;
      int peak = 0;
      for (int i = 0; i < back; i++) s_pcm[i] = s_ring[(head - back + i + KEPT) % KEPT], peak = std::max(peak, std::abs((int) s_pcm[i]));
      for (int i = 0; i < back / CHUNK; i++) s_above[i] = above[((head - back + KEPT) / CHUNK + i) % (KEPT / CHUNK)];
      s_fill = back, s_peak = peak, s_due = 0, s_voiced = s_loud = back, s_somebody = !by_key || voice.mute * CHUNK < back, s_began = clock - back, s_first = clock - back, s_known = known, s_number++, s_by_voice = !by_key, state = s_state = LISTENING;
    } else {
      s_due = held = said = 0;                               // a tap or a noise while the last one was being written down
    }
  }
  above[head / CHUNK] = loud;
  for (int i = 0; i < n; i++) s_ring[head] = x[i], head = (head + 1) % KEPT;        // always: after a tap the next press needs what was said in between
  clock += n, fresh = std::min(KEPT, fresh + n);
  const bool on = want || (speaks && (state != LISTENING || s_by_voice));
  left = on ? AFTER : closed ? 0 : left - n;                 // after the release 0.2 s more: the finger is often faster than the last syllable
  if (state != LISTENING) {
    if (s_due) s_due = std::min(KEPT, s_due + n);
    return;
  }

  const int at = s_fill, k = std::min(n, MOST - at), size = at + k;
  memcpy(s_pcm + at, x, k * 2);
  if (k) s_above[at / CHUNK] = loud;
  if (!voice.mute) s_voiced = size, s_somebody = true;       // both before s_fill: the other side must not take this piece for a quiet one
  if (!voice.quiet) s_loud = size;
  s_fill = size, s_peak = std::max((int) s_peak, top);
  const uint32_t c = s_cut;
  const int place = c >> 11 == (s_number & 0x1FFFFFu) ? (c & 2047) * CHUNK : 0;
  const bool told = s_by_voice && size - s_loud >= std::clamp<int>(s_patience, 600, 900) * (RATE / 1000) && s_turn == s_number && whole(s_told);
  int end = size;
  if (left <= 0 || told || (size == MOST && !on) || (s_by_voice && verdict == OVER && voice.mute >= MUTE && s_voiced > place)) {
    const bool word = s_by_voice ? said >= SOUNDS : held >= TAP;
    held = said = 0;
    if (!word) return s_state = READY, void();               // a noise, a tap
    fresh = std::min(fresh, std::max(voice.mute, s_by_voice ? Voice::PATIENCE : 0) * CHUNK);       // what came after the last vowel may be the first consonant of the next word
  } else if (s_by_voice && place && (verdict == SILENT || (verdict == OVER && voice.mute >= MUTE))) {
    end = std::min(size, place), fresh = at + n - end;       // where the look ends that says so: by now somebody may be speaking again
    const bool more = s_voiced > end + REST * CHUNK;
    held = 0, said = more ? SENTENCE : 0, s_due = more ? fresh : 0;      // it has words already: a press right now must not throw it away
  } else if (verdict == SPLIT || size == MOST || (place && !s_by_voice && verdict >= OVER && s_voiced > place + REST * CHUNK)) {      // the key is held, and somebody goes on after a rest
    end = place && place < size ? place : size - CHUNK;
    fresh = s_due = at + n - end, held = s_by_voice ? 0 : TAP, said = s_by_voice ? SENTENCE : 0;
  } else {
    return wake();                                           // there is something to do already
  }
  s_voiced = std::min((int) s_voiced, end), s_loud = std::min((int) s_loud, end), s_fill = end, s_ended = s_began + end, s_state = THINKING, s_all = true;
  wake();
}

// ---- from the recogniser's task only, whenever it was woken: true when s_out holds the text of a whole recording ----
static int s_look = 0;                                       // how much of the recording the look now goes over
static bool s_spoilt = false;                                // the last look was given up for a better one: this one may finish

static bool calm(int n) {                                    // somebody has stopped speaking well before the end of the first n samples. In a loud room that takes longer to tell
  return n >= s_voiced + MUTE * CHUNK && (n >= s_loud + SOUNDS * CHUNK || n >= s_voiced + 3 * MUTE * CHUNK);
}
static bool whole(int n) { return n == s_fill || (n < s_fill && n >= s_voiced + MUTE * CHUNK && n >= s_loud); }     // nothing was said after them
static int enough() {                                        // asked between two layers of the network: is this look still wanted?
  if (s_number != s_turn) return 1;
  const State state = s_state;
  if (state == LISTENING) return !s_spoilt && !calm(s_look) && calm(s_fill);     // somebody has just stopped speaking: the next look has it all
  // It has ended: the first look at all that was said will do. Later ones are there for OVER and SILENT: the same words, and more of the silence after them
  return state != THINKING || !whole(s_look) || whole(s_told);
}

// A chair, a cough, a hum begin a recording too, and now and then the network finds a word in it that nobody said. Two things tell such a text, and neither
// is enough alone. The network finds it hardly likelier than silence (stt_out_t.sure): but so it does with one of ten short words that somebody did say. And
// the sound keeps its colour (stt_moves): but so does one of six short words 12 dB above the room, and every second one from 2.5 m away. Both at once: one
// short word of a hundred close to the board, one of nine from 2.5 m. A voice less than CLEAR above the room loses its colour in the noise: nothing is held
// against that one. What goes in any case is a grunt, อืม, เอ๊ย, โอ้, or a single letter: that is what the network writes for any note that rises or falls,
// now and then with a good score. With the key held every text stays, unless there was no voice at all
static bool grunt(const char *t) {
  static const char *const all[] = {"อย", "อะ", "อา", "อาว", "อือ", "อืม", "อึม", "อุย", "ออ", "เอ", "เออ", "เอะ", "เอย", "แอ", "โอ", "โอย", "ฮา", "ฮึ", "ฮือ", "เฮ", "เฮย", "เฮอ", "โห", "แหม"};
  char b[16];
  int n = 0;
  for (; *t; t += 3) {                                       // a Thai letter has three bytes
    if (uint8_t(*t) != 0xE0 || n > 9) return false;
    if (uint8_t(t[1]) != 0xB9 || uint8_t(t[2]) < 0x88 || uint8_t(t[2]) > 0x8E) memcpy(b + n, t, 3), n += 3;       // without the marks above: เอ๊ย is เอย. But ก็ is a word
  }
  b[n] = 0;
  for (const char *g : all) if (!strcmp(b, g)) return true;
  return n <= 3;
}
static bool s_steady = false;                                // what steady() says of this recording
static int strength(int n) {                                 // how many dB the voice in its first n samples is above the room
  int with = 0, sum = 0;
  for (int i = 0; i < n / CHUNK; i++) with += s_above[i] > 0, sum += s_above[i];
  return with ? sum / with : 0;
}
static bool steady(int n) { return s_by_voice && strength(n) >= CLEAR && stt_moves(s_above, n / CHUNK) < STEADY; }        // the same samples. Asked before stt_pcm(), which uses the features up
static bool nobody(const stt_out_t &o) { return o.text[0] && (s_by_voice ? grunt(o.text) || (o.sure < SURE && s_steady) : o.sure < SURE && !s_somebody); }

static int s_taken = 0;                                      // s_out is the text of a look at so many samples; 0: the whole recording was computed in one go
static bool turn(int *error) {
  static int looked = 0, heard = 0, seen = 0;                // samples: up to the last look, whatever became of it; of the features; that s_sofar is about
  static stt_out_t next;
  const bool all = s_all.exchange(false);                    // first: after it the number and the length are final
  if (s_turn != s_number) s_told = 0, s_turn = (int) s_number, looked = s_known, heard = seen = 0, s_spoilt = false, stt_begin();
  const int n = s_fill;
  if (all) {
    *error = s_taken = 0;
    const bool look = seen && !s_in_one && (whole(seen) || (seen > n && s_sofar.said * FRAME <= n));
    if (!look && n < heard) stt_begin();                     // cut: some of the features were made of sound that is not in it any more
    if (!look && s_by_voice) stt_hear(s_pcm, n);             // stt_pcm() then has only the rest to do
    s_steady = steady(n);
    if (look) s_out = s_sofar, s_taken = seen, stt_begin();
    else if (hurry(true), *error = stt_pcm(s_pcm, n, &s_out), hurry(false), *error) s_out.text[0] = 0;
    if (nobody(s_out)) s_out.text[0] = 0;                    // before anybody sees it: no text, no bell, and what comes next does not go on with it
    if (s_out.text[0]) s_first = s_began + s_out.first * FRAME;
    s_follows = follows();
    if (s_out.text[0]) s_spoken = std::max<uint32_t>(1, s_ended), s_word = s_began + s_out.said * FRAME;
    return true;
  }
  if (s_state != LISTENING) return false;
  stt_hear(s_pcm, heard = n);
  if ((n - looked < STEP && (calm(looked) || !calm(n))) || s_part) return false;
  looked = s_look = n;
  hurry(calm(n));                                            // nobody speaks any more: most likely this look finds the final text
  const int given_up = stt_so_far(s_pcm, n, &next, enough);
  hurry(false);
  if (given_up) return s_spoilt = true, false;
  s_sofar = next, seen = n, s_told = 0, s_spoilt = false;
  const stt_out_t &o = s_sofar;
  if (!o.said) {
    if (n >= DOUBT) s_empty = n, s_verdict = s_turn * 8 + NOTHING;
    return false;
  }
  const float still = (float) (o.frames - o.said) * FRAME / RATE;
  const uint32_t here = (uint32_t) s_turn << 11;
  if (still >= PAUSE) {
    // The place: a little before the end, there somebody may just have begun to speak again. If a voice is there already, where it is quietest since the last
    // word: otherwise the first word of the new sentence would be cut off. With the key held right behind the last word: all that came after it counts, too
    const int last = o.said * FRAME;
    s_cut = here | (s_by_voice && n >= s_voiced + MUTE * CHUNK ? n / CHUNK - TAIL : quietest(last, s_by_voice ? n : std::min(n, last + LEAD)));
    if (s_by_voice || !s_in_one) s_verdict = s_turn * 8 + (still >= 2 * PAUSE ? SILENT : OVER);
  } else {
    // Where to cut, when it comes to that: in the longest rest between two words of the later half, or where that half is quietest
    const bool rest = o.rest >= 3;
    s_cut = here | quietest(rest ? o.rest_at * FRAME : n / 2, rest ? (o.rest_at + o.rest) * FRAME : n);
    if (n >= LONG && o.rest >= REST && !s_in_one) s_verdict = s_turn * 8 + SPLIT;
  }
  s_steady = steady(n);
  if (o.text[0] && !nobody(o)) s_first = s_began + o.first * FRAME, s_told = o.sure >= CERTAIN && strength(n) >= STRONG ? n : 0, s_part = true;
  return false;
}
#endif
