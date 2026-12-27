#pragma once
// For emulator.sh: a finger on the screen of the real app, recorded sentences for its microphone, pictures of what its panel shows, and a pulled plug.
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "esp_heap_caps.h"
#include "esp_http_client.h"
#include "esphome/components/stand_in/stand_in.h"
#include "esphome/components/thai_stt/thai_stt.h"
#include "esphome/components/thai_stt/thai_text.h"
#include "esphome/core/log.h"
#include "lvgl.h"

namespace emulator {
using namespace esphome;
using stand_in::Panel;
using thai_stt::State;
struct Buttons {
  lv_obj_t *menu, *alone, *single, *turn;                     // the three bars; behind them: listening without a finger, one sentence at a time, turn the screen
};
inline thai_stt::ThaiStt *stt;
inline Panel *panel;
inline stand_in::Finger *finger;
inline stand_in::Sound *sound;
inline Buttons button;
inline std::string url;
inline int *angle, wrong = 0;

inline void wait(int ms) { vTaskDelay(pdMS_TO_TICKS(ms)); }
inline void must(bool ok, const char *what) { ESP_LOGI("test", "%s: %s", ok ? "ok" : "WRONG", what), wrong += !ok; }

// ---- the PC on the other side: emulator.py ----
class Answer {                                                // read piece by piece: the board has no room for a whole recording
 public:
  int size = 0;
  explicit Answer(const std::string &path, const void *data = nullptr, int n = 0) : url_(url + path) {       // with data: a POST
    esp_http_client_config_t c{};
    c.url = url_.c_str(), c.timeout_ms = 60000, c.method = data ? HTTP_METHOD_POST : HTTP_METHOD_GET;
    http_ = esp_http_client_init(&c);
    if (esp_http_client_open(http_, n) != ESP_OK) return;
    if (n) esp_http_client_write(http_, (const char *) data, n);
    size = std::max(0, (int) esp_http_client_fetch_headers(http_));
  }
  Answer(const Answer &) = delete;
  ~Answer() { esp_http_client_cleanup(http_); }
  int read(void *to, int room) {
    int have = 0;
    for (int n; have < room && (n = esp_http_client_read(http_, (char *) to + have, room - have)) > 0;) have += n;
    return have;
  }

 protected:
  std::string url_;
  esp_http_client_handle_t http_;
};
inline std::string words(const std::string &path) {
  Answer a(path);
  std::string s(a.size, 0);
  s.resize(a.read(s.data(), a.size));
  return s;
}
inline void picture(const std::string &name) { Answer("/panel/" + name + "?angle=" + std::to_string(*angle), panel->px, Panel::W * Panel::H * 2); }

// ---- somebody in front of the board ----
inline void press(lv_obj_t *b = nullptr) {                    // a button, or the words; from the app's turned screen back to the upright panel
  lv_area_t a;
  lv_obj_get_coords(b ? b : lv_screen_active(), &a);
  const int x = (a.x1 + a.x2) / 2, y = b ? (a.y1 + a.y2) / 2 : 46;       // the words: right below the state line, where no menu lies
  switch (*angle) {
    case 90: finger->at = (Panel::W - 1 - y) << 16 | x; break;
    case 180: finger->at = (Panel::W - 1 - x) << 16 | (Panel::H - 1 - y); break;
    case 270: finger->at = y << 16 | (Panel::H - 1 - x); break;
    default: finger->at = x << 16 | y;
  }
}
inline void tap(lv_obj_t *b = nullptr) { press(b), wait(150), finger->at = -1, wait(500); }
inline void quiet(int pieces) {
  const std::vector<uint8_t> none(640);
  for (; pieces > 0; pieces--) sound->hear(none), wait(20);
}

inline std::vector<uint32_t> letters(const std::string &s) {
  auto c = thai_stt::codes(s);
  c.erase(std::remove(c.begin(), c.end(), ' '), c.end());
  return c;
}
// Is it the text that the PC writes down, but for one letter in five? The pauses around the sentence are other ones, and that may change a word.
// Before it the screen may still show the sentence before, or its end.
inline bool same(const std::string &got, const std::string &text, const std::string &before) {
  const auto a = letters(got), b = letters(text), c = letters(before);
  std::vector<int> d(b.size() + 1), row(b.size() + 1);        // letters to change until a's beginning is b's
  for (size_t j = 0; j <= b.size(); j++) d[j] = j;
  int free = 0;                                               // how much of a's beginning is the end of c
  for (int n = std::min(a.size(), c.size()); n > 0 && !free; n--)
    if (std::equal(a.begin(), a.begin() + n, c.end() - n)) free = n;
  for (size_t i = 1; i <= a.size(); i++) {
    row[0] = (int) i <= free ? 0 : i - free;
    for (size_t j = 1; j <= b.size(); j++) row[j] = std::min({row[j - 1] + 1, d[j] + 1, d[j - 1] + (a[i - 1] != b[j - 1])});
    d = row;
  }
  return !b.empty() && d[b.size()] * 5 <= (int) b.size();
}

enum How { HELD, ALONE, CLOSED };
inline void say(int number, How how, const std::string &name = "") {
  const std::string text = words("/" + std::to_string(number) + ".txt");      // what the same C code writes down on the PC
  Answer sentence("/" + std::to_string(number) + ".raw");
  std::vector<uint8_t> piece(640);                            // 20 ms
  const int rang = sound->rang;
  const std::string before = stt->words();
  quiet(50);
  if (how == HELD) {
    press();
    for (int k = 0; k < 50 && stt->state() != State::LISTENING; k++) quiet(1);
    must(stt->state() == State::LISTENING, "a finger that stays starts the recording");
  }
  bool heard = false;
  const int size = sentence.size / 640;
  for (int k = 0; k < size && sentence.read(piece.data(), 640) == 640; k++) {
    sound->hear(piece), wait(20), heard |= stt->state() != State::READY;
    if (k == size * 2 / 3 && !name.empty()) picture(name + "-listening");
  }
  finger->at = -1;
  if (how == CLOSED) {
    quiet(100);
    return must(!heard && stt->words() == before && sound->rang == rang, "a closed microphone hears nothing");
  }
  int still = 0;                                              // a long sentence may come in several parts
  for (int k = 0; k < 2000 && still < 35; k++) quiet(1), still = stt->state() == State::READY ? still + 1 : 0;
  must(still == 35, how == HELD ? "letting go ends it, the text comes" : "it ends by itself, the text comes");
  if (!name.empty()) picture(name + "-text");
  const std::string got = stt->words();
  const std::string both = "  PC    " + text + "\n  board " + got + "\n";
  fwrite(both.data(), 1, both.size(), stdout), fflush(stdout);
  must(same(got, text, before), "the text of the PC, or close to it");
  must(sound->rang == rang + 1, "one bell");
}

inline void twice(int number, const std::string &name) {      // the same sentence twice, 1.2 s apart: one text of both, or the second alone
  const std::string text = words("/" + std::to_string(number) + ".txt"), all = stt->single() ? text : text + text;
  quiet(200);                                                 // more than 3 s: whatever was said before does not belong to it
  for (int i = 0; i < 2; i++) {
    Answer sentence("/" + std::to_string(number) + ".raw");
    std::vector<uint8_t> piece(640);
    while (sentence.read(piece.data(), 640) == 640) sound->hear(piece), wait(20);
    quiet(60);
  }
  for (int k = 0, still = 0; k < 2000 && still < 35; k++) quiet(1), still = stt->state() == State::READY ? still + 1 : 0;
  picture(name);
  const std::string got = stt->words(), line = "  board " + got + "\n";
  fwrite(line.data(), 1, line.size(), stdout), fflush(stdout);
  must(same(got, all, "") && letters(got).size() * 5 <= letters(all).size() * 6, stt->single() ? "one sentence at a time" : "two sentences as one text");
}

inline void task(void *) {
  for (int k = 0; k < 6000 && stt->state() != State::READY; k++) wait(10);
  must(stt->state() == State::READY, "the model comes from the flash");
  int sentences = 0;
  for (int k = 0; k < 60 && !sentences; k++) wait(500), sentences = atoi(words("/count").c_str());         // the network may need longer than the model
  must(sentences > 0, "there are sentences");
  if (words("/start") == "1") {                               // the first start: somebody closes the microphone and pulls the plug right after that
    tap(), must(stt->mute(), "a tap closes the microphone"), wait(2000);
    ESP_LOGI("test", "PULL THE PLUG");                        // emulator.sh does, and starts the board again
    return vTaskDelete(nullptr);
  }
  must(stt->mute(), "the microphone is still closed after the plug was pulled"), tap(), must(!stt->mute(), "a tap opens it");
  picture("ready");
  for (int i = 1; i <= sentences; i++) say(i, i % 2 ? ALONE : HELD, std::to_string(i));
  tap(), must(stt->mute(), "a tap closes the microphone"), picture("closed");
  say(1, CLOSED);
  tap(), must(!stt->mute(), "the next tap opens it");
  tap(button.menu), wait(300), picture("menu"), tap(button.alone), must(!stt->hands_free(), "a button switches listening without a finger off");
  say(1, CLOSED), say(1, HELD);
  tap(button.menu), tap(button.alone), must(stt->hands_free(), "and on again"), tap(button.menu);
  twice(1, "as-one"), tap(button.menu), tap(button.single), must(stt->single(), "a button switches to one sentence at a time"), tap(button.menu), twice(1, "one-by-one");
  tap(button.menu), tap(button.single), must(!stt->single(), "and back");
  const int was = *angle;
  tap(button.turn), must(*angle == (was + 90) % 360, "a button turns the screen"), tap(button.menu);        // the menu closes
  say(2, ALONE, "turned");
  ESP_LOGI("test", "free %d KB inside, %d KB PSRAM", (int) heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024, (int) heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024);
  ESP_LOGI("test", "RESULT %s", wrong ? "FAIL" : "PASS");
  vTaskDelete(nullptr);
}

inline void begin(thai_stt::ThaiStt *s, Panel *p, stand_in::Finger *f, stand_in::Sound *m, Buttons b, int *turned, const char *u) {
  stt = s, panel = p, finger = f, sound = m, button = b, angle = turned, url = u;
  xTaskCreatePinnedToCore(task, "test", 8192, nullptr, 1, nullptr, 1);
}
}  // namespace emulator
