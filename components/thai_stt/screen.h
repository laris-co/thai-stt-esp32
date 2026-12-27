// The screen of a board that writes down what is said: 320x240 or upright with touch, or 240x240 with a knob. On top what it is doing
// and whether the microphone is open; then the words, as they come; at the bottom how busy the chip is, and how loud it is.
// All of it belongs to the task that LVGL runs in: screen() once, tick() about every 60 ms, and at once when there are new words. The other tasks only set the facts below.
#pragma once
#ifdef THAI_STT_APP                                          // ESPHome puts every header of a component into its main.cpp: this one is for the app's own file only
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <string>

#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/idf_additions.h"
#include "freertos/task.h"
#include "listen.h"
#include "lvgl.h"
#include "thai_text.h"

static std::atomic<bool> s_news{false};                      // s_out holds the text of a recording: tick() shows it, and then the next one may begin
static std::atomic<bool> s_debug{true};                      // the strip with the load is on
static std::atomic<bool> s_mqtt{false}, s_sent{false};       // what is written down leaves the board, over MQTT; the last text did
static std::atomic<int> s_percent{-1};                       // of the model, while it is loaded; -1: no network yet to load it from
static std::atomic<const char *> s_problem{""}, s_broken{nullptr};       // why there is no model yet; why there never will be a text
static bool s_rings = false;                                 // there are new words on the screen, and no bell has rung for them yet

// ---- how busy the chip is ----
static constexpr int SPAN = 80;                              // so many measurements in the graph, ten a second
static std::atomic<uint8_t> s_busy[2][SPAN];                 // percent, of both cores
static std::atomic<uint32_t> s_measured{0};

static void load_task(void *) {                              // on core 1: an idle task's time is only counted when another one takes over
  configRUN_TIME_COUNTER_TYPE idle[2] = {};
  int64_t before = 0;
  for (TickType_t t = xTaskGetTickCount();;) {
    vTaskDelayUntil(&t, pdMS_TO_TICKS(100));
    const int64_t now = esp_timer_get_time();
    for (int c = 0; c < 2; c++) {
      const auto i = ulTaskGetIdleRunTimeCounterForCore(c);
      s_busy[c][s_measured % SPAN] = 100 - std::min<int64_t>(100, (configRUN_TIME_COUNTER_TYPE) (i - idle[c]) * 100LL / (now - before));
      idle[c] = i;
    }
    before = now, s_measured++;
  }
}

static int used(uint32_t caps) { return 100 - heap_caps_get_free_size(caps) * 100LL / heap_caps_get_total_size(caps); }

// ---- the parts of the screen ----
static constexpr int SIZES[] = {31, 25, 21, 18}, NSIZES = 4;   // px, SarabunForms-Medium: a line is 1.3 times as high
static constexpr int TOP = 34, BAR = 6, NUMBERS = 17, GRAPH = 15, SIGN = 28;     // px: the state line, from below: loudness, numbers, graph; the microphone in the corner
static lv_font_t *s_font[NSIZES];
static const int8_t *s_ends;                                 // where Thai words end: font/breaks.bin
static const char *s_key, *s_open;                           // what to do with the key ("แตะจอ"), and what the state line says while the microphone is closed
static int s_w = 0, s_h = 0, s_floor = 0;                    // the screen, and where the words must end: the strip, or the line that shows the loudness
static int s_left = 0;                                       // px at the left of the state line that belong to somebody else: a button
static constexpr int ROWS = 16;                              // of words: more than any of the screens has room for
static lv_obj_t *s_root, *s_top, *s_line, *s_mic, *s_row[ROWS], *s_bar, *s_numbers, *s_graph, *s_cover;
static lv_chart_series_t *s_core[2];

static void hide(lv_obj_t *o, bool yes) { yes ? lv_obj_add_flag(o, LV_OBJ_FLAG_HIDDEN) : lv_obj_remove_flag(o, LV_OBJ_FLAG_HIDDEN); }

// The display is drawn in bands of some rows, and LVGL leaves out every line whose box lies outside the band. The raised marks of Thai and the vowels
// below stick out of that box, so they lost rows at the edge of a band. That is why the boxes are higher here; the lines keep their distance.
static int above(int i) { return (SIZES[i] + 2) / 4; }
static int below(int) { return 4; }
static int high(int i) { return lv_font_get_line_height(s_font[i]) - above(i) - below(i); }
static void letters(lv_obj_t *label, int i) {
  lv_obj_set_style_text_font(label, s_font[i], 0);
  lv_obj_set_style_text_line_space(label, -above(i) - below(i), 0);
}

// The text as a label can show it: marks in their right forms (font: test/font.py), lines of at most `width` pixels. The words that may still change stand
// at its end, behind LIVE.
static constexpr uint32_t LIVE = 1;
static std::string lines(const std::string &s, const std::string &live, const lv_font_t *f, int width) {
  auto t = shape(words(codes(s), s_ends));
  if (!live.empty()) {
    const auto l = shape(words(codes(live), s_ends));
    if (!t.empty()) t.push_back(' ');
    t.push_back(LIVE), t.insert(t.end(), l.begin(), l.end());
  }
  return wrap(t, width, [f](uint32_t c, uint32_t next) { return c == LIVE ? 0 : (int) lv_font_get_glyph_width(f, c, next); });
}

// the last `most` lines, the live words in their own colour: a command for every line, because LVGL's colours end with the line
static std::string last(const std::string &t, int most) {
  static const std::string TEAL = "#9FD8CF ";
  std::string r;
  bool live = false;
  int skip = std::max(0, (int) std::count(t.begin(), t.end(), '\n') + 1 - most);
  for (size_t a = 0, b; a <= t.size(); a = b + 1) {
    b = std::min(t.size(), t.find('\n', a));
    std::string l = t.substr(a, b - a);
    const size_t at = l.find((char) LIVE);
    if (at != std::string::npos) l = l.substr(0, at) + TEAL + l.substr(at + 1) + "#", live = true;
    else if (live) l = TEAL + l + "#";
    if (skip-- > 0) continue;
    r += (skip < -1 ? "\n" : "") + l;
  }
  return r;
}

// A label for every line: only a line that has changed is drawn again. All of them take the ES3C28P a tenth of a second.
static void show_row(int k, const std::string &line, int i) {
  static std::string had[ROWS];
  static int size[ROWS];                                     // of the letters, from 1 on
  if (line == had[k] && (line.empty() || size[k] == i + 1)) return;
  if (size[k] != i + 1) {
    size[k] = i + 1, letters(s_row[k], i);
    lv_obj_set_y(s_row[k], TOP + k * high(i)), lv_obj_set_height(s_row[k], lv_font_get_line_height(s_font[i]));
  }
  had[k] = line, lv_label_set_text(s_row[k], line.c_str());
}

static std::string s_shown[2];
static bool s_live = false;                                  // there are words on the screen of a recording that still goes on
static void show_words(const std::string &s, const std::string &live = "") {      // the biggest letters with which it fits; of a very long text its end
  s_shown[0] = s, s_shown[1] = live;
  for (int i = 0; i < NSIZES; i++) {
    const int fit = (s_floor - TOP - above(i)) / high(i);
    const std::string t = lines(s, live, s_font[i], s_w - 16);
    if (std::count(t.begin(), t.end(), '\n') >= fit && i < NSIZES - 1) continue;
    const std::string all = last(t, fit);
    for (size_t k = 0, a = 0, b; k < ROWS; k++, a = b + 1) {
      b = std::min(all.size(), all.find('\n', a));
      show_row(k, a < b ? all.substr(a, b - a) : "", i);
    }
    return;
  }
}

static int line_font() { return s_w - s_left - SIGN < 200 ? 3 : 2; }

static void layout() {                                       // at the start, and when somebody has turned the screen or switched the strip
  s_w = lv_display_get_horizontal_resolution(nullptr), s_h = lv_display_get_vertical_resolution(nullptr);
  const bool strip = s_debug;
  s_floor = s_h - BAR - (strip ? NUMBERS + GRAPH : 0);
  lv_obj_set_size(s_root, s_w, s_h), lv_obj_set_size(s_cover, s_w, s_h);
  lv_obj_set_size(s_top, s_w, TOP);
  const int up = (TOP - high(line_font())) / 2 - above(line_font());
  lv_obj_set_pos(s_line, s_left, up), lv_obj_set_size(s_line, s_w - s_left - SIGN, TOP - up), letters(s_line, line_font());
  lv_obj_set_pos(s_mic, s_w - SIGN, -4), lv_obj_set_size(s_mic, SIGN, TOP + 4);
  for (lv_obj_t *o : s_row) lv_obj_set_width(o, s_w - 10);
  lv_obj_set_pos(s_graph, 0, s_floor + below(0)), lv_obj_set_size(s_graph, s_w, GRAPH - below(0));      // a vowel may hang below the last line
  lv_obj_set_pos(s_numbers, 0, s_floor + GRAPH), lv_obj_set_width(s_numbers, s_w);
  lv_obj_set_pos(s_bar, 0, s_h - BAR), lv_obj_set_size(s_bar, s_w, BAR);
  hide(s_graph, !strip), hide(s_numbers, !strip);
  lv_label_set_text(s_cover, lines("ถอดเสียงพูดไทย\nบนบอร์ดเอง\nภาพนี้ไม่แสดงคำพูด", "", s_font[1], s_w - 4).c_str());
  show_words(std::string(s_shown[0]), std::string(s_shown[1]));
}

static void show_load() {                                    // the strip: numbers twice a second, the graph with every measurement
  static uint32_t shown = 0;
  for (const uint32_t now = s_measured; shown != now; shown++) {
    if (now - shown > SPAN) shown = now - SPAN;
    for (int c = 0; c < 2; c++) lv_chart_set_next_value(s_graph, s_core[c], s_busy[c][shown % SPAN]);
    if (shown % 5) continue;
    int busy[2] = {};
    for (int c = 0; c < 2; c++)
      for (uint32_t i = 0; i < 5; i++) busy[c] += s_busy[c][(shown + SPAN - i) % SPAN] / 5;
    lv_label_set_text_fmt(s_numbers, "CPU #2DD4BF %d%%# #FB923C %d%%#   RAM %d%% %d%%", busy[0], busy[1], used(MALLOC_CAP_INTERNAL), used(MALLOC_CAP_SPIRAM));
  }
}

static void shorten(std::string &s) {                        // of a long dictation the screen has room for the end only
  static constexpr size_t MANY = 600;
  if (s.size() <= MANY) return;
  size_t at = s.find(' ', s.size() - MANY);
  if (at == std::string::npos) at = s.size() - MANY;
  while (at < s.size() && (s[at] == ' ' || (s[at] & 0xC0) == 0x80)) at++;
  s.erase(0, at);
}

static void usage() {                                        // while nothing is written down yet
  const std::string key = s_key;
  if (s_state == LOADING) return show_words("รอสักครู่");
  show_words(s_mute ? "ไมค์ปิดอยู่\n" + key + "\nเพื่อเปิด" : s_auto ? "พูดได้เลย\nหรือ" + key + "\nค้างไว้ตอนพูด" : key + "ค้าง\nแล้วพูด\nปล่อยเมื่อพูดจบ");
}

static void show() {
  static State was = LOADING;
  static bool first = true, sent = false, strip = true, shut = false, alone = true;
  static int ticks = 0;
  static float sound = 0, took = 0;                          // seconds, of all the recordings whose words are on the screen
  static std::string said;                                   // what is written down for good
  if (first || strip != s_debug || s_w != lv_display_get_horizontal_resolution(nullptr)) strip = s_debug, layout(), ticks = -1;
  if (strip) show_load();
  if (screen_off() && !said.empty()) said.clear(), sound = 0, usage();             // whoever wakes the screen later does not read what was said before
  if (s_part) {
    show_words(follows() ? said : "", spaced(s_sofar.text));
    s_live = true, s_part = false;                           // only now: the next look overwrites what was just read
  }
  if (s_news.exchange(false)) {
    const std::string text = spaced(s_out.text);
    const bool on = s_follows && !said.empty();
    if (!text.empty() || (!s_by_voice && !on)) {             // a noise that was no word leaves the last text where it is
      if (!on) said.clear(), sound = took = 0;
      said += (on ? " " : "") + text, shorten(said);
      sent = s_sent, sound += s_fill / (float) RATE, took += (s_out.mel_ms + s_out.net_ms + s_out.text_ms) / 1000;
      show_words(said.empty() ? "(ไม่ได้ยินคำพูด)" : said);
      s_rings |= !text.empty();
    } else if (s_live) {
      show_words(said);
    }
    s_live = false;
    s_state = READY;                                         // only now: the next recording overwrites what was just read
  }
  const bool waits = s_state == READY && s_due;              // the next recording begins with the next piece of sound
  const State now = waits ? LISTENING : (State) s_state;
  lv_bar_set_value(s_bar, now == LOADING ? (int) s_percent : (int) (s_level * 100), LV_ANIM_OFF);
  if (now == READY && s_live) {                              // what there was so far has turned out to be a noise
    s_live = false, show_words(said);
  }
  const bool switched = shut != s_mute || alone != s_auto, changed = first || now != was || switched;
  if (!changed && ++ticks % 4) return;
  shut = s_mute, alone = s_auto;
  char t[128];
  uint32_t color = 0x1E7F4F;
  switch (now) {
    case LOADING: color = 0x16343A; s_percent < 0 ? snprintf(t, sizeof(t), "กำลังต่อ Wi-Fi") : snprintf(t, sizeof(t), "กำลังโหลดโมเดล %d%%", (int) s_percent); break;
    case THINKING:
      if (!s_due) { color = 0x1D4ED8, snprintf(t, sizeof(t), "กำลังถอดเสียง"); break; }
      [[fallthrough]];                                       // somebody goes on speaking meanwhile
    case LISTENING:                                          // orange only when it is about words: a room has many noises
      if (waits || s_live || !s_by_voice || s_began == s_spoken) {
        color = 0xC2410C;
        // one sentence at a time: nobody knows yet whether what waits is another one, so the clock stands still meanwhile
        const float so_far = (waits || follows() ? sound : 0) + ((waits ? 0 : (int) s_fill) + (s_single ? 0 : (int) s_due)) / (float) RATE;
        snprintf(t, sizeof(t), "กำลังฟัง %.*f วินาที", so_far < 100, so_far);
      }
      else color = 0x16343A, snprintf(t, sizeof(t), "ได้ยินเสียง");
      break;
    case FAILED: color = 0x8A2A2A; snprintf(t, sizeof(t), s_broken ? "ใช้งานไม่ได้" : "โหลดโมเดลไม่ได้"); break;
    default:
      if (shut) color = 0xB91C1C, snprintf(t, sizeof(t), "%s", s_open);
      else if (sound > 0 && sent) snprintf(t, sizeof(t), "ส่ง MQTT แล้ว  %.*f วิ", sound < 100, sound);
      else if (sound > 0 && s_mqtt) snprintf(t, sizeof(t), "เปิด MQTT อยู่  %.*f วิ", sound < 100, sound);
      else if (sound > 0) snprintf(t, sizeof(t), "%.*f วิ ถอดใน %.*f วิ", sound < 100, sound, sound < 100 ? 2 : 0, took);
      else if (s_mqtt) snprintf(t, sizeof(t), "%s", alone ? "พูดแล้วส่ง MQTT" : "กดพูดแล้วส่ง MQTT");
      else snprintf(t, sizeof(t), "%s", alone ? "พร้อมแล้ว พูดได้เลย" : "กดค้างแล้วพูด");
  }
  lv_obj_set_style_bg_color(s_top, lv_color_hex(color), 0);
  lv_label_set_text(s_line, last(lines(t, "", s_font[line_font()], s_w - s_left - SIGN - 2), 1).c_str());
  lv_label_set_text(s_mic, shut ? "\uF131" : "\uF130");
  lv_obj_set_style_text_opa(s_mic, shut || alone ? LV_OPA_COVER : LV_OPA_50, 0);
  if (changed && said.empty() && !s_live) {
    if (now == FAILED) show_words(s_broken ? std::string(s_broken) : std::string(s_problem) + "\nลองใหม่ใน 10 วินาที");
    else if (first || switched || was == LOADING || was == FAILED) usage();
  }
  first = false, was = now;
}

static void tick() {
  const bool words = s_part || s_news;
  show();
  if (words) lv_refr_now(nullptr);                           // at once: LVGL's own turn may be 33 ms away
}

// For a picture that leaves the board: anybody may ask for one, and even the state line and the graph tell whether somebody is speaking right now.
static void cover(bool on) { hide(s_cover, !on); }

// Behind everything else on `page`. fonts: SIZES, they are made higher here. ends: font/breaks.bin
static void screen(lv_obj_t *page, lv_font_t *const fonts[NSIZES], const int8_t *ends, const char *key, const char *open, int left = 0) {
  s_ends = ends, s_key = key, s_open = open, s_left = left;
  for (int i = 0; i < NSIZES; i++) s_font[i] = fonts[i], s_font[i]->line_height += above(i) + below(i), s_font[i]->base_line += below(i);
  const auto make = [](lv_obj_t *o, uint32_t back) {
    lv_obj_remove_style_all(o);
    lv_obj_remove_flag(o, LV_OBJ_FLAG_SCROLLABLE);
    lv_obj_set_style_text_color(o, lv_color_white(), 0);
    if (back) lv_obj_set_style_bg_color(o, lv_color_hex(back), 0), lv_obj_set_style_bg_opa(o, LV_OPA_COVER, 0);
    return o;
  };
  const auto label = [&](lv_obj_t *in, uint32_t back) {
    lv_obj_t *o = make(lv_label_create(in), back);
    lv_label_set_text(o, "");
    return o;
  };
  s_root = make(lv_obj_create(page), 0x0B1F22);
  lv_obj_move_to_index(s_root, 0);
  s_numbers = label(s_root, 0);
  lv_obj_set_style_text_align(s_numbers, LV_TEXT_ALIGN_CENTER, 0);
  lv_obj_set_style_text_font(s_numbers, &lv_font_montserrat_14, 0);
  lv_label_set_recolor(s_numbers, true);
  s_graph = make(lv_chart_create(s_root), 0);
  lv_obj_remove_flag(s_graph, LV_OBJ_FLAG_CLICKABLE);
  lv_obj_set_style_line_width(s_graph, 1, LV_PART_ITEMS);
  lv_chart_set_type(s_graph, LV_CHART_TYPE_LINE);
  lv_chart_set_div_line_count(s_graph, 0, 0);
  lv_chart_set_axis_range(s_graph, LV_CHART_AXIS_PRIMARY_Y, 0, 100);
  lv_chart_set_point_count(s_graph, SPAN);
  for (int c = 0; c < 2; c++) s_core[c] = lv_chart_add_series(s_graph, lv_color_hex(c ? 0xFB923C : 0x2DD4BF), LV_CHART_AXIS_PRIMARY_Y);
  s_top = make(lv_obj_create(s_root), 0x16343A);
  lv_obj_remove_flag(s_top, LV_OBJ_FLAG_CLICKABLE);
  s_line = label(s_top, 0);
  lv_obj_set_style_text_align(s_line, LV_TEXT_ALIGN_CENTER, 0);
  s_mic = label(s_top, 0);
  letters(s_mic, 1);
  for (lv_obj_t *&o : s_row) o = label(s_root, 0), lv_label_set_recolor(o, true), lv_obj_set_x(o, 8);
  s_bar = make(lv_bar_create(s_root), 0x16343A);
  lv_obj_remove_flag(s_bar, LV_OBJ_FLAG_CLICKABLE);
  lv_obj_set_style_bg_color(s_bar, lv_color_hex(0x2DD4BF), LV_PART_INDICATOR);
  lv_obj_set_style_bg_opa(s_bar, LV_OPA_COVER, LV_PART_INDICATOR);
  s_cover = label(s_root, 0x0B1F22);
  lv_obj_set_style_pad_top(s_cover, 60, 0);
  lv_obj_set_style_text_align(s_cover, LV_TEXT_ALIGN_CENTER, 0);
  letters(s_cover, 1);
  cover(false);
}
#endif
