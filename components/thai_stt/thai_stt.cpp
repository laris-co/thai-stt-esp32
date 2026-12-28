#define THAI_STT_APP
#include "thai_stt.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "esp_heap_caps.h"
#include "esphome/core/log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "mmrt_s3.h"
#include "stt.h"
#include "thai_text.h"
#ifdef THAI_STT_FROM_NET
#include "esp_http_client.h"
#include "esp_rom_md5.h"
#include "esphome/components/network/util.h"
#else
#include "flash.h"
#endif

// files that lie in the app itself, so they always fit the firmware
#define FILE_IN_APP(name, path) \
  __asm__(".section .rodata." #name ", \"a\"\n.balign 64\n.global " #name "\n" #name ":\n.incbin \"" path "\"\n.global " #name "_end\n" #name "_end:\n.previous\n")
#ifdef THAI_STT_LM
FILE_IN_APP(thai_lm, THAI_STT_LM);
extern "C" const uint8_t thai_lm[], thai_lm_end[];
#endif
#ifdef USE_LVGL
FILE_IN_APP(thai_breaks, THAI_STT_BREAKS);
extern "C" const int8_t thai_breaks[];
#include "screen.h"
#else
#include "listen.h"
static std::atomic<bool> s_news{false};
static std::atomic<int> s_percent{-1};
static std::atomic<const char *> s_problem{""}, s_broken{nullptr};
#endif

static TaskHandle_t s_task = nullptr;                          // the recogniser's
static std::atomic<bool> s_done{false}, s_dark{false};         // s_out holds the text of a recording, loop() is to go on with it; the screen is off
static void wake() { xTaskNotifyGive(s_task); }
static void hurry(bool on) { vTaskPrioritySet(nullptr, on ? 3 : 1); }         // ESPHome's loop has rank 1, and 2 while it draws new words
bool screen_off() { return s_dark; }
#ifdef THAI_STT_LAB
#include "lab.h"
#endif

namespace esphome::thai_stt {

static const char *const TAG = "thai_stt";
static unsigned inside() { return heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024; }
static unsigned outside() { return heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024; }

// The engine's two cores read weights at the same time, each its own 32 KB. In the same 64 KB block of the chip's memory they would wait for each
// other, so the end of the first and the beginning of the second meet where two blocks do. If the heap has no such place, any will do, only slower.
static const uint8_t *weights = nullptr;
bool ThaiStt::apart() { return ((uintptr_t) weights & 0xFFFF) == 0x8000; }
static void *two_blocks(size_t n) {
  const auto take = [](size_t align, size_t size) { return (uint8_t *) heap_caps_aligned_alloc(align, size, MALLOC_CAP_INTERNAL); };
  uint8_t *p = take(16, n);
  const size_t further = (0x8000 - (uintptr_t) p) & 0xFFFF;     // from where the heap puts it to where it should be
  if (p && further) {
    heap_caps_free(p);
    // what lies before that place, only for a moment. First as long as both, so that it does not go into a hole elsewhere, then cut to its size
    uint8_t *before = further > 2100 ? take(16, further + n) : nullptr;
    if (before) before = (uint8_t *) heap_caps_realloc(before, further - 2048, MALLOC_CAP_INTERNAL);
    p = take(4096, n);
    heap_caps_free(before);
    if (!p) p = take(16, n);
  }
  return (void *) (weights = p);
}

static int s_steps = 0;                                         // that the core's voltage was raised by
void ThaiStt::setup() {
  if (THAI_STT_VOLTAGE_STEPS) s_steps = mmrt_s3_voltage(THAI_STT_VOLTAGE_STEPS);
  mmrt_s3_set_buffer_provider(two_blocks, nullptr);
  // everything big is taken now, while PSRAM is in one piece, and kept: later there may be enough of it but no hole of 6 MB
  s_pcm = (int16_t *) heap_caps_malloc(MOST * 2, MALLOC_CAP_SPIRAM);
  s_ring = (int16_t *) heap_caps_calloc(KEPT, 2, MALLOC_CAP_SPIRAM);
  const int room = stt_room(MOST);
  this->model_ = (uint8_t *) heap_caps_aligned_alloc(64, ROOM, MALLOC_CAP_SPIRAM);
#ifdef THAI_STT_LM
  if (stt_lm(thai_lm, thai_lm_end - thai_lm)) ESP_LOGE(TAG, "the language model does not fit this firmware, going on without it");
#elif !defined(THAI_STT_FROM_NET)
  s_percent = 0;                                               // nothing to wait for
  // the language model stays in the flash: the search reads a few bytes here and there
  const esp_partition_t *p = in_flash("words");
  const void *lm = nullptr;
  esp_partition_mmap_handle_t h;
  if (!p || esp_partition_mmap(p, 0, p->size, ESP_PARTITION_MMAP_DATA, &lm, &h) != ESP_OK) ESP_LOGW(TAG, "no place for a language model in the flash, going on without it");
  else if (stt_lm(lm, p->size)) ESP_LOGE(TAG, "the flash has no language model for this firmware, going on without it: more mistakes. Flash the board over USB once, that writes it, too");
#endif
  if (mmrt_s3_init() || !s_pcm || !s_ring || !this->model_ || room < 0 ||
      xTaskCreatePinnedToCore([](void *me) { ((ThaiStt *) me)->task_(); }, "thai_stt", 12 * 1024, this, 1, &s_task, 1) != pdPASS) {
    this->broken("no memory");                                 // not mark_failed(): loop() has to show it
    this->status_set_error(LOG_STR("no memory"));
  }
}

void ThaiStt::dump_config() {
  ESP_LOGCONFIG(TAG, "Thai speech to text:\n  Model: %s\n  Free: %u KB inside, %u KB PSRAM\n  Core voltage: %d steps over ESP-IDF's",
                this->url_.empty() ? "in the flash" : this->url_.c_str(), inside(), outside(), s_steps);
}

void ThaiStt::loop() {
  if (s_done.exchange(false)) {
    const float s = s_fill / (float) RATE, took = (s_out.mel_ms + s_out.net_ms + s_out.text_ms) / 1000;
    const bool quietly = s_by_voice;
    // ESPHome's MQTT client sends the log to the broker: never what was said, and when somebody speaks in a room is nobody's business
    if (!quietly)
      ESP_LOGI(TAG, "%.1f s of sound in %.2f s (%.0f + %.0f + %.0f ms), crc %08x, free %u KB inside, %u KB PSRAM, stack left %u", s, took, s_out.mel_ms, s_out.net_ms, s_out.text_ms,
               (unsigned) s_out.crc, inside(), outside(), (unsigned) uxTaskGetStackHighWaterMark(s_task));
    if (!quietly || s_out.text[0]) this->on_text_.trigger(spaced(s_out.text), s, took);
    s_news = true;                                             // from here on the next recording may begin
  }
  if (millis() - this->ticked_ < 60 && !s_news && !s_part) return;
  this->ticked_ = millis();
#ifdef USE_LVGL
  if (s_root) {
    const bool words = s_news || s_part;                       // nobody should have to wait for them until the next look is through
    const UBaseType_t rank = uxTaskPriorityGet(nullptr);
    if (words) vTaskPrioritySet(nullptr, std::max<UBaseType_t>(rank, 2));
    tick();
    if (words) vTaskPrioritySet(nullptr, rank);
    const State now = s_state;
    if (s_live || (now == LISTENING && !s_by_voice)) lv_display_trigger_activity(nullptr);       // no screen sleep while somebody speaks
    if (s_rings && now == READY && !s_due && !s_speaks) s_rings = false, this->on_done_.trigger();
    return;
  }
#endif
  s_part = false;                                              // nobody is there to look at it
  if (s_news.exchange(false)) s_state = READY;
}

void ThaiStt::feed(const int16_t *x, int n) {                  // listen.h wants pieces of 20 ms
  static int16_t piece[CHUNK];
  static int have = 0;
  if (!s_ring) return;
  while (n > 0) {
    const int k = std::min(n, CHUNK - have);
    memcpy(piece + have, x, k * 2);
    have += k, x += k, n -= k;
    if (have < CHUNK) continue;
    ::feed(piece, CHUNK), have = 0;
#ifdef THAI_STT_LAB
    lab_watch();
#endif
  }
}

void ThaiStt::start(int early_ms) { s_early = early_ms * (RATE / 1000), s_want = true; }
void ThaiStt::stop() { s_want = false; }
void ThaiStt::hands_free(bool on) { s_auto = on; }
bool ThaiStt::hands_free() const { return s_auto; }
void ThaiStt::patience(int ms) { s_patience = ms; }
void ThaiStt::mute(bool on) { s_mute = on; }
bool ThaiStt::mute() const { return s_mute; }
void ThaiStt::dark(bool off, bool dim) {
  s_dark = off;
  if (off) this->stop();                                     // a paused LVGL does not tell when the finger goes away
  if (this->dim_ && !off && !dim) this->lit_ = millis();
  this->dim_ = off || dim;
}
bool ThaiStt::woken() {
  const bool yes = this->dim_ || (this->lit_ && millis() - this->lit_ < 600);
  this->dim_ = false, this->lit_ = 0;
  return yes;
}
void ThaiStt::in_one(bool on) { s_in_one = on; }
void ThaiStt::broken(const char *why) { s_broken = s_problem = why, s_state = FAILED; }
State ThaiStt::state() const { return s_state; }
int ThaiStt::percent() const { return s_percent; }
float ThaiStt::seconds() const { return s_fill / (float) RATE; }
float ThaiStt::level() const { return s_level; }
const char *ThaiStt::problem() const { return s_problem; }
std::string ThaiStt::shaped(const std::string &s) { return text(shape(codes(s))); }

#ifdef USE_LVGL
void ThaiStt::single(bool on) { s_single = on; }
bool ThaiStt::single() const { return s_single; }
void ThaiStt::strip(bool on) { s_debug = on; }
bool ThaiStt::strip() const { return s_debug; }
void ThaiStt::sends(bool on) { s_mqtt = on; }
void ThaiStt::sent(bool on) { s_sent = on; }
void ThaiStt::cover(bool on) { ::cover(on); }
std::string ThaiStt::words() const { return s_shown[0]; }

static void touched(lv_event_t *e) {
  auto *me = (ThaiStt *) lv_event_get_user_data(e);
  switch (lv_event_get_code(e)) {
    case LV_EVENT_LONG_PRESSED: me->start(400); break;         // ms: so long LVGL waits until it says so (long_press_time)
    case LV_EVENT_RELEASED:
    case LV_EVENT_PRESS_LOST: me->stop(); break;
    case LV_EVENT_SHORT_CLICKED:
      if (me->woken()) break;
      me->mute(!me->mute());
      ESP_LOGI(TAG, "%s", me->mute() ? "microphone closed (tap)" : "microphone open (tap)");
      me->get_change_trigger()->trigger();
      break;
    default: break;
  }
}

void ThaiStt::screen(lv_obj_t *page, const std::array<font::Font *, 4> &fonts, int left) {
  static lv_font_t own[NSIZES];                                // ESPHome's are used elsewhere, too, and these get higher boxes
  lv_font_t *mine[NSIZES];
  for (int i = 0; i < NSIZES; i++) own[i] = *fonts[i]->get_lv_font(), mine[i] = &own[i];
  ::screen(page, mine, thai_breaks, "แตะจอ", "ไมค์ปิด แตะเพื่อเปิด", left);
  lv_obj_add_flag(s_root, LV_OBJ_FLAG_CLICKABLE);
  lv_obj_add_event_cb(s_root, touched, LV_EVENT_ALL, this);
  xTaskCreatePinnedToCore(load_task, "load", 2560, nullptr, 4, nullptr, 1);
}
#endif

void ThaiStt::task_() {
  while (!this->load_()) {
    ESP_LOGE(TAG, "model: %s, next try in 10 s", (const char *) s_problem);
    s_state = FAILED;
    vTaskDelay(pdMS_TO_TICKS(10000));
  }
  ESP_LOGI(TAG, "ready: model of %d bytes, free %u KB inside, %u KB PSRAM", this->size_, inside(), outside());
  if (!apart()) ESP_LOGW(TAG, "both cores may read their weights from the same memory block, the network can take longer");
  s_state = READY;
  if (s_broken) return s_state = FAILED, vTaskDelete(nullptr);
  for (int e = 0;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    if (!turn(&e)) continue;
    if (e) ESP_LOGE(TAG, "no memory for %.1f s of sound (%d)", this->seconds(), e);
#ifdef THAI_STT_LAB
    lab_tell();
#endif
    s_done = true;                                             // loop() goes on with it
  }
}

#ifdef THAI_STT_FROM_NET
// a file of at most `room` bytes into `to`
bool ThaiStt::get_(const std::string &url, uint8_t *to, int room, int *got) {
  esp_http_client_config_t c{};
  c.url = url.c_str(), c.timeout_ms = 15000, c.buffer_size = 2048;
  auto *h = esp_http_client_init(&c);
  if (!h) return s_problem = "no memory", false;
  bool ok = false;
  *got = 0;
  s_problem = "cannot reach the server";
  if (esp_http_client_open(h, 0) == ESP_OK) {
    const int64_t all = esp_http_client_fetch_headers(h);
    if (esp_http_client_get_status_code(h) != 200) {
      s_problem = "not on the server";
    } else if (all <= 0 || all > room) {
      s_problem = "not a model for this firmware";
    } else {
      s_problem = "connection lost";
      int n;
      while (*got < all && (n = esp_http_client_read(h, (char *) to + *got, std::min((int) all - *got, 16384))) > 0) {
        *got += n;
        if (all > 100000) s_percent = (int64_t) *got * 100 / all;
      }
      ok = *got == all;
    }
  }
  esp_http_client_cleanup(h);
  return ok;
}

bool ThaiStt::load_() {
  while (!network::is_connected()) vTaskDelay(pdMS_TO_TICKS(200));
  s_percent = 0, s_state = LOADING;
  char want[65]{}, have[33]{};
  int n = 0;
  const uint32_t t = xTaskGetTickCount();
  if (!this->get_(this->url_ + ".md5", (uint8_t *) want, 64, &n)) return false;
  if (!this->get_(this->url_, this->model_, ROOM, &this->size_)) return false;
  want[32] = 0;                                                // a line end may follow
  md5_context_t m;
  uint8_t d[16];
  esp_rom_md5_init(&m), esp_rom_md5_update(&m, this->model_, this->size_), esp_rom_md5_final(d, &m);
  for (int i = 0; i < 16; i++) snprintf(have + 2 * i, 3, "%02x", d[i]);
  if (strcasecmp(have, want)) return s_problem = "wrong checksum", false;
  if (stt_open(this->model_, this->size_)) return s_problem = "not a model for this firmware", false;
  ESP_LOGI(TAG, "%d bytes in %.1f s", this->size_, pdTICKS_TO_MS(xTaskGetTickCount() - t) / 1000.0f);
  return true;
}
#else
bool ThaiStt::load_() { return (this->size_ = model_from_flash(this->model_, ROOM)) && !stt_open(this->model_, this->size_); }
#endif

}  // namespace esphome::thai_stt
