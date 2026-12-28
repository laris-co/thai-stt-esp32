// Thai speech to text on the ESP32-P4-EYE itself: no server, no network. Speak, and the text appears while you do.
//
//   (no hand)               speak: it begins and ends by itself
//   knob held               speak: what is said meanwhile is written down. Works in a loud room, too
//   knob tapped             the microphone closed / open. Closed means closed: the knob held does not open it
//   knob turned             how far the microphone is turned up, x1 to x32
//   first button (GPIO3)    the strip with CPU and memory on / off
//   second button (GPIO4)   one sentence at a time on the screen / what is said within 3 s as one text
//   third button (GPIO5)    turns the screen; held for 1 s: listening without a hand on / off
// All of it is kept over a restart.
//
// What to do with the text: on_text(). As it is here, the text goes out over the USB cable and nowhere else, and the sound goes nowhere at all.
//
// The recogniser is ../../components/thai_stt: when a recording begins and ends, listen.h; what the screen shows, screen.h; where the models lie, flash.h.
// Core 1 computes, the engine's helper takes the other half of the work on core 0. The screen belongs to LVGL's task: tick() asks what is new.
#define THAI_STT_APP
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <string>

#include "bsp/esp-bsp.h"
#include "button_gpio.h"
#include "driver/i2s_pdm.h"
#include "esp_heap_caps.h"
#include "esp_lcd_panel_ops.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "flash.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "iot_button.h"
#include "iot_knob.h"
#include "lab.h"
#include "lvgl.h"
#include "nvs.h"
#include "nvs_flash.h"
#include "screen.h"
#include "stt.h"

// A text is there for good. seconds: length of the sound, took: seconds of computing. The next recording waits until this has returned.
static void on_text(const std::string &text, float seconds, float took) { printf("text: %s\n", text.c_str()); }

extern const uint8_t font_ttf[] asm("_binary_SarabunForms_Medium_ttf_start"), font_end[] asm("_binary_SarabunForms_Medium_ttf_end");
extern const uint8_t word_ends[] asm("_binary_breaks_bin_start");

static const char *TAG = "stt";
static constexpr int GAINS[] = {1, 2, 4, 6, 8, 12, 16, 24, 32}, NGAINS = sizeof(GAINS) / sizeof(GAINS[0]);
static std::atomic<int> s_gain{4};                           // x8: people about a metre away
static uint8_t *s_model, *s_words;
static int s_model_room = 0, s_words_room = 0;
static TaskHandle_t s_task;

static void wake() { xTaskNotifyGive(s_task); }
static void hurry(bool on) { vTaskPrioritySet(nullptr, on ? 6 : 2); }         // LVGL's task has rank 4
bool screen_off() { return false; }

// ---- what somebody has chosen ----
static int setting(const char *key, int otherwise) {
  nvs_handle_t h;
  int32_t v = otherwise;
  if (nvs_open("thai-stt", NVS_READONLY, &h) == ESP_OK) nvs_get_i32(h, key, &v), nvs_close(h);
  return (int) v;
}
static void keep(const char *key, int value) {
  nvs_handle_t h;
  if (nvs_open("thai-stt", NVS_READWRITE, &h) == ESP_OK) nvs_set_i32(h, key, value), nvs_commit(h), nvs_close(h);
}

// ---- sound ----
static void mic_task(void *) {                               // a PDM microphone: GPIO22 clock, GPIO21 data
  i2s_chan_handle_t rx = nullptr;
  i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG((i2s_port_t) CONFIG_BSP_I2S_NUM, I2S_ROLE_MASTER);
  i2s_pdm_rx_config_t pc = {};
  pc.clk_cfg = I2S_PDM_RX_CLK_DEFAULT_CONFIG(RATE);
  pc.slot_cfg = I2S_PDM_RX_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO);
  pc.gpio_cfg.clk = BSP_I2S_CLK;
  pc.gpio_cfg.din = BSP_I2S_DSIN;
  if (i2s_new_channel(&cc, nullptr, &rx) != ESP_OK || i2s_channel_init_pdm_rx_mode(rx, &pc) != ESP_OK || i2s_channel_enable(rx) != ESP_OK) {
    s_broken = "the microphone did not start", s_state = FAILED;
    vTaskDelete(nullptr);
  }
  static int16_t x[CHUNK];
  float dc = 0;
  for (;;) {
    size_t got = 0;
    if (i2s_channel_read(rx, x, sizeof(x), &got, pdMS_TO_TICKS(500)) != ESP_OK || got < 2) continue;
    const int n = got / 2, g = GAINS[s_gain];
    for (int i = 0; i < n; i++) {
      dc += (x[i] - dc) * (1.f / 1024);                      // about 2.5 Hz
      x[i] = (int16_t) std::max(-32768L, std::min(32767L, lrintf((x[i] - dc) * g)));
    }
    feed(x, n);
#ifdef THAI_STT_LAB
    lab_watch();
#endif
  }
}

// ---- the recogniser ----
static bool load() {
  const int64_t t = esp_timer_get_time();
  const int size = model_from_flash(s_model, s_model_room);
  if (!size) return false;
  static bool open = false;                                  // once is enough: what the network has unpacked of its weights stays for the next try
  if (!open && !(open = !stt_open(s_model, size))) return s_problem = "not a model for this firmware", false;
  const esp_partition_t *p = in_flash("words");
  if (!p || esp_partition_read(p, 0, s_words, s_words_room) != ESP_OK) ESP_LOGW(TAG, "no place for a language model in the flash, going on without it");
  else if (stt_lm(s_words, s_words_room)) ESP_LOGE(TAG, "the flash has no language model for this firmware, going on without it: more mistakes. Flash the board over USB once, that writes it, too");
  // a second of silence: the first run unpacks the weights and tries the vector unit out, better now than when somebody has spoken
  memset(s_pcm, 0, RATE * 2);
  if (stt_pcm(s_pcm, RATE, &s_out)) return s_problem = "no memory", false;
  ESP_LOGI(TAG, "ready after %.1f s, free %u KB inside, %u KB PSRAM", (esp_timer_get_time() - t) / 1e6, (unsigned) heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024,
           (unsigned) heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024);
  return true;
}

static void stt_task(void *) {
  while (!load()) {
    ESP_LOGE(TAG, "%s, next try in 10 s", (const char *) s_problem);
    s_state = FAILED;
    vTaskDelay(pdMS_TO_TICKS(10000));
  }
  if (s_broken) s_state = FAILED, vTaskDelete(nullptr);
  s_state = READY;
  for (int e = 0;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    if (!turn(&e)) continue;
    if (e) ESP_LOGE(TAG, "no memory for %.1f s of sound (%d)", s_fill / (float) RATE, e);
#ifdef THAI_STT_LAB
    lab_tell();
#endif
    const std::string text = spaced(s_out.text);
    const float seconds = s_fill / (float) RATE, took = (s_out.mel_ms + s_out.net_ms + s_out.text_ms) / 1000;
    s_news = true;                                           // from here on the next recording may begin: tick() has read s_out by then
    if (!text.empty()) on_text(text, seconds, took);
  }
}

// ---- the screen ----
// After bsp_display_lcd_init() in espressif/esp32_p4_eye 2.0.3, Copyright 2025-2026 Espressif Systems (Shanghai) CO LTD, Apache-2.0 (LICENSES/Apache-2.0.txt).
// Changed: bsp_display_start() without its input devices, and turned by software: turning the ST7789 itself shifts a 240x240 window by 80 rows at 90 and 180 degrees
static lv_display_t *display_start() {
  lvgl_port_cfg_t lp = ESP_LVGL_PORT_INIT_CONFIG();
  lp.task_stack = 16 * 1024;                                 // it draws the letters from the font file and breaks the lines of the text
  ESP_ERROR_CHECK(lvgl_port_init(&lp));
  bsp_display_config_t bc = {};
  bc.max_transfer_sz = BSP_LCD_H_RES * CONFIG_BSP_LCD_DRAW_BUF_HEIGHT * sizeof(uint16_t);
  esp_lcd_panel_handle_t panel = nullptr;
  esp_lcd_panel_io_handle_t io = nullptr;
  ESP_ERROR_CHECK(bsp_display_new(&bc, &panel, &io));
  esp_lcd_panel_disp_on_off(panel, true);
  lvgl_port_display_cfg_t dc = {};
  dc.io_handle = io, dc.panel_handle = panel;
  dc.buffer_size = BSP_LCD_H_RES * CONFIG_BSP_LCD_DRAW_BUF_HEIGHT;
#if CONFIG_BSP_LCD_DRAW_BUF_DOUBLE
  dc.double_buffer = true;
#endif
  dc.hres = BSP_LCD_H_RES, dc.vres = BSP_LCD_V_RES;
  dc.flags.buff_dma = true, dc.flags.swap_bytes = BSP_LCD_BIGENDIAN, dc.flags.sw_rotate = true;
  return lvgl_port_add_disp(&dc);
}

static lv_obj_t *s_note;
static lv_timer_t *s_note_timer;
static void note(const std::string &text) {                  // for 1.5 s in the middle of the screen
  if (!bsp_display_lock(200)) return;
  lv_label_set_text(s_note, lines(text, "", s_font[1], s_w - 8).c_str());
  hide(s_note, false), lv_timer_reset(s_note_timer), lv_timer_resume(s_note_timer);
  bsp_display_unlock();
}

static void screen_start(int turned) {
  lv_display_t *d = display_start();
  bsp_display_backlight_on();
  bsp_display_lock(0);
  lv_font_t *f[NSIZES];
  for (int i = 0; i < NSIZES; i++) f[i] = lv_tiny_ttf_create_data_ex(font_ttf, font_end - font_ttf, SIZES[i], LV_FONT_KERNING_NONE, 96);
  lv_display_set_rotation(d, (lv_display_rotation_t) turned);
  screen(lv_screen_active(), f, (const int8_t *) word_ends, "กดปุ่มหมุน", "ไมค์ปิด กดเพื่อเปิด");
  s_note = lv_label_create(lv_screen_active());
  lv_obj_set_style_bg_color(s_note, lv_color_black(), 0), lv_obj_set_style_bg_opa(s_note, LV_OPA_80, 0);
  lv_obj_set_style_text_color(s_note, lv_color_white(), 0), lv_obj_set_style_text_align(s_note, LV_TEXT_ALIGN_CENTER, 0);
  lv_obj_set_style_pad_all(s_note, 10, 0), lv_obj_align(s_note, LV_ALIGN_CENTER, 0, 0), letters(s_note, 1), hide(s_note, true);
  s_note_timer = lv_timer_create([](lv_timer_t *t) { hide(s_note, true), lv_timer_pause(t); }, 1500, nullptr);
  lv_timer_create([](lv_timer_t *) { static int k = 0; if (s_news || s_part || ++k % 4 == 0) tick(); }, 15, nullptr);     // every 60 ms, and at once when there are new words
  bsp_display_unlock();
}

// ---- the knob and the buttons ----
enum Act : uint8_t { DOWN, UP, MORE, LESS, STRIP, SINGLE, TURN, HANDS };
static QueueHandle_t s_acts;
static void post(void *, void *a) {                          // in the timer's task: never wait
  const Act x = (Act) (uintptr_t) a;
  xQueueSend(s_acts, &x, 0);
}
static button_handle_t button(int pin, uint16_t hold_ms) {
  button_config_t bc = {};
  bc.long_press_time = hold_ms;
  button_gpio_config_t gc = {};
  gc.gpio_num = pin, gc.active_level = 0;
  button_handle_t h = nullptr;
  if (iot_button_new_gpio_device(&bc, &gc, &h) != ESP_OK) ESP_LOGE(TAG, "the button at GPIO%d does not work", pin);
  return h;
}
static void on(button_handle_t h, button_event_t what, Act a) {
  if (h) iot_button_register_cb(h, what, nullptr, post, (void *) (uintptr_t) a);
}

extern "C" void app_main() {
  if (nvs_flash_init() != ESP_OK) nvs_flash_erase(), nvs_flash_init();
  s_gain = std::max(0, std::min(NGAINS - 1, setting("gain", s_gain)));
  s_auto = setting("hands_free", 1), s_mute = setting("mute", 0), s_debug = setting("strip", 1), s_single = setting("single", 0);
  s_patience = setting("patience", 900);                     // ms, 600 to 900: after so long a silence a sentence has ended, if its text is there by then
  int turned = setting("turned", 0) & 3;
  s_percent = 0;

  // everything big is taken now, while PSRAM is in one piece, and kept
  const esp_partition_t *m = in_flash("model"), *w = in_flash("words");
  s_model_room = m ? m->size : 0, s_words_room = w ? w->size : 0;
  s_pcm = (int16_t *) heap_caps_aligned_alloc(64, MOST * 2, MALLOC_CAP_SPIRAM);
  s_ring = (int16_t *) heap_caps_calloc(KEPT, 2, MALLOC_CAP_SPIRAM);
  s_model = (uint8_t *) heap_caps_aligned_alloc(64, s_model_room + 64, MALLOC_CAP_SPIRAM);
  s_words = (uint8_t *) heap_caps_aligned_alloc(64, s_words_room + 64, MALLOC_CAP_SPIRAM);
  const bool ok = s_pcm && s_ring && s_model && s_words && stt_room(MOST) > 0;
  if (!ok) s_broken = "no memory", s_state = FAILED;
  screen_start(turned);
  if (!ok) return;
  xTaskCreatePinnedToCore(stt_task, "stt", 10 * 1024, nullptr, 2, &s_task, 1);
  xTaskCreatePinnedToCore(mic_task, "mic", 5120, nullptr, 5, nullptr, 0);
  xTaskCreatePinnedToCore(load_task, "load", 2560, nullptr, 4, nullptr, 1);

  s_acts = xQueueCreate(32, sizeof(Act));
  knob_config_t kc = {};
  kc.gpio_encoder_a = BSP_ENCODER_A, kc.gpio_encoder_b = BSP_ENCODER_B;
  if (knob_handle_t k = iot_knob_create(&kc)) {
    iot_knob_register_cb(k, KNOB_LEFT, post, (void *) (uintptr_t) MORE);
    iot_knob_register_cb(k, KNOB_RIGHT, post, (void *) (uintptr_t) LESS);
  }
  const button_handle_t knob = button(BSP_ENCODER_PRESS, 1000), first = button(3, 1000), second = button(4, 1000), third = button(5, 1000);
  on(knob, BUTTON_PRESS_DOWN, DOWN), on(knob, BUTTON_PRESS_UP, UP);
  on(first, BUTTON_SINGLE_CLICK, STRIP), on(second, BUTTON_SINGLE_CLICK, SINGLE);
  on(third, BUTTON_SINGLE_CLICK, TURN), on(third, BUTTON_LONG_PRESS_START, HANDS);

  bool louder = false;                                       // not saved yet: only 3 s after the last turn, not at every click of the knob
  for (Act a;;) {
    if (!xQueueReceive(s_acts, &a, louder ? pdMS_TO_TICKS(3000) : portMAX_DELAY)) {
      keep("gain", s_gain), louder = false;
      continue;
    }
    switch (a) {
      case DOWN: press(); break;
      case UP:
        if (let_go()) keep("mute", s_mute = !s_mute);         // a tap
        break;
      case MORE:
      case LESS:
        s_gain = std::max(0, std::min(NGAINS - 1, s_gain + (a == MORE ? 1 : -1))), louder = true;
        note("ไมค์ x" + std::to_string(GAINS[s_gain]));
        break;
      case STRIP: keep("strip", s_debug = !s_debug); break;
      case SINGLE:
        keep("single", s_single = !s_single);
        note(s_single ? "ทีละประโยค" : "ข้อความ\nต่อเนื่อง");
        break;
      case TURN:
        turned = (turned + 1) % 4;
        if (bsp_display_lock(500)) lv_display_set_rotation(lv_display_get_default(), (lv_display_rotation_t) turned), bsp_display_unlock();
        keep("turned", turned);
        break;
      case HANDS:
        keep("hands_free", s_auto = !s_auto);
        note(s_auto ? "ฟังเอง\nไม่ต้องกด" : "ฟังเฉพาะ\nตอนกดค้าง");
        break;
    }
  }
}
