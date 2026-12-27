// For lab builds only, never for a board in everyday use: every recording goes out over USB with its text, the
// sound as lines of base64, to hear on a PC where a sentence was cut and why a word is wrong. A task of its own sends it, so that nobody waits for it.
#pragma once
#ifdef THAI_STT_APP                                          // ESPHome puts every header of a component into its main.cpp: this one is for the app's own file only
#include <cstdio>
#include <string>

#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/idf_additions.h"
#include "freertos/task.h"
#include "listen.h"

static std::atomic<int16_t *> s_lab_sound{nullptr};          // the task's as long as it is not null
static int s_lab_size = 0;                                   // samples
static TaskHandle_t s_lab_task = nullptr;

static void lab_line(const std::string &s) { fwrite((s + "\n").data(), 1, s.size() + 1, stdout); }       // printf() stops ESPHome at 512 bytes

static void lab_task(void *) {
  static const char *const A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    const uint8_t *d = (const uint8_t *) (int16_t *) s_lab_sound;
    if (!d) continue;
    const int size = s_lab_size * 2;
    lab_line("SOUND begin " + std::to_string(s_lab_size));
    for (int at = 0; at < size; at += 96) {                  // the last line is filled up with silence
      std::string l = "SOUND ";
      for (int i = at; i < at + 96; i += 3) {
        const auto b = [&](int k) -> uint32_t { return k < size ? d[k] : 0; };
        const uint32_t v = b(i) << 16 | b(i + 1) << 8 | b(i + 2);
        for (int k = 18; k >= 0; k -= 6) l += A[v >> k & 63];
      }
      lab_line(l);
      if (at % (96 * 40) == 0) vTaskDelay(1);
    }
    lab_line("SOUND end");
    fflush(stdout);
    heap_caps_free(s_lab_sound.exchange(nullptr));
  }
}

static void lab_watch() {                                    // in the microphone's task, after feed(): what voice.h makes of the last three seconds
  static float like = 0, loud = 0;
  static int pieces = 0, with = 0;
  const float above = s_voice.level - s_voice.room;
  like = std::max(like, above > 3 ? s_voice.like : 0), loud = std::max(loud, above), with += !s_voice.mute;
  if (++pieces < 150) return;
  char b[120];
  snprintf(b, sizeof(b), "EAR room %.0f dB, at most +%.0f dB, like a voice %.2f, %d pieces of 20 ms with a pitch%s", s_voice.room, loud, like, with, s_mute ? ", closed" : "");
  lab_line(b);
  like = loud = 0, pieces = with = 0;
}

static void lab_tell(bool sound = true) {                    // in the recogniser's task, before the next recording may begin
  if (!s_lab_task) xTaskCreatePinnedToCore(lab_task, "lab", 4096, nullptr, 1, &s_lab_task, 0);
  char b[240];
  snprintf(b, sizeof(b), "TOOK %s, %.1f s of sound (%d samples, the text is that of %d) in %.0f + %.0f + %.0f ms, peak %d%%, crc %08x, free %u KB inside, %u KB PSRAM, sure %.1f", s_by_voice ? "voice" : "key",
           s_fill / (float) RATE, (int) s_fill, s_taken ? s_taken : (int) s_fill, s_out.mel_ms, s_out.net_ms, s_out.text_ms, s_peak * 100 / 32767, (unsigned) s_out.crc,
           (unsigned) heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024, (unsigned) heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024, s_out.sure);
  lab_line(b);
  lab_line(std::string("TEXT ") + s_out.text);
  if (!sound) return;
  if (s_lab_sound) return lab_line("SOUND none, the last one is still on its way");
  const int n = std::max((int) s_fill, s_taken);
  auto *copy = (int16_t *) heap_caps_malloc(n * 2, MALLOC_CAP_SPIRAM);
  if (!copy) return lab_line("SOUND none, no memory for it");
  memcpy(copy, s_pcm, n * 2), s_lab_size = n, s_lab_sound = copy;
  xTaskNotifyGive(s_lab_task);
}
#endif
