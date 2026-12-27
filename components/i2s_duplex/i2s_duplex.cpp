#include "i2s_duplex.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "esp_heap_caps.h"
#include "esphome/core/log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

namespace esphome::i2s_duplex {

static const char *const TAG = "i2s_duplex";

void I2sDuplex::setup() {
  if (this->amplifier_) this->amplifier_->setup(), this->amplifier_->digital_write(false);
  // two notes that die away. High ones: a voice is told by what lies below 1 kHz, and the filter below can take them out of the microphone's sound
  this->bell_ = (int16_t *) heap_caps_malloc(BELL * sizeof(int16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  for (int i = 0; this->bell_ && i < BELL; i++) {
    const float t = i / (float) RATE, begins = std::min(1.0f, t / 0.002f), ends = std::min(1.0f, (BELL - i) / (0.01f * RATE));
    const float x = std::sin(2 * M_PI * 4978 * t) * std::exp(-t / 0.08f) + 0.5f * std::sin(2 * M_PI * 6645 * t) * std::exp(-t / 0.04f);
    this->bell_[i] = (int16_t) lrintf(x * begins * ends * 0.22f * 32767);
  }

  i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_AUTO, I2S_ROLE_MASTER);
  cc.dma_desc_num = 4, cc.dma_frame_num = CHUNK;
  cc.auto_clear = true;                                        // silence when nothing is written
  i2s_std_config_t in = {.clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(RATE), .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO), .gpio_cfg = {}};
  in.gpio_cfg.mclk = (gpio_num_t) this->mclk_, in.gpio_cfg.bclk = (gpio_num_t) this->bclk_, in.gpio_cfg.ws = (gpio_num_t) this->lrclk_;
  in.gpio_cfg.dout = (gpio_num_t) this->dout_, in.gpio_cfg.din = (gpio_num_t) this->din_;
  i2s_std_config_t out = in;
  in.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT, out.slot_cfg.slot_mask = I2S_STD_SLOT_BOTH;
  if (!this->bell_ || i2s_new_channel(&cc, &this->tx_, &this->rx_) != ESP_OK || i2s_channel_init_std_mode(this->tx_, &out) != ESP_OK ||
      i2s_channel_init_std_mode(this->rx_, &in) != ESP_OK || i2s_channel_enable(this->tx_) != ESP_OK || i2s_channel_enable(this->rx_) != ESP_OK ||
      xTaskCreatePinnedToCore([](void *me) { ((I2sDuplex *) me)->task_(); }, "i2s_duplex", 4096, this, 10, nullptr, 0) != pdPASS) {
    ESP_LOGE(TAG, "I2S did not start");
    this->mark_failed();
  }
}

void I2sDuplex::dump_config() {
  ESP_LOGCONFIG(TAG, "Microphone and loudspeaker on one bus: MCLK %d, BCLK %d, LRCLK %d, DIN %d, DOUT %d", this->mclk_, this->bclk_, this->lrclk_, this->din_, this->dout_);
  LOG_PIN("  Amplifier: ", this->amplifier_);
}

void I2sDuplex::task_() {
  static int16_t x[CHUNK], y[CHUNK];
  static float low[TAPS], past[TAPS - 1 + CHUNK];
  float sum = 0;                                               // what stays of the sound while the bell rings: below 3.8 kHz (a Blackman window: nothing is left from 4.4 kHz on)
  for (int i = 0; i < TAPS; i++) {
    const int m = i - TAPS / 2;
    const float a = 2 * M_PI * i / (TAPS - 1);
    low[i] = (m ? std::sin(2 * M_PI * 3600 / RATE * m) / m : 2 * M_PI * 3600 / RATE) * (0.42f - 0.5f * std::cos(a) + 0.08f * std::cos(2 * a)), sum += low[i];
  }
  for (float &v : low) v /= sum;
  constexpr int ALL = BEFORE + BELL + AFTER;
  int at = ALL;                                                // samples since the bell was asked for
  bool loud = false;
  for (;;) {
    size_t got = 0;
    if (i2s_channel_read(this->rx_, x, sizeof(x), &got, pdMS_TO_TICKS(500)) != ESP_OK || got < 2) continue;
    const int n = got / 2;
    if (this->rings_.exchange(false)) at = at < ALL ? BEFORE : 0;        // the amplifier may be on already
    const bool now = at < ALL;
    if (now != loud && this->amplifier_) this->amplifier_->digital_write(now);
    loud = now;
    for (int i = 0; i < n; i++) past[TAPS - 1 + i] = x[i];
    if (now) {
      const int from = at - BEFORE;
      for (int i = 0; i < n; i++) y[i] = from + i >= 0 && from + i < BELL ? this->bell_[from + i] : 0;
      at += n;
      i2s_channel_write(this->tx_, y, n * 2, &got, pdMS_TO_TICKS(20));
      for (int i = 0; i < n; i++) {
        float v = 0;
        for (int j = 0; j < TAPS; j++) v += low[j] * past[i + j];
        x[i] = (int16_t) lrintf(std::max(-32768.0f, std::min(32767.0f, v)));
      }
    }
    memmove(past, past + n, (TAPS - 1) * sizeof(float));
    this->on_data_.trigger(x, n);
  }
}

}  // namespace esphome::i2s_duplex
