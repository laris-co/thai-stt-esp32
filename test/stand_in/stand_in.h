#pragma once
#include <atomic>
#include <cstring>
#include <vector>

#include "esp_heap_caps.h"
#include "esphome/components/display/display.h"
#include "esphome/components/touchscreen/touchscreen.h"
#include "esphome/core/automation.h"

namespace esphome::stand_in {

class Panel : public display::Display {                       // upright 240 x 320 like the ILI9341, 16 bits a pixel, high byte first
 public:
  static constexpr int W = 240, H = 320;
  uint16_t *px{nullptr};
  void setup() override { this->px = (uint16_t *) heap_caps_calloc(W * H, 2, MALLOC_CAP_SPIRAM); }
  void update() override {}
  void draw_pixel_at(int, int, Color) override {}
  void draw_pixels_at(int x, int y, int w, int h, const uint8_t *from, display::ColorOrder, display::ColorBitness, bool, int dx, int dy, int pad) override {
    for (int i = 0; this->px && i < h; i++) memcpy(this->px + (y + i) * W + x, (const uint16_t *) from + (dy + i) * (dx + w + pad) + dx, w * 2);
  }
  display::DisplayType get_display_type() override { return display::DISPLAY_TYPE_COLOR; }

 protected:
  int get_width_internal() override { return W; }
  int get_height_internal() override { return H; }
};

class Finger : public touchscreen::Touchscreen {
 public:
  std::atomic<int> at{-1};                                    // where on the panel: x << 16 | y, or -1: not there
  void setup() override { this->x_raw_max_ = Panel::W, this->y_raw_max_ = Panel::H; }

 protected:
  void update_touches() override {
    const int p = this->at;
    if (p >= 0) this->add_raw_touch_position_(0, p >> 16, p & 0xffff);
  }
};

class Sound : public Component {                              // microphone and loudspeaker
 public:
  std::atomic<int> rang{0};
  void hear(const std::vector<uint8_t> &x) { this->on_data_.trigger((const int16_t *) x.data(), x.size() / 2); }   // from the test's task, as the real one from its own
  void ring() { this->rang++; }
  Trigger<const int16_t *, int> *get_data_trigger() { return &this->on_data_; }

 protected:
  Trigger<const int16_t *, int> on_data_;
};

}  // namespace esphome::stand_in
