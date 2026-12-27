#pragma once
#include <atomic>
#include <cstdint>

#include "driver/i2s_std.h"
#include "esphome/core/automation.h"
#include "esphome/core/component.h"
#include "esphome/core/gpio.h"

namespace esphome::i2s_duplex {

class I2sDuplex final : public Component {
 public:
  void setup() override;
  void dump_config() override;
  float get_setup_priority() const override { return setup_priority::PROCESSOR; }   // after the codec
  void set_pins(int mclk, int bclk, int lrclk, int din, int dout) { this->mclk_ = mclk, this->bclk_ = bclk, this->lrclk_ = lrclk, this->din_ = din, this->dout_ = dout; }
  void set_amplifier(GPIOPin *pin) { this->amplifier_ = pin; }
  Trigger<const int16_t *, int> *get_data_trigger() { return &this->on_data_; }

  void ring() { this->rings_ = true; }                         // from the beginning again if it still rings

 protected:
  static constexpr int RATE = 16000, CHUNK = 320;              // samples: 20 ms at a time
  static constexpr int BELL = RATE * 35 / 100;
  static constexpr int BEFORE = 2 * CHUNK, AFTER = 5 * CHUNK;  // the amplifier is on so much earlier and longer; AFTER: also what is still on its way to the loudspeaker, and the echo
  static constexpr int TAPS = 65;
  void task_();

  i2s_chan_handle_t tx_{nullptr}, rx_{nullptr};
  int mclk_{-1}, bclk_{-1}, lrclk_{-1}, din_{-1}, dout_{-1};
  GPIOPin *amplifier_{nullptr};
  Trigger<const int16_t *, int> on_data_;
  std::atomic<bool> rings_{false};
  int16_t *bell_{nullptr};
};

}  // namespace esphome::i2s_duplex
