#pragma once
#include <array>
#include <string>
#include <vector>

#include "esphome/core/automation.h"
#include "esphome/core/component.h"
#include "esphome/core/defines.h"
#include "state.h"
#ifdef USE_LVGL
#include "esphome/components/font/font.h"
#include "lvgl.h"
#endif

namespace esphome::thai_stt {

// There is one of it on a board. When a recording begins and ends: listen.h. What the screen shows: screen.h.
class ThaiStt final : public Component {
 public:
  void setup() override;
  void loop() override;
  void dump_config() override;
  float get_setup_priority() const override { return setup_priority::HARDWARE; }   // the engine's 72 KB of fast RAM before anyone else splits it
  void set_url(const std::string &url) { this->url_ = url; }
  Trigger<std::string, float, float> *get_text_trigger() { return &this->on_text_; }
  Trigger<> *get_done_trigger() { return &this->on_done_; }
  Trigger<> *get_change_trigger() { return &this->on_change_; }

  // the microphone, 16 kHz, 16 bit, mono; from its own task, any length
  void feed(const int16_t *x, int n);
  void feed(const std::vector<uint8_t> &x) { this->feed(reinterpret_cast<const int16_t *>(x.data()), x.size() / 2); }

  void start(int early_ms = 0);                                // the key: from here on (and 0.3 s before, and early_ms more) is what to write down, also in a loud room
  void stop();                                                 // that was it (0.2 s more are still taken)
  void hands_free(bool on);                                    // a voice alone begins a recording, too
  bool hands_free() const;
  void patience(int ms);                                       // 600 to 900: after so long a silence what a voice began has ended, if its text is there by then
  void mute(bool on);                                          // the microphone is closed: nothing listens, the key neither
  bool mute() const;
  void dark(bool off, bool dim = false);                       // off: the board looks switched off, only the key begins a recording. A tap on a dark or a dimmed screen only wakes it
  bool woken();                                                // was that such a tap? Says so once: the next tap counts

  void broken(const char *why);                                // no text until the next start, for example without a microphone: the screen says why
  State state() const;
  int percent() const;                                         // of the model, while LOADING
  float seconds() const;                                       // recorded so far
  float level() const;                                         // loudness, 0 to 1
  const char *problem() const;                                 // why FAILED, in a few words
  static std::string shaped(const std::string &s);             // for the app's own labels: Thai marks in their right forms
  static void in_one(bool on);                                 // for tests: start() and stop() alone say where a recording ends, and all of it is computed in one go
  static bool apart();                                         // do the engine's two cores read their weights from different memory blocks? If not, it is slower

#ifdef USE_LVGL
  // behind everything else on this page: the state, the words and the load. A finger that stays on it is the key, a tap closes and opens the microphone.
  // Fonts: SarabunForms-Medium in 31, 25, 21 and 18 px. left: px at the left of the state line that belong to a button of the app.
  void screen(lv_obj_t *page, const std::array<font::Font *, 4> &fonts, int left = 0);
  void cover(bool on);                                         // for a picture that leaves the board: not what was said
  std::string words() const;                                   // what stands on the screen, without line breaks
  void single(bool on);                                        // one sentence at a time. Otherwise what is said within 3 s goes on behind the last text
  bool single() const;
  void strip(bool on);                                         // how busy the chip is, at the bottom
  bool strip() const;
  void sends(bool on);                                         // from now on what is written down leaves the board: the state line says so
  void sent(bool on);                                          // this text did; to be called from on_text
#endif

 protected:
  static constexpr int ROOM = 6220160 + 65536;                 // bytes: a model with 4-bit weights, and some more for the next one
  void task_();
  bool load_();
#ifdef THAI_STT_FROM_NET
  bool get_(const std::string &url, uint8_t *to, int room, int *got);
#endif

  std::string url_;                                            // empty: the model lies in the flash
  Trigger<std::string, float, float> on_text_;
  Trigger<> on_done_, on_change_;
  uint8_t *model_{nullptr};
  int size_{0};
  uint32_t ticked_{0}, lit_{0};                                // ms: the last look at what is new for the screen; since when it is bright again
  bool dim_{false};
};

}  // namespace esphome::thai_stt
