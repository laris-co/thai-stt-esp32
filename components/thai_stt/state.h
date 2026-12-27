#pragma once
#include <cstdint>

namespace esphome::thai_stt {
enum State : uint8_t { LOADING, READY, LISTENING, THINKING, FAILED };        // what the board is doing (listen.h)
}  // namespace esphome::thai_stt
