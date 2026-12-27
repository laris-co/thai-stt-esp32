// Hands-free, without a key: is somebody speaking? A voice has a pitch, the rumble of a room and the clicks of a keyboard have none. So the sound
// between 150 and 900 Hz, where a voice is strongest, is compared with itself 2.5 to 12.5 ms earlier (400 to 80 Hz), every 20 ms.
// Whether it was speech in the end, the recogniser says (listen.h).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

struct Voice {
  static constexpr float LIKE = 0.62f;               // so much like itself one period earlier: a voice
  static constexpr float LOUD = 5, STILL = 4;        // dB above the room in that band: a voice begins, and goes on
  static constexpr int BEGIN = 4, PATIENCE = 35;     // pieces of 20 ms: so many with a voice and it has begun, so many without in a row and it has ended
  static constexpr int LAGS = 50, FROM = 10, W = 120;                 // samples at 4 kHz: the periods, the 30 ms that are compared
  float room = 90, level = 0, like = 0;              // dB; the room's goes down to something quieter in 0.1 s, up to something louder in 10 s
  float low[4] = {}, past[LAGS + W] = {};
  int voiced = 0, quiet = 0, heard = 0, mute = 0;    // heard: pieces with a voice since it began; mute: pieces in a row without one, however loud the room is
  bool on = false;

  bool hear(const int16_t *x, int n) {               // 20 ms at 16 kHz
    const int k = n / 4;
    memmove(past, past + k, (LAGS + W - k) * sizeof(float));
    for (int i = 0; i < k * 4; i++) {
      low[0] += 0.298f * (x[i] - low[0]), low[1] += 0.298f * (low[0] - low[1]);              // below 900 Hz
      low[2] += 0.0572f * (low[1] - low[2]);                                                 // and without what is below 150 Hz
      low[3] += 0.0572f * (low[1] - low[2] - low[3]);
      if (i % 4 == 3) past[LAGS + W - k + i / 4] = low[1] - low[2] - low[3];
    }
    const float *now = past + LAGS;
    float own = 1, best = 0;
    for (int i = 0; i < W; i++) own += now[i] * now[i];
    for (int lag = FROM; lag <= LAGS; lag++) {
      float both = 0, then = 1;
      for (int i = 0; i < W; i++) both += now[i] * now[i - lag], then += now[i - lag] * now[i - lag];
      best = std::max(best, both / std::sqrt(own * then));
    }
    like = best, level = 10 * std::log10(own / W);
    room += (level - room) * (level < room ? 0.2f : on ? 0.0005f : 0.002f);
    const bool pitch = like > LIKE && level > room + LOUD;
    voiced = pitch ? voiced + 1 : std::max(0, voiced - 1), quiet = pitch || level > room + STILL ? 0 : quiet + 1, mute = pitch ? 0 : mute + 1;
    if (!on && voiced >= BEGIN) on = true, heard = voiced;
    else heard += on && pitch;
    if (on && quiet >= PATIENCE) on = false, voiced = 0;
    return on;
  }
};
