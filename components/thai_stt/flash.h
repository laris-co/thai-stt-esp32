// The files that the recogniser needs, in the chip's flash, each in a partition of its own: "model" (.mmrt, 6.2 MB) and "words" (.lm, 3.9 MB). For boards
// that are to work without a network.
#pragma once
#ifdef THAI_STT_APP                                          // ESPHome puts every header of a component into its main.cpp: this one is for the app's own file only
#include <algorithm>

#include "esp_partition.h"
extern "C" {
#include "mmrt.h"
}
#include "screen.h"

static const esp_partition_t *in_flash(const char *name) { return esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, name); }

// The network reads all of its model for every text, and PSRAM is several times as fast as flash: so it moves there. Returns its size; 0: s_problem says why not
static int model_from_flash(uint8_t *to, int room) {
  const esp_partition_t *p = in_flash("model");
  mmrt_header_t head;
  s_percent = 0, s_state = LOADING, s_problem = "no model in the flash";
  if (!p || esp_partition_read(p, 0, &head, sizeof(head)) != ESP_OK || head.magic != MMRT_MAGIC) return 0;
  const uint64_t size = (uint64_t) head.blob_off + head.blob_size;
  s_problem = "not a model for this firmware";
  if (size > (uint64_t) room || size > p->size) return 0;
  s_problem = "cannot read the flash";
  for (int at = 0, n; at < (int) size; at += n, s_percent = (int) (at * 100LL / (int) size)) {
    n = std::min((int) size - at, 65536);
    if (esp_partition_read(p, at, to + at, n) != ESP_OK) return 0;
  }
  return (int) size;
}
#endif
