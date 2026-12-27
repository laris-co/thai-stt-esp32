#!/usr/bin/env bash
# emulator.sh [OUT]      the real app of the ES3C28P (es3c28p/thai-stt.yaml, not one line changed) in Espressif's emulator: a finger on its screen, recorded
#                        sentences spoken into its microphone, and OUT (test/out) gets pictures of what its screen shows. Takes a few minutes, needs no board.
# Needs ESPHome 2026.8 (or ESPHOME="uvx --from esphome==2026.8.1 esphome") and qemu-system-xtensa from ESP-IDF: idf_tools.py install qemu-xtensa
set -euo pipefail
cd "$(dirname "$0")"; here=$PWD; root=${here%/*}; out=${1:-$here/out}; mkdir -p "$out"; out=$(cd "$out" && pwd); a=$here/.build
q=
for x in ${QEMU:-} $(printf '%s\n' ~/.espressif/tools/qemu-xtensa/*/qemu/bin/qemu-system-xtensa | sort -r) $(command -v qemu-system-xtensa || true); do
  if [[ $("$x" -machine help 2>/dev/null) == *esp32s3* ]]; then q=$x; break; fi         # the usual QEMU does not know this chip
done
[ -n "$q" ] || { echo "no qemu-system-xtensa that knows the ESP32-S3; ESP-IDF brings one: idf_tools.py install qemu-xtensa"; exit 1; }
mkdir -p "$a/es3c28p" "$a/components"
ln -sfn "$root/components/thai_stt" "$a/components/thai_stt"; ln -sfn "$here/i2s_duplex" "$a/components/i2s_duplex"; ln -sfn "$root/model" "$a/model"
cp "$root/partitions.csv" "$a/"; cp "$root/es3c28p/thai-stt.yaml" "$a/es3c28p/"; cp "$here/board.yaml" "$a/es3c28p/"
${ESPHOME:-esphome} -s test "$here" compile "$a/es3c28p/thai-stt.yaml" | tail -5
b=$a/es3c28p/.esphome/build/thai-stt; cp "$b/build/firmware.factory.bin" "$b/flash.bin"; truncate -s 16M "$b/flash.bin"
pids=(); trap 'kill "${pids[@]}" 2>/dev/null || true' EXIT
python3 emulator.py "$root/model/thai-stt.mmrt" "$root/model/thai-stt.lm" "$out" 8099 >"$out/server.log" 2>&1 & pids+=($!)
until grep -q ready "$out/server.log"; do kill -0 "${pids[0]}" || { cat "$out/server.log"; exit 1; }; sleep 1; done
start() {                                                     # start LOG WORDS: the board runs until its log says these words, or something bad
  "$q" -machine esp32s3 -m 8M -global driver=ssi_psram,property=is_octal,value=true -nographic -no-reboot -nic user,model=open_eth \
    -drive "file=$b/flash.bin,if=mtd,format=raw" </dev/null >"$1" 2>&1 & emu=$!; pids+=($emu)
  for ((t = 0; t < 400; t++)); do sleep 1; grep -a -q "$2\|Guru Meditation\|abort()\|Rebooting" "$1" && break; kill -0 $emu 2>/dev/null || break; done
  grep -a '\[test:\|^  PC \|^  board \|thai_stt:\|Guru\|abort()\|Rebooting\|Backtrace' "$1" || tail -5 "$1"
}
start "$out/board-first.log" 'PULL THE PLUG'; kill -9 $emu 2>/dev/null || true; wait $emu 2>/dev/null || true
start "$out/board.log" RESULT
grep -a -q 'RESULT PASS' "$out/board.log"
