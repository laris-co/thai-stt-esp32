#!/usr/bin/env bash
# check.sh      ./tools.sh ./check.sh, after build.sh: both programs on an emulated C906 against the checksums of the ESP32 boards, and the vector loops alone
set -uo pipefail
cd "$(dirname "$0")"
want="8afdb1fe aafba112 0424b21c 610120c4 f1994bed" bad=0
hear() { qemu-riscv64 -cpu "$1" "build/$2/thai-stt" ../model/thai-stt.mmrt ../model/thai-stt.lm ../test/speech/[1-5].wav; }
hear c906fdv c906 > build/said-c906 & hear c906fdv c906-v > build/said-c906-v & qemu-riscv64 -cpu c906fdv build/c906-v/kernels > build/said-kernels; k=$?; wait
for b in c906 c906-v; do
  [ "$(awk '{printf "%s%s", s, $4; s = " "}' build/said-$b)" = "$want" ] && echo "$b: five of five as on the boards" || { echo "$b: NOT AS ON THE BOARDS"; bad=1; }
done
cat build/said-c906-v
tail -2 build/said-kernels; [ $k = 0 ] || bad=1
(ulimit -c 0; hear c906fd c906-v > /dev/null 2>&1) && { echo "vectors ran on a processor without vectors?"; bad=1; } || echo "on a C906 without vectors the second program stops, as it must"
exit $bad
