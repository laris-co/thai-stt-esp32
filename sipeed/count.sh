#!/usr/bin/env bash
# count.sh      ./tools.sh ./count.sh, after build.sh: how many instructions a C906 runs for one recording of 4.6 s. The recording once and twice; the difference leaves
#               out the start of the program. A number of instructions is not a time
set -euo pipefail
cd "$(dirname "$0")"
one=../test/speech/2.wav
count() { qemu-riscv64 -cpu c906fdv -d plugin -plugin build/count.so "$@" 2>&1 | awk '$1 == "instructions" {print $2}'; }
for b in c906 c906-v; do
  p="build/$b/thai-stt ../model/thai-stt.mmrt ../model/thai-stt.lm"
  once=$(count $p $one) twice=$(count $p $one $one)
  printf '%-8s once %5d million, twice %5d, for one recording %5d\n' $b $((once / 1000000)) $((twice / 1000000)) $(((twice - once + 500000) / 1000000))
done
