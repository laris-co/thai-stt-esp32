#!/usr/bin/env bash
# build.sh      into build/: the program for the big processor of a K230, for a Cortex-A53 and for this PC, each in one file that needs no library, and
#               count.so for QEMU. Runs in the tools image: ./tools.sh ./build.sh
set -euo pipefail
cd "$(dirname "$0")"; stt=../components/thai_stt
# -ffp-contract=off: gcc fuses a multiplication and an addition on RISC-V and ARM, but not on a PC. Then 9 of the 300 sounds of "check.py more" got a sound
# feature that was rounded to the other side, and one another text. Not fused, all processors compute the same, bit for bit, for 0.07 % more instructions.
build() {     # build NAME COMPILER [FLAG ...]
  mkdir -p "build/$1"
  "$2" "${@:3}" -O3 -ffp-contract=off -Wall -static -I esp -I "$stt" -I "$stt/mmrt" -o "build/$1/thai-stt" main.c "$stt"/{stt,beam,stt_core}.c \
    "$stt"/mmrt/{mmrt,mmrt_ref,mmrt_f32,mmrt_port}.c -lm
}
build riscv64 riscv64-linux-gnu-gcc -march=rv64gc_zba_zbb_zbs      # what a C908 has, without its vectors: plain C
build aarch64 aarch64-linux-gnu-gcc -mcpu=cortex-a53
build x86_64 gcc
# shellcheck disable=SC2046
gcc -O2 -Wall -shared -fPIC $(pkg-config --cflags glib-2.0) -I /opt/qemu/include -o build/count.so count.c
ls -l build/*/thai-stt build/count.so
