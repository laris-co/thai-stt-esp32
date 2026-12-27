#!/usr/bin/env bash
# build.sh      into build/: the program for the big processor of a K230, with its vectors (riscv64) and without them (riscv64-c), for a Cortex-A53 and for this
#               PC, each in one file that needs no library; riscv64/kernels, a test of the vectors; and count.so for QEMU.
#               Runs in the tools image: ./tools.sh ./build.sh
set -euo pipefail
cd "$(dirname "$0")"; stt=../components/thai_stt mmrt=../components/thai_stt/mmrt
mkdir -p build/{riscv64,riscv64-c,aarch64,x86_64}
# -ffp-contract=off: gcc fuses a multiplication and an addition on RISC-V and ARM, but not on a PC. Then 9 of the 300 sounds of "check.py more" got a sound
# feature that was rounded to the other side, and one another text. Not fused, all processors compute the same, bit for bit, for 0.07 % more instructions.
build() {     # build NAME COMPILER [FLAG or FILE ...]
  "$2" "${@:3}" -O3 -ffp-contract=off -Wall -static -I . -I esp -I "$stt" -I "$mmrt" -o "build/$1/thai-stt" main.c "$stt"/{stt,beam,stt_core}.c \
    "$mmrt"/{mmrt,mmrt_ref,mmrt_f32,mmrt_port}.c -lm
}
c908=-march=rv64gc_zba_zbb_zbs                                    # what a C908 has, without its vectors
build riscv64-c riscv64-linux-gnu-gcc "$c908"
build aarch64 aarch64-linux-gnu-gcc -mcpu=cortex-a53
build x86_64 gcc
# Only this file is compiled for the vectors: with them, gcc makes more instructions of all the rest than without
riscv64-linux-gnu-gcc -march=rv64gcv_zba_zbb_zbs -O3 -Wall -DMMRT_RVV -I "$mmrt" -c -o build/riscv64/mmrt_rvv.o mmrt_rvv.c
build riscv64 riscv64-linux-gnu-gcc "$c908" -DMMRT_RVV build/riscv64/mmrt_rvv.o
# --wrap: this test puts the memory that the vectors ask for next to memory that nobody may touch
riscv64-linux-gnu-gcc "$c908" -O3 -Wall -static -DMMRT_RVV -I . -I "$mmrt" -Wl,--wrap=aligned_alloc,--wrap=free -o build/riscv64/kernels kernels.c \
  build/riscv64/mmrt_rvv.o "$mmrt"/{mmrt,mmrt_ref,mmrt_port}.c -lm
# shellcheck disable=SC2046
gcc -O2 -Wall -shared -fPIC $(pkg-config --cflags glib-2.0) -I /opt/qemu/include -o build/count.so count.c
ls -l build/*/thai-stt build/riscv64/kernels build/count.so
