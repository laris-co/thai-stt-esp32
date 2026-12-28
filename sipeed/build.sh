#!/usr/bin/env bash
# build.sh      ./tools.sh ./build.sh: the recogniser for the C906 of the LicheeRV Nano and MaixCAM, build/c906 in plain C and build/c906-v with its vectors.
#               -ffp-contract=off: see ../k230/README.md. The C906 has no zba, zbb and zbs: a program built for the K230 stops there with "Illegal instruction"
set -euo pipefail
cd "$(dirname "$0")"
S=../components/thai_stt E=../components/thai_stt/mmrt K=../k230 CC=riscv64-linux-gnu-gcc
mkdir -p build/c906 build/c906-v
source="$K/main.c $S/stt.c $S/beam.c $S/stt_core.c $E/mmrt.c $E/mmrt_ref.c $E/mmrt_f32.c $E/mmrt_port.c"
flags="-march=rv64gc -O3 -ffp-contract=off -Wall -static -I $K -I $K/esp -I $S -I $E"
$CC $flags -o build/c906/thai-stt $source -lm &
# only this file gets the vectors of the C906, an older kind than RVV 1.0: gcc must not use them anywhere else
$CC -march=rv64gc_xtheadvector -O3 -Wall -DMMRT_RVV -I $E -c -o build/c906-v/mmrt_rvv.o $K/mmrt_rvv.c
$CC $flags -DMMRT_RVV -o build/c906-v/thai-stt $source build/c906-v/mmrt_rvv.o -lm
$CC -march=rv64gc -O3 -Wall -static -DMMRT_RVV -I $K -I $E -Wl,--wrap=aligned_alloc,--wrap=free -o build/c906-v/kernels \
  $K/kernels.c build/c906-v/mmrt_rvv.o $E/mmrt.c $E/mmrt_ref.c $E/mmrt_port.c -lm
wait %1
gcc -shared -fPIC -O2 $(pkg-config --cflags glib-2.0) -I /opt/xuantie/include -o build/count.so count.c
ls -l build/c906*/thai-stt
