#!/usr/bin/env bash
# nncase.sh COMMAND ...      runs a command in the image of this folder: at most 3 GB of memory, no network, and only build/ can be written to. It gets two
#                            processors, or as many as CPUS says: CPUS=6 ./nncase.sh ...    (--init: without it "timeout" could not end it)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=${here%/*/*}
[ -f "$root/bench/clips.bin" ] || python3 "$root/bench/bench.py" clips
mkdir -p "$here/build"
# --shm-size: every simulator shares 11 MB with Python, and Docker alone would give all of them together 64 MB
exec docker run --rm --init --network none --memory 3g --memory-swap 3g --shm-size 512m --cpus "${CPUS:-2}" --cpu-shares 64 -u "$(id -u):$(id -g)" \
  -e HOME=/tmp -e CPUS \
  -v "$root:/thai-stt:ro" -v "$here/build:/thai-stt/k230/kpu/build" -w /thai-stt/k230/kpu thai-stt-k230-nncase "$@"
