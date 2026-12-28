#!/usr/bin/env bash
# py.sh SCRIPT ...      a script of this folder in the image of ../k230/kpu, after its `./nncase.sh ./kpu.py engine`
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=${here%/*}
exec docker run --rm --init --network none --memory 3g --memory-swap 3g --shm-size 512m --cpus "${CPUS:-2}" -e CPUS --cpu-shares 64 -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$root:/thai-stt:ro" -v "$root/k230/kpu/build:/thai-stt/k230/kpu/build" -v "$here/build/ai:/ai" -w /thai-stt/sipeed thai-stt-k230-nncase \
  python3 "$@"
