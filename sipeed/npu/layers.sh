#!/usr/bin/env bash
# layers.sh      single layers through Pulsar2 and its simulator, each as a tiny network with random numbers: which ones make the simulator stop? About a minute
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
exec docker run --rm --init --network none --memory 5g --memory-swap 5g --shm-size 512m --cpus 5 --cpu-shares 64 -v "$here:/npu:ro" --entrypoint bash pulsar2:8.0 -c '
  printf "%8s %6s %5s  %-24s %s\n" channels length taps "empty frames" simulator
  printf "%s\n" "64 63 5 layer" "64 63 7 layer" "64 63 9 layer" "64 63 11 layer" "64 63 13 layer" "64 63 11 own" "64 63 13 own" | xargs -P 5 -L1 bash /npu/layer.sh | sort -k4,4 -k3,3n'
