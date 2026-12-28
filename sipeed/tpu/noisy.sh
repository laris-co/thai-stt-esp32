#!/usr/bin/env bash
# noisy.sh FRAMES KIND      ../build/ai/noisy-FRAMES through the simulator of the SG2002, four at a time; keeps only the scores
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
exec docker run --rm --init --network none --memory 6g --memory-swap 6g --shm-size 512m --cpus 4 --cpu-shares 64 -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$here/../build/ai:/ai" thai-stt-sg2002-tpu bash -c '
    cd /tmp; export n=$1 out=/ai/tpu-$1-$2
    one() { s=$(basename "$1" .npz); mkdir -p "$s"; cd "$s"; model_runner.py --input "$1" --model "$out/t$n.cvimodel" --output o.npz > log 2>&1 || { tail -5 log; exit 255; }
            python3 -c "import numpy as np, sys; np.save(sys.argv[1], np.load(\"o.npz\")[\"scores_Conv_f32\"])" "$out/noisy-$s.npy"; rm o.npz; }
    export -f one; ls /ai/noisy-$n/*.npz | xargs -P 4 -I{} bash -c "one {}"; ls $out/noisy-*.npy | wc -l' - "$1" "$2"
