#!/usr/bin/env bash
# tpu.sh FRAMES BF16|INT8      the network through TPU-MLIR for the SG2002 (cv181x), then the finished file in its simulator, with the recordings of ../../bench.
#                              Before it: docker build -t thai-stt-sg2002-tpu . and ../prepare.py. Results in ../build/ai/tpu-FRAMES-KIND
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [ "${3-}" != inside ]; then
  exec docker run --rm --init --network none --memory 6g --memory-swap 6g --shm-size 512m --cpus 4 --cpu-shares 64 -u "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$here/../build/ai:/ai" -v "$here:/tpu:ro" -w /ai thai-stt-sg2002-tpu bash /tpu/tpu.sh "$1" "$2" inside
fi
n=$1 kind=$2 out=/ai/tpu-$1-$2; mkdir -p "$out"; cd "$out"
first=$(ls /ai/try-"$n"/middle.npz)
model_transform.py --model_name "t$n" --model_def "/ai/t$n.onnx" --input_shapes "[[1,80,1,$n]]" --test_input "$first" --test_result top.npz --mlir "t$n.mlir"
table=()
if [ "$kind" = INT8 ]; then
  mkdir -p measure; cp /ai/measure-"$n"/*.npz measure/
  run_calibration.py "t$n.mlir" --dataset measure --input_num "$(ls measure | wc -l)" -o table
  table=(--calibration_table table)
fi
model_deploy.py --mlir "t$n.mlir" --quantize "$kind" "${table[@]}" --processor cv181x --test_input "$first" --test_reference top.npz \
  --tolerance 0.6,0.3 --model "t$n.cvimodel"
for f in /ai/try-"$n"/*.npz; do model_runner.py --input "$f" --model "t$n.cvimodel" --output "said-$(basename "$f")"; done
ls -l
