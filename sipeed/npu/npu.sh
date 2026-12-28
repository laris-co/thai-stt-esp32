#!/usr/bin/env bash
# npu.sh FRAMES U8|U16      the network through Pulsar2 for the AX630C of the MaixCAM2, then the finished file in its simulator, with the recordings of ../../bench.
#                           Before it: ../prepare.py, and once the maker's image, 3.9 GB, no registration:
#   curl -fLO https://huggingface.co/AXERA-TECH/Pulsar2/resolve/main/8.0/ax_pulsar2_8.0.tar.gz
#   echo '84f88a7361494499fb1c6857191022dc233eac924ffa99a43c7b91209702f21e  ax_pulsar2_8.0.tar.gz' | sha256sum -c && docker load -i ax_pulsar2_8.0.tar.gz
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [ "${3-}" != inside ]; then
  exec docker run --rm --init --network none --memory 8g --memory-swap 8g --shm-size 512m --cpus 4 --cpu-shares 64 -e OWNER="$(id -u):$(id -g)" \
    -v "$here/../build/ai:/ai" -v "$here:/npu:ro" -w /ai --entrypoint bash pulsar2:8.0 /npu/npu.sh "$1" "$2" inside
fi
trap 'chown -R "$OWNER" "$out"' EXIT      # as root, as the maker's guide has it: another user is told that a licence key is missing
n=$1 kind=$2 out=/ai/npu-$1-$2; mkdir -p "$out/in" "$out/said"; cd "$out"
tar -cf measure.tar -C "/ai/measure-$n" $(cd "/ai/measure-$n" && ls ./*.npy)
layers='[]'; [ "$kind" = U8 ] || layers='[{"start_tensor_names":["DEFAULT"],"end_tensor_names":["DEFAULT"],"data_type":"U16"}]'
cat > config.json <<END
{"model_type": "ONNX", "npu_mode": "NPU2", "input": "$out/net.onnx", "output_dir": "$out/made", "target_hardware": "AX620E",
 "quant": {"input_configs": [{"tensor_name": "features", "calibration_dataset": "$out/measure.tar", "calibration_format": "Numpy", "calibration_size": -1,
                              "calibration_mean": [0], "calibration_std": [1]}],
           "calibration_method": "MinMax", "precision_analysis": true, "layer_configs": $layers},
 "compiler": {"check": 0}}
END
python3 /npu/pads.py "/ai/t$n.onnx" net.onnx
pulsar2 build --config config.json
: > list
for f in /ai/try-"$n"/*.npy; do
  name=$(basename "$f" .npy); mkdir -p "in/$name"; echo "$name" >> list
  python3 -c "import numpy, sys; numpy.load(sys.argv[1]).tofile(sys.argv[2])" "$f" "in/$name/features.bin"
done
pulsar2 run --model made/compiled.axmodel --input_dir in --output_dir said --list list
ls -lR made/compiled.axmodel said
