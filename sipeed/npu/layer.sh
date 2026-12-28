# layer.sh CHANNELS LENGTH TAPS layer|own      one line of layers.sh; runs in the image
w=$(mktemp -d); cd "$w"
python3 - "$@" <<'P'
import os, sys
import numpy as np, onnx
from onnx import helper as h, numpy_helper as nh
C, T, k, own = *map(int, sys.argv[1:4]), sys.argv[4] == "own"
r, p = np.random.default_rng(0), k // 2
const = {"W": r.normal(0, .3, (C, 1, 1, k)).astype(np.float32), "P": r.normal(0, .1, (C, C, 1, 1)).astype(np.float32)}
nodes = [h.make_node("Conv", ["e" if own else "features", "W"], ["a"], "depthwise", kernel_shape=[1, k], pads=[0, 0, 0, 0] if own else [0, p, 0, p], group=C),
         h.make_node("Relu", ["a"], ["b"]), h.make_node("Conv", ["b", "P"], ["scores"], "1x1", kernel_shape=[1, 1])]
if own:
    const["n"] = np.int64([0, 0, 0, p, 0, 0, 0, p])
    nodes.insert(0, h.make_node("Pad", ["features", "n"], ["e"], "empty"))
g = h.make_graph(nodes, "g", [h.make_tensor_value_info("features", 1, [1, C, 1, T])], [h.make_tensor_value_info("scores", 1, [1, C, 1, T])],
                 [nh.from_array(v, n) for n, v in const.items()])
m = h.make_model(g, opset_imports=[h.make_opsetid("", 13)])
m.ir_version = 8
onnx.save(m, "m.onnx"), os.makedirs("in/x"), open("list", "w").write("x\n")
for i in range(4):
    np.save(f"{i}.npy", r.normal(0, 1, (1, C, 1, T)).astype(np.float32))
np.load("0.npy").tofile("in/x/features.bin")
P
tar -cf m.tar ./[0-3].npy
echo '{"model_type":"ONNX","npu_mode":"NPU2","input":"m.onnx","output_dir":"made","target_hardware":"AX620E","quant":{"input_configs":[{"tensor_name":"features",
"calibration_dataset":"m.tar","calibration_format":"Numpy","calibration_size":-1,"calibration_mean":[0],"calibration_std":[1]}],"calibration_method":"MinMax"},"compiler":{"check":0}}' > c.json
pulsar2 build --config c.json > build.log 2>&1 || { echo "$* not built"; exit 0; }
if pulsar2 run --model made/compiled.axmodel --input_dir in --output_dir said --list list > run.log 2>&1; then said=runs; else said="stops: $(grep -o 'assert(layer_cfg.ifm_buffer_width_m1' run.log | head -1)"; fi
printf "%8s %6s %5s  %-24s %s\n" "$1" "$2" "$3" "$([ "$4" = own ] && echo own step || echo inside the layer)" "$said"
