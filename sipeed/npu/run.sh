#!/usr/bin/env bash
# run.sh FOLDER GROUP [reference]      recordings of ../build/ai/GROUP (try-501, noisy-501) through the finished file of npu.sh in the maker's simulator;
#                                      reference: through the network with its 8 bit steps, but before it was laid out for the chip. Scores: FOLDER/GROUP-NAME.npy
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
exec docker run --rm --init --network none --memory 6g --memory-swap 6g --shm-size 512m --cpus 4 --cpu-shares 64 -e OWNER="$(id -u):$(id -g)" \
  -v "$here/../build/ai:/ai" --entrypoint bash pulsar2:8.0 -c '
    set -euo pipefail; out=/ai/$1 group=$2 w=$(mktemp -d); trap "chown -R $OWNER $out" EXIT; cd "$w"; mkdir in said
    python3 - "$group" <<END
import glob, numpy, os, sys
for f in sorted(glob.glob(f"/ai/{sys.argv[1]}/*.npy")):
    n = os.path.basename(f)[:-4]; os.makedirs(f"in/{n}"); numpy.load(f).tofile(f"in/{n}/features.bin"); print(n, file=open("list", "a"))
END
    if [ "${3-}" = reference ]; then what="$out/made/quant/quant_axmodel.onnx --target_hardware AX620E --mode Reference"; else what=$out/made/compiled.axmodel; fi
    split -n r/4 list part-                                   # four at a time: each of them uses one processor
    ids=(); for l in part-*; do pulsar2 run --model $what --input_dir in --output_dir said --list "$l" > "$l.log" 2>&1 & ids+=($!); done
    for i in "${ids[@]}"; do wait "$i" || { tail -n 20 part-*.log; exit 1; }; done
    python3 - "$group" "$out" <<END
import glob, numpy, sys
for n in open("list").read().split():
    f, = glob.glob(f"said/{n}/scores*"); numpy.save(f"{sys.argv[2]}/{sys.argv[1].split(chr(45))[0]}-{n}.npy", numpy.fromfile(f, numpy.float32))
END
    ls "$out" | grep -c npy' - "$@"
