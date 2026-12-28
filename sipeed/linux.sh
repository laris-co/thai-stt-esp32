#!/usr/bin/env bash
# linux.sh FOLDER      the program started by the Python of an official image of Sipeed, on an emulated C906. FOLDER: the unpacked root file system of the image,
#                      its second partition: debugfs -R "rdump / FOLDER" PARTITION. The kernel is that of this PC, only the files are Sipeed's
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$1" && pwd)
exec docker run --rm --init --network none --memory 3g --memory-swap 3g -u "$(id -u):$(id -g)" -e HOME=/tmp -v "${here%/*}:/thai-stt:ro" -v "$root:/image:ro" \
  -w /thai-stt/sipeed thai-stt-sipeed-tools bash -c '
    ulimit -c 0; q="qemu-riscv64 -cpu c906fdv -L /image"
    sed -n "s/^PRETTY_NAME=//p" /image/etc/os-release
    cat > /tmp/start.py <<END
import platform, subprocess, sys
print("Python", sys.version.split()[0], "on", platform.machine(), flush=True)
emulator = ["/opt/xuantie/bin/qemu-riscv64", "-cpu", "c906fdv"]      # a board does not need this
model = ["../model/thai-stt.mmrt", "../model/thai-stt.lm"]
for i in range(1, 6):
    said = subprocess.run(emulator + ["build/c906-v/thai-stt", *model, f"../test/speech/{i}.wav"], stdout=subprocess.PIPE, check=True).stdout
    print(said.decode().strip(), flush=True)
END
    PYTHONHOME=/image/usr $q -E LD_LIBRARY_PATH=/image/usr/lib /image/usr/bin/python3.11 /tmp/start.py
    printf "the shell of the image on a C906 without vectors: "
    qemu-riscv64 -cpu c906fd -L /image /image/usr/bin/busybox true 2>/dev/null && echo runs || echo "stops, code $?"'
