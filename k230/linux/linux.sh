#!/usr/bin/env bash
# linux.sh      the recogniser on the K230's own Linux, without a board. Boots the maker's Linux in QEMU as a whole machine, twice, with our programs in it:
#                 1. QEMU's "k230" machine. It has the K230's small core, which has no vectors: the program in plain C, and what happens to the other one
#                 2. QEMU's "virt" machine with a C908 that has vectors: the maker's card from its kernel to its Python, which starts the program with vectors,
#                    alone and eight at a time on one core. The kernel must then put the vector registers away and bring them back in the middle of the loops
#               Ends with an error unless all of them give the checksums of the ESP32 boards and the texts of the PC. Before it, in the folder above:
#                 docker build -t thai-stt-k230-system linux      some minutes, once
#                 ./tools.sh ./build.sh                           the programs
#               Loads 121 MB from the maker, once. What comes from there runs in QEMU only, and QEMU in a container without a network. Takes some 5 minutes.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p build/linux
card=CanMV-K230_LCKFB_linux_v1.6_nncase_v2.11.0_c18d3dcc_sdcard.img.gz            # k230_linux_sdk v1.6 of 17 December 2026, for the Lushan Pi
from=https://download.kendryte.com/k230/release/linux_sdk_images/v1.6/k230_canmv_lckfb_defconfig

if [ "${1-}" != inside ]; then
  box() { docker run --rm --cpus 4 --memory 4g --memory-swap 4g -u "$(id -u):$(id -g)" -v "${PWD%/*}:/thai-stt" -w /thai-stt/k230 "$@"; }
  [ -f "build/linux/$card" ] || { box thai-stt-k230-system curl -fsSL -o "build/linux/part" "$from/$card"; mv build/linux/part "build/linux/$card"; }
  box --network none thai-stt-k230-system linux/linux.sh inside; exit
fi

cd build/linux
echo "2daacb8c480142eae8160c2c55fd3c4ef32d603f8455e776eb84658babdfd3c1  $card" | sha256sum -c
files=(../../../model/thai-stt.{mmrt,lm} ../../../test/speech/[1-5].wav)
../x86_64/thai-stt "${files[@]}" > right                                          # what the PC says. These are the checksums of the boards:
[ "$(cut -d ' ' -f 4 right | xargs)" = "aaa231ff 30db36cb a7f2b69c ec44cd33 145869a1" ] || { echo "the program for the PC is wrong already"; exit 1; }
check() {     # check TIMES FILE: has each of the five lines so many times, and no other line about these sounds
  diff <(for _ in $(seq "$1"); do cat right; done | sort) <(grep -a '^[1-5]\.wav ' "$2" | sort)
  echo "$((5 * $1)) times the right checksum and the right text"
}
gzip -dc "$card" > card.img
boot="card.img?offset=$((8192 * 512))" root="card.img?offset=$((262144 * 512))"   # its two partitions
debugfs -R "dump /Image Image" "$boot"; debugfs -R "dump /k230-canmv-lckfb.dtb k230.dtb" "$boot"

echo "1. The small core, in QEMU's k230, with the maker's kernel"
# The kernel stays as it is. The maker's device tree is that of the board, where Linux runs on the big core. Four things are not so in this machine:
# shellcheck disable=SC2046
fdtput -t s k230.dtb /cpus/cpu@0 riscv,isa-extensions $(fdtget k230.dtb /cpus/cpu@0 riscv,isa-extensions | sed 's/ v / /')         # it has no vectors,
fdtput -t s k230.dtb /soc/dw200@90008000 status disabled                          # no video scaler, for which its driver would wait for ever,
fdtput -t s k230.dtb /soc/sysctl/sysctl_reset@91101000 status disabled            # no reset unit. Without it, "reboot" asks the watchdog, and that is there.
fdtput -t x k230.dtb /memory@0 reg 0 0 0 40000000                                 # And 1 GB of memory, not half of it: QEMU puts small.cpio.gz behind that half
rm -rf small; mkdir -p small/{bin,proc,stt}
cp /opt/riscv64/usr/bin/busybox small/bin; cp "${files[@]}" small/stt; cp ../riscv64-c/thai-stt small/stt/plain; cp ../riscv64/thai-stt small/stt/vectors
cat > small/init <<'END'
#!/bin/busybox sh
busybox mount -t proc proc /proc
busybox uname -sr
cd /stt
./plain thai-stt.mmrt thai-stt.lm [1-5].wav; echo "plain C: exit $?"
./vectors thai-stt.mmrt thai-stt.lm 1.wav; echo "vectors: exit $?"
busybox reboot -f
END
chmod +x small/init; (cd small && find . | cpio -o -H newc -R 0:0 --quiet | gzip) > small.cpio.gz
timeout 600 qemu-system-riscv64 -M k230 -kernel Image -dtb k230.dtb -initrd small.cpio.gz -append "console=ttyS0 loglevel=3" -nographic -no-reboot \
  | tr -d '\r' > small.log
grep -aE '^(Linux|plain C: exit 0$)' small.log
check 1 small.log
grep -a '^vectors: exit 132$' small.log                                           # 128 + 4: an illegal instruction, as it must be on this core

echo "2. A big core, in QEMU's virt, with the maker's card. Nothing on it is changed, only our files are added"
cat > hear.py <<'END'
import os, resource, subprocess, sys
os.chdir("/stt")
FILES = ["thai-stt.mmrt", "thai-stt.lm", *(f"{n}.wav" for n in range(1, 6))]

def end(p):
    print(p.communicate()[0].decode(), end="")
    assert p.returncode == 0, p.returncode

print("Linux", os.uname().release, "Python", sys.version.split()[0], "cores", os.cpu_count())
for program in "plain", "vectors":                # the most memory that it takes: Linux knows it, while the program waits for a sixth sound out of a pipe
    os.mkfifo(program + ".wav")
    p = subprocess.Popen(["./" + program, *FILES, program + ".wav"], stdout=subprocess.PIPE)
    with open(program + ".wav", "wb") as pipe:    # goes on when the program opens the other end
        print(program, *(" ".join(line.split()) for line in open(f"/proc/{p.pid}/status") if line.startswith(("VmHWM", "RssFile"))))
        pipe.write(open("1.wav", "rb").read())
    end(p)
for _ in range(3):
    for p in [subprocess.Popen(["./vectors", *FILES], stdout=subprocess.PIPE) for _ in range(8)]:
        end(p)
print("the kernel took the core away from them", resource.getrusage(resource.RUSAGE_CHILDREN).ru_nivcsw, "times")
END
printf '#!/bin/sh\npython3 /stt/hear.py > /dev/console 2>&1\nsync; poweroff -f\n' > S99hear     # the maker's init starts it after all the rest
{ echo "mkdir /stt"
  for f in "${files[@]}" hear.py; do echo "write $f /stt/${f##*/}"; done
  echo "write ../riscv64-c/thai-stt /stt/plain"; echo "write ../riscv64/thai-stt /stt/vectors"; echo "write S99hear /etc/init.d/S99hear"
  for f in /stt/plain /stt/vectors /etc/init.d/S99hear; do echo "set_inode_field $f mode 0100755"; done; } > onto-the-card
debugfs -w -f onto-the-card "$root" > onto-the-card.log 2>&1
timeout 3000 qemu-system-riscv64 -M virt -cpu thead-c908v -smp 1 -m 1G -kernel Image -append "console=ttyS0 loglevel=3 root=/dev/vda2 rw" \
  -drive file=card.img,format=raw,if=none,id=card -device virtio-blk-device,drive=card -nographic -no-reboot | tr -d '\r' > big.log
grep -aE '^(Linux .* Python|plain Vm|vectors Vm|the kernel took)' big.log
check 26 big.log                                                                  # one alone in plain C, one alone with vectors, three times eight
