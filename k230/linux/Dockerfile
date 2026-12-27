# For linux.sh: QEMU for whole riscv64 machines, and what takes files out of a card image and puts some in without mounting it.
#   docker build -t thai-stt-k230-system linux       in the folder above, some minutes, once
FROM debian:trixie-slim AS qemu
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl xz-utils build-essential ninja-build pkg-config python3 python3-venv \
    libglib2.0-dev libfdt-dev
# The checksum is that of a file with a good signature: key CEACC9E15534EBABB82D3FA03353C9CEF108B584, QEMU's release manager
RUN mkdir /src && cd /src && curl -fsSLO https://download.qemu.org/qemu-11.1.4.tar.xz \
 && echo '2ec793f6eb71425797906837e05f7539df2ba580810d5bcfcbb06f2dc9b07458  qemu-11.1.4.tar.xz' | sha256sum -c \
 && tar -xJf qemu-11.1.4.tar.xz --strip-components=1
RUN cd /src && ./configure --prefix=/opt/qemu --target-list=riscv64-softmmu --disable-docs --disable-tools --disable-werror \
 && ninja -C build -j4 qemu-system-riscv64 && mkdir -p /opt/qemu/bin /opt/qemu/share/qemu && cp build/qemu-system-riscv64 /opt/qemu/bin \
 && strip /opt/qemu/bin/qemu-system-riscv64 && cp pc-bios/opensbi-riscv64-generic-fw_dynamic.bin /opt/qemu/share/qemu

FROM debian:trixie-slim
# busybox is for the machine inside: a shell for riscv64 in one file, without vectors
RUN dpkg --add-architecture riscv64 && apt-get update && apt-get install -y --no-install-recommends ca-certificates curl cpio e2fsprogs device-tree-compiler \
    libglib2.0-0t64 libfdt1 && cd /tmp && apt-get download busybox-static:riscv64 && dpkg-deb -x busybox-static_*.deb /opt/riscv64 \
 && rm -rf /tmp/*.deb /var/lib/apt/lists/*
COPY --from=qemu /opt/qemu /opt/qemu
ENV PATH="/opt/qemu/bin:${PATH}"
