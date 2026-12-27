# The tools for this folder: gcc 14 for riscv64 (with RVV 1.0 intrinsics), for aarch64 and for this PC, and QEMU's user mode to run what the first two make.
#   docker build -t thai-stt-k230-tools .       some minutes, once
# QEMU is built here because Debian's is linked statically. Such a QEMU loads no plugins, and without one nobody can count instructions (count.c).
FROM debian:trixie-slim AS qemu
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl xz-utils build-essential ninja-build pkg-config python3 python3-venv \
    libglib2.0-dev
# The checksum is that of a file with a good signature: key CEACC9E15534EBABB82D3FA03353C9CEF108B584, QEMU's release manager
RUN mkdir /src && cd /src && curl -fsSLO https://download.qemu.org/qemu-11.1.4.tar.xz \
 && echo '2ec793f6eb71425797906837e05f7539df2ba580810d5bcfcbb06f2dc9b07458  qemu-11.1.4.tar.xz' | sha256sum -c \
 && tar -xJf qemu-11.1.4.tar.xz --strip-components=1
RUN cd /src && ./configure --prefix=/opt/qemu --target-list=riscv64-linux-user,aarch64-linux-user --enable-plugins --disable-docs --disable-tools \
    --disable-werror && ninja -C build -j6 && ninja -C build install && mkdir /opt/qemu/plugins \
 && cp build/contrib/plugins/*.so build/tests/tcg/plugins/libinsn.so /opt/qemu/plugins/ && strip /opt/qemu/bin/qemu-*

FROM debian:trixie-slim
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev gcc-riscv64-linux-gnu libc6-dev-riscv64-cross gcc-aarch64-linux-gnu \
    libc6-dev-arm64-cross libglib2.0-dev pkg-config python3 && rm -rf /var/lib/apt/lists/*
COPY --from=qemu /opt/qemu /opt/qemu
ENV PATH="/opt/qemu/bin:${PATH}"
