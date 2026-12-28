# The tools for this folder: a gcc newer than 14 (that one breaks off with an internal error at our vector loops for the C906), and the QEMU of the maker of the
# C906, which knows its older vectors (RVV 0.7.1, "XTheadVector"). QEMU's own releases do not.
#   docker build -t thai-stt-sipeed-tools .       some minutes, once
FROM debian:trixie-slim AS qemu
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git build-essential ninja-build pkg-config python3 python3-venv python3-pip \
    libglib2.0-dev flex bison
RUN git init -q /src && cd /src && git fetch -q --depth 1 https://github.com/XUANTIE-RV/qemu 0258f62b9436e72a8d6710f924ff09b6e54d4abf && git checkout -q FETCH_HEAD
RUN cd /src && ./configure --prefix=/opt/xuantie --target-list=riscv64-linux-user --enable-plugins --disable-docs --disable-tools --disable-werror \
 && ninja -C build -j4 && ninja -C build install && strip /opt/xuantie/bin/qemu-*

FROM debian:forky-slim
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev gcc-riscv64-linux-gnu libc6-dev-riscv64-cross gcc-aarch64-linux-gnu \
    libc6-dev-arm64-cross libglib2.0-dev pkg-config python3 && rm -rf /var/lib/apt/lists/*
COPY --from=qemu /opt/xuantie /opt/xuantie
ENV PATH="/opt/xuantie/bin:${PATH}"
