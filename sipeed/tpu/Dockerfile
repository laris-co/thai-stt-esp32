# TPU-MLIR, the compiler for the AI unit (TPU) of the SG2002 in LicheeRV Nano and MaixCAM, with its simulator. From PyPI, no registration.
# Ubuntu 22.04 and nothing newer: the package brings the C library of that system (2.35) along, and its Python then finds no newer one.
#   docker build -t thai-stt-sg2002-tpu .
FROM ubuntu:22.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3 python3-dev python3-pip gcc libc6-dev libgomp1 libgl1 \
    libglib2.0-0 libquadmath0 libncurses6 libtinfo6 && rm -rf /var/lib/apt/lists/*
# psutil and torch: its tools need them, but the package does not ask for them
RUN pip install --no-cache-dir 'tpu_mlir[onnx]==1.31' psutil && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
