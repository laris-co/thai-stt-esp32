# TPU-MLIR, the compiler for the AI unit (TPU) of the SG2002 in LicheeRV Nano and MaixCAM, with its simulator. From PyPI, no registration.
#   docker build -t thai-stt-sg2002-tpu .
FROM python:3.10-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev libgomp1 libgl1 libglib2.0-0 libquadmath0 libncurses6 libtinfo6 \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir 'tpu_mlir[onnx]==1.31'
