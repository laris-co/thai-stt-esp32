# nncase, the compiler for the K230's KPU, with its simulator. nncase 2.11 is a .NET 7 program behind a Python package: neither belongs on the PC itself.
#   docker build -t thai-stt-k230-nncase .      once
FROM mcr.microsoft.com/dotnet/runtime:7.0 AS dotnet
FROM python:3.12-slim-bookworm
COPY --from=dotnet /usr/share/dotnet /usr/share/dotnet
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir nncase==2.11.0 nncase-kpu==2.11.0 numpy==1.26.4 onnx==1.17.0 onnxruntime==1.20.1
# the simulator starts a program of its own, nncase.simulator.k230.sc, and looks for it in the PATH
ENV DOTNET_ROOT=/usr/share/dotnet PATH=/usr/share/dotnet:$PATH:/usr/local/lib/python3.12/site-packages
# we have no plugins for it, but without a folder for them every process of nncase begins with a warning
ENV DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1 DOTNET_CLI_TELEMETRY_OPTOUT=1 PYTHONDONTWRITEBYTECODE=1 NNCASE_PLUGIN_PATH=/opt
