#!/usr/bin/env bash
# tools.sh COMMAND ...      runs a command in the tools image, in this folder, with at most 3 GB of memory and 6 processors
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
exec docker run --rm --init --ulimit core=0 --memory 3g --memory-swap 3g --cpus 6 -u "$(id -u):$(id -g)" -v "${here%/*}:/thai-stt" -w /thai-stt/sipeed thai-stt-sipeed-tools "$@"
