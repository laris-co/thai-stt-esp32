#!/usr/bin/env bash
# fetch.sh [PART...]     everything that the training needs, from public places and without a login
#
# Without a name: all parts, 18 GB. They go to $STT, or to work/ beside this file. Run it again after a break: finished
# files are not loaded twice.
#
#   english   0.04 GB   NVIDIA's English Citrinet-256: the weights that the training begins with
#   fleurs    2.4 GB    FLEURS, Thai: sentences read aloud, for training and for tests
#   porjai    7.5 GB    Porjai, Central Thai
#   cv22      6.8 GB    Common Voice 22, Thai
#   noises    0.9 GB    500 sounds of AudioSet and 210 pieces of music of FMA
#   rooms     0.01 GB   the echoes of 270 real rooms, measured by MIT
#   texts     0.5 GB    for the language model: scb-mt-en-th-2020 and Thai Wikipedia
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "${STT:=$here/work}"
cd "$STT"

if command -v hf >/dev/null; then hf=(hf); else hf=(uvx --from huggingface_hub hf); fi # Hugging Face's own tool
data() { "${hf[@]}" download --repo-type dataset "$@"; }

[ $# -gt 0 ] || set -- english fleurs porjai cv22 noises rooms texts
for part; do
  echo "== $part"
  case $part in
    english)
      "${hf[@]}" download nvidia/stt_en_citrinet_256_ls stt_en_citrinet_256_ls.nemo --local-dir en256
      tar -xf en256/stt_en_citrinet_256_ls.nemo -C en256 ./model_weights.ckpt ./vocab.txt # a .nemo file is a tar archive
      ;;
    fleurs) data google/fleurs --include "data/th_th/*" --local-dir corpora/fleurs ;;
    porjai) data CMKL/Porjai-Thai-voice-dataset-central --include "data/*" --local-dir corpora/porjai ;;
    cv22)
      wanted=()
      for s in test dev train other; do wanted+=(--include "audio/th/$s/*" --include "transcript/th/$s.tsv"); done
      data fsicoli/common_voice_22_0 "${wanted[@]}" --local-dir corpora/cv22
      ;;
    noises)
      data agkphysics/AudioSet data/bal_train/09.parquet --local-dir corpora/noises
      data mchl914/fma_xsmall fma_xs.zip --local-dir corpora/noises
      ;;
    rooms) data davidscripka/MIT_environmental_impulse_responses --include "16khz/*" --local-dir corpora/rooms ;;
    texts)
      data wikimedia/wikipedia --include "20231101.th/*" --local-dir texts/wiki
      if [ ! -e texts/scb.zip ]; then
        curl -fL --retry 5 -C - -o texts/scb.zip.part https://archive.org/download/scb_mt_enth_2020/data.zip
        mv texts/scb.zip.part texts/scb.zip
      fi
      ;;
    *) echo "fetch.sh: no part called $part" >&2; exit 2 ;;
  esac
done
