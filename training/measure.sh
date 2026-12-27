#!/usr/bin/env bash
# measure.sh NAME FILE.lm...     all there is to know about runs/NAME/final.pt; it also goes into runs/NAME/measured.txt
#
# Letters wrong per 100 on all dev and test sets, without and with every language model at five weights; how the network copes
# with echo and noise; what it writes when nobody speaks. The last two with the first language model as the board uses it.
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,5s/^# \?//p' "$0"; exit 2; }
export PYTHONUTF8=1 PYTHONWARNINGS=ignore
here=$(cd "$(dirname "$0")" && pwd)
runs=${STT:-$here/work}/runs
run=$1
shift
python=${PYTHON:-python3}
network=$runs/$run/final.pt
scores=$runs/$run/scores.npz
out=$runs/$run/measured.txt

say() { echo "$(date +%T) $*" | tee -a "$out"; }
measure() { "$python" "$here/$1.py" "${@:2}"; }

: >"$out"
say "letters wrong per 100"
measure lm scores "$network" "$scores"
plain=
for lm; do
  for pair in "0.3 1.2" "0.4 1.6" "0.5 2.0" "0.6 2.4" "0.7 2.8"; do
    read -r weight bonus <<<"$pair"
    result=$(measure lm test "$lm" "$scores" --weight "$weight" --bonus "$bonus")
    if [ -z "$plain" ]; then # the same every time
      plain=$(grep -a "^plain" <<<"$result")
      echo "$plain" | tee -a "$out"
    fi
    echo "$(basename "$lm") $weight $bonus: $(grep -a "^with" <<<"$result" | cut -d"{" -f2)" | tee -a "$out"
  done
done
say "echo and noise"
measure noisy "$network" cv_test:300 fleurs_test:300 --lm "$1" | tee -a "$out"
say "nobody speaks"
measure silence "$network" 300 --lm "$1" | tee -a "$out"
say "done"
