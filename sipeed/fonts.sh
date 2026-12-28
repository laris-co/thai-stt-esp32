#!/usr/bin/env bash
# fonts.sh FOLDER ...      which fonts of an unpacked image have Thai letters? Asks every font for the letter ko kai. Needs fontconfig
set -euo pipefail
for d in "$@"; do
  find "$d" -type f \( -iname '*.ttf' -o -iname '*.otf' -o -iname '*.ttc' \) -print0 | xargs -0 -r -P 4 -n 8 fc-query -f '%{family[0]}\t%{charset}\n' 2>/dev/null | sort -u -t$'\t' -k1,1 |
    awk -F'\t' -v d="$(basename "$d")" 'function hex(s,  i, v) { for (i = 1; i <= length(s); i++) v = 16 * v + index("0123456789abcdef", substr(s, i, 1)) - 1; return v }
      { n++; m = split($2, r, " "); for (i = 1; i <= m; i++) { split(r[i], x, "-"); a = hex(x[1]); b = x[2] ? hex(x[2]) : a; if (a <= 3585 && b >= 3585) { t++; print "  " $1; break } } }
      END { print d ": " n + 0 " families, with Thai letters: " t + 0 }'
done
