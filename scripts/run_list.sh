#!/bin/bash
# Run every line of a run list, PAR at a time (default 4), from the repository root:
#     scripts/run_list.sh experiments/11_mnist_four/runs.txt [PAR]
# Each line is "<output dir> <python module> [<arguments>...]". A run whose output dir already has a stdout file is
# skipped, so an interrupted list can be restarted. Progress goes to <list>.log.
set -u
LIST=$1; PAR=${2:-4}; LOG=$LIST.log
PY=${PY:-python}
one() {
  out=$1; mod=$2; shift 2
  [ -e "$out.stdout" ] && return
  mkdir -p "$(dirname "$out")"
  if PYTHONPATH=. $PY -m "$mod" "$@" --out "$out" > "$out.stdout" 2>&1; then echo "$(date '+%F %T') done $out" >> "$LOG"
  else echo "$(date '+%F %T') FAILED $out" >> "$LOG"; fi
}
export -f one; export LOG PY
echo "$(date '+%F %T') start $LIST PAR $PAR" >> "$LOG"
sed 's/ *$//' "$LIST" | grep -v '^$' | grep -v '^#' | xargs -P "$PAR" -L 1 bash -c 'one "$@"' _
echo "$(date '+%F %T') end $LIST" >> "$LOG"
