#!/usr/bin/env bash
# Record one Clawhauser program on the pod, export its observations and render its videos.
# Usage: record_program.sh PROGRAM   (writes $T/recordings-v2/<program's directory>, log in $T/logs/record-PROGRAM.log)
set -uo pipefail
T=/workspace/diagen/clawhauser-task
worker=$T/genesis/examples/validation/clawhauser/venv-worker.sh
program=$1
dir=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["directory"])' \
    "$T/genesis/examples/validation/clawhauser/programs.json" "$program")
out=$T/${OUTROOT:-recordings-v2}/$dir
log=$T/logs/record-$program${TAG:-}.log
mkdir -p "$(dirname "$out")"
[[ -e $out ]] && { echo "refused: $out exists" >> "$log"; exit 1; }
cd "$T"
say() { echo "$(date -u +%FT%TZ) $*" >> "$log"; }
say "record $program -> $out"
WORKER_INDEX=$program "$worker" record --trajectory "$program" --out "$out" ${SUBSTEPS:+--substeps $SUBSTEPS} >> "$log" 2>&1 || { say "record failed"; echo 3 > "$T/logs/record-$program.exit"; exit 3; }
say "observations"
WORKER_INDEX=$program "$worker" observations "$out" >> "$log" 2>&1 || { say "observations failed"; echo 4 > "$T/logs/record-$program.exit"; exit 4; }
say "video"
WORKER_INDEX=$program "$worker" video "$out" >> "$log" 2>&1 || { say "video failed"; echo 5 > "$T/logs/record-$program.exit"; exit 5; }
say "done"
echo 0 > "$T/logs/record-$program.exit"
