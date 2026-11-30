#!/usr/bin/env bash
# Replay a single archived clip using the Arrhenius takeover allocations.
set -eu
if (( $# != 2 )); then
    echo "Usage: replay-allocated.sh /absolute/path/to/capture /absolute/path/to/fresh-output" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
task=$(cd "$here/../../../.." && pwd)
handoff="$(dirname "$task")/pivot-handoff-20261130T012700Z"
capture=$(realpath "$1")
output=$(realpath -m "$2")
cd "$task"
if [[ -n "${WORKER_INDEX:-}" ]]; then
    exec "$here/replay-worker.sh" "$capture" "$output"
fi
active() { [[ "$(squeue -h -j "$1" -o '%u %T' 2>/dev/null)" == "$(id -un) RUNNING" ]]; }
if active 5903198 && active 5920690; then
    exec "$handoff/run-on-four.sh" "$here/replay-worker.sh" "$capture" "$output"
fi
if active 5920690; then
    exec srun --jobid=5920690 --exact --exclusive --nodes=1 --ntasks=2 --cpus-per-task=8 --mem=64G \
        --gpus-per-task=nvidia_gh200_120gb:1 --gpu-bind=single:1 \
        bash -c 'export WORKER_INDEX=$SLURM_LOCALID WORKER_COUNT=2; exec "$@"' bash "$here/replay-worker.sh" "$capture" "$output"
fi
echo "The takeover allocations have ended. On an allocated GPU, run worker.sh record --replay $capture/observations/commands.npz --out $output" >&2
exit 1
