#!/usr/bin/env bash
set -eu
# Use this entry with the handoff launcher. A single worker replays all recorded commands.
if (( WORKER_INDEX != 0 )); then exit 0; fi
if (( $# != 2 )); then
    echo "Usage: replay-worker.sh /absolute/path/to/capture /absolute/path/to/new-replay" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
exec "$here/worker.sh" record --role record --replay "$1/observations/commands.npz" --out "$2"
