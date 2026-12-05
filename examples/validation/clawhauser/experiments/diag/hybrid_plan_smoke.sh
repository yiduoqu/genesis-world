#!/usr/bin/env bash
# One fixed-plan hybrid execution in the hybrid-line test workspace, with the smoke asset and its observation.
# Use: hybrid_plan_smoke.sh WS PLAN_JSON
set -uo pipefail
ws=$1
plan=$2
planner=$ws/simpact/part-aware-sim-control
here=$ws/hanson-genesis/examples/validation/clawhauser/simpact
smoke=$ws/smoke
run=$smoke/plan
export PYTHONPATH="$planner:$planner/examples/10_heterogeneous" ROBOSIMSTUDIO_RENDERER=tiled PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
py=$planner/.venv/bin/python
rm -rf "$run" "$run.log" "$smoke/plan.done"
mkdir -p "$run"
$py -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["task"]))' "$smoke/observe/observation.json" > "$run/task.json"
start=$(date +%s)
( nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader -l 20 > "$run/gpu.txt" ) &
mon=$!
$py "$here/worker.py" --model hybrid --parameters "$smoke/parameters.json" --video worker --index 0 \
    --task-config "$run/task.json" --plan "$plan" --out "$run/attempt" > "$run.log" 2>&1
code=$?
kill $mon
{
    echo "plan exit $code after $(( $(date +%s) - start )) s"
    tail -3 "$run.log" | cut -c1-300
    $py -c 'import json,sys; d=json.load(open(sys.argv[1])); o=d["outcome"]; print(json.dumps({k: v for k, v in o.items() if k not in ("mesh_quality", "model_validity", "native_hybrid_outcome", "diagnostics")})[:2500]); print("native", json.dumps(o.get("native_hybrid_outcome"))[:600]); print("timing", d["timing"]); print("frames", len(d.get("trajectory", d.get("frames", []))))' "$run/attempt/rollout.json" 2>&1 | head -8
    ls "$run/attempt"
    sort -t, -k2 -n "$run/gpu.txt" | tail -3
} > "$smoke/plan.txt" 2>&1
touch "$smoke/plan.done"
