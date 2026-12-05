#!/usr/bin/env bash
# Smoke-test the SIMPACT hanging workers: one common initial observation per model, and optionally one
# fixed plan execution. Parameters come from whichever fits are finished; an unfinished EMPM fit is
# replaced by the previous run's selected material, written as a receipt marked smoke-only.
# Use: simpact_smoke.sh MODEL [PLAN_JSON]
set -uo pipefail
T=/workspace/diagen/clawhauser-task
model=$1
plan=${2:-}
root=$T/simpact
planner=$root/part-aware-sim-control
here=$T/genesis/examples/validation/clawhauser/simpact
smoke=$T/simpact-smoke
stamp=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$smoke"
export PYTHONPATH="$planner:$planner/examples/10_heterogeneous"
export ROBOSIMSTUDIO_RENDERER=tiled PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
py=$planner/.venv/bin/python
rm -f "$smoke/$model.done"
{
    echo "start $stamp model $model plan ${plan:-none}"
    $py - "$smoke/params-$model.json" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "/workspace/diagen/clawhauser-task/genesis/examples/validation/clawhauser/simpact")
import select_parameters as s
T = Path("/workspace/diagen/clawhauser-task")
c = T / "calibration"
out = {"schema": "clawhauser-simpact-parameters-v1", "smoke": True}
try:
    out["hybrid"] = s.hybrid(c / "newton/fit01", 1)
except Exception as error:
    print("hybrid parameters unavailable:", type(error).__name__, error)
out["mass_spring"] = s.mass_spring(c / "phystwin/official-fit", c / "contact-data", T / "recordings/calibration-1-tail-bend/observations")
try:
    out["mpm"] = s.mpm(c / "empm/offline-fit-20-frames/result.json")
except Exception as error:
    receipt = T / "simpact-smoke/empm-smoke-receipt.json"
    receipt.write_text(json.dumps({
        "status": "complete", "method": "offline_adamw", "smoke_only": True,
        "empm_revision": "smoke: previous 20-frame run's selected material",
        "selected_iteration": 24, "winner": {"young_pa": 499520.57, "poisson_ratio": 0.30113},
    }))
    out["mpm"] = s.mpm(receipt)
    print("mpm parameters: smoke receipt", error)
Path(sys.argv[1]).write_text(json.dumps(out, indent=2))
print(json.dumps({k: v.get("plush_young_pa", v.get("young_pa", v.get("selected_epoch"))) for k, v in out.items() if isinstance(v, dict)}))
EOF
    obs=$smoke/$model-observe-$stamp
    start=$(date +%s)
    $py "$here/worker.py" --model "$model" --parameters "$smoke/params-$model.json" observe --task clawhauser_hang --out "$obs" > "$obs.log" 2>&1
    echo "observe exit $? after $(( $(date +%s) - start )) s -> $obs"
    tail -4 "$obs.log" | cut -c1-400
    if [[ -s $obs/observation.json ]]; then
        $py - "$obs/observation.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
g, s0 = d["geometry"], d["snapshots"][0]
print("representation", g.get("representation"), "weight_n", round(g["weight_n"], 4), "radius", g.get("toy_contact_radius_m"),
      "rod_free_end", [round(x, 4) for x in g["rod_free_end_world_m"]], "rod_len", round(g["rod_length_m"], 4))
print("loop nominal", [round(x, 4) for x in g["grasp_candidates"]["loop"]["nominal_pad_center_world_m"]],
      "tail nominal", [round(x, 4) for x in g["grasp_candidates"]["tail"]["nominal_pad_center_world_m"]])
o = s0["objects"]["clawhauser_hang"]
print("initial min_z", round(o["minimum_z"], 4), "shifts", {k: [round(x, 4) for x in v] for k, v in o.get("settled_part_shifts_m", {}).items()})
h = s0["hanging"]
print("hanging", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in h.items() if not isinstance(v, list)})
print("loop center", [round(x, 4) for x in h["loop_center_world_m"]], "hole", [round(x, 4) for x in h["hole_center_world_m"]])
print("outcome", d["outcome"], "build_s", round(d["timing"]["build_seconds"], 1), "wall_s", round(d["timing"]["wall_seconds"], 1))
print("revisions", d["revisions"], "local_changes", d["controller_has_local_changes"])
EOF
    fi
    if [[ -n $plan ]]; then
        run=$smoke/$model-plan-$stamp
        start=$(date +%s)
        mkdir -p "$run"
        cp "$obs/observation.json" "$run/" 2>/dev/null
        $py "$here/worker.py" --model "$model" --parameters "$smoke/params-$model.json" --video worker --index 0 \
            --task-config <($py -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["task"]))' "$obs/observation.json") \
            --plan "$plan" --out "$run/attempt" > "$run.log" 2>&1
        echo "plan exit $? after $(( $(date +%s) - start )) s -> $run"
        tail -3 "$run.log" | cut -c1-300
        $py -c 'import json,sys; d=json.load(open(sys.argv[1])); o=d["outcome"]; print(json.dumps({k: v for k, v in o.items() if k not in ("mesh_quality", "model_validity")})[:3000]); print("timing", d["timing"])' "$run/attempt/rollout.json" 2>&1 | head -5
    fi
    echo "end $(date -u +%FT%TZ)"
} > "$smoke/$model-$stamp.txt" 2>&1
touch "$smoke/$model.done"
