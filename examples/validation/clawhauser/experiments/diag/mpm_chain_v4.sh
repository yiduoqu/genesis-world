#!/usr/bin/env bash
# MPM line on this pod with the official drivers, unmodified:
#   wait for the new recordings -> prepare_data/prepare_contact (profile-v2) -> run_empm.py bracket over the
#   profile's Young's modulus seeds plus CMA-ES -> fit_empm_offline.py from the bracket's winner -> rod task.
set -uo pipefail
task=/workspace/diagen/clawhauser-task
L=$task/logs/mpm-chain-v4.log
R=$task/calibration-v4
profile=examples/validation/clawhauser/calibration/profile-v4.json
say() { echo "$(date -u +%FT%TZ) $*" >> "$L"; }
say "chain start"
for p in tail-swing tail-lift tail-squeeze; do
    until [[ -e $task/logs/record-$p.exit ]]; do sleep 20; done
    say "record $p exit $(cat $task/logs/record-$p.exit)"
done
[[ $(cat $task/logs/record-tail-lift.exit)$(cat $task/logs/record-tail-swing.exit)$(cat $task/logs/record-tail-squeeze.exit) == 000 ]] || { say "a calibration recording failed, stop"; exit 1; }
[[ -d $R/v2/contact-data ]] || REC=recordings-v4 bash $task/diag/prepare_v2.sh profile-v4.json ../calibration-v4/v2 >> "$L" 2>&1 || { say "prepare failed"; exit 1; }
touch $R/v2/READY
cd "$task/hanson-genesis"
export MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true PYTHONDONTWRITEBYTECODE=1
py=$task/venv-empm/bin/python
s=examples/validation/calibration
if [[ ! -f $R/empm/bracket/result.json ]] || ! grep -q '"status": "complete"' $R/empm/bracket/result.json; then
    mkdir -p $R/empm
    extra=(); [[ -d $R/empm/bracket ]] && extra=(--resume)
    say "run_empm bracket ${extra[*]:-}"
    $py $s/run_empm.py --profile $profile --empm third-party/empm --recordings $task/recordings-v4 \
        --prepared $R/v2/contact-data --out $R/empm/bracket --fine-grid --cma-generations 2 "${extra[@]}" >> $task/logs/empm-bracket-v4.log 2>&1
    say "run_empm exit $?"
fi
read young poisson < <($py -c 'import json,sys; w=json.load(open(sys.argv[1]))["winner"]; print(w["young_pa"], w["poisson_ratio"])' $R/empm/bracket/result.json)
say "bracket winner young $young poisson $poisson"
if [[ ! -f $R/empm/offline/result.json ]] || ! grep -q '"status": "complete"' $R/empm/offline/result.json; then
    extra=(); [[ -d $R/empm/offline ]] && extra=(--resume)
    say "fit_empm_offline from $young ${extra[*]:-}"
    $py $s/fit_empm_offline.py --profile $profile --empm third-party/empm --recordings $task/recordings-v4 \
        --prepared $R/v2/contact-data --out $R/empm/offline --initial-young-pa $young --initial-poisson $poisson \
        "${extra[@]}" >> $task/logs/empm-offline-v4.log 2>&1
    say "fit_empm_offline exit $?"
fi
$py -c 'import json,sys; r=json.load(open(sys.argv[1])); print("offline winner", r["winner"]["young_pa"], r["winner"]["poisson_ratio"])' $R/empm/offline/result.json >> "$L" 2>&1
planner=$task/simpact/part-aware-sim-control
hang=$task/genesis/examples/validation/clawhauser/calibration
mkdir -p $R/hang
if false; then
    say "rod task"
    (cd $planner && PYTHONPATH="$planner:$planner/examples/10_heterogeneous" ROBOSIMSTUDIO_RENDERER=tiled \
        .venv/bin/python $hang/run_empm_hang.py --fit $R/empm/offline/result.json --out $R/hang/empm) >> $task/logs/hang-empm-v4.log 2>&1
    say "rod task exit $?"
fi
touch $R/empm/DONE; say "chain done"
