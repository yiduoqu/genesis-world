#!/usr/bin/env bash
# The SIMPACT hanging campaign on the three calibrated Clawhauser models, end to end: wait for the
# fits, record the parameters each model runs with, record each model's common initial observation,
# run the planner TRIALS times per model and tabulate. Rerunning resumes: finished trials are kept,
# an interrupted trial is moved aside and run again.
#
# Environment (defaults in brackets):
#   T              task root [/workspace/diagen/clawhauser-task]
#   OUT            campaign directory [$T/simpact-campaign]
#   TRIALS         planner runs per model [5]
#   MODELS         object models [hybrid mass_spring mpm]
#   PARALLEL       1: the models' trials run at the same time; 0: trial-major, one at a time [1]
#   PER_MODEL      with PARALLEL=1, trials of one model running at the same time on the GPU [1]
#   VLM_MODEL      Codex model [gpt-6-sol]
#   WAIT_FOR_FITS  wait for the MODELS' fits' done markers in $T/logs/calibration-s1 [1]
#   RETRY_ERRORS   rerun a trial whose planner record says error [1]
#   FIRSTS         with PARALLEL=1, which chains to run here (e.g. "1" on one machine, "2" on another) [all]
#   CAMPAIGN_DIR   directory holding worker.py, plan.py and prompts/ (e.g. ../ms_panda/simpact) [this directory]
#
# The directory layout under T is the one setup_hybrid_line.sh builds (and the calibration pod's).
set -uo pipefail
T=${T:-/workspace/diagen/clawhauser-task}
shared=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
here=${CAMPAIGN_DIR:-$shared}
root=$T/simpact
planner=$root/part-aware-sim-control
out=${OUT:-$T/simpact-campaign}
trials=${TRIALS:-5}
per_model=${PER_MODEL:-1}
models=${MODELS:-"hybrid mass_spring mpm"}
vlm=${VLM_MODEL:-gpt-6-sol}
sim_py=$planner/.venv/bin/python
plan_py=$root/venv-planner/bin/python
params=$out/selected_parameters.json
log=$out/campaign.log
export PATH="$root/node/bin:$PATH"
export PYTHONPATH="$planner:$planner/examples/10_heterogeneous"
export ROBOSIMSTUDIO_RENDERER=tiled PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
mkdir -p "$out/trials" "$out/observations"
rm -f "$out/campaign.done"

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$log"; }

say "start models=[$models] trials=$trials vlm=$vlm parallel=${PARALLEL:-1} per_model=$per_model code=$here"
codex login status > /dev/null 2>&1 || say "Codex is not logged in yet; the trials wait for it"

if [[ ${WAIT_FOR_FITS:-1} == 1 ]]; then
    declare -A markers=([hybrid]=newton.done [mass_spring]=phystwin.done [mpm]=empm-offline.done)
    for model in $models; do
        marker=${markers[$model]}
        [[ -e $T/logs/calibration-s1/$marker ]] || say "waiting for $marker"
        until [[ -e $T/logs/calibration-s1/$marker ]]; do sleep 60; done
    done
fi

if [[ ! -s $params ]]; then
    # shellcheck disable=SC2086
    "$sim_py" "$shared/select_parameters.py" --calibration "$T/calibration" --models $models \
        --observations "$T/recordings/calibration-1-tail-bend/observations" --out "$params" >> "$log" 2>&1 \
        || { say "parameter selection failed, see $log"; exit 2; }
fi
say "parameters $(sha256sum "$params" | cut -c1-16)"

for model in $models; do
    obs=$out/observations/$model
    [[ -s $obs/observation.json ]] && continue
    rm -rf "$obs"
    say "observe $model"
    "$sim_py" "$here/worker.py" --model "$model" --parameters "$params" observe --task clawhauser_hang --out "$obs" \
        > "$obs.log" 2>&1 || { say "observe $model failed, see $obs.log"; exit 4; }
done

if ! codex login status > /dev/null 2>&1; then
    say "waiting for Codex login: run 'PATH=$root/node/bin:\$PATH codex login --device-auth' on this machine"
    until codex login status > /dev/null 2>&1; do sleep 60; done
fi
# One short request with the planner's Codex flags, so a model the account cannot use stops the campaign here
# instead of failing every trial.
check=$(mktemp -d)
if (cd "$check" && timeout 300 codex exec --ephemeral --ignore-user-config --skip-git-repo-check --sandbox read-only \
    --model "$vlm" --output-last-message "$check/reply.txt" "Reply with the single word OK." < /dev/null) \
    > "$out/codex-check.log" 2>&1 && [[ -s $check/reply.txt ]]; then
    say "Codex answers with $vlm: $(head -c 40 "$check/reply.txt")"
    rm -rf "$check"
else
    say "Codex could not answer with $vlm, see $out/codex-check.log"
    exit 5
fi

field() { "$plan_py" -c 'import json, sys; print(json.load(open(sys.argv[1])).get(sys.argv[2]))' "$1" "$2" 2> /dev/null; }

trial() {
    local model=$1 n=$2
    local dir=$out/trials/$model/trial-$n
    if [[ -s $dir/result.json ]] && [[ $(field "$dir/result.json" status) != error || ${RETRY_ERRORS:-1} != 1 ]]; then
        return
    fi
    [[ -e $dir ]] && mv "$dir" "$dir.aborted-$(date -u +%Y%m%dT%H%M%SZ)"
    [[ -e $dir.log ]] && mv "$dir.log" "$dir.aborted-$(date -u +%Y%m%dT%H%M%SZ).log"
    mkdir -p "$(dirname "$dir")"
    say "trial $model $n start"
    "$plan_py" "$here/plan.py" plan --observation "$out/observations/$model/observation.json" \
        --worker-command "$sim_py $here/worker.py --model $model --parameters $params --video" \
        --provider codex --model "$vlm" --out "$dir" > "$dir.log" 2>&1
    local code=$?
    say "trial $model $n exit $code status $(field "$dir/result.json" status) success $(field "$dir/result.json" success)"
}

chain() {
    # chain MODEL FIRST: trials FIRST, FIRST + PER_MODEL, ... of MODEL, one after another.
    local n
    for n in $(seq "$2" "$per_model" "$trials"); do trial "$1" "$n"; done
}

if [[ ${PARALLEL:-1} == 1 ]]; then
    for model in $models; do
        for first in ${FIRSTS:-$(seq 1 "$per_model")}; do chain "$model" "$first" & done
    done
    wait
else
    for n in $(seq 1 "$trials"); do
        for model in $models; do trial "$model" "$n"; done
    done
fi
"$sim_py" "$shared/summarize.py" --campaign "$out" >> "$log" 2>&1
say "done"
touch "$out/campaign.done"
