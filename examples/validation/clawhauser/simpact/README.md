# SIMPACT hanging campaign on the three calibrated Clawhauser models

The planner of `yiduoqu/part-aware-sim-control` (`part_aware_control`, branch
`hanson/model-representation-integration` at `29bc158433bce12f864e9eecdcf5661ab4712cf2`) plans and executes
the Clawhauser hanging task with SIMPACT: ten proposals from the VLM, all executed, then up to three
refinements of the best and one confirmation of a verified success. This directory runs that planner,
unchanged, on each calibrated object model -- the hybrid, the PhysTwin mass-spring and the EMPM MPM
Clawhauser -- five times per model.

- `select_parameters.py` records each model's parameters: its own fit's winner, as the three runners in
  `../calibration` read them, with the files' SHA-256.
- `worker.py` is the simulator worker. `hanging_models.install` makes the planner's own worker build the
  chosen model on the hybrid scene's rod, arm and camera, with the runners' code: `FittedHybrid`,
  `transfer` and `write_model`, each checked against the live solver. Every execution writes the model's
  asset and `material_provenance.json` to `OUT/model`.
- All three models are judged by one gate read from particle positions (`hanging_models` lists it):
  lifted, threaded on the rod, released, clear of the table, settled, and the model's own integrity
  check. The planner's native gate reads contact forces of the hybrid's VBD solver, which the
  mass-spring and MPM solvers do not report; it is still recorded for the hybrid as
  `native_hybrid_outcome`.
- `plan.py` is `python -m part_aware_control` with the hanging prompts of `prompts/`, which are the
  planner's with the gate sentences rewritten for that gate.
- A rollout the simulation loses to nonfinite state is recorded as a rejected execution
  (`reject_nonfinite`), as the planner records an unreachable pose, instead of ending the trial.
- `run_campaign.sh` runs everything in order and resumes when run again; `summarize.py` writes
  `summary.{json,csv,md}`.

On the pod, after the three fits and with Codex logged in
(`PATH=$T/simpact/node/bin:$PATH codex login --device-auth`):

```bash
nohup setsid examples/validation/clawhauser/simpact/run_campaign.sh > /dev/null 2>&1 &
tail -f /workspace/diagen/clawhauser-task/simpact-campaign/campaign.log
```

The simulator environment is the planner checkout's `.venv` (Newton `f46f596d`, the upstream-merged 1.9 the
branch moved to in `6b94dae`), built with `uv pip install -e ../newton[sim] -e .` because the checkout's
`uv.lock` still records Newton 1.8; `simulator-constraints.txt` pins the versions of the pod's environment.
The planner environment holds SIMPACT `692aab2b` and the Codex CLI.

## The hybrid line on another machine

The hybrid calibration on the three recordings and its SIMPACT trials, end to end, on any Linux GPU machine.
The bundle carries its own instructions (`HYBRID_LINE.md`, as its `README.md`) and a prompt for an AI
assistant running the line (`HYBRID_LINE_AI_PROMPT.md`, as its `AI_PROMPT.md`).

1. Where the recordings and a clone of the private `yiduoqu/part-aware-sim-control` are, pack the bundle:

   ```bash
   examples/validation/clawhauser/simpact/make_hybrid_bundle.sh RECORDINGS USB_HUB_HANDOFF/code PART_AWARE_SIM_CONTROL OUT
   ```

   `OUT/clawhauser-hybrid-line.zip` (about 360 MB) holds this example directory, the four recordings (videos,
   3D landmarks and sensors; the fit reads the three training clips of `calibration/profile.json`, the
   held-out one is for evaluation), the USB hub handoff code, and `git archive`s of the planner at
   `e0b8091` (the files the calibration exports the hybrid asset with) and at `29bc158` (the planner SIMPACT
   runs). The planner archives are private code.

2. On the GPU machine (Linux x86_64, an NVIDIA GPU with 24 GB and a CUDA 12 driver, git, curl, xz,
   [uv](https://docs.astral.sh/uv/), about 10 GB of disk):

   ```bash
   unzip -q clawhauser-hybrid-line.zip
   export T=$HOME/clawhauser-task
   clawhauser-hybrid-line/clawhauser/simpact/setup_hybrid_line.sh
   ```

   It lays out `T` as on the calibration pod, builds the four environments, and checks them: the planner's
   unit tests, a two-tick hybrid fit smoke, and one SIMPACT observation of the hybrid rod scene. A few
   minutes on the pod; the log is `$T/logs/setup-hybrid-line.log`. Rerunning skips what is in place.

3. Log in to Codex with your own account, at any time before the trials start (the fit does not need it).
   The account must be able to use `gpt-6-sol`, or set `VLM_MODEL`:

   ```bash
   export PATH=$T/simpact/node/bin:$PATH
   codex login --device-auth
   ```

4. Run the line, detached:

   ```bash
   nohup setsid $T/hanson-genesis/examples/validation/clawhauser/simpact/run_hybrid_line.sh > /dev/null 2>&1 &
   tail -f $T/simpact-campaign/campaign.log
   ```

   The hybrid fit (`fit_newton.py`) tries up to five plush Young's moduli, about an hour each on an RTX A5000,
   and writes `$T/calibration/newton/fit01/result.json`. The campaign then records the winner in
   `selected_parameters.json`, records the common initial observation, checks that Codex answers with the
   model, and runs the five trials one after another (`PER_MODEL=2` runs two at a time on the GPU). Each
   trial executes up to 14 plans: the ten proposals, up to three refinements and one confirmation. Running
   it again resumes: finished fit values and finished trials are kept, an interrupted trial is run again.

   The results are `$T/simpact-campaign/summary.{md,csv,json}`, each trial's planner record
   `trials/hybrid/trial-N/result.json` with its rollouts and VLM responses, and the fit receipt.
