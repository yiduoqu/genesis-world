# Clawhauser hybrid line on the Franka Panda: calibration → SIMPACT → Genesis transfer

This folder holds the code and receipts of the December 2026 hybrid run: the calibrated hybrid FEM Clawhauser model, the
Clawhauser rod-hang task re-built on the Franka Panda (RoboSimStudio), the SIMPACT campaign on that scene, and the
replay of its successful plans on the Genesis full-FEM ground truth. Everything ran on two RunPod RTX A5000 pods under
`/workspace/diagen/clawhauser-task/`. The pod folders map to this folder as follows:

| here | on the pod | what |
|---|---|---|
| `calibration/` | `hybrid-v5/` | the tail/body modulus fits and their receipts |
| `panda/` | `hybrid-v5/panda/` | the Panda scene, the IK/workspace probes, the tet inversion probe and the mesh repair |
| `simpact/` | `hybrid-v5/simpact-panda/` | the SIMPACT line as it ran (a copy of `../simpact/` plus the Panda changes) |
| `transfer/` | `hybrid-v5/transfer/` | Newton re-record → Genesis replay → side-by-side render |
| `diag/` | `hybrid-v5/` | the scripts used to diagnose the earlier (colleague's) hybrid report |
| `tools/` | local | the watchers that polled both pods; `pa.sh` takes the pod hosts from `POD_{A,B}_{HOST,PORT}` |
| `results/` | `simpact-campaign-v5-hybrid-panda/`, `hybrid-v5/transfer/replays/` | trial results, rollout outcomes, transferred plans, Genesis verdicts |

## 1. Calibration (`calibration/`)

Only the tail and body Young's moduli are fitted. Score: `fit_newton.landmark_error` with `../calibration/profile-v4.json`
on the v4 recordings `calibration-2-tail-swing`, `calibration-4-tail-lift`, `calibration-3-tail-squeeze`.

- One modulus for tail and body (`fit_official_v4.sh`, receipt `receipts/fit01_one_modulus.json`):
  15.8k 21.04 mm, **50k 18.07 mm**, 158k 22.09 mm, 500k 23.12 mm, 5M 33.39 mm.
- Two moduli (`fit2d.py --points tail:body,...`, receipt `receipts/fit2d_two_modulus.json`). Four of the nine
  {50k, 158k, 500k}² points ran:

  | tail E | body E | mean error |
  |---|---|---|
  | **50k** | **158k** | **17.02 mm** (selected) |
  | 50k | 500k | 17.87 mm |
  | 158k | 50k | 20.27 mm |
  | 500k | 50k | 24.48 mm |

- The profile's 5 mm target is not met (`target_met: false`). The loop carries the largest error (26–37 mm).
- Not fitted: loop E (1e8 Pa, rigid group), Poisson ratios (0.4 / 0.4 / 0.32), densities (nominal 250 / 250 / 1050
  scaled to the 0.12 kg total, giving 285 / 285 / 1198 kg/m³), pad contact (generic defaults, friction 0.725), damping.
- `export_variant.py` builds a hybrid asset for one (tail, body) point; `make_compat_fit.py` wraps it as a fit directory
  the SIMPACT line accepts. `receipts/asset_*.json` are the selected asset's `model.json`, `inferred_params.json` and
  `mesh_repair.json`.

## 2. Panda scene (`panda/`)

The AIRBOT rejected 64 of 65 SIMPACT plans at IK. `PANDA_SCENE.md` documents the Panda variant: same rod scene,
toy, physics, gates, grip cap and IK tolerances; the arm is RoboSimStudio's `panda` with the Franka hand, mounted at
(−0.50, −0.10) yaw 10° after the workspace probes (`probe_panda.py`, `probe_results.json`, `workspace.json`). The prompts
gain an explicit ACTION SPACE section (`prompt-panda.diff`). `arm_gripper_panda.py` replaces `arm_gripper` in
`sys.modules`; `run_hang_panda.py` / `hang_panda.sh` run one plan in the scene.

### Mesh repair

The first Panda campaign failed every rollout on `valid`. `probe_inversion.py PLAN N OUT` replays a plan in the worker
with a per-tet Jacobian probe; `analyze_inversion.py OUT/inversion.npz` summarises it. Exactly one tet inverted:
tet 4856, a 0.16 mm³ surface sliver at the body–loop neck (median tet 18 mm³, quality 0.31). `make_meshfix.py SRC DST
4856` removes it (6,850 → 6,849 tets, vertices unchanged, 4.5e-8 kg) and records the repair; `simpact/fitted_per_part.py`
accepts the repaired mesh only when its `mesh_repair.json` matches the original and repaired hashes. On the same replay
the repaired mesh had no inversion.

## 3. SIMPACT campaign (`simpact/`, `results/`)

`launch.sh` runs `run_campaign.sh` with the hybrid model only: 5 trials, 10 proposals, up to 3 refinement rounds,
planner `gpt-6-sol` via Codex; pod A ran trials 1, 3, 5 and pod B trials 2, 4. Parameters:
`results/selected_parameters.json` (tail 50k, body 158k, repaired mesh). Per-rollout gates and minimum Jacobians are in
`results/rollout_outcomes.jsonl`.

| trial | planning rollouts | result | note |
|---|---|---|---|
| 1 | 12 | success (attempt 11, confirmation passed) | |
| 2 | 11 | success (attempt 10, confirmation passed) | |
| 3 | 13 | failure | mostly `placed`, `supported`, `valid` |
| 4 | 13 | failure | 2 rollouts failed only `valid` |
| 5 | 11 | failure | attempt 10 passed; its confirmation failed `settled` (3.6 mm, 15.7 mm/s) |

The body still runs close to inversion: the same plan gives body min J 0.084, 0.037 and −0.199 on three runs (the VBD
solve is not bit-reproducible on the GPU).

## 4. Genesis transfer (`transfer/`, `results/transfer/`, `results/plans/`)

`chain.sh NAME PLAN TASK_JSON` re-records the plan in Newton (`record_newton.sh` → `simpact/transfer_record_panda.py`),
then replays the recorded Panda joint targets on the Genesis full-FEM ground-truth toy (`replay_genesis.sh` →
`genesis_replay_panda.py`) and scores it with the same `unified_geometric_v1` gates on the Genesis vertices.
`render_compare.sh NAME` renders the Genesis replay (`render_replay_panda.py`, `panda_render.xml`) and writes the
Newton | Genesis side-by-side video. `render_replay_panda.py` and `genesis_replay_panda.py` are copied from the
mass-spring Panda line.

| plan | Newton hybrid | Genesis ground truth | why |
|---|---|---|---|
| t1a011 | success | **fail** at 15.3 s, invalid substep | after the −0.91 rad roll the hybrid toy stays level while the ground truth droops 5–7 cm and hits the rod (45 N) |
| t2a010 | success | **success**: winding 1.0, rod load 1.189 N = weight, drift 0.002 mm | +2.23 rad roll, 30 mm grip |
| t5a010 | success | **fail** at 11.4 s, invalid substep | 16 mm grip command (26 N) plus the −0.91 rad roll invert the ground-truth toy |

## Known gaps

1. The loop is rigid in the hybrid model and never fitted, so plans learn to squeeze it harder than the ground truth allows.
2. The hybrid body cantilevers stiffer than the ground truth when the toy is held sideways by its loop; no calibration
   clip covers that load case.
3. Body tets other than 4856 sit near inversion; they have not been located yet (`panda/probe_inversion.py` does it).
4. The two-modulus grid is incomplete (4 of 9 points).
