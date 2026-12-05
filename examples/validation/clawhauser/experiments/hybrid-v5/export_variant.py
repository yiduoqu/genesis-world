"""Export a Clawhauser hybrid asset with per-part overrides, for diagnostics and the two-modulus fit.

Wraps the handoff's replay_model.prepare (unchanged) and then patches the exported files:
  --tail-e / --body-e         plush moduli of part 0 / part 1 (Pa)
  --loop-density-ratio        loop class density relative to plush (handoff default 1050/250 = 4.2)
  --attach-stiffness          rigid-part attach stiffness (N/m), handoff default 1e4
  --no-rigid                  model the loop as FEM (diagnostic only)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--handoff", type=Path, required=True)
p.add_argument("--planner", type=Path, required=True)
p.add_argument("--clip-dir", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--tail-e", type=float, required=True)
p.add_argument("--body-e", type=float, required=True)
p.add_argument("--loop-density-ratio", type=float, default=None)
p.add_argument("--attach-stiffness", type=float, default=None)
p.add_argument("--attach-damping", type=float, default=None)
p.add_argument("--loop-e", type=float, default=None)
p.add_argument("--no-rigid", action="store_true")
p.add_argument("--iterations", type=int, default=None)
p.add_argument("--substeps", type=int, default=None)
a = p.parse_args()

code = a.handoff.resolve() / "code"
sys.path[:0] = [str(code / "calibration"), str(a.planner), str(a.planner / "examples/10_heterogeneous")]
import replay_model as rm  # noqa: E402
from replay_model import hub_module  # noqa: E402

if a.loop_density_ratio is not None:
    rm.DENSITY_PRIOR = np.array([250.0, 250.0, 250.0 * a.loop_density_ratio])
if a.no_rigid:
    rm.RIGID_GROUPS = []
if a.loop_e is not None:
    rm.HARD_SKIN_PA = a.loop_e
obs = hub_module("backend").observations(a.clip_dir)
receipt = rm.prepare(a.planner, obs, "hybrid", a.tail_e, a.out)

young = np.array([a.tail_e, a.body_e, rm.HARD_SKIN_PA])
with np.load(a.out / "heterogeneous_params.npz") as z:
    d = {k: z[k] for k in z.files}
d["tet_E_nu"][:, 0] = young[d["tet_part_labels"]]
np.savez(a.out / "heterogeneous_params.npz", **d)
inf = json.loads((a.out / "inferred_params.json").read_text())
for row in inf["predictions"]:
    row["youngs_modulus_pa"] = float(young[row["part_index"]])
(a.out / "inferred_params.json").write_text(json.dumps(inf, indent=2) + "\n")
receipt.update(parameter="tail_E_pa,body_E_pa", value=[a.tail_e, a.body_e])
if a.attach_stiffness is not None:
    receipt["attach_stiffness_n_m"] = a.attach_stiffness
if a.attach_damping is not None:
    receipt["attach_damping_n_s_m"] = a.attach_damping
if a.iterations is not None:
    receipt["solver"]["iterations"] = a.iterations
if a.substeps is not None:
    receipt["solver"]["physics_substeps"] = a.substeps
receipt["variant"] = {k: v for k, v in vars(a).items() if k not in ("handoff", "planner", "clip_dir", "out")}
(a.out / "model.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps({"out": str(a.out), "young": young.tolist(), "groups": receipt["groups"],
                  "density": receipt["normalized_density_kg_m3"], "region_mass_kg": receipt["region_mass_kg"],
                  "attach": receipt["attach_stiffness_n_m"]}))
