"""Mass-spring Clawhauser on the Franka Panda: the model fixes of overnight-v4/rod-hang/FIXED.md.

Importing this module (before ``hanging_models``) does two things:

1. puts the Franka Panda module in ``sys.modules["arm_gripper"]``, as ``simpact-panda/worker.py`` does;
2. wraps ``run_phystwin_hang.transfer`` so the transferred PhysTwin model gets
   - per-part particle mass in the Genesis GT proportions (total mass unchanged; PhysTwin's uniform
     per-particle mass made the dense 1.9 g loop weigh 23 g), and
   - a per-particle contact radius of half the mean distance to the 3 nearest particles, in
     [1.5, 5] mm (the borrowed 1.5 mm left gaps the rod and fingers slipped through).
   Spring stiffness, damping, rest lengths, drag and every other calibrated value are unchanged.

``MS_PART_MASS=0`` / ``MS_RADIUS=orig`` turn either fix off.
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GENESIS_CLAWHAUSER = HERE.parents[1]  # examples/validation/clawhauser
for p in (str(GENESIS_CLAWHAUSER / "calibration"), str(GENESIS_CLAWHAUSER / "simpact"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import arm_gripper_panda  # noqa: E402

sys.modules["arm_gripper"] = arm_gripper_panda
if os.environ.get("MS_GRIP_N"):
    arm_gripper_panda.GRASP_LIMIT_N = float(os.environ["MS_GRIP_N"])

import run_phystwin_hang as rph  # noqa: E402

# Genesis GT part masses [kg] (recordings-v4 evaluator geometry.json): tail, body, loop_and_clasp.
GT_PART_MASS = np.array((0.017530379374169104, 0.1004800283649537, 0.0019241184208284))
PART_MASS = os.environ.get("MS_PART_MASS", "1") == "1"
RADIUS = os.environ.get("MS_RADIUS", "nn")


def part_mass(model):
    lab = np.asarray(model.label)
    mass = np.asarray(model.mass, dtype=np.float64)
    total, new = mass.sum(), mass.copy()
    for k, share in enumerate(GT_PART_MASS / GT_PART_MASS.sum()):
        new[lab == k] = total * share / np.count_nonzero(lab == k)
    return replace(model, mass=new.astype(np.asarray(model.mass).dtype))


def contact_radius(model):
    from scipy.spatial import cKDTree

    d = cKDTree(model.positions).query(model.positions, k=4)[0][:, 1:].mean(axis=1)
    return replace(model, radius=np.clip(0.5 * d, 0.0015, 0.005).astype(np.float32))


_transfer = rph.transfer


def transfer(*args, **kwargs):
    model_path, model, config, audit = _transfer(*args, **kwargs)
    if RADIUS == "nn":
        model = contact_radius(model)
    if PART_MASS:
        model = part_mass(model)
    rph.model_io.save(model_path, model)
    lab = np.asarray(model.label)
    audit.update(
        embodiment="Franka Panda + Franka hand (arm_gripper_panda.py)",
        task_jaw_force_n=arm_gripper_panda.GRASP_LIMIT_N,
        model_fixes="clawhauser/ms_panda/simpact/ms_patch.py: per-part mass and nn contact radius; springs unchanged",
        part_mass=PART_MASS,
        radius_mode=RADIUS,
        mass_kg_by_part=[float(np.asarray(model.mass, dtype=np.float64)[lab == k].sum()) for k in range(3)],
        contact_radius_m_range=[float(np.min(model.radius)), float(np.max(model.radius))],
    )
    return model_path, model, config, audit


rph.transfer = transfer
