"""Probe AIRBOT wrist reachability in the clawhauser_hang scene: seeded IK (as the rollout does) vs many random seeds."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

T = Path("/workspace/diagen/clawhauser-task")
SIMPACT = T / "genesis/examples/validation/clawhauser/simpact"
sys.path[:0] = [str(SIMPACT), str(SIMPACT.parent / "calibration")]
import hanging_models  # noqa: E402

params = json.loads((T / "simpact-campaign-v4-mass_spring/selected_parameters.json").read_text())
folder = Path(tempfile.mkdtemp()) / "model"
folder.mkdir(parents=True)
hanging_models.install("mass_spring", params["mass_spring"], folder)

from part_aware_control.tasks import Task, build_scene, example  # noqa: E402

sim, obj, camera, geometry, hz, hanging = build_scene(Task(name="clawhauser_hang"))
arm_module = example("arm_gripper")
control = arm_module.ArmControl(sim)
arm = control.arm
model = sim.model
dofs = list(arm.arm_dofs)
lower = model.joint_limit_lower.numpy()[dofs]
upper = model.joint_limit_upper.numpy()[dofs]
coords = control.coords
q_init = sim.pipeline.state_0.joint_q.numpy().astype(np.float32)
print("arm joint limits (deg):", np.round(np.degrees(lower), 1).tolist(), np.round(np.degrees(upper), 1).tolist())
print("initial arm q (deg):", np.round(np.degrees(q_init[coords]), 1).tolist())

p0 = np.asarray(geometry["common_initial_tcp_world_m"], float)
q0 = np.asarray(geometry["common_initial_quaternion_xyzw"], float)
offset = np.asarray(geometry["pad_midpoint_offset_tool_m"], float)
print("initial TCP", np.round(p0, 4).tolist(), "quat", np.round(q0, 4).tolist(), "pad offset tool", offset.tolist())
grasp = p0 + np.array([-0.003262, -0.004731, -0.229])
lifted = grasp + np.array([0.00843, 0.0, 0.2463])
rng = np.random.default_rng(0)


def solve(seed, pos, quat):
    q = arm.solve_q_full(seed, pos, quat)
    pe, ae = arm.pose_errors(q, pos, quat)
    return q, float(pe), float(np.degrees(ae))


def probe(name, pos, axis, angles, pivot_on_pads=True):
    print(f"== {name}: rotate about world {axis}, pad-midpoint pivot={pivot_on_pads}")
    with arm.host_fk():
        seed_q = q_init.copy()
        # walk to the start pose the way a route would (seeded from the previous solve)
        for s in np.linspace(0, 1, 15):
            seed_q, _, _ = solve(seed_q, p0 + (pos - p0) * s, q0)
        base_seed = seed_q.copy()
        prev = base_seed.copy()
        for ang in angles:
            rot = R.from_euler(axis, np.radians(ang))
            quat = (rot * R.from_quat(q0)).as_quat()
            target = pos
            if pivot_on_pads:
                pad = pos + R.from_quat(q0).apply(offset)
                target = pad - R.from_quat(quat).apply(offset)
            # seeded, continuing from the previous angle (like a route)
            prev, pe_s, ae_s = solve(prev, target, quat)
            best = (1e9, 1e9)
            for _ in range(60):
                seed = q_init.copy()
                seed[coords] = rng.uniform(lower, upper)
                _, pe, ae = solve(seed, target, quat)
                if pe < 0.002 and ae < best[1]:
                    best = (pe, ae)
            print(
                f"  {ang:+5.0f} deg: seeded pos {1000 * pe_s:6.1f} mm ori {ae_s:5.1f} deg | best of 60 random seeds"
                f" (pos<2mm) ori {best[1]:6.1f} deg"
            )


angles = [0, 15, 30, 45, 60, 75, 90, -15, -30, -45, -60, -90]
probe("lifted, near rod height", lifted, "x", angles)
probe("lifted, near rod height", lifted, "y", [0, 30, 60, 90, -30, -60, -90])
probe("lifted, near rod height", lifted, "z", [0, 45, 90, -45, -90])
probe("at loop grasp height", grasp, "x", [0, 30, 60, 90, -30, -60, -90])
