"""Continuous (seeded, 0.5 deg steps) wrist-turn limits about world x/y/z, both signs, at the grasp and rod-height poses."""
import json, sys, tempfile
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
T = Path("/workspace/diagen/clawhauser-task")
SIMPACT = T / "genesis/examples/validation/clawhauser/simpact"
sys.path[:0] = [str(SIMPACT), str(SIMPACT.parent / "calibration")]
import hanging_models
params = json.loads((T / "simpact-campaign-v4-mass_spring/selected_parameters.json").read_text())
folder = Path(tempfile.mkdtemp()) / "model"; folder.mkdir(parents=True)
hanging_models.install("mass_spring", params["mass_spring"], folder)
from part_aware_control.tasks import Task, build_scene, example
sim, obj, camera, geometry, hz, hanging = build_scene(Task(name="clawhauser_hang"))
control = example("arm_gripper").ArmControl(sim); arm = control.arm
q_init = sim.pipeline.state_0.joint_q.numpy().astype(np.float32)
p0 = np.asarray(geometry["common_initial_tcp_world_m"], float); q0 = np.asarray(geometry["common_initial_quaternion_xyzw"], float)
offset = np.asarray(geometry["pad_midpoint_offset_tool_m"], float)
origin = np.asarray(geometry["surface_origin_world_m"], float)
print("geometry keys:", sorted(geometry)[:80])
rod = [geometry.get(k) for k in ("rod_free_end_world_m", "rod_axis_world", "rod_z_m")]
print("rod info:", rod)
poses = {}
for name, cand in (("tail grasp", "tail"), ("loop grasp", "loop")):
    pass
tail = origin + np.asarray(geometry.get("grip_centre_m", [0, 0, 0]), float)
poses["loop pickup height (plan's grasp)"] = p0 + np.array([-0.003262, -0.004731, -0.229])
poses["lifted to rod height"] = poses["loop pickup height (plan's grasp)"] + np.array([0.00843, 0.0, 0.2463])
def walk(q, a, b, quat, n=40):
    for s in np.linspace(0, 1, n):
        q = arm.solve_q_full(q, a + (b - a) * s, quat)
    return q
with arm.host_fk():
    for pname, pos in poses.items():
        start = walk(q_init.copy(), p0, pos, q0)
        out = []
        for axis in "xyz":
            for sign in (+1, -1):
                q = start.copy(); reach = 0.0
                for ang in np.arange(0.5, 180.01, 0.5):
                    quat = (R.from_euler(axis, np.radians(sign * ang)) * R.from_quat(q0)).as_quat()
                    pad = pos + R.from_quat(q0).apply(offset)
                    tgt = pad - R.from_quat(quat).apply(offset)
                    q = arm.solve_q_full(q, tgt, quat)
                    pe, ae = arm.pose_errors(q, tgt, quat)
                    if np.degrees(ae) > 5 or pe > 0.002:
                        break
                    reach = sign * ang
                out.append(f"{axis}{'+' if sign > 0 else '-'}: {reach:+.0f}")
        print(f"{pname} TCP {np.round(pos, 3).tolist()}:", ", ".join(out))
