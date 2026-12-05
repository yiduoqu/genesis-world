"""Fine-step seeded route vs random-seed solutions: which joints block the wrist roll."""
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
control = example("arm_gripper").ArmControl(sim); arm = control.arm; coords = control.coords
dofs = list(arm.arm_dofs)
lower = sim.model.joint_limit_lower.numpy()[dofs]; upper = sim.model.joint_limit_upper.numpy()[dofs]
q_init = sim.pipeline.state_0.joint_q.numpy().astype(np.float32)
p0 = np.asarray(geometry["common_initial_tcp_world_m"], float); q0 = np.asarray(geometry["common_initial_quaternion_xyzw"], float)
offset = np.asarray(geometry["pad_midpoint_offset_tool_m"], float)
lifted = p0 + np.array([-0.003262, -0.004731, -0.229]) + np.array([0.00843, 0.0, 0.2463])
rng = np.random.default_rng(1)
deg = lambda q: np.round(np.degrees(q[coords]), 1).tolist()
def target_for(ang, axis="x"):
    quat = (R.from_euler(axis, np.radians(ang)) * R.from_quat(q0)).as_quat()
    pad = lifted + R.from_quat(q0).apply(offset)
    return pad - R.from_quat(quat).apply(offset), quat
with arm.host_fk():
    q = q_init.copy()
    for s in np.linspace(0, 1, 30):
        q = arm.solve_q_full(q, p0 + (lifted - p0) * s, q0)
    start = q.copy()
    print("start (lifted, no roll) joints deg:", deg(start))
    for final in (90, -58):
        q = start.copy()
        print(f"== seeded fine route to roll {final:+d} deg (0.5 deg steps)")
        for ang in np.arange(0, final + np.sign(final) * 0.5, np.sign(final) * 0.5):
            tgt, quat = target_for(ang)
            q = arm.solve_q_full(q, tgt, quat)
            pe, ae = arm.pose_errors(q, tgt, quat)
            if abs(ang) % 10 == 0 or np.degrees(ae) > 5:
                print(f"  roll {ang:+6.1f}: ori err {np.degrees(ae):6.1f} deg pos {1000*pe:5.1f} mm joints {deg(q)}")
                if np.degrees(ae) > 5:
                    break
        tgt, quat = target_for(final)
        sols = []
        for _ in range(200):
            seed = q_init.copy(); seed[coords] = rng.uniform(lower, upper)
            s = arm.solve_q_full(seed, tgt, quat); pe, ae = arm.pose_errors(s, tgt, quat)
            if pe < 0.002 and np.degrees(ae) < 2:
                sols.append(s[coords])
        print(f"  random seeds reaching roll {final:+d}: {len(sols)}/200")
        if sols:
            sols = np.degrees(np.array(sols))
            uniq = np.unique(np.round(sols / 20) * 20, axis=0)
            for u in uniq[:6]:
                m = sols[np.all(np.abs(sols - u) <= 10, axis=1)]
                print("   branch ~", np.round(m.mean(0), 0).tolist(), "n", len(m))
    # also: the same +90 roll if the arm starts the episode on the start-joint variants found
