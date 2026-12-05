"""Pick the Panda's mount and grasp orientation for the Clawhauser rod scene, and measure its pad geometry.

For each candidate mount (work-surface frame) and each of the two downward grasp orientations that close
the jaws along world x, builds an arm-only scene in the rod scene's cell and measures, with the worker's
own IK (``solve_q_full`` seeded along a continuous route from the common initial pose, 1 degree steps,
the worker's 5 degree / 2 mm tolerance):

- whether the loop pickup, tail pickup and rod-height poses are reached;
- the wrist range about world X, Y and Z at each of them.

Then, for the chosen mount, the pad box geometry: pad bottoms below the TCP and pad-face offsets.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arm_gripper_panda as P  # noqa: E402
import robosimstudio as rss  # noqa: E402

COMMON = np.array((0.47, 0.0, 1.00))
POSES = {
    "loop_pickup": np.array((0.4733, 0.0, 0.762)),
    "tail_pickup": np.array((0.4705, -0.1729, 0.762)),
    "rod_height": np.array((0.4733, 0.05, 1.035)),
}
MOUNTS = {
    "behind_x-0.55": (-0.55, 0.0, 0.0, *P.yaw_quat(0.0)),
    "behind_x-0.50_y-0.10": (-0.50, -0.10, 0.0, *P.yaw_quat(10.0)),
    "side_y-0.55": (-0.13, -0.55, 0.0, *P.yaw_quat(90.0)),
    "diag": (-0.48, -0.35, 0.0, *P.yaw_quat(40.0)),
    "behind_x-0.45": (-0.45, 0.0, 0.0, *P.yaw_quat(0.0)),
}
QUATS = {"halfturn_x": (1.0, 0.0, 0.0, 0.0), "halfturn_y": (0.0, 1.0, 0.0, 0.0)}
OFFSET = np.array((0.0, 0.0, 0.0))  # pivot about the TCP for the probe


def build(mount):
    scene = rss.Scene(cell=P.CELL, physics=rss.MUJOCO_500HZ, name="panda_probe")
    P.add_arm(scene, base_offset=mount)
    return scene.build(device="cuda:0", warmup=False, use_cuda_graph=False)


def walk(arm, q, a, b, quat, n=40):
    for s in np.linspace(0, 1, n):
        q = arm.solve_q_full(q, a + (b - a) * s, quat)
    return q


def reach_ok(arm, q, pos, quat):
    pe, ae = arm.pose_errors(q, pos, quat)
    return bool(pe <= 0.002 and np.degrees(ae) <= 5), float(pe), float(np.degrees(ae))


def sweep(arm, start, pos, q0, step=1.0, limit=180.0):
    out = {}
    for axis in "xyz":
        for sign in (+1, -1):
            q = start.copy()
            reach = 0.0
            for ang in np.arange(step, limit + 1e-6, step):
                quat = (R.from_euler(axis, np.radians(sign * ang)) * R.from_quat(q0)).as_quat()
                q = arm.solve_q_full(q, pos, quat)
                ok, _, _ = reach_ok(arm, q, pos, quat)
                if not ok:
                    break
                reach = sign * ang
            out[f"{axis}{'+' if sign > 0 else '-'}"] = reach
    return out


def main():
    only = os.environ.get("PROBE_MOUNTS")
    mounts = {k: v for k, v in MOUNTS.items() if not only or k in only.split(",")}
    results = {}
    for mname, mount in mounts.items():
        sim = build(mount)
        arm = sim.arm(P.ARM)
        q_home = sim.pipeline.state_0.joint_q.numpy().astype(np.float32)
        for qname, q0 in QUATS.items():
            q0 = np.asarray(q0, float)
            key = f"{mname}/{qname}"
            row = {}
            with arm.host_fk():
                q_init = arm.solve_q_full(q_home.copy(), COMMON, q0)
                for _ in range(3):
                    q_init = arm.solve_q_full(q_init, COMMON, q0)
                ok, pe, ae = reach_ok(arm, q_init, COMMON, q0)
                row["common_initial"] = {"ok": ok, "pos_err_mm": pe * 1e3, "ang_err_deg": ae,
                                         "q7_deg": float(np.degrees(q_init[arm.arm_coords][-1]))}
                for pname, pos in POSES.items():
                    start = walk(arm, q_init.copy(), COMMON, pos, q0)
                    ok, pe, ae = reach_ok(arm, start, pos, q0)
                    entry = {"ok": ok, "pos_err_mm": pe * 1e3, "ang_err_deg": ae}
                    if ok:
                        entry["range_deg"] = sweep(arm, start, pos, q0)
                    row[pname] = entry
            results[key] = row
            print(json.dumps({key: row}), flush=True)
        sim.close()
    (HERE / "probe_results.json").write_text(json.dumps(results, indent=2) + "\n")


def pads():
    """Pad geometry for the current module mount and grasp: run with PROBE=pads."""
    sim = build(P.MOUNT)
    arm, hand = sim.arm(P.ARM), sim.gripper(P.ARM)
    q0 = np.asarray(P.GRASP_QUAT, float)
    out = {"hand_coords": list(map(int, hand.coords))}
    for label, q_f in (("closed", (0.0, 0.0)), ("open", (0.04, -0.04))):
        with arm.host_fk():
            q = arm.solve_q_full(sim.pipeline.state_0.joint_q.numpy().astype(np.float32), COMMON, q0)
            for _ in range(3):
                q = arm.solve_q_full(q, COMMON, q0)
        q = np.asarray(q, np.float32).copy()
        q[list(hand.coords)] = q_f
        for state in (sim.pipeline.state_0,):
            state.joint_q.assign(q)
        import newton
        newton.eval_fk(sim.model, sim.pipeline.state_0.joint_q, sim.pipeline.state_0.joint_qd, sim.pipeline.state_0)
        tcp, quat = arm.ee_pose(sim.pipeline.state_0)
        corners = P.pad_corners(sim).reshape(-1, 8, 3)
        close_w = P._rotate(np.asarray(quat), np.asarray(P.CLOSE_AXIS))
        faces = []
        for box in corners:
            along = (box - tcp) @ close_w
            faces.append([float(along.min()), float(along.max())])
        out[label] = {
            "tcp": np.asarray(tcp).tolist(),
            "quat": np.asarray(quat).tolist(),
            "pad_bottom_below_tcp_m": float(tcp[2] - corners[:, :, 2].min()),
            "pad_top_below_tcp_m": float(tcp[2] - corners[:, :, 2].max()),
            "pad_extent_along_close_axis_m": faces,
            "close_axis_world": close_w.tolist(),
            "pad_xy_extent_m": (corners.reshape(-1, 3).max(0) - corners.reshape(-1, 3).min(0)).tolist(),
        }
    print(json.dumps(out, indent=2))
    sim.close()


def workspace():
    """Reachable TCP translations, tool down, from the loop pickup and from rod height: PROBE=workspace."""
    sim = build(P.MOUNT)
    arm = sim.arm(P.ARM)
    q0 = np.asarray(P.GRASP_QUAT, float)
    q_home = sim.pipeline.state_0.joint_q.numpy().astype(np.float32)
    out = {"mount": list(P.MOUNT), "grasp_quat": list(P.GRASP_QUAT)}
    with arm.host_fk():
        q_init = arm.solve_q_full(q_home.copy(), COMMON, q0)
        for _ in range(3):
            q_init = arm.solve_q_full(q_init, COMMON, q0)
        for pname in ("loop_pickup", "rod_height"):
            pos = POSES[pname]
            start = walk(arm, q_init.copy(), COMMON, pos, q0)
            row = {}
            for axis, direction in (("x", 1), ("x", -1), ("y", 1), ("y", -1), ("z", 1), ("z", -1)):
                vec = np.zeros(3)
                vec["xyz".index(axis)] = direction
                q, reach = start.copy(), 0.0
                for d in np.arange(0.005, 0.6001, 0.005):
                    q = arm.solve_q_full(q, pos + vec * d, q0)
                    ok, _, _ = reach_ok(arm, q, pos + vec * d, q0)
                    if not ok:
                        break
                    reach = d
                row[f"{axis}{'+' if direction > 0 else '-'}"] = round(direction * reach, 3)
            out[pname] = {"tcp": pos.tolist(), "reach_m": row}
    print(json.dumps(out, indent=2))
    sim.close()


if __name__ == "__main__":
    {"pads": pads, "workspace": workspace}.get(os.environ.get("PROBE", ""), main)()
