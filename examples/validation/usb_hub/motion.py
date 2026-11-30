"""Generate joint references from the pinned AIRBOT URDF, with smooth segments between IK keyframes."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def joint_transform(joint):
    origin = joint.find("origin")
    frame = np.eye(4)
    frame[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.attrib["rpy"], sep=" ")).as_matrix()
    frame[:3, 3] = np.fromstring(origin.attrib["xyz"], sep=" ")
    return frame


def references(cfg, urdf, role, program=None):
    joints = {j.attrib["name"]: j for j in ET.parse(urdf).findall("joint")}
    arm = [joints[f"joint{k}"] for k in range(1, 7)]
    frames = [joint_transform(j) for j in arm]
    tip = joint_transform(joints["end_joint"])
    low, high = np.array([[float(j.find("limit").attrib[key]) for j in arm] for key in ("lower", "upper")])
    paths = []
    for side in range(2):
        base = np.eye(4)
        base[:3, :3] = Rotation.from_euler("z", cfg["base_yaw_deg"][side], degrees=True).as_matrix()
        base[:3, 3] = cfg["base_positions_m"][side]
        # x of link6 is the closing axis. z of link6 points towards the tabletop.
        sign = 1 if side == 0 else -1
        target_r = np.array([[0, sign, 0], [sign, 0, 0], [0, 0, -1]]) @ tip[:3, :3]

        def fk(q, base=base):
            world = base.copy()
            for frame, angle in zip(frames, q):
                c, s = np.cos(angle), np.sin(angle)
                spin = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
                world = world @ frame @ spin
            return world @ tip

        x = cfg["jacket_grasp_x_m" if side else "housing_grasp_x_m"]
        if side and program is not None:
            x += program["grasp_offset_m"]
        z = cfg["jacket_tcp_z_m" if side else "housing_tcp_z_m"]
        gap = cfg["jacket_gap_m" if side else "housing_gap_m"]
        lift = cfg["jacket_lift_m" if side else "housing_lift_m"]
        sweep = cfg["jacket_sweep_m"]
        housing_open = cfg.get("housing_approach_gap_m", 0.062)
        if side == 0:
            keys = [
                (0, 0, z + 0.038, housing_open),
                (1, 0, z, housing_open),
                (3, 0, z, gap),
                (3.7, 0, z + lift, gap),
                (10, 0, z + lift, gap),
            ]
        else:
            keys = [
                (0, 0, z + 0.048, 0.032),
                (3.7, 0, z + 0.048, 0.032),
                (4.45, 0, z, 0.032),
                (5, 0, z, gap),
                (5.35, 0, z, gap),
                (6.0, 0, z + lift, gap),
                (7.1, sweep, z + lift, gap),
                (7.5, sweep, z + lift, gap),
                (7.75, sweep, z + lift, 0.030),
                (8.25, sweep, z + lift + 0.042, 0.034),
                (10, sweep, z + lift + 0.042, 0.034),
            ]
        if program is not None:
            waypoints = program["waypoints"]
            if side:
                keys = keys[:5] + [
                    (t, dy, z + dz, gap if aperture is None else aperture) for t, dy, dz, aperture in waypoints
                ]
            else:
                keys[-1] = (waypoints[-1][0], *keys[-1][1:])
        if role in ("cable", "fine") and side:
            keys = [
                (0, 0, z + 0.006, 0.016),
                (0.25, 0, z, 0.016),
                (0.65, 0, z, gap),
                (1, 0, z, gap),
                (1.35, 0.008, z + 0.008, gap),
                (2, 0.008, z + 0.008, 0.025),
                (10, 0.008, z + 0.008, 0.025),
            ]
        if role == "housing" and not side:
            keys = [
                (0, 0, z + 0.008, 0.040),
                (0.3, 0, z, 0.040),
                (0.9, 0, z, gap),
                (1.3, 0, z, gap),
                (1.8, 0, z + lift, gap),
                (10, 0, z + lift, gap),
            ]
        if role in ("cable", "fine", "settle") and not side or role in ("housing", "settle") and side:
            keys = [(0, 0, z + 0.045, 0.045), (10, 0, z + 0.045, 0.045)]
        q = np.array([0.25, -1.3, 0.97, 1.55, -1.25, -0.5])
        ik_cache = {}
        values = []
        for t, y, height, aperture in keys:
            target = np.array([x, y, height])

            def error(q, target=target, target_r=target_r):
                T = fk(q)
                return np.r_[T[:3, 3] - target, 0.18 * Rotation.from_matrix(T[:3, :3] @ target_r.T).as_rotvec()]

            if (y, height) not in ik_cache:
                for seed in [
                    q,
                    np.array([0.5, -1.6, 1.8, -1.55, 1.1, 0.2]),
                    *np.random.default_rng(42).uniform(low, high, (16, 6)),
                ]:
                    sol = least_squares(error, seed, bounds=(low, high), gtol=1e-12)
                    if np.linalg.norm(sol.fun) < 1e-7:
                        break
                else:
                    raise ValueError(f"unreachable AIRBOT target {target}, side {side}, error {sol.fun}")
                ik_cache[(y, height)] = sol.x
            q = ik_cache[(y, height)]
            values.append(np.r_[q, aperture / 2, aperture / 2])
        ticks = np.rint(np.array(keys)[:, 0] * cfg["control_hz"]).astype(int)
        trace = []
        for j in range(len(ticks) - 1):
            u = np.arange(ticks[j + 1] - ticks[j]) / (ticks[j + 1] - ticks[j])
            w = (u * u * (3 - 2 * u))[:, None]
            trace.extend(values[j] * (1 - w) + values[j + 1] * w)
        paths.append(trace)
    return np.stack(paths, axis=1)
