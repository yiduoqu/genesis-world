"""Generate joint references from the pinned AIRBOT URDF, with smooth segments between IK keyframes."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# Link 6 in its own arm's base frame. Its x, the closing axis, lies across the base's forward
# direction. Its z points towards the tabletop.
DOWNWARD = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])


def joint_transform(joint):
    origin = joint.find("origin")
    frame = np.eye(4)
    frame[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.attrib["rpy"], sep=" ")).as_matrix()
    frame[:3, 3] = np.fromstring(origin.attrib["xyz"], sep=" ")
    return frame


PARTS = ("ring", "tail")
# The loop is gripped from 4 s and the tail from 6 s. A program's waypoints begin once both grips have settled.
GRASPED_S = 6.35


def stations(cfg):
    """World TCP positions at the ring grasp and the tail grasp, measured on the settled toy."""
    return [np.array(cfg[f"{part}_tcp_m"], dtype=float) for part in PARTS]


def approach(cfg, side, wait, down, closed):
    """Stay parked until `wait`, straddle the part by `down` and close on it by `closed`."""
    at, wide = stations(cfg)[side], cfg["approach_gap_m"]
    up = at + (0, 0, cfg["park_height_m"])
    return [(0, up, wide), (wait, up, wide), (down, at, wide), (closed, at, cfg[f"{PARTS[side]}_gap_m"])]


def keyframes(cfg, role, program=None):
    """For each arm, a list of (time in s, world TCP position in m, summed jaw opening in m).

    In the `record` role arm 0 closes on the loop while the toy is alone and arm 1 then closes on the tail,
    at the intervals of the USB hub's reference program. From `GRASPED_S` the program's mover follows its
    waypoints, each a time, an offset from its grasp TCP and a jaw opening, where a null jaw keeps the grip.
    The other arm holds still to the end.
    """
    if role == "record":
        keys = [approach(cfg, 0, 1, 2, 4), approach(cfg, 1, 4.7, 5.45, 6.0)]
        if program.get("solo"):  # v9 GT: only the mover grips; the other arm stays parked above its station
            other = 1 - PARTS.index(program["mover"])
            keys[other] = [(0, stations(cfg)[other] + (0, 0, cfg["park_height_m"]), cfg["approach_gap_m"])]
        mover = PARTS.index(program["mover"])
        at, grip = stations(cfg)[mover], cfg[f"{program['mover']}_gap_m"]
        keys[mover].append((GRASPED_S, at, grip))
        for t, dx, dy, dz, jaw in program["waypoints"]:
            keys[mover].append((t, at + (dx, dy, dz), grip if jaw is None else jaw))
        holder = keys[1 - mover]
        holder.append((program["waypoints"][-1][0], *holder[-1][1:]))
        return keys
    end = {"settle": 10, "ring": 5}[role]
    wide = cfg["approach_gap_m"]
    parked = [
        [(0, at + (0, 0, cfg["park_height_m"]), wide), (end, at + (0, 0, cfg["park_height_m"]), wide)]
        for at in stations(cfg)
    ]
    if role == "ring":
        parked[0] = [*approach(cfg, 0, 1, 2, 4), (end, stations(cfg)[0], cfg["ring_gap_m"])]
    return parked


def references(cfg, urdf, role, program=None):
    joints = {j.attrib["name"]: j for j in ET.parse(urdf).findall("joint")}
    arm = [joints[f"joint{k}"] for k in range(1, 7)]
    frames = [joint_transform(j) for j in arm]
    tip = joint_transform(joints["end_joint"])
    low, high = np.array([[float(j.find("limit").attrib[key]) for j in arm] for key in ("lower", "upper")])
    paths = []
    for side, keys in enumerate(keyframes(cfg, role, program)):
        base = np.eye(4)
        base[:3, :3] = Rotation.from_euler("z", cfg["base_yaw_deg"][side], degrees=True).as_matrix()
        base[:3, 3] = cfg["base_positions_m"][side]
        target_r = base[:3, :3] @ DOWNWARD @ tip[:3, :3]

        def fk(q, base=base):
            world = base.copy()
            for frame, angle in zip(frames, q):
                c, s = np.cos(angle), np.sin(angle)
                spin = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
                world = world @ frame @ spin
            return world @ tip

        q = np.array([0.25, -1.3, 0.97, 1.55, -1.25, -0.5])
        ik_cache = {}
        values = []
        for _, target, aperture in keys:

            def error(q, target=target, target_r=target_r):
                T = fk(q)
                return np.r_[T[:3, 3] - target, 0.18 * Rotation.from_matrix(T[:3, :3] @ target_r.T).as_rotvec()]

            if tuple(target) not in ik_cache:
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
                ik_cache[tuple(target)] = sol.x
            q = ik_cache[tuple(target)]
            values.append(np.r_[q, aperture / 2, aperture / 2])
        ticks = np.rint(np.array([t for t, _, _ in keys]) * cfg["control_hz"]).astype(int)
        trace = []
        for j in range(len(ticks) - 1):
            u = np.arange(ticks[j + 1] - ticks[j]) / (ticks[j + 1] - ticks[j])
            w = (u * u * (3 - 2 * u))[:, None]
            trace.extend(values[j] * (1 - w) + values[j + 1] * w)
        paths.append(trace)
    return np.stack(paths, axis=1)
