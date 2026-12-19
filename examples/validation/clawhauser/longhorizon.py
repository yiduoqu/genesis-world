"""Long-horizon single-arm AIRBOT episodes on the Clawhauser FEM toy, planned phase by phase from the toy's current state.

The simulation runs in the toy frame (toy at the workcell's translation, unrotated). The lab frame places the arm,
table and cameras; an episode's `toy_pose` (x, y, yaw in degrees) puts the toy in the lab. The planner reads the
toy state only to aim the gripper; observations are exported separately by `longhorizon_render.py`.
"""

import argparse
import json
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from motion import DOWNWARD, joint_transform

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "longhorizon.json").read_text())
FINGER_TIP_BELOW_TCP_M = 0.005  # fingertip bottom below the end_link TCP (URDF meshes)
FINGER_HALF_THICKNESS_M = 0.0285  # closed fingers' half extent along the closing axis
HOVER_M = 0.07
RELEASE_GAP_M = 0.072  # G2 finger limit is 2 x 0.0366 m
PARK_CLEAR_M = 0.2  # rise to this height before the sideways park move
TABLE_CLEARANCE_M = 0.001  # every gripper shell point stays this far above the table top


def rz(deg):
    return Rotation.from_euler("z", deg, degrees=True).as_matrix()


class Frame:
    """The toy's pose in the lab: lab = R sim + t."""

    def __init__(self, x, y, yaw):
        self.R, self.t, self.yaw = rz(yaw), np.array([x, y, 0.0]), yaw

    def to_sim(self, p):
        return (np.asarray(p, float) - self.t) @ self.R

    def to_lab(self, p):
        return np.asarray(p, float) @ self.R.T + self.t

    def dir_sim(self, v):
        return np.asarray(v, float) @ self.R


class Kinematics:
    """AIRBOT Play FK and top-down IK; `theta` is the world yaw of the jaws' closing axis."""

    def __init__(self, urdf, base_pos, base_yaw):
        joints = {j.attrib["name"]: j for j in ET.parse(urdf).findall("joint")}
        arm = [joints[f"joint{k}"] for k in range(1, 7)]
        self.frames = [joint_transform(j) for j in arm]
        self.tip = joint_transform(joints["end_joint"])
        self.eef = joint_transform(joints["arm_connect_joint"]) @ joint_transform(joints["connect_eef_joint"])
        self.jaws = [joint_transform(joints[n]) for n in ("g2_left_joint", "g2_right_joint")]
        self.low, self.high = np.array([[float(j.find("limit").attrib[k]) for j in arm] for k in ("lower", "upper")])
        self.base = np.eye(4)
        self.base[:3, :3], self.base[:3, 3] = rz(base_yaw), base_pos
        self.down = rz(-90) @ DOWNWARD @ self.tip[:3, :3]  # closing axis along world x
        self.rng = np.random.default_rng(42)

    def link6(self, q):
        world = self.base.copy()
        for frame, angle in zip(self.frames, q):
            c, s = np.cos(angle), np.sin(angle)
            world = world @ frame @ np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        return world

    def fk(self, q):
        return self.link6(q) @ self.tip

    def lowest(self, path, shells):
        """Lowest world z of the gripper collision shells over a joint path (6 arm + 2 finger values per tick)."""
        z = []
        for q in path:
            w6 = self.link6(q[:6])
            eef = w6 @ self.eef
            poses = {"link6": w6, "eef_connect_base_link": eef, "g2_base_link": eef}
            for name, jaw, d in zip(("g2_left_link", "g2_right_link"), self.jaws, q[6:]):
                slide = np.eye(4)
                slide[2, 3] = d
                poses[name] = eef @ jaw @ slide
            z.append(min((shells[n] @ T[:3, :3].T)[:, 2].min() + T[2, 3] for n, T in poses.items()))
        return min(z)

    def solve(self, target, thetas, seed, strict=True):
        """The reachable solution closest to `seed` over the candidate closing-axis yaws, and the yaw it used.

        A non-strict target (the toy carried in the air) only needs the position; the gripper may tilt up to 35 deg.
        """
        best = None
        weight = 0.18 if strict else 0.002
        for theta in thetas:
            target_r = rz(theta) @ self.down

            def error(q):
                T = self.fk(q)
                return np.r_[T[:3, 3] - target, weight * Rotation.from_matrix(T[:3, :3] @ target_r.T).as_rotvec()]

            def ok(f):
                return np.linalg.norm(f) < 1e-7 if strict else np.linalg.norm(f[:3]) < 1e-5 and np.linalg.norm(f[3:]) < weight * np.radians(35)

            for s in [seed, np.array([0.5, -1.6, 1.8, -1.55, 1.1, 0.2]), *self.rng.uniform(self.low, self.high, (24, 6))]:
                sol = least_squares(error, np.clip(s, self.low, self.high), bounds=(self.low, self.high), gtol=1e-12)
                if ok(sol.fun):
                    if best is None or np.abs(sol.x - seed).max() < np.abs(best[0] - seed).max():
                        best = (sol.x, theta)
                    break
        if best is None:
            raise ValueError(f"unreachable AIRBOT target {np.round(target, 4)}")
        return best


def kabsch(a, b):
    """Rotation and translation taking points `a` onto `b`, with the rotation kept about z (the toy lies on a table)."""
    ca, cb = a.mean(0), b.mean(0)
    h = (a - ca)[:, :2].T @ (b - cb)[:, :2]
    yaw = np.arctan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    R = rz(np.degrees(yaw))
    return R, cb - ca @ R.T


class Planner:
    """Turns phases into TCP keyframes (duration s, sim-frame position, jaw opening m, closing-axis yaws)."""

    def __init__(self, cfg, frame, reference, parts):
        self.cfg, self.frame, self.ref = cfg, frame, reference
        self.station = {"loop": np.array(cfg["ring_tcp_m"]), "tail": np.array(cfg["tail_tcp_m"])}
        near = lambda p: np.where(np.linalg.norm(reference[:, :2] - p[:2], axis=1) < 0.03)[0]
        self.ids = {"loop": near(self.station["loop"]), "tail": near(self.station["tail"]), "body": parts[1]}
        self.gap = {"loop": cfg["ring_gap_m"], "tail": cfg["tail_gap_m"]}
        self.wide = cfg["approach_gap_m"]
        self.grip = None  # (TCP position at grasp, yaw, jaw, part)
        self.last = (frame.to_sim(SPEC["lab"]["park_m"]), self.wide, None)

    def pose(self, part, x):
        R, t = kabsch(self.ref[self.ids[part]], x[self.ids[part]])
        return R, t, np.degrees(np.arctan2(R[1, 0], R[0, 0]))

    def keys(self, ph, x):
        do = ph["do"]
        pos, jaw, theta = self.last
        yaws = None if theta is None else [theta]
        out = []
        if do == "settle":
            out = [(ph["dur"], pos, jaw, None)]
        elif do in ("grasp", "squeeze"):
            part = ph["part"]
            R, t, yaw = self.pose(part, x)
            at = R @ self.station[part] + t
            up = at + (0, 0, HOVER_M)
            yaws = [yaw, yaw + 180]
            out = [(1.5, up, self.wide, yaws), (1.2, at, self.wide, None)]
            if do == "grasp":
                out += [(1.0, at, self.gap[part], None), (0.4, at, self.gap[part], None)]
                self.grip = (at, part)
            else:
                for g in ph["gaps"]:
                    out += [(ph["dur"] / len(ph["gaps"]), at, g, None), (0.5, at, g, None)]
                out += [(0.6, at, self.wide, None), (1.0, up, self.wide, None)]
        elif do == "push":
            R, t, _ = self.pose("body", x)
            body = x[self.ids["body"]]
            c = body.mean(0)
            d = R @ np.array([*ph["dir"], 0.0])
            d /= np.linalg.norm(d)
            start = c + d * ((body - c) @ d).min() - d * (FINGER_HALF_THICKNESS_M + 0.015)
            start[2] = 0.012
            end = start + d * (0.015 + ph["dist"])
            yaw = np.degrees(np.arctan2(d[1], d[0]))
            out = [
                (1.5, start + (0, 0, HOVER_M), 0.0, [yaw, yaw + 180]),
                (1.0, start, 0.0, None),
                (ph["dur"], end, 0.0, None),
                (1.0, end + (0, 0, HOVER_M), 0.0, None),
            ]
        elif do == "press":
            R, t, yaw = self.pose("body", x)
            body = x[self.ids["body"]]
            c = body.mean(0)
            top = body[np.linalg.norm(body[:, :2] - c[:2], axis=1) < 0.015, 2].max()
            above = np.array([c[0], c[1], top + 0.05])
            low = np.array([c[0], c[1], top - ph["depth"] + FINGER_TIP_BELOW_TCP_M])
            out = [
                (1.5, above, 0.0, [yaw, yaw + 180]),
                (ph["dur"] / 2, low, 0.0, None),
                (0.6, low, 0.0, None),
                (ph["dur"] / 2, above, 0.0, None),
            ]
        elif do == "move":
            at, part = self.grip
            out = [(ph["dur"], at + self.frame.dir_sim(ph["to"]), jaw, yaws, "carried")]
        elif do == "hold":
            out = [(ph["dur"], pos, jaw, yaws, "carried")]
        elif do == "swing":
            axis = self.frame.dir_sim(ph["axis"])
            axis /= np.linalg.norm(axis)
            a, p = ph["amp"], ph["period"]
            out = [(p / 4, pos + a * axis, jaw, yaws, "carried")]
            for i in range(2 * ph["cycles"] - 1):
                out.append((p / 2, pos + (-1) ** (i + 1) * a * axis, jaw, yaws, "carried"))
            out.append((p / 4, pos, jaw, yaws, "carried"))
        elif do == "release":
            out = [(0.8, pos, RELEASE_GAP_M, yaws, "carried"), (2.0, pos + (0, 0, HOVER_M), RELEASE_GAP_M, yaws, "carried")]
            self.grip = None
        elif do == "park":
            park = self.frame.to_sim(SPEC["lab"]["park_m"])
            up = np.r_[pos[:2], max(pos[2], PARK_CLEAR_M)]
            out = [(1.5, up, jaw, yaws, "carried"), (2.0, np.r_[park[:2], up[2]], jaw, yaws, "carried"), (1.5, park, self.wide, None)]
        else:
            raise ValueError(f"unknown phase {do}")
        return out

    def fingers(self, ph):
        """Finger gains set: the loop grip uses the gentle set, everything else the firm one."""
        part = self.grip[1] if self.grip else ph.get("part")
        return 0 if part == "loop" else 1


def shell_vertices():
    """Vertices of the gripper collision shells, per link."""
    import colliders
    import trimesh

    return {name: trimesh.load(path).vertices for name, path in colliders.build().items()}


def joint_path(kin, keys, q0, hz, yaw):
    """IK each keyframe and smoothstep in joint space; returns per-tick (6 arm + 2 finger) references and the last yaw."""
    q, values = q0[:6], [q0]
    for dur, target, jaw, yaws, *strict in keys:
        yaws = yaws or [yaw]
        q, yaw = kin.solve(target, yaws, q, strict=not strict)
        values.append(np.r_[q, jaw / 2, jaw / 2])
    ticks = np.cumsum([0] + [max(1, int(round(k[0] * hz))) for k in keys])
    trace = []
    for j in range(len(keys)):
        u = np.arange(ticks[j + 1] - ticks[j]) / (ticks[j + 1] - ticks[j])
        w = (u * u * (3 - 2 * u))[:, None]
        trace.extend(values[j] * (1 - w) + values[j + 1] * w)
    trace.append(values[-1])
    return np.array(trace[1:]), yaw


def lab_cfg(cfg, frame):
    """The workcell with one arm and the table placed in the sim (toy) frame."""
    lab = SPEC["lab"]
    table_center = frame.to_sim(lab["table_center_m"])
    table_center[2] = lab["table_center_m"][2]
    return cfg | {
        "base_positions_m": [frame.to_sim(lab["arm_base_m"]).tolist()],
        "base_yaw_deg": [lab["arm_yaw_deg"] - frame.yaw],
        "table_size_m": lab["table_size_m"],
        "table_center_m": table_center.tolist(),
        "table_yaw_deg": -frame.yaw,
    }


def add_arm(scene, cfg, folder, robot):
    """The AIRBOT with closed collision shells on every gripper link, all of which collide with the toy."""
    import colliders
    import genesis as gs

    shells = colliders.build()
    tree = ET.parse(robot.DERIVED_URDF)
    for link in tree.findall("link"):
        for c in link.findall("collision"):
            if link.get("name") in shells:
                c.find("geometry/mesh").set("filename", str(shells[link.get("name")]))
            else:
                link.remove(c)
    for mesh in tree.findall(".//mesh"):
        mesh.set("filename", str((robot.DERIVED_URDF.parent / mesh.get("filename")).resolve()))
    urdf = folder / "play_g2.colliders.urdf"
    tree.write(urdf)
    return scene.add_entity(
        morph=gs.morphs.URDF(
            file=str(urdf),
            pos=cfg["base_positions_m"][0],
            euler=(0, 0, cfg["base_yaw_deg"][0]),
            fixed=True,
            merge_fixed_links=False,
            convexify=False,
            decimate=False,
            watertighten=None,
            recompute_inertia=False,
            requires_jac_and_IK=False,
        ),
        material=gs.materials.Rigid(
            coup_collision_links=tuple(shells),
            coup_friction=cfg["pad_friction"],
            sdf_cell_size=cfg["finger_sdf_cell_m"],
            sdf_max_res=192,
            gravity_compensation=1.0,
        ),
        name="ring",
    )


def run(args):
    import arm as robot
    import genesis as gs
    from geometry import audit, part_vertices, read_source
    from record import ASSET, GRAVITY, array

    episode = SPEC["episodes"][args.episode]
    frame = Frame(*episode["toy_pose"])
    cfg = lab_cfg(json.loads((HERE / "workcell.json").read_text()), frame)
    hz, sub = cfg["control_hz"], cfg["substeps"]
    out = args.out.resolve()
    ev = out / "evaluator"
    ev.mkdir(parents=True, exist_ok=False)
    (ev / "workcell.json").write_text(json.dumps(cfg, indent=2))
    (ev / "episode.json").write_text(json.dumps({"name": args.episode, **episode, "lab": SPEC["lab"]}, indent=2))
    mesh, material = read_source(ASSET, cfg["part_overrides"])
    np.savez(ev / "material.npz", **material)
    robot.verify()
    kin = Kinematics(robot.DERIVED_URDF, cfg["base_positions_m"][0], cfg["base_yaw_deg"][0])
    shells = shell_vertices()
    table_top = cfg["table_center_m"][2] + cfg["table_size_m"][2] / 2

    gs.init(backend=gs.cuda, precision="64", seed=0, logging_level="warning")
    scene = gs.Scene(
        show_viewer=False,
        show_FPS=False,
        sim_options=gs.options.SimOptions(dt=1 / (hz * sub), substeps=1, gravity=(0, 0, 0), floor_height=-0.20),
        rigid_options=gs.options.RigidOptions(enable_collision=False),
        fem_options=gs.options.FEMOptions(
            use_implicit_solver=True,
            linear_solver="sparse_direct",
            n_newton_iterations=3,
            damping_alpha=cfg["rayleigh_alpha_per_s"],
            damping_beta=cfg["rayleigh_beta_s"],
            enable_qualification_safety_extrema=True,
        ),
        coupler_options=gs.options.SAPCouplerOptions(
            linear_solver="contact_schur",
            n_sap_iterations=220,
            n_linesearch_iterations=18,
            sap_sigma=cfg["sap_sigma"],
            sap_taud=0.035,
            hydroelastic_stiffness=3e10,
            linesearch_max_step_size=1.0,
            linesearch_ftol=1e-9,
            contact_schur_true_residual_atol=1e-10,
            sap_convergence_atol=2e-6,
            contact_schur_max_rows=16384,
            enable_fem_self_tet_contact=False,
            rigid_rigid_contact_type="none",
            rigid_floor_contact_type="none",
            fem_floor_contact_type="none",
            rigid_fem_tangent_relaxation_s=cfg["tangent_relaxation_s"],
            rigid_fem_rest_pressure_gradient=cfg["pressure_gradient_pa_per_m"],
        ),
    )
    arm = add_arm(scene, cfg, ev, robot)
    toy = scene.add_entity(
        morph=gs.morphs.TetMesh(file=str(ASSET / "final_mesh.mesh"), pos=cfg["object_translation_m"], scale=1.0),
        material=gs.materials.FEM.Elastic(
            model="stable_neohookean",
            friction_mu=cfg["fem_friction"],
            heterogeneous=gs.materials.FEM.HeterogeneousMaterial(file=str(ev / "material.npz")),
        ),
        name="clawhauser",
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            size=cfg["table_size_m"], pos=cfg["table_center_m"], euler=(0, 0, cfg["table_yaw_deg"]), fixed=True
        ),
        material=gs.materials.Rigid(coup_friction=cfg["table_friction"]),
        name="table",
    )
    scene.build(n_envs=1)
    rest = audit(toy, mesh, material, np.array(cfg["object_translation_m"]), ev)
    print("Pre-gravity geometry verified", flush=True)

    dof_names = robot.ARM_JOINTS + robot.FINGER_JOINTS
    ids = [int(arm.get_joint(name=n).dofs_idx_local[0]) for n in dof_names]
    planner = Planner(cfg, frame, rest, part_vertices(mesh, material))
    q_park, yaw = kin.solve(planner.last[0], [0, 90, 180, 270], np.array([0.25, -1.3, 0.97, 1.55, -1.25, -0.5]))
    planner.last = (planner.last[0], planner.wide, yaw)
    q = np.r_[q_park, planner.wide / 2, planner.wide / 2]
    arm.set_dofs_position(q[None], dofs_idx_local=ids, zero_velocity=True)

    def gains(k):
        for j, idx in enumerate([ids[:6], ids[6:]]):
            kp = cfg["finger_kp"][k] if j else cfg["arm_kp"]
            kv = cfg["finger_kv"][k] if j else cfg["arm_kv"]
            cap = cfg["finger_force_limits_n"][k] if j else cfg["arm_effort_limit_nm"]
            arm.set_dofs_kp(np.full(len(idx), kp), dofs_idx_local=idx)
            arm.set_dofs_kv(np.full(len(idx), kv), dofs_idx_local=idx)
            arm.set_dofs_force_range(np.full(len(idx), -cap), np.full(len(idx), cap), dofs_idx_local=idx)

    gains(1)
    scene.sim.set_gravity((0.0, 0.0, -GRAVITY))
    (ev / "run.json").write_text(
        json.dumps(
            {
                "episode": args.episode,
                "git_commit": subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip(),
                "link_names": [link.name for link in arm.links],
                "dof_names": list(dof_names),
                "control_hz": hz,
            },
            indent=2,
        )
    )
    x = rest.copy()
    vertices, samples, phases, commands = [rest.astype(np.float32)], [], [], []
    labels = material["tet_part_labels"]

    def sample(cmd, loads):
        samples.append(
            {
                "q": array(arm.get_dofs_position(dofs_idx_local=ids))[0],
                "qd": array(arm.get_dofs_velocity(dofs_idx_local=ids))[0],
                "links": np.concatenate([array(arm.get_links_pos())[0], array(arm.get_links_quat())[0]], axis=1),
                "command": cmd,
                "pad_loads": loads,
            }
        )

    def save():
        np.save(ev / "vertices_m.partial.npy", np.stack(vertices))
        (ev / "vertices_m.partial.npy").replace(ev / "vertices_m.npy")
        np.savez(ev / "samples.partial.npz", t=np.arange(len(samples)) / hz, **{k: np.stack([s[k] for s in samples]) for k in samples[0]})
        (ev / "samples.partial.npz").replace(ev / "samples.npz")
        (ev / "phases.json").write_text(json.dumps(phases, indent=2))

    sample(q, np.zeros((2, 3)))
    start = time.monotonic()
    stamps = [start]
    plan = episode["phases"] + [{"do": "park"}]
    with (ev / "solver.jsonl").open("w", buffering=1) as health_log:
        for n, ph in enumerate(plan):
            keys = planner.keys(ph, x)
            path, yaw = joint_path(kin, keys, q, hz, planner.last[2])
            low = kin.lowest(path, shells) - table_top
            if low < TABLE_CLEARANCE_M:
                save()
                raise RuntimeError(f"phase {n} {ph['do']} would put the gripper {-low * 1e3:.1f} mm into the table")
            planner.last = (keys[-1][1], keys[-1][2], yaw)
            gains(planner.fingers(ph))
            phases.append({"index": n, **ph, "start_tick": len(samples) - 1, "end_tick": len(samples) - 1 + len(path)})
            print(f"phase {n} {ph['do']} {ph.get('part', '')}: {len(path)} ticks", flush=True)
            for cmd in path:
                arm.control_dofs_position(cmd[None], dofs_idx_local=ids)
                loads = np.zeros((2, 3))
                for j in range(sub):
                    scene.step(update_visualizer=False, refresh_visualizer=False)
                    h = scene.get_last_completed_solver_health().substeps[0]
                    b = scene.get_rigid_fem_contacts()
                    names = np.asarray(b.rigid_entity_names, dtype=str)
                    links = np.asarray(b.rigid_link_names, dtype=str)
                    rgn = labels[b.fem_element_idx_local]
                    for f, name in enumerate(robot.FINGER_LINKS):
                        keep = (names == "ring") & (links == name)
                        np.add.at(loads[f], rgn[keep], b.normal_impulse_ns[keep] * hz / sub)
                    report = {
                        "k": len(samples) - 1,
                        "j": j,
                        "contacts": len(rgn),
                        "min_j": h.fem_safety_extrema.min_j,
                        "finite": h.finite and h.implicit_fem.finite,
                        "converged": h.solver_converged and h.implicit_fem.converged,
                        "overflow": h.contact_overflow,
                    }
                    health_log.write(json.dumps(report) + "\n")
                    if not report["finite"] or report["min_j"] <= 0 or report["overflow"]:
                        save()
                        raise RuntimeError(f"invalid physical substep: {report}")
                x = array(toy.get_state(track_grad=False).pos)[0]
                vertices.append(x.astype(np.float32))
                sample(cmd, loads)
                q = cmd
                stamps.append(time.monotonic())
                if len(samples) % 60 == 0:
                    save()
                    print(f"tick {len(samples) - 1}, elapsed {time.monotonic() - start:.0f}s", flush=True)
            if ph["do"] == "settle":  # the grasp stations were measured on the settled toy
                planner.ref = x.copy()
    save()
    tick_s = np.diff(stamps)
    timing = {"ticks": len(samples) - 1, "wall_s": float(tick_s.sum()), "median_tick_s": float(np.median(tick_s))}
    (ev / "completed.json").write_text(json.dumps(timing))
    print(json.dumps(timing), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("episode", choices=list(SPEC["episodes"]))
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
