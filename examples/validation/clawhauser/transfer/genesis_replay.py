"""Replay a Newton SIMPACT execution of the Clawhauser hanging task on the full-FEM Genesis Clawhauser.

    genesis_replay.py --newton NEWTON_RUN --out OUT [--steps N]

``NEWTON_RUN`` is the output of ``transfer_record.py``: its ``transfer/scene.json`` holds the Newton
rod scene and ``transfer/commands.npz`` the 60 Hz command stream the planner's controller sent.
This builds the same workcell in Genesis -- the table top, the rod with its post, the AIRBOT base where
Newton had it, the toy where Newton built it -- with the ground-truth toy of the calibration recordings
(``workcell.json``'s material with its part overrides) and the AIRBOT Play with G2 fingers of those
recordings, then plays the commands back.

Transfer of the commands. Newton's AIRBOT MJCF and this URDF share the joint conventions of the arm,
but not the hand: the Newton hand's pads are boxes whose bottoms sit 20 mm along the approach axis
from its tool centre, the G2 wedges' tips 251.5 mm from ``link6``. Each frame's commanded tool pose
is therefore carried over as a pad-tip midpoint and a hand orientation, and the G2 arm's joint
targets are solved for that pose, seeded from Newton's own joint targets. The fingers are commanded
to the same inner-face gap (G2 opening ``2 q``, at most 73.2 mm; the Newton hand opens 80 mm).

The run is judged by the planner's unified geometric gate (``hanging_models``), read from the FEM
vertices: lifted, placed on the rod, released, supported clear of the table, settled, valid.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
CLAWHAUSER = HERE.parent
sys.path.insert(0, str(CLAWHAUSER))

import arm as robot  # noqa: E402
from geometry import part_mass, read_source  # noqa: E402

TASK = CLAWHAUSER.parents[3]
ASSET = TASK / "inputs/examples/10_heterogeneous/assets/clawhauser"
HZ = 60
INITIAL_SETTLE_FRAMES = 60
"""``Task.initial_settle_seconds`` at 60 Hz: the planner's ``initial`` snapshot is taken after these frames."""
NEWTON_TIP_M = 0.020
"""The Newton hand's pad bottoms along its approach axis from the tool centre (measured pad boxes)."""
G2_TIP_M = 0.2515
"""The G2 wedges' tips along ``link6`` z, from the finger collision meshes of the pinned URDF."""
G2_MAX_Q = 0.0366
NEWTON_TO_G2 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
"""``R_link6 = R_newton_tool @ NEWTON_TO_G2``: both hands' approach axis is their z; the Newton hand closes
along its y, the G2 along ``link6`` x. Checked against Newton's measured pose at its own joint values."""
ROD_MU = 0.5
RELEASED_JAW = 0.060
GRAVITY = 9.81


# ---------------------------------------------------------------- kinematics -------------------------
def _origin(joint):
    origin = joint.find("origin")
    frame = np.eye(4)
    frame[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.attrib["rpy"], sep=" ")).as_matrix()
    frame[:3, 3] = np.fromstring(origin.attrib["xyz"], sep=" ")
    return frame


class ArmKinematics:
    def __init__(self, base_xyz_xyzw):
        joints = {j.attrib["name"]: j for j in ET.parse(robot.DERIVED_URDF).findall("joint")}
        arm = [joints[f"joint{k}"] for k in range(1, 7)]
        self.frames = [_origin(j) for j in arm]
        self.low, self.high = (np.array([float(j.find("limit").attrib[k]) for j in arm]) for k in ("lower", "upper"))
        self.base = np.eye(4)
        self.base[:3, :3] = Rotation.from_quat(base_xyz_xyzw[3:]).as_matrix()
        self.base[:3, 3] = base_xyz_xyzw[:3]

    def link6(self, q):
        world = self.base.copy()
        for frame, angle in zip(self.frames, q):
            c, s = np.cos(angle), np.sin(angle)
            world = world @ frame @ np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        return world

    def tip(self, q):
        T = self.link6(q)
        return T[:3, 3] + T[:3, 2] * G2_TIP_M, T[:3, :3]

    def solve(self, tip, rotation, seeds):
        def error(q):
            p, r = self.tip(q)
            return np.r_[p - tip, 0.05 * Rotation.from_matrix(r @ rotation.T).as_rotvec()]

        best = None
        for seed in seeds:
            seed = np.clip(seed, self.low + 1e-6, self.high - 1e-6)
            sol = least_squares(error, seed, bounds=(self.low, self.high), xtol=1e-12, ftol=1e-12, gtol=1e-12)
            if best is None or sol.cost < best.cost:
                best = sol
            if np.linalg.norm(sol.fun) < 1e-7:
                break
        p, r = self.tip(best.x)
        angle = float(np.linalg.norm(Rotation.from_matrix(r @ rotation.T).as_rotvec()))
        return best.x, float(np.linalg.norm(p - tip)), angle


def transfer_commands(scene, commands):
    """Per frame G2 joint targets (6 arm + 2 fingers) for Newton's commanded pad-tip midpoint and hand pose."""
    kin = ArmKinematics(np.asarray(scene["arm"]["base_body_world_xyz_xyzw"], dtype=float))
    tcp, quat, half = commands["command_tcp"], commands["command_quat_xyzw"], commands["command_half_gap"]
    newton_q = commands["target_q"][:, :6]
    n = len(tcp)
    q = np.zeros((n, 8))
    errors = np.zeros((n, 2))
    tips = np.zeros((n, 3))
    previous, last_key = None, None
    for k in range(n):
        rn = Rotation.from_quat(quat[k]).as_matrix()
        tip = tcp[k] + rn[:, 2] * NEWTON_TIP_M
        target_r = rn @ NEWTON_TO_G2
        key = (tuple(np.round(tip, 9)), tuple(np.round(quat[k], 9)))
        if key != last_key:
            seeds = [s for s in (previous, newton_q[k]) if s is not None]
            solution, pos_err, rot_err = kin.solve(tip, target_r, seeds)
            previous, last_key = solution, key
            errors[k] = pos_err, rot_err
        else:
            errors[k] = errors[k - 1]
        q[k, :6] = previous
        q[k, 6:] = np.clip(half[k], 0.0, G2_MAX_Q)
        tips[k] = tip
    return q, errors, tips, kin


# ---------------------------------------------------------------- gate ----------------------------------
def threading_geometry(contour, rod_origin):
    """``part_aware_control.hanging.threading_geometry``: winding of the hole contour about the rod's +Y axis."""
    delta = np.asarray(contour) - np.asarray(rod_origin)
    projected = delta[:, [0, 2]]
    following = np.roll(projected, -1, axis=0)
    cross = projected[:, 0] * following[:, 1] - projected[:, 1] * following[:, 0]
    angles = np.arctan2(cross, (projected * following).sum(axis=1))
    return {
        "rod_axis_winding": float(angles.sum() / (2 * np.pi)),
        "minimum_hole_engagement_m": float(delta[:, 1].min()),
        "maximum_hole_engagement_m": float(delta[:, 1].max()),
    }


def judge(scene, vertices, samples, valid_report):
    """The unified geometric gate of ``hanging_models.measure`` on the FEM vertices, one sample per control tick."""
    toy, rod = scene["toy"], scene["rod"]
    groups = [np.asarray(g) for g in toy["contour_groups"]]
    loop = np.asarray(toy["loop_ids"])
    rod_origin = np.asarray(rod["free_end_world_m"], dtype=float)
    table = float(scene["table_top_z_m"])
    ticks = np.arange(INITIAL_SETTLE_FRAMES, len(vertices))  # the planner's samples start at its initial snapshot
    times = ticks / HZ
    window = ticks[times >= times[-1] - 0.5]
    positions = vertices[window].mean(axis=1)
    drift = float(np.linalg.norm(positions - positions[-1], axis=1).max())
    speed = float((np.linalg.norm(np.diff(positions, axis=0), axis=1) * HZ).max())
    readings = []
    for k in window:
        contour = np.asarray([vertices[k][g].mean(axis=0) for g in groups])
        readings.append(
            {**threading_geometry(contour, rod_origin), "loop_center_world_m": vertices[k][loop].mean(axis=0)}
        )
    offsets = [abs(r["loop_center_world_m"][0] - rod_origin[0]) for r in readings]
    placed = all(
        abs(r["rod_axis_winding"]) >= 0.5
        and r["minimum_hole_engagement_m"] >= 0.010
        and r["maximum_hole_engagement_m"] <= rod["length_m"]
        and o < 0.010
        for r, o in zip(readings, offsets)
    )
    widths = samples["q"][window][:, 6:].sum(axis=1)
    finger_contacts = samples["finger_contacts"][window]
    released = bool(np.all(widths >= RELEASED_JAW) and np.all(finger_contacts == 0))
    min_z = vertices[:, :, 2].min(axis=1)
    lifted = float(min_z[INITIAL_SETTLE_FRAMES:].max() - min_z[INITIAL_SETTLE_FRAMES])
    clearance = float(min_z[window].min() - table)
    gates = {
        "valid": bool(valid_report["valid"]),
        "lifted": lifted >= 0.03,
        "placed": bool(placed),
        "released": released,
        "supported": clearance >= 0.020,
        "settled": bool(times[-1] - times[0] >= 0.45 and drift <= 0.003 and speed <= 0.01),
    }
    return {
        "success": all(gates.values()),
        **gates,
        "gate_definition": "unified_geometric_v1 on Genesis FEM vertices",
        "representation": "genesis_full_fem_ground_truth",
        "lifted_m": lifted,
        "minimum_final_absolute_winding": min(abs(r["rod_axis_winding"]) for r in readings),
        "minimum_final_hole_engagement_m": min(r["minimum_hole_engagement_m"] for r in readings),
        "maximum_final_hole_engagement_m": max(r["maximum_hole_engagement_m"] for r in readings),
        "maximum_final_loop_x_offset_m": max(offsets),
        "minimum_final_jaw_width_m": float(widths.min()),
        "maximum_final_finger_contacts": int(finger_contacts.max()),
        "final_clearance_m": clearance,
        "final_position_world_m": positions[-1].tolist(),
        "final_drift_m": drift,
        "final_peak_speed_m_s": speed,
        "model_validity": valid_report,
        "reason": ", ".join(k for k, v in gates.items() if not v) or "all measured hanging gates passed",
    }


# ---------------------------------------------------------------- scene ---------------------------------
def add_arm(gs, scene, cfg, base, folder):
    tree = ET.parse(robot.DERIVED_URDF)
    for link in tree.findall("link"):
        if link.get("name") not in robot.FINGER_LINKS:
            for c in link.findall("collision"):
                link.remove(c)
    for mesh in tree.findall(".//mesh"):
        mesh.set("filename", str((robot.DERIVED_URDF.parent / mesh.get("filename")).resolve()))
    urdf = folder / "play_g2.pads.urdf"
    tree.write(urdf)
    xyzw = np.asarray(base[3:], dtype=float)
    return scene.add_entity(
        morph=gs.morphs.URDF(
            file=str(urdf),
            pos=tuple(base[:3]),
            quat=(xyzw[3], *xyzw[:3]),
            fixed=True,
            merge_fixed_links=False,
            convexify=False,
            decimate=False,
            watertighten=None,
            recompute_inertia=False,
            requires_jac_and_IK=False,
        ),
        material=gs.materials.Rigid(
            coup_collision_links=robot.FINGER_LINKS,
            coup_friction=cfg["pad_friction"],
            sdf_cell_size=cfg["finger_sdf_cell_m"],
            sdf_max_res=192,
            gravity_compensation=1.0,
        ),
        name="arm",
    )


def add_rod(gs, scene, statics):
    """The Newton rod's colliding pieces as fixed rigid primitives: rod, elbow, post and base plate."""
    shapes = {s["key"]: s for s in statics}
    material = gs.materials.Rigid(coup_friction=ROD_MU, sdf_cell_size=0.0005, sdf_max_res=256)
    added = {}
    for key in ("rod", "rod_post"):
        s = shapes[key]
        p, q = s["transform_xyz_xyzw"][:3], s["transform_xyz_xyzw"][3:]
        added[key] = scene.add_entity(
            morph=gs.morphs.Cylinder(
                radius=s["scale"][0], height=2 * s["scale"][1], pos=tuple(p), quat=(q[3], *q[:3]), fixed=True
            ),
            material=material,
            name=key,
        )
    s = shapes["rod_elbow"]
    added["rod_elbow"] = scene.add_entity(
        morph=gs.morphs.Sphere(radius=s["scale"][0], pos=tuple(s["transform_xyz_xyzw"][:3]), fixed=True),
        material=material,
        name="rod_elbow",
    )
    s = shapes["rod_base"]
    added["rod_base"] = scene.add_entity(
        morph=gs.morphs.Box(size=tuple(2 * np.asarray(s["scale"])), pos=tuple(s["transform_xyz_xyzw"][:3]), fixed=True),
        material=material,
        name="rod_base",
    )
    return added


def run(args):
    import genesis as gs

    newton = args.newton.resolve()
    scene_ref = json.loads((newton / "transfer/scene.json").read_text())
    with np.load(newton / "transfer/commands.npz") as archive:
        commands = {key: archive[key] for key in archive.files}
    with np.load(newton / "transfer/source_mesh.npz") as archive:
        source = {key: archive[key] for key in archive.files}
    cfg = json.loads((CLAWHAUSER / "workcell.json").read_text())
    out = args.out.resolve()
    ev = out / "evaluator"
    ev.mkdir(parents=True, exist_ok=False)

    # The ground-truth toy: the recordings' asset and material, checked against the mesh Newton placed.
    mesh, material = read_source(ASSET, cfg["part_overrides"])
    np.testing.assert_allclose(mesh.vertices, source["vertices"], atol=1e-9)
    np.testing.assert_array_equal(mesh.tetrahedra, source["tets"])
    np.savez(ev / "material.npz", **material)
    rotation = np.asarray(scene_ref["toy"]["rotation_world_from_source"])
    translation = np.asarray(scene_ref["toy"]["translation_world_m"])
    if not np.allclose(rotation, np.eye(3), atol=1e-6):
        raise ValueError("the Newton toy was built rotated; this replay places the source mesh by translation")

    # The commands on the G2 arm.
    q_cmd, ik_err, tips, kin = transfer_commands(scene_ref, commands)
    steps = min(args.steps or len(q_cmd), len(q_cmd))
    ik = {
        "frames": int(len(q_cmd)),
        "max_tip_position_error_m": float(ik_err[:, 0].max()),
        "max_hand_orientation_error_deg": float(np.degrees(ik_err[:, 1].max())),
        "max_joint_change_from_newton_rad": np.abs(q_cmd[:, :6] - commands["target_q"][:, :6]).max(axis=0).tolist(),
        "newton_tip_m": NEWTON_TIP_M,
        "g2_tip_m": G2_TIP_M,
        "finger_q_clipped_frames": int(np.count_nonzero(commands["command_half_gap"] > G2_MAX_Q)),
    }
    print(json.dumps({"ik": ik}), flush=True)
    np.savez(ev / "commands.npz", q=q_cmd, ik_error=ik_err, tip_target=tips, control_hz=HZ)
    if ik["max_tip_position_error_m"] > 0.002 or ik["max_hand_orientation_error_deg"] > 5.0:
        raise ValueError(f"the G2 arm cannot follow the Newton commands: {ik}")

    sub = args.substeps
    os.environ.setdefault("GENESIS_FEM_SPARSE_DIRECT_BACKEND", "cudss")
    gs.init(backend=gs.cuda, precision="64", seed=0, logging_level="info")
    scene = gs.Scene(
        show_viewer=False,
        show_FPS=False,
        sim_options=gs.options.SimOptions(dt=1 / (HZ * sub), substeps=1, gravity=(0, 0, 0)),
        rigid_options=gs.options.RigidOptions(enable_collision=False),
        fem_options=gs.options.FEMOptions(
            use_implicit_solver=True,
            linear_solver="sparse_direct",
            n_newton_iterations=3,
            n_pcg_iterations=500,
            max_vertex_constraints=0,
            damping_alpha=cfg["rayleigh_alpha_per_s"],
            damping_beta=cfg["rayleigh_beta_s"],
            enable_qualification_safety_extrema=True,
        ),
        # The recordings' contact settings, as hanson/usb-hub-guanxiong names them ("direct" solver, "archived" law).
        coupler_options=gs.options.SAPCouplerOptions(
            linear_solver="contact_schur",
            n_sap_iterations=220,
            n_pcg_iterations=100,
            n_linesearch_iterations=18,
            enable_completed_solver_health=True,
            max_rigid_fem_snap_constraints=0,
            rigid_fem_archived_patch_law=True,
            enable_lagged_friction=False,
            sap_beta=1.0,
            sap_convergence_rtol=1e-5,
            sap_convergence_atol=2e-6,
            sap_sigma=cfg["sap_sigma"],
            sap_taud=0.035,
            hydroelastic_stiffness=3e10,
            linesearch_max_step_size=1.0,
            linesearch_ftol=1e-9,
            contact_schur_true_residual_atol=1e-10,
            contact_schur_max_rows=16384,
            enable_fem_self_collision=False,
            rigid_rigid_contact_type="none",
            enable_rigid_floor_contact=False,
            rigid_fem_tangent_relaxation_s=cfg["tangent_relaxation_s"],
            rigid_fem_rest_pressure_gradient=cfg["pressure_gradient_pa_per_m"],
        ),
    )
    arm = add_arm(gs, scene, cfg, scene_ref["arm"]["base_body_world_xyz_xyzw"], ev)
    toy = scene.add_entity(
        morph=gs.morphs.TetMesh(file=str(ASSET / "final_mesh.mesh"), pos=tuple(translation), scale=1.0),
        material=gs.materials.FEM.Elastic(
            model="linear_corotated",
            friction_mu=cfg["fem_friction"],
            heterogeneous=gs.materials.FEM.HeterogeneousMaterial(file=str(ev / "material.npz")),
        ),
        name="clawhauser",
    )
    table_top = float(scene_ref["table_top_z_m"])
    table = next(s for s in scene_ref["statics"] if s["key"] == "table")
    # Newton's bench top, as a slab 55 mm thick like the recordings' table.
    scene.add_entity(
        morph=gs.morphs.Box(
            size=(2 * table["scale"][0], 2 * table["scale"][1], 0.055),
            pos=(table["transform_xyz_xyzw"][0], table["transform_xyz_xyzw"][1], table_top - 0.0275),
            fixed=True,
        ),
        material=gs.materials.Rigid(coup_friction=cfg["table_friction"]),
        name="table",
    )
    add_rod(gs, scene, scene_ref["statics"])
    scene.build(n_envs=1)

    def host(x):
        return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)

    rest = host(toy.get_verts_pos())[0]
    np.testing.assert_allclose(rest - translation, mesh.vertices, atol=1e-12, rtol=0)
    weight = float(part_mass(mesh, material).sum()) * GRAVITY
    names = robot.ARM_JOINTS + robot.FINGER_JOINTS
    dofs = [int(arm.get_joint(name=n).dofs_idx_local[0]) for n in names]
    arm.set_dofs_kp(np.full(6, cfg["arm_kp"]), dofs_idx_local=dofs[:6])
    arm.set_dofs_kv(np.full(6, cfg["arm_kv"]), dofs_idx_local=dofs[:6])
    arm.set_dofs_force_range(np.full(6, -cfg["arm_effort_limit_nm"]), np.full(6, cfg["arm_effort_limit_nm"]), dofs_idx_local=dofs[:6])
    arm.set_dofs_kp(np.full(2, args.finger_kp), dofs_idx_local=dofs[6:])
    arm.set_dofs_kv(np.full(2, args.finger_kv), dofs_idx_local=dofs[6:])
    arm.set_dofs_force_range(np.full(2, -args.finger_force), np.full(2, args.finger_force), dofs_idx_local=dofs[6:])
    arm.set_dofs_position(q_cmd[0:1], dofs_idx_local=dofs, zero_velocity=True)
    scene.sim.set_gravity((0.0, 0.0, -GRAVITY))

    link6 = arm.get_link(name="link6").idx_local
    run_info = {
        "newton_run": str(newton),
        "newton_representation": scene_ref["representation"],
        "steps": steps,
        "physics_substeps": sub,
        "control_hz": HZ,
        "finger_force_limit_n": args.finger_force,
        "finger_kp": args.finger_kp,
        "finger_kv": args.finger_kv,
        "rod_friction": ROD_MU,
        "genesis_commit": subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip(),
        "weight_n": weight,
        "ik": ik,
        "link_names": [link.name for link in arm.links],
    }
    (ev / "run.json").write_text(json.dumps(run_info, indent=2) + "\n")
    vertices = np.lib.format.open_memmap(ev / "vertices_m.npy", "w+", np.float64, (steps + 1, len(rest), 3))
    vertices[0] = rest
    data = []
    fingers = set(robot.FINGER_LINKS)

    def sample(finger_contacts=0, finger_load=0.0, table_load=0.0, rod_load=0.0, finger_penetration=0.0):
        q = host(arm.get_dofs_position(dofs_idx_local=dofs))[0]
        links = np.concatenate([host(arm.get_links_pos())[0], host(arm.get_links_quat())[0]], axis=1)
        tip, _ = kin.tip(q[:6])
        return {
            "q": q,
            "links": links,
            "tip": tip,
            "finger_contacts": finger_contacts,
            "finger_load_n": finger_load,
            "finger_penetration_m": finger_penetration,
            "table_load_n": table_load,
            "rod_load_n": rod_load,
        }

    data.append(sample())
    valid = {"valid": True, "min_j": 1.0, "first_failure": None}
    start = time.monotonic()
    completed = 0
    with (ev / "solver.jsonl").open("w", buffering=1) as health_log:
        try:
            for k in range(steps):
                arm.control_dofs_position(q_cmd[k : k + 1], dofs_idx_local=dofs)
                contacts = 0
                finger_load = table_load = rod_load = penetration = 0.0
                for j in range(sub):
                    scene.step(update_visualizer=False, refresh_visualizer=False)
                    h = scene.get_last_completed_solver_health().substeps[0]
                    b = scene.get_rigid_fem_contacts()
                    entity = np.asarray(b.rigid_entity_names, dtype=str)
                    link = np.asarray(b.rigid_link_names, dtype=str)
                    impulse = np.asarray(b.normal_impulse_ns)
                    on_finger = (entity == "arm") & np.isin(link, list(fingers))
                    if j == sub - 1:
                        contacts = int(np.count_nonzero(on_finger & (impulse > 0)))
                    finger_load += float(impulse[on_finger].sum()) * HZ
                    table_load += float(impulse[entity == "table"].sum()) * HZ
                    rod_load += float(impulse[np.char.startswith(entity, "rod")].sum()) * HZ
                    penetration = max(penetration, float(np.max(np.asarray(b.penetration_m)[on_finger], initial=0.0)))
                    report = {
                        "k": k,
                        "j": j,
                        "contacts": int(len(impulse)),
                        "min_j": h.fem_safety_extrema.min_j,
                        "finite": bool(h.finite),
                        "sap_converged": h.solver_converged,
                        "overflow": h.contact_overflow,
                        "unexpected_link": bool(h.unwhitelisted_rigid_fem_link_names),
                    }
                    health_log.write(json.dumps(report) + "\n")
                    valid["min_j"] = min(valid["min_j"], float(report["min_j"]))
                    if not report["finite"] or report["min_j"] <= 0 or report["overflow"]:
                        valid.update(valid=False, first_failure=report)
                        raise RuntimeError(f"invalid physical substep: {report}")
                vertices[k + 1] = host(toy.get_verts_pos())[0]
                data.append(sample(contacts, finger_load, table_load, rod_load, penetration))
                completed = k + 1
                if k % 30 == 0 or k + 1 == steps:
                    vertices.flush()
                    print(
                        f"tick {k + 1}/{steps} t={(k + 1) / HZ:.2f}s min z {vertices[k + 1][:, 2].min() - table_top:+.4f} "
                        f"finger contacts {contacts} load {finger_load:.2f} N rod {rod_load:.3f} N table {table_load:.3f} N "
                        f"width {data[-1]['q'][6:].sum() * 1000:.1f} mm min J {valid['min_j']:.4f} "
                        f"elapsed {time.monotonic() - start:.0f}s",
                        flush=True,
                    )
        except RuntimeError as error:
            print(f"stopped: {error}", flush=True)
        finally:
            vertices.flush()
            samples = {key: np.stack([np.asarray(r[key]) for r in data]) for key in data[0]}
            np.savez(ev / "samples.npz", t=np.arange(len(data)) / HZ, **samples)
    used = np.asarray(vertices[: completed + 1])
    result = {"completed_ticks": completed, "requested_ticks": steps, "wall_s": time.monotonic() - start}
    if completed == len(q_cmd):
        result["outcome"] = judge(scene_ref, used, samples, valid)
    else:
        result["outcome"] = {
            "success": False,
            "valid": valid["valid"],
            "reason": "stopped early" if valid["valid"] else "invalid physical substep",
            "model_validity": valid,
        }
    newton_rollout = newton / "rollout.json"
    if newton_rollout.is_file():
        result["newton_outcome"] = json.loads(newton_rollout.read_text())["outcome"]
    (out / "result.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    print(json.dumps({k: v for k, v in result["outcome"].items() if k != "model_validity"}, indent=1, default=float))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--newton", type=Path, required=True, help="transfer_record.py output directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, help="stop after this many control ticks (smoke tests)")
    parser.add_argument("--substeps", type=int, default=12)
    parser.add_argument("--finger-force", type=float, default=20.0, help="per-finger force limit [N], Newton's GRASP_LIMIT_N")
    parser.add_argument("--finger-kp", type=float, default=3200.0)
    parser.add_argument("--finger-kv", type=float, default=22.0)
    run(parser.parse_args())
