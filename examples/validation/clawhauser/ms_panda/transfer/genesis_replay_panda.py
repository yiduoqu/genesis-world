"""Replay a Newton SIMPACT execution on the full-FEM Genesis Clawhauser with the same Franka Panda.

    genesis_replay_panda.py --newton NEWTON_RUN --out OUT [--steps N]

A copy of hanson-genesis ``examples/validation/clawhauser/transfer/genesis_replay.py`` for plans made with
the Franka Panda (``arm_gripper_panda.py``). ``NEWTON_RUN`` is the output of ``ms-panda``'s
``transfer_record.py``. The workcell, the ground-truth toy and its material, the FEM / SAP settings, the
rod and the gate are the original's, unchanged. What differs is the arm:

- Genesis loads the very MJCF Newton built (RoboSimStudio's ``panda_standalone.xml``, robosuite's Panda
  with the Franka hand) at the base pose Newton had, so the two arms share kinematics, joint names and
  hand geometry; no IK re-targeting is needed and none is done.
- Each 60 Hz frame plays Newton's own joint targets (7 arm + 2 finger coordinates) through Genesis'
  position servo with gravity compensation, as Newton's arm does.
- The hand's collision bodies (hand, both fingers, both pad tips) couple with the FEM toy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

import panda_task_scores

HERE = Path(__file__).resolve().parent
CLAWHAUSER = HERE.parents[1]  # examples/validation/clawhauser: geometry helpers and workcell.json (the GT toy)
TASK = CLAWHAUSER.parents[3]  # the task root this checkout sits in
sys.path.insert(0, str(CLAWHAUSER))

from geometry import SHA256, part_mass, read_source  # noqa: E402

ASSET = TASK / "inputs/examples/10_heterogeneous/assets/clawhauser"
PANDA_MJCF = TASK / "simpact/part-aware-sim-control/assets/embodiments/panda/panda_standalone.xml"
WORKCELL = CLAWHAUSER / "workcell.json"
WORKCELL_SHA256 = "e9a2319db5f0bfe362f3fb7034615ae54d44560f715528ba044535e272b54bc9"
HZ = 60
INITIAL_SETTLE_FRAMES = 60
"""``Task.initial_settle_seconds`` at 60 Hz: the planner's ``initial`` snapshot is taken after these frames."""
ARM_JOINTS = tuple(f"robot0_joint{k}" for k in range(1, 8))
FINGER_JOINTS = ("gripper0_finger_joint1", "gripper0_finger_joint2")
HAND_LINKS = (
    "gripper0_right_gripper",
    "gripper0_leftfinger",
    "gripper0_rightfinger",
    "gripper0_finger_joint1_tip",
    "gripper0_finger_joint2_tip",
)
"""The links whose collision geometry couples with the toy: the hand body, the fingers and the pad tips."""
FINGER_CONTACT_LINKS = HAND_LINKS[1:]
ARM_EFFORT_NM = (80.0, 80.0, 80.0, 80.0, 80.0, 12.0, 12.0)
"""``panda.py``: the MJCF's force limits, which Newton keeps (80 N m on the first five joints, 12 on the wrist)."""
PAD_INNER_OFFSET = -0.0005
"""``arm_gripper_panda.PAD_INNER_OFFSET``: pad-face separation = (q1 - q2) + 2 * this."""
ROD_MU = 0.5
RELEASED_JAW = 0.060
GRAVITY = 9.81


def jaw_width(q):
    """Pad-face separation [m] from the two finger coordinates (joint1 opens +, joint2 opens -)."""
    q = np.asarray(q)
    return q[..., 7] - q[..., 8] + 2 * PAD_INNER_OFFSET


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


def judge(scene, vertices, samples, valid_report, initial_settle_frames=INITIAL_SETTLE_FRAMES):
    """The unified geometric gate of ``hanging_models.measure`` on the FEM vertices, one sample per control tick."""
    toy, rod = scene["toy"], scene["rod"]
    groups = [np.asarray(g) for g in toy["contour_groups"]]
    loop = np.asarray(toy["loop_ids"])
    rod_origin = np.asarray(rod["free_end_world_m"], dtype=float)
    table = float(scene["table_top_z_m"])
    ticks = np.arange(initial_settle_frames, len(vertices))  # the planner's samples start at its initial snapshot
    times = ticks / HZ
    window = ticks[times >= times[-1] - 0.5]
    positions = vertices[window].mean(axis=1)
    drift = float(np.linalg.norm(positions - positions[-1], axis=1).max())
    speed = float((np.linalg.norm(np.diff(positions, axis=0), axis=1) * HZ).max(initial=0.0))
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
    widths = jaw_width(samples["q"][window])
    finger_contacts = samples["finger_contacts"][window]
    released = bool(np.all(widths >= RELEASED_JAW) and np.all(finger_contacts == 0))
    min_z = vertices[:, :, 2].min(axis=1)
    lifted = float(min_z[initial_settle_frames:].max() - min_z[initial_settle_frames])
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
def add_arm(gs, scene, cfg, base, args, panda_mjcf):
    xyzw = np.asarray(base[3:], dtype=float)
    return scene.add_entity(
        morph=gs.morphs.MJCF(
            file=str(panda_mjcf),
            pos=tuple(base[:3]),
            quat=(xyzw[3], *xyzw[:3]),
            convexify=True,
            requires_jac_and_IK=False,
        ),
        material=gs.materials.Rigid(
            coup_collision_links=HAND_LINKS,
            coup_friction=args.pad_friction if args.pad_friction is not None else cfg["pad_friction"],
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
    task = scene_ref.get("task_id", "hang")
    if task not in panda_task_scores.TASKS:
        raise ValueError(f"unknown Clawhauser task {task!r}")
    initial_settle = int(scene_ref.get("initial_settle_frames", INITIAL_SETTLE_FRAMES))
    modern_handoff = "reference_workcell_sha256" in scene_ref
    cfg_bytes = WORKCELL.read_bytes()
    workcell_digest = hashlib.sha256(cfg_bytes).hexdigest()
    if modern_handoff:
        if workcell_digest != WORKCELL_SHA256 or scene_ref["reference_workcell_sha256"] != WORKCELL_SHA256:
            raise ValueError("Panda handoff does not match the pinned Genesis workcell")
        if scene_ref["toy"].get("source_sha256") != SHA256:
            raise ValueError("Panda handoff does not match the pinned full-FEM source asset")
    cfg = json.loads(cfg_bytes)
    if args.planning_root is None:
        asset, panda_mjcf = ASSET, PANDA_MJCF
    else:
        asset = args.planning_root / "representations/hybrid_hetero/assets/clawhauser"
        panda_mjcf = args.planning_root / "assets/embodiments/panda/panda_standalone.xml"
    commands_path = newton / "transfer/commands.npz"
    with np.load(commands_path) as archive:
        commands = {key: archive[key] for key in archive.files}
    with np.load(newton / "transfer/source_mesh.npz") as archive:
        source = {key: archive[key] for key in archive.files}
    out = args.out.resolve()
    ev = out / "evaluator"
    ev.mkdir(parents=True, exist_ok=False)

    # The ground-truth toy: the recordings' asset and material, checked against the mesh Newton placed.
    mesh, material = read_source(asset, cfg["part_overrides"])
    np.testing.assert_allclose(mesh.vertices, source["vertices"], atol=1e-9)
    np.testing.assert_array_equal(mesh.tetrahedra, source["tets"])
    np.savez(ev / "material.npz", **material)
    rotation = np.asarray(scene_ref["toy"]["rotation_world_from_source"])
    translation = np.asarray(scene_ref["toy"]["translation_world_m"])
    if not np.allclose(rotation, np.eye(3), atol=1e-6):
        raise ValueError("the Newton toy was built rotated; this replay places the source mesh by translation")

    # Newton's own joint targets on the same Panda.
    q_cmd = np.asarray(commands["target_q"], dtype=np.float64)
    if q_cmd.ndim != 2 or q_cmd.shape[1] != 9 or not np.isfinite(q_cmd).all():
        raise ValueError(f"expected finite 7 arm + 2 finger targets per frame, got {q_cmd.shape}")
    if modern_handoff and (tuple(commands["joints"]) != ARM_JOINTS + FINGER_JOINTS or int(commands["control_hz"]) != HZ):
        raise ValueError("the handoff joint order or control rate does not match the Panda")
    base = scene_ref["arm"].get("base_body_world_xyz_xyzw")
    if base is None:
        raise ValueError("scene.json carries no Panda base pose (robot0_base)")
    if not len(q_cmd) or not 0 <= initial_settle < len(q_cmd):
        raise ValueError("the handoff must include commands after the initial settle")
    steps = min(args.steps or len(q_cmd), len(q_cmd))
    np.savez(ev / "commands.npz", q=q_cmd, control_hz=HZ)
    print(json.dumps({"frames": len(q_cmd), "base": base}), flush=True)

    sub = args.substeps if args.substeps is not None else cfg["substeps"]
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
    arm = add_arm(gs, scene, cfg, base, args, panda_mjcf)
    toy = scene.add_entity(
        morph=gs.morphs.TetMesh(file=str(asset / "final_mesh.mesh"), pos=tuple(translation), scale=1.0),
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
    names = ARM_JOINTS + FINGER_JOINTS
    dofs = [int(arm.get_joint(name=n).dofs_idx_local[0]) for n in names]
    arm.set_dofs_kp(np.full(7, args.arm_kp), dofs_idx_local=dofs[:7])
    arm.set_dofs_kv(np.full(7, args.arm_kv), dofs_idx_local=dofs[:7])
    arm.set_dofs_force_range(-np.asarray(ARM_EFFORT_NM), np.asarray(ARM_EFFORT_NM), dofs_idx_local=dofs[:7])
    arm.set_dofs_kp(np.full(2, args.finger_kp), dofs_idx_local=dofs[7:])
    arm.set_dofs_kv(np.full(2, args.finger_kv), dofs_idx_local=dofs[7:])
    arm.set_dofs_force_range(np.full(2, -args.finger_force), np.full(2, args.finger_force), dofs_idx_local=dofs[7:])
    start_q = np.asarray(commands["joint_q"][0], dtype=np.float64)
    arm.set_dofs_position(start_q[None], dofs_idx_local=dofs, zero_velocity=True)
    scene.sim.set_gravity((0.0, 0.0, -GRAVITY))

    eef = arm.get_link(name="gripper0_eef").idx_local
    pad_names = FINGER_CONTACT_LINKS[-2:]
    pad_ids = [arm.get_link(name=name).idx_local for name in pad_names]
    xml = ElementTree.parse(panda_mjcf)
    pad_offsets = np.array(
        [
            np.fromstring(xml.find(f".//body[@name='{name}']/geom[@type='box']").attrib["pos"], sep=" ")
            for name in pad_names
        ]
    )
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
        "genesis_commit": subprocess.check_output(["git", "-C", str(CLAWHAUSER), "rev-parse", "HEAD"], text=True).strip(),
        "weight_n": weight,
        "arm_kp": args.arm_kp,
        "arm_kv": args.arm_kv,
        "pad_friction": args.pad_friction if args.pad_friction is not None else cfg["pad_friction"],
        "task_id": task,
        "initial_settle_frames": initial_settle,
        "reference_workcell_sha256": workcell_digest,
        "commands_sha256": hashlib.sha256(commands_path.read_bytes()).hexdigest(),
        "panda_mjcf": str(panda_mjcf),
        "arm_base_world_xyz_xyzw": base,
        "link_names": [link.name for link in arm.links],
    }
    (ev / "run.json").write_text(json.dumps(run_info, indent=2) + "\n")
    vertices = np.lib.format.open_memmap(ev / "vertices_m.npy", "w+", np.float64, (steps + 1, len(rest), 3))
    vertices[0] = rest
    data = []
    fingers = set(FINGER_CONTACT_LINKS)

    def sample(finger_contacts=0, finger_load=0.0, table_load=0.0, rod_load=0.0, finger_penetration=0.0):
        q = host(arm.get_dofs_position(dofs_idx_local=dofs))[0]
        links = np.concatenate([host(arm.get_links_pos())[0], host(arm.get_links_quat())[0]], axis=1)
        tip = links[eef, :3]
        pad_positions = host(arm.get_links_pos(links_idx_local=pad_ids, relative=False))[0]
        pad_quaternions = host(arm.get_links_quat(links_idx_local=pad_ids, relative=False))[0]
        pad_centres = pad_positions + Rotation.from_quat(pad_quaternions[:, [1, 2, 3, 0]]).apply(pad_offsets)
        return {
            "q": q,
            "links": links,
            "tip": tip,
            "pad_midpoint": pad_centres.mean(axis=0),
            "finger_contacts": finger_contacts,
            "finger_load_n": finger_load,
            "finger_penetration_m": finger_penetration,
            "table_load_n": table_load,
            "rod_load_n": rod_load,
        }

    data.append(sample())
    allow_inversions = modern_handoff and not args.strict_inversions
    valid = {
        "valid": True,
        "strict_valid": True,
        "inversion_policy": "report" if allow_inversions else "fail",
        "min_j": 1.0,
        "inverted_substeps": 0,
        "first_failure": None,
    }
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
                    inverted = report["min_j"] <= 0
                    hard = not report["finite"] or report["overflow"]
                    if inverted:
                        valid["inverted_substeps"] += 1
                    if hard or inverted:
                        valid["strict_valid"] = False
                        if valid["first_failure"] is None:
                            valid["first_failure"] = report
                        valid["invalid_substeps"] = valid.get("invalid_substeps", 0) + 1
                        if hard or not allow_inversions:
                            valid["valid"] = False
                        if hard or (not allow_inversions and not args.diagnostic_continue):
                            raise RuntimeError(f"invalid physical substep: {report}")
                vertices[k + 1] = host(toy.get_verts_pos())[0]
                data.append(sample(contacts, finger_load, table_load, rod_load, penetration))
                completed = k + 1
                if k % 30 == 0 or k + 1 == steps:
                    vertices.flush()
                    print(
                        f"tick {k + 1}/{steps} t={(k + 1) / HZ:.2f}s min z {vertices[k + 1][:, 2].min() - table_top:+.4f} "
                        f"finger contacts {contacts} load {finger_load:.2f} N rod {rod_load:.3f} N table {table_load:.3f} N "
                        f"width {jaw_width(data[-1]['q']) * 1000:.1f} mm min J {valid['min_j']:.4f} "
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
    result = {
        "task_id": task,
        "completed_ticks": completed,
        "requested_ticks": steps,
        "recorded_ticks": len(q_cmd),
        "wall_s": time.monotonic() - start,
    }
    if completed == len(q_cmd) and initial_settle < completed:
        hanging_outcome = (
            judge(scene_ref, used, samples, valid, initial_settle) if task.startswith("hang") else None
        )
        if task == "hang":
            result["outcome"] = hanging_outcome
        else:
            part_counts = np.zeros((len(mesh.vertices), len(panda_task_scores.PARTS)), dtype=np.int64)
            for part in range(part_counts.shape[1]):
                np.add.at(part_counts[:, part], mesh.tetrahedra[material["tet_part_labels"] == part].ravel(), 1)
            result["outcome"] = panda_task_scores.score(
                task,
                used,
                samples,
                part_counts.argmax(axis=1),
                jaw_width(samples["q"]),
                initial_settle,
                HZ,
                valid,
                hanging_outcome,
            )
    else:
        result["outcome"] = {
            "success": False,
            "valid": False,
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
    parser.add_argument(
        "--diagnostic-continue",
        action="store_true",
        help="log inverted elements (run marked invalid) but keep replaying; non-finite state still stops",
    )
    parser.add_argument("--substeps", type=int, help="override the pinned workcell's substeps")
    parser.add_argument("--planning-root", type=Path, help="part-aware-sim-control checkout with the Panda and toy assets")
    parser.add_argument("--strict-inversions", action="store_true", help="fail new handoffs on any inverted tet")
    parser.add_argument("--finger-force", type=float, default=20.0, help="per-finger force limit [N], Newton's GRASP_LIMIT_N")
    parser.add_argument("--finger-kp", type=float, default=3200.0)
    parser.add_argument("--finger-kv", type=float, default=22.0)
    parser.add_argument("--arm-kp", type=float, default=650.0, help="Newton's Panda arm target_ke")
    parser.add_argument("--arm-kv", type=float, default=100.0, help="Newton's Panda arm target_kd")
    parser.add_argument("--pad-friction", type=float, default=None, help="default: workcell.json's pad_friction")
    run(parser.parse_args())
