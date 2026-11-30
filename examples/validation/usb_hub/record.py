"""One independent control stream for both AIRBOT arms in an exact labelled Genesis TetMesh scene."""

import argparse
import json
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from geometry import audit, read_source
from hag4r_mpc.assets.play_g2 import ARM_JOINTS, DERIVED_URDF, FINGER_JOINTS, FINGER_LINKS
from motion import references

import genesis as gs

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[3]
ASSET = TASK / "inputs/examples/10_heterogeneous/assets/usb_hub_gen_coarse"
ROLES = ("housing", "cable")


def array(x):
    return x.detach().cpu().numpy()


def add_arm(scene, cfg, side, folder):
    # Preserve CAD, inertias, active joints and both original collision pad meshes.
    # Collisions outside the fingers are clear of the object along the designed path.
    tree = ET.parse(DERIVED_URDF)
    for link in tree.findall("link"):
        if link.get("name") not in FINGER_LINKS:
            for c in link.findall("collision"):
                link.remove(c)
    for mesh in tree.findall(".//mesh"):
        mesh.set("filename", str((DERIVED_URDF.parent / mesh.get("filename")).resolve()))
    urdf = folder / "play_g2.pads.urdf"
    tree.write(urdf)
    return scene.add_entity(
        morph=gs.morphs.URDF(
            file=str(urdf),
            pos=cfg["base_positions_m"][side],
            euler=(0, 0, cfg["base_yaw_deg"][side]),
            fixed=True,
            merge_fixed_links=False,
            convexify=False,
            decimate=False,
            watertighten=None,
            recompute_inertia=False,
            requires_jac_and_IK=False,
        ),
        material=gs.materials.Rigid(
            coup_collision_links=FINGER_LINKS,
            coup_friction=cfg["pad_friction"],
            sdf_cell_size=cfg["finger_sdf_cell_m"],
            sdf_max_res=192,
            gravity_compensation=1.0,
        ),
        name=ROLES[side],
    )


def run(args):
    cfg = json.loads(args.config.read_text())
    nominal_substeps = cfg["substeps"] * (2 if args.role == "fine" else 1)
    if args.replay:
        evaluator = args.replay.parent.parent / "evaluator"
        cfg = json.loads((evaluator / "workcell.json").read_text())
        nominal_substeps = json.loads((evaluator / "run.json").read_text())["physics_substeps"]
    programs = json.loads((HERE / "programs.json").read_text())
    program_name = args.trajectory
    if args.replay:
        program_name = json.loads((evaluator / "run.json").read_text()).get("trajectory", "reference")
    program = dict(programs[program_name], name=program_name)
    if args.replay and (evaluator / "program.json").exists():
        program = json.loads((evaluator / "program.json").read_text())
    sub = args.substeps or nominal_substeps
    hz = cfg["control_hz"]
    out = args.out.resolve()
    ev, obs = out / "evaluator", out / "observations"
    for folder in [ev, obs]:
        folder.mkdir(parents=True, exist_ok=False)
    (ev / "workcell.json").write_text(json.dumps(cfg, indent=2))
    (ev / "program.json").write_text(json.dumps(program, indent=2) + "\n")
    mesh, material = read_source(ASSET)
    gs.init(backend=gs.cuda, precision="64", seed=0, logging_level="info")
    scene = gs.Scene(
        show_viewer=False,
        show_FPS=False,
        sim_options=gs.options.SimOptions(dt=1 / (hz * sub), substeps=1, gravity=(0, 0, 0), floor_height=-0.20),
        rigid_options=gs.options.RigidOptions(enable_collision=False),
        fem_options=gs.options.FEMOptions(
            use_implicit_solver=True,
            linear_solver="sparse_direct",
            n_newton_iterations=3,
            damping_alpha=cfg.get("rayleigh_alpha_per_s", 0.5),
            damping_beta=cfg.get("rayleigh_beta_s", 0.0005),
            enable_qualification_safety_extrema=True,
        ),
        coupler_options=gs.options.SAPCouplerOptions(
            linear_solver="contact_schur",
            n_sap_iterations=220,
            n_linesearch_iterations=18,
            sap_sigma=cfg.get("sap_sigma", 0.001),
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
            rigid_fem_tangent_relaxation_s=cfg.get("tangent_relaxation_s"),
            rigid_fem_rest_pressure_gradient=cfg["pressure_gradient_pa_per_m"],
        ),
    )
    arms = [add_arm(scene, cfg, i, ev) for i in range(2)]
    hub = scene.add_entity(
        morph=gs.morphs.TetMesh(file=str(ASSET / "final_mesh.mesh"), pos=cfg["object_translation_m"], scale=1.0),
        material=gs.materials.FEM.Elastic(
            model="linear_corotated",
            friction_mu=cfg["fem_friction"],
            heterogeneous=gs.materials.FEM.HeterogeneousMaterial(file=str(ASSET / "heterogeneous_params.npz")),
        ),
        name="usb_hub_gen_coarse",
    )
    table = scene.add_entity(
        morph=gs.morphs.Box(size=cfg["table_size_m"], pos=cfg["table_center_m"], fixed=True),
        material=gs.materials.Rigid(coup_friction=cfg["table_friction"]),
        name="table",
    )
    scene.build(n_envs=1)
    rest = audit(hub, mesh, material, np.array(cfg["object_translation_m"]), ev)
    print("Pre-gravity geometry verified", flush=True)
    if args.replay:
        archive = np.load(args.replay, allow_pickle=False)
        commands, initial = archive["commands"], archive["initial"]
        shutil.copyfile(args.replay, obs / "commands.npz")
    else:
        commands = references(cfg, DERIVED_URDF, args.role, program if args.role == "record" else None)
        initial = commands[0].copy()
        np.savez(
            obs / "commands.npz",
            commands=commands,
            initial=initial,
            roles=ROLES,
            control_hz=hz,
            dof_names=ARM_JOINTS + FINGER_JOINTS,
        )
    dofs = []
    for i, arm in enumerate(arms):
        ids = [int(arm.get_joint(name=n).dofs_idx_local[0]) for n in ARM_JOINTS + FINGER_JOINTS]
        dofs.append(ids)
        for j, indices in enumerate([ids[:6], ids[6:]]):
            kp = cfg["finger_kp"][i] if j else cfg["arm_kp"]
            kv = cfg["finger_kv"][i] if j else cfg["arm_kv"]
            cap = cfg["finger_force_limits_n"][i] if j else cfg["arm_effort_limit_nm"]
            arm.set_dofs_kp(np.full(len(indices), kp), dofs_idx_local=indices)
            arm.set_dofs_kv(np.full(len(indices), kv), dofs_idx_local=indices)
            arm.set_dofs_force_range(np.full(len(indices), -cap), np.full(len(indices), cap), dofs_idx_local=indices)
        arm.set_dofs_position(initial[i : i + 1], dofs_idx_local=ids, zero_velocity=True)
    scene.sim.set_gravity((0.0, 0.0, -9.81))
    limits = {"settle": 28, "housing": 115, "cable": 110, "fine": 110, "record": len(commands)}
    steps = min(args.steps or limits[args.role], len(commands))
    (ev / "run.json").write_text(
        json.dumps(
            {
                "steps": steps,
                "physics_substeps": sub,
                "role": args.role,
                "trajectory": program_name,
                "designation": program["designation"],
                "git_commit": subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip(),
                "link_names": [[l.name for l in arm.links] for arm in arms],
            },
            indent=2,
        )
    )
    np.savez(ev / "material.npz", **material)
    state_vertices = np.lib.format.open_memmap(ev / "vertices_m.npy", "w+", np.float64, (steps + 1, len(rest), 3))
    state_vertices[0] = rest
    labels = material["tet_part_labels"]
    data = []

    def sample():
        return {
            "q": np.stack([array(a.get_dofs_position(dofs_idx_local=ids))[0] for a, ids in zip(arms, dofs)]),
            "qd": np.stack([array(a.get_dofs_velocity(dofs_idx_local=ids))[0] for a, ids in zip(arms, dofs)]),
            "links": np.stack(
                [np.concatenate([array(a.get_links_pos())[0], array(a.get_links_quat())[0]], axis=1) for a in arms]
            ),
        }

    data.append(
        dict(
            **sample(),
            loads=np.zeros((2, 2, 4)),
            table_loads=np.zeros(4),
            penetration=np.zeros((2, 2)),
            contact_normal_resultant_n=np.zeros((2, 2, 3)),
            contact_points=np.full((2, 2, 3), np.nan),
        )
    )
    start = time.monotonic()
    with (ev / "solver.jsonl").open("w", buffering=1) as health_log:
        for k in range(steps):
            for i, a in enumerate(arms):
                a.control_dofs_position(commands[k, i : i + 1], dofs_idx_local=dofs[i])
            loads = np.zeros((2, 2, 4))
            table_loads = np.zeros(4)
            penetration = np.zeros((2, 2))
            normal_resultant = np.zeros((2, 2, 3))
            weighted_points = np.zeros((2, 2, 3))
            for j in range(sub):
                scene.step(update_visualizer=False, refresh_visualizer=False)
                h = scene.get_last_completed_solver_health().substeps[0]
                b = scene.get_rigid_fem_contacts()
                idx = b.fem_element_idx_local
                rgn = labels[idx]
                assert np.all(b.fem_entity_idx == hub.idx) and np.isclose(b.dt_s, 1 / (sub * hz))
                names = np.asarray(b.rigid_entity_names, dtype=str)
                links = np.asarray(b.rigid_link_names, dtype=str)
                for i, role in enumerate(ROLES):
                    for f, name in enumerate(FINGER_LINKS):
                        keep = (names == role) & (links == name)
                        normal_resultant[i, f] += (b.normal_impulse_ns[keep, None] * b.normal_world[keep]).sum(
                            axis=0
                        ) * hz
                        weighted_points[i, f] += (b.normal_impulse_ns[keep, None] * b.point_m[keep]).sum(axis=0) * hz
                        np.add.at(loads[i, f], rgn[keep], b.normal_impulse_ns[keep] * hz)
                        penetration[i, f] = max(penetration[i, f], np.max(b.penetration_m[keep], initial=0.0))
                keep = names == "table"
                np.add.at(table_loads, rgn[keep], b.normal_impulse_ns[keep] * hz)
                report = {
                    "k": k,
                    "j": j,
                    "contacts": len(idx),
                    "min_j": h.fem_safety_extrema.min_j,
                    "finite": h.finite and h.implicit_fem.finite,
                    "converged": h.solver_converged and h.implicit_fem.converged,
                    "fem_converged": h.implicit_fem.converged,
                    "sap_converged": h.solver_converged,
                    "fem_max_dx": h.implicit_fem.max_newton_update_m_by_batch,
                    "unexpected_link": bool(h.unwhitelisted_rigid_fem_link_names),
                    "unknown_mode": h.unknown_rigid_fem_contact_mode,
                    "sap_iterations": h.contact_schur_sap_iterations_by_batch,
                    "sap_outer": h.contact_schur_sap_converged_by_batch,
                    "sap_linear": h.contact_schur_linear_converged_by_batch,
                    "overflow": h.contact_overflow,
                    "sap_residual": h.contact_schur_final_original_momentum_norm_by_batch,
                    "fem_residual": h.implicit_fem.sparse_direct_true_residual_norm_by_batch,
                }
                health_log.write(json.dumps(report) + "\n")
                if not report["finite"] or report["min_j"] <= 0 or report["overflow"]:
                    raise RuntimeError(f"invalid physical substep: {report}")
            state_vertices[k + 1] = array(hub.get_state(track_grad=False).pos)[0]
            total_load = loads.sum(2)[..., None]
            centers = np.divide(
                weighted_points, total_load, out=np.full_like(weighted_points, np.nan), where=total_load > 0
            )
            data.append(
                dict(
                    **sample(),
                    loads=loads,
                    table_loads=table_loads,
                    penetration=penetration,
                    contact_normal_resultant_n=normal_resultant,
                    contact_points=centers,
                )
            )
            if k % 10 == 0 or k + 1 == steps:
                state_vertices.flush()
                np.savez(
                    ev / "samples.partial.npz",
                    t=np.arange(len(data)) / hz,
                    **{key: np.stack([r[key] for r in data]) for key in data[0]},
                )
                (ev / "samples.partial.npz").replace(ev / "samples.npz")
                print(
                    f"tick {k + 1}/{steps}, pad loads {loads.sum(2).round(3).tolist()}, min J {report['min_j']:.4f}, elapsed {time.monotonic() - start:.1f}s",
                    flush=True,
                )
    (ev / "completed.json").write_text(json.dumps({"completed": steps}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", choices=("reference", "faster", "vertical", "diagonal"), default="reference")
    p.add_argument("--config", type=Path, default=HERE / "workcell.json")
    p.add_argument("--role", choices=("settle", "housing", "cable", "fine", "record"), default="record")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int)
    p.add_argument("--substeps", type=int)
    p.add_argument("--replay", type=Path)
    run(p.parse_args())
