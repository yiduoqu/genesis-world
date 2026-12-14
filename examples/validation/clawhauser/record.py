"""One control stream for both AIRBOT arms around an exact labelled Clawhauser TetMesh on a table."""

import os
import argparse
import json
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from geometry import PARTS, audit, part_mass, part_vertices, read_source

import genesis as gs

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[3]
ASSET = TASK / "inputs/examples/10_heterogeneous/assets/clawhauser"
ROLES = ("ring", "tail")
GRAVITY = 9.81
# The `toy` role builds no arm, so it runs without the robot model. The roles that move an arm run
# to the end of their keyframes unless `--steps` cuts them short.
ROLES_OF_RUN = ("toy", "settle", "ring", "record")
TRAJECTORIES = tuple(json.loads((HERE / "programs.json").read_text()))
LIMITS = {"toy": 120, "settle": 120}


def array(x):
    return x.detach().cpu().numpy()


def add_arm(scene, cfg, side, folder, robot):
    # Preserve CAD, inertias, active joints and both original collision pad meshes.
    # Only the fingers collide with the toy.
    tree = ET.parse(robot.DERIVED_URDF)
    for link in tree.findall("link"):
        if link.get("name") not in robot.FINGER_LINKS:
            for c in link.findall("collision"):
                link.remove(c)
    for mesh in tree.findall(".//mesh"):
        mesh.set("filename", str((robot.DERIVED_URDF.parent / mesh.get("filename")).resolve()))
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
            coup_collision_links=robot.FINGER_LINKS,
            coup_friction=cfg["pad_friction"],
            sdf_cell_size=cfg["finger_sdf_cell_m"],
            sdf_max_res=192,
            gravity_compensation=1.0,
        ),
        name=ROLES[side],
    )


def settling(vertices, table_loads, parts, hz, weight):
    """How close the last sixth of a second is to rest, and how far each part has dropped from its placed height."""
    window = slice(-min(10, len(table_loads)), None)
    speed = np.linalg.norm(np.diff(vertices, axis=0), axis=2).max(axis=1) * hz
    load = float(table_loads[window].sum(axis=1).mean())
    return {
        "ticks": len(table_loads),
        "weight_n": weight,
        "table_load_n": load,
        "table_load_over_weight": load / weight,
        "max_vertex_speed_m_s": float(speed[window].max()),
        "lowest_vertex_z_m": float(vertices[-1][:, 2].min()),
        "part_centre_drop_m": {
            name: float(vertices[0][ids, 2].mean() - vertices[-1][ids, 2].mean()) for name, ids in zip(PARTS, parts)
        },
    }


def run(args):
    cfg = json.loads(args.config.read_text())
    program = None
    if args.role == "record":
        program = dict(json.loads((HERE / "programs.json").read_text())[args.trajectory], name=args.trajectory)
        # A program may change the workcell, for example its grasp station or finger force limits.
        cfg |= program.get("workcell", {})
    sub = args.substeps or cfg["substeps"]
    hz = cfg["control_hz"]
    out = args.out.resolve()
    ev, obs = out / "evaluator", out / "observations"
    for folder in [ev, obs]:
        folder.mkdir(parents=True, exist_ok=False)
    (ev / "workcell.json").write_text(json.dumps(cfg, indent=2))
    if program:
        (ev / "program.json").write_text(json.dumps(program, indent=2) + "\n")
    # The toy is built from the asset's material with the workcell's part overrides applied.
    mesh, material = read_source(ASSET, cfg["part_overrides"])
    np.savez(ev / "material.npz", **material)
    weight = float(part_mass(mesh, material).sum()) * GRAVITY
    robot = None
    if args.role != "toy":
        import arm as robot

        robot.verify()
    finger_links = robot.FINGER_LINKS if robot else ()
    gs.init(backend=gs.cuda, precision="64", seed=0, logging_level="info")
    scene = gs.Scene(
        show_viewer=False,
        show_FPS=False,
        sim_options=gs.options.SimOptions(dt=1 / (hz * sub), substeps=1, gravity=(0, 0, 0), floor_height=-0.20),
        rigid_options=gs.options.RigidOptions(enable_collision=False),
        fem_options=gs.options.FEMOptions(
            use_implicit_solver=True,
            linear_solver="sparse_direct",
            n_newton_iterations=int(os.environ.get("CLAW_NEWTON_ITERS", "3")),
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
    arms = [add_arm(scene, cfg, i, ev, robot) for i in range(2)] if robot else []
    toy = scene.add_entity(
        morph=gs.morphs.TetMesh(file=str(ASSET / "final_mesh.mesh"), pos=cfg["object_translation_m"], scale=1.0),
        material=gs.materials.FEM.Elastic(
            model=os.environ.get("CLAW_FEM_MODEL", "stable_neohookean"),
            friction_mu=cfg["fem_friction"],
            heterogeneous=gs.materials.FEM.HeterogeneousMaterial(file=str(ev / "material.npz")),
        ),
        name="clawhauser",
    )
    scene.add_entity(
        morph=gs.morphs.Box(size=cfg["table_size_m"], pos=cfg["table_center_m"], fixed=True),
        material=gs.materials.Rigid(coup_friction=cfg["table_friction"]),
        name="table",
    )
    if not robot:
        # The SAP coupler sizes its rigid fields by degrees of freedom, and the fixed table has none.
        # A weightless free cube one metre above the table supplies six without touching anything.
        scene.add_entity(
            morph=gs.morphs.Box(size=(0.02, 0.02, 0.02), pos=(0.0, 0.0, 1.0)),
            material=gs.materials.Rigid(gravity_compensation=1.0),
            name="placeholder",
        )
    scene.build(n_envs=1)
    rest = audit(toy, mesh, material, np.array(cfg["object_translation_m"]), ev)
    print("Pre-gravity geometry verified", flush=True)
    steps = args.steps or LIMITS.get(args.role)
    if robot:
        from motion import references

        commands = references(cfg, robot.DERIVED_URDF, args.role, program)
        initial = commands[0].copy()
        steps = min(steps or len(commands), len(commands))
        np.savez(
            obs / "commands.npz",
            commands=commands,
            initial=initial,
            roles=ROLES,
            control_hz=hz,
            dof_names=robot.ARM_JOINTS + robot.FINGER_JOINTS,
        )
    dofs = []
    for i, arm in enumerate(arms):
        ids = [int(arm.get_joint(name=n).dofs_idx_local[0]) for n in robot.ARM_JOINTS + robot.FINGER_JOINTS]
        dofs.append(ids)
        for j, indices in enumerate([ids[:6], ids[6:]]):
            kp = cfg["finger_kp"][i] if j else cfg["arm_kp"]
            kv = cfg["finger_kv"][i] if j else cfg["arm_kv"]
            cap = cfg["finger_force_limits_n"][i] if j else cfg["arm_effort_limit_nm"]
            arm.set_dofs_kp(np.full(len(indices), kp), dofs_idx_local=indices)
            arm.set_dofs_kv(np.full(len(indices), kv), dofs_idx_local=indices)
            arm.set_dofs_force_range(np.full(len(indices), -cap), np.full(len(indices), cap), dofs_idx_local=indices)
        arm.set_dofs_position(initial[i : i + 1], dofs_idx_local=ids, zero_velocity=True)
    scene.sim.set_gravity((0.0, 0.0, -GRAVITY))
    (ev / "run.json").write_text(
        json.dumps(
            {
                "steps": steps,
                "physics_substeps": sub,
                "role": args.role,
                "trajectory": program and program["name"],
                "designation": program and program["designation"],
                "git_commit": subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip(),
                "link_names": [[link.name for link in arm.links] for arm in arms],
            },
            indent=2,
        )
    )
    state_vertices = np.lib.format.open_memmap(ev / "vertices_m.npy", "w+", np.float64, (steps + 1, len(rest), 3))
    state_vertices[0] = rest
    labels = material["tet_part_labels"]
    regions = len(PARTS)
    data = []

    def sample():
        if not arms:
            return {}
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
            loads=np.zeros((2, 2, regions)),
            table_loads=np.zeros(regions),
            penetration=np.zeros((2, 2)),
            contact_normal_resultant_n=np.zeros((2, 2, 3)),
            contact_points=np.full((2, 2, 3), np.nan),
        )
    )
    start = time.monotonic()
    stamps = [start]
    with (ev / "solver.jsonl").open("w", buffering=1) as health_log:
        for k in range(steps):
            for i, a in enumerate(arms):
                a.control_dofs_position(commands[k, i : i + 1], dofs_idx_local=dofs[i])
            loads = np.zeros((2, 2, regions))
            table_loads = np.zeros(regions)
            penetration = np.zeros((2, 2))
            normal_resultant = np.zeros((2, 2, 3))
            weighted_points = np.zeros((2, 2, 3))
            for j in range(sub):
                scene.step(update_visualizer=False, refresh_visualizer=False)
                h = scene.get_last_completed_solver_health().substeps[0]
                b = scene.get_rigid_fem_contacts()
                idx = b.fem_element_idx_local
                rgn = labels[idx]
                assert np.all(b.fem_entity_idx == toy.idx) and np.isclose(b.dt_s, 1 / (sub * hz))
                names = np.asarray(b.rigid_entity_names, dtype=str)
                links = np.asarray(b.rigid_link_names, dtype=str)
                for i, role in enumerate(ROLES):
                    for f, name in enumerate(finger_links):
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
            state_vertices[k + 1] = array(toy.get_state(track_grad=False).pos)[0]
            stamps.append(time.monotonic())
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
                    f"tick {k + 1}/{steps}, table load {table_loads.sum():.4f} N of {weight:.4f} N, "
                    f"pad loads {loads.sum(2).round(3).tolist()}, min J {report['min_j']:.4f}, "
                    f"elapsed {time.monotonic() - start:.1f}s",
                    flush=True,
                )
    summary = settling(
        np.asarray(state_vertices),
        np.stack([r["table_loads"] for r in data[1:]]),
        part_vertices(mesh, material),
        hz,
        weight,
    )
    (ev / "settling.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    # The first ticks include kernel compilation, so the median tick is the steady rate.
    tick_s = np.diff(stamps)
    timing = {
        "wall_s": float(tick_s.sum()),
        "first_tick_s": float(tick_s[0]),
        "median_tick_s": float(np.median(tick_s)),
    }
    print(json.dumps(timing), flush=True)
    (ev / "completed.json").write_text(json.dumps({"completed": steps, **timing}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", choices=TRAJECTORIES, default="tail-bend")
    p.add_argument("--config", type=Path, default=HERE / "workcell.json")
    p.add_argument("--role", choices=ROLES_OF_RUN, default="record")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int)
    p.add_argument("--substeps", type=int)
    run(p.parse_args())
