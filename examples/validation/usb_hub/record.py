"""One independent control stream for both AIRBOT arms in an exact labelled Genesis TetMesh scene."""

import argparse
import json
import os
import shutil
import socket
import subprocess
import time
import xml.etree.ElementTree as ET
from importlib.metadata import version
from pathlib import Path

import numpy as np
import quadrants as qd
import torch
from geometry import audit, read_source
from hag4r_mpc.assets.play_g2 import ARM_JOINTS, DERIVED_URDF, FINGER_JOINTS, FINGER_LINKS
from motion import references

import genesis as gs
from genesis.utils.misc import qd_to_numpy

HERE = Path(__file__).resolve().parent
TASK = Path(os.environ.get("USB_HUB_TASK_ROOT", HERE.parents[3]))
ASSET = TASK / "inputs/examples/10_heterogeneous/assets/usb_hub_gen_coarse"
ROLES = ("housing", "cable")


def array(x):
    return x.detach().cpu().numpy()


def predictor_health(fem, enabled):
    """Read the terminal free-solve state. The merged SAP report omits this optional predictor."""
    if not enabled:
        return {"fem_converged": None, "fem_pcg_active": None, "fem_last_newton_rms_m": None}
    state = fem.fem_state
    env = state.envs_solve
    step = float(qd_to_numpy(env.step_size).item())
    direction = qd_to_numpy(state.vertices_solve.x, row_mask=0, transpose=True, keepdim=False)
    rms = float(abs(step) * np.sqrt(np.square(direction.astype(np.float64)).sum() / fem.n_vertices))
    pcg_active = bool(qd_to_numpy(env.is_pcg_active).item())
    return {
        "fem_converged": not bool(qd_to_numpy(env.is_active).item()) and not pcg_active and step > 0,
        "fem_pcg_active": pcg_active,
        "fem_last_newton_rms_m": rms,
    }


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
    gx = args.solver == "gx"
    is_gpu = args.backend == "gpu"
    backend = gs.cuda if is_gpu else gs.cpu
    device_name = torch.cuda.get_device_name() if is_gpu else "CPU"
    synchronize_device = torch.cuda.synchronize if is_gpu else qd.sync
    sap_linear_solver = {"gx": "pcg", "direct": "contact_schur", "gx-direct": "sparse_direct"}[args.solver]
    gs.init(backend=backend, precision=args.precision, seed=0, logging_level="info")
    scene = gs.Scene(
        show_viewer=False,
        show_FPS=False,
        sim_options=gs.options.SimOptions(
            dt=1 / (hz * sub),
            substeps=1,
            gravity=(0, 0, 0),
        ),
        rigid_options=gs.options.RigidOptions(enable_collision=False),
        fem_options=gs.options.FEMOptions(
            use_implicit_solver=True,
            linear_solver="pcg" if gx else "sparse_direct",
            n_newton_iterations=args.newton or (1 if gx else 3),
            n_pcg_iterations=500,
            pcg_threshold=1e-9 if gx else None,
            enable_rigid_mode_deflation=gx,
            enable_material_coarse_preconditioner=gx,
            enable_sap_free_motion_predictor=gx,
            max_vertex_constraints=0,
            damping_alpha=cfg.get("rayleigh_alpha_per_s", 0.5),
            damping_beta=cfg.get("rayleigh_beta_s", 0.0005),
            enable_qualification_safety_extrema=not args.timing_only,
        ),
        coupler_options=gs.options.SAPCouplerOptions(
            linear_solver=sap_linear_solver,
            n_sap_iterations=100 if gx else 220,
            n_pcg_iterations=100,
            n_linesearch_iterations=10 if gx else 18,
            enable_completed_solver_health=not args.timing_only,
            enable_rigid_fem_snap_coarse_preconditioner=gx,
            enable_rigid_fem_snap_coarse_all_materials=gx,
            max_rigid_fem_snap_constraints=16 if gx else 0,
            rigid_fem_archived_patch_law=args.contact == "archived",
            enable_lagged_friction=args.contact == "stock",
            sap_beta=1.0,
            sap_convergence_rtol=1e-3 if gx else 1e-5,
            sap_sigma=cfg.get("sap_sigma", 0.001),
            sap_taud=0.035,
            hydroelastic_stiffness=3e10,
            linesearch_max_step_size=1.0,
            linesearch_ftol=1e-3 if gx else 1e-9,
            contact_schur_true_residual_atol=1e-10,
            sap_convergence_atol=1e-5 if gx else 2e-6,
            contact_schur_max_rows=16384,
            enable_fem_self_collision=False,
            rigid_rigid_contact_type="none",
            enable_rigid_floor_contact=False,
            rigid_fem_tangent_relaxation_s=cfg["tangent_relaxation_s"] if args.contact == "archived" else None,
            rigid_fem_rest_pressure_gradient=cfg["pressure_gradient_pa_per_m"] if args.contact != "stock" else None,
        ),
    )
    (ev / "settings.json").write_text(
        json.dumps(
            {
                "solver": args.solver,
                "contact": args.contact,
                "precision": args.precision,
                "device": device_name,
                "gpu": device_name if is_gpu else None,
                "host": socket.gethostname(),
                "slurm_job_id": os.getenv("SLURM_JOB_ID"),
                "cuda": torch.version.cuda,
                "quadrants": version("quadrants"),
                "torch": torch.__version__,
                "resolved_fem_pcg_threshold": float(scene.fem_solver._pcg_threshold),
                "sparse_direct_backend": os.getenv("GENESIS_FEM_SPARSE_DIRECT_BACKEND"),
                "cudss_contact_hessian": (not gx and os.getenv("GENESIS_CONTACT_FULL_H_CUDSS") == "1"),
                "dt": 1 / (hz * sub),
                "fem": scene.options.fem.model_dump(mode="json"),
                "sap": scene.options.coupler.model_dump(mode="json"),
                "timing": "Synchronized physics-only calls over fixed observed contact windows."
                if args.timing_only
                else "Synchronized scene.step wall time, includes integrated solver health, excludes rendering, explicit telemetry, first 60 control ticks and the first substep of each new contact regime.",
            },
            indent=2,
        )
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
    assert not scene.get_rigid_fem_snap_constraints()["rows"]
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
    if args.timing_only:
        # Each window starts well after this contact regime's first kernel launches.
        # GPU synchronization brackets physics only, once per full control interval.
        windows = {"settled": (30, 60), "housing": (240, 265), "loaded": (325, 445), "released": (510, 590)}
        timings = {name: [] for name in windows}
        for k in range(steps):
            for i, arm in enumerate(arms):
                arm.control_dofs_position(commands[k, i : i + 1], dofs_idx_local=dofs[i])
            qd.sync()
            synchronize_device()
            clock = time.perf_counter()
            for _ in range(sub):
                scene.step(update_visualizer=False, refresh_visualizer=False)
            qd.sync()
            synchronize_device()
            elapsed = time.perf_counter() - clock
            for phase, (low, high) in windows.items():
                if low <= k < high:
                    timings[phase].append(elapsed)
            if k % 60 == 0:
                print(f"Timing tick {k}/{steps}", flush=True)
        assert not scene.get_rigid_fem_snap_constraints()["rows"]
        np.savez(ev / "timing_endpoint.npz", vertices_m=array(hub.get_verts_pos())[0])
        (ev / "physics-only.json").write_text(
            json.dumps(
                {
                    "windows_control_ticks": windows,
                    "window_tick_wall_s": timings,
                    "steps": steps,
                    "substeps_per_tick": sub,
                    "settings": args.solver,
                    "precision": args.precision,
                    "device": device_name,
                    "gpu": device_name if is_gpu else None,
                },
                indent=2,
            )
        )
        return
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
    seen_regimes = set()
    with (ev / "solver.jsonl").open("w", buffering=1) as health_log:
        for k in range(steps):
            for i, a in enumerate(arms):
                a.control_dofs_position(commands[k, i : i + 1], dofs_idx_local=dofs[i])
            loads = np.zeros((2, 2, 4))
            table_loads = np.zeros(4)
            penetration = np.zeros((2, 2))
            normal_resultant = np.zeros((2, 2, 3))
            weighted_points = np.zeros((2, 2, 3))
            snap_count = len(scene.get_rigid_fem_snap_constraints()["rows"])
            assert snap_count == 0
            for j in range(sub):
                qd.sync()
                synchronize_device()
                physics_start = time.perf_counter()
                scene.step(update_visualizer=False, refresh_visualizer=False)
                qd.sync()
                synchronize_device()
                physics_s = time.perf_counter() - physics_start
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
                regime = (bool(len(idx)), bool(np.any(names == "housing")), bool(np.any(names == "cable")))
                first_regime = regime not in seen_regimes
                seen_regimes.add(regime)
                predictor = predictor_health(scene.fem_solver, gx)
                update = predictor["fem_last_newton_rms_m"]
                report = {
                    **predictor,
                    "physics_s": physics_s,
                    "warm_sample": k >= 60 and not first_regime,
                    "solver": h.linear_solver,
                    "fem_solver": scene.options.fem.linear_solver,
                    "sap_active": h.sap_active_by_batch,
                    "pcg_budget_exhausted": h.pcg_budget_exhausted_by_batch,
                    "linesearch_budget_exhausted": h.linesearch_budget_exhausted_by_batch,
                    "gradient_norm": h.gradient_norm_by_batch,
                    "contact_solve_executed": h.contact_solve_executed,
                    "sap_pcg_residual_squared": h.pcg_residual_squared_by_batch,
                    "schur_linear_residual": h.contact_schur_true_residual_norm_by_batch,
                    "snap_rows": snap_count,
                    "k": k,
                    "j": j,
                    "contacts": len(idx),
                    "min_j": h.fem_safety_extrema.min_j,
                    "finite": bool(h.finite and (update is None or np.isfinite(update))),
                    "converged": h.solver_converged and predictor["fem_converged"] is not False,
                    "sap_converged": h.solver_converged,
                    "unexpected_link": bool(h.unwhitelisted_rigid_fem_link_names),
                    "unknown_mode": h.unknown_rigid_fem_contact_mode,
                    "sap_iterations": h.contact_schur_sap_iterations_by_batch or h.sparse_direct_sap_iterations_by_batch,
                    "sap_outer": h.contact_schur_sap_converged_by_batch or h.sparse_direct_converged_by_batch,
                    "sap_linear": h.contact_schur_linear_converged_by_batch,
                    "overflow": h.contact_overflow,
                    "sap_residual": h.contact_schur_final_original_momentum_norm_by_batch or h.sparse_direct_final_original_momentum_norm_by_batch,
                }
                health_log.write(json.dumps(report) + "\n")
                if not report["finite"] or report["min_j"] <= 0 or report["overflow"]:
                    raise RuntimeError(f"invalid physical substep: {report}")
            state_vertices[k + 1] = array(hub.get_verts_pos())[0]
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
    assert not scene.get_rigid_fem_snap_constraints()["rows"]
    (ev / "completed.json").write_text(json.dumps({"completed": steps}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", choices=("reference", "faster", "vertical", "diagonal"), default="reference")
    p.add_argument("--config", type=Path, default=HERE / "workcell.json")
    p.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    p.add_argument("--solver", choices=("direct", "gx", "gx-direct"), default="direct")
    p.add_argument("--precision", choices=("64", "32"), default="64")
    p.add_argument("--contact", choices=("stock", "pressure", "archived"), default="archived")
    p.add_argument("--newton", type=int)
    p.add_argument("--timing-only", action="store_true")
    p.add_argument("--role", choices=("settle", "housing", "cable", "fine", "record"), default="record")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int)
    p.add_argument("--substeps", type=int)
    p.add_argument("--replay", type=Path)
    run(p.parse_args())
