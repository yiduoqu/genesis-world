"""Transfer the fitted PhysTwin object graph to the Newton Clawhauser rod scene."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from representations.hybrid_hetero import ASSETS
from representations.hybrid_hetero.entity import load_labelled_tets
from representations.mass_spring import SolverConfig, asset, load, model_io
from representations.mass_spring.tasks import clawhauser_on_rod as task
from scipy.spatial import cKDTree

OBJECT = "clawhauser"
# PhysTwin builds its graph on the first training clip's grasp-start mesh; the prepared manifest names it.


def first_clip(prepared):
    return json.loads((prepared / "manifest.json").read_text())["clips"][0]["clip"]


def transfer(fit, prepared, observations, asset_dir):
    receipt = json.loads((fit / "result.json").read_text())
    if receipt["status"] != "complete" or receipt["smoke_only"] or not receipt.get("winner"):
        raise ValueError("Expected a completed PhysTwin fit")
    data_path = prepared / "all_training/final_data.pkl"
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != receipt["data_sha256"]:
        raise ValueError("PhysTwin training data does not match the checkpoint")

    checkpoint = fit / "best_model.npz"
    with np.load(checkpoint) as saved:
        edge_count = int(saved["num_object_springs"])
        edges = saved["springs"][:edge_count]
        fitted_rest = saved["rest_lengths"][:edge_count]
        particle_count = int(edges.max()) + 1
        fitted_world = saved["vertices"][:particle_count] * [1, 1, -1]
        fitted_mass = saved["masses"][:particle_count]
        source_y = np.exp(saved["log_spring_y"][:edge_count].astype(np.float64))
        source_damping = float(saved["dashpot_damping"])
        dropped = saved["springs"][edge_count:]
        if len(dropped) == 0 or not np.any(dropped >= particle_count, axis=1).all():
            raise ValueError("Unexpected controller links in the PhysTwin checkpoint")
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(fitted_world[edges], axis=1)[:, 0], axis=1), fitted_rest, atol=2e-7, rtol=1e-5
    )

    mesh = ASSETS / OBJECT
    actual = hashlib.sha256((observations / "geometry/final_mesh.mesh").read_bytes()).hexdigest()
    if hashlib.sha256((mesh / "final_mesh.mesh").read_bytes()).hexdigest() != actual:
        raise ValueError("The rod task asset and observation meshes differ")
    vertices, tets, tet_labels, _, _ = load_labelled_tets(mesh / "final_mesh.mesh", mesh / "heterogeneous_params.npz")
    bindings = json.loads((observations / "landmarks.json").read_text())
    ids = np.array([marker["physics_vertices"] for marker in bindings])
    weights = np.array([marker["weights"] for marker in bindings])
    initial_mesh = np.load(prepared / first_clip(prepared) / "initial_vertices_world_m.npy")
    marker_count = len(bindings)
    np.testing.assert_allclose(
        fitted_world[:marker_count], np.einsum("mnc,mn->mc", initial_mesh[ids], weights), atol=2e-7, rtol=0
    )
    distance, vertex_ids = cKDTree(initial_mesh).query(fitted_world[marker_count:])
    if distance.max() >= 2e-7 or len(np.unique(vertex_ids)) != len(vertex_ids):
        raise ValueError("PhysTwin structural points do not map to distinct mesh vertices")

    # Keep the fitted node IDs and edge order when placing the graph in the asset's rest pose.
    rest_markers = np.einsum("mnc,mn->mc", vertices[ids], weights)
    positions = np.concatenate((rest_markers, vertices[vertex_ids]))
    rest = np.linalg.norm(np.diff(positions[edges], axis=1)[:, 0], axis=1)
    if np.min(rest) <= 1e-6:
        raise ValueError("The rest pose collapses an object spring")
    base = load(asset(OBJECT))
    neighbours = cKDTree(base.positions).query(positions)[1]
    labels, radius = base.label[neighbours], base.radius[neighbours]
    np.testing.assert_array_equal(np.unique(labels), np.unique(tet_labels))

    # Newton's tiled renderer draws triangles in the model. These carry zero elastic force.
    surface = cKDTree(positions).query(base.positions)[1][base.triangles]
    a, b, c = positions[surface].transpose(1, 0, 2)
    surface = surface[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-12]
    _, first = np.unique(np.sort(surface, axis=1), axis=0, return_index=True)
    surface = surface[np.sort(first)].astype(np.int32)

    # PhysTwin multiplies a dimensionless strain by Y. Newton multiplies the extension by k.
    settings = receipt["settings"]
    active = source_y > settings["spring_Y_min"]
    mass_scale = base.mass.sum(dtype=np.float64) / fitted_mass.sum(dtype=np.float64)
    mass = (mass_scale * fitted_mass).astype(np.float32)
    stiffness = (mass_scale * np.minimum(source_y, settings["spring_Y_max"]) / fitted_rest * active).astype(np.float32)
    damping = (mass_scale * source_damping * active).astype(np.float32)
    meta = {key: base.meta[key] for key in ("schema", "geometry", "units", "frame", "source", "solver")}
    meta.update(
        counts={"particles": particle_count, "springs": edge_count, "triangles": len(surface)},
        total_mass_kg=float(mass.sum(dtype=np.float64)),
        parts=[
            {
                **{key: part[key] for key in ("label", "name", "color_rgb")},
                "mass_kg": float(mass[labels == part["label"]].sum(dtype=np.float64)),
            }
            for part in base.meta["parts"]
        ],
        rigid_groups=[],
        **{"global": {"drag_per_s": settings["drag_damping"]}},
    )
    model = replace(
        base,
        positions=positions.astype(np.float32),
        mass=mass,
        radius=radius,
        label=labels,
        springs=edges,
        rest_length=rest.astype(np.float32),
        stiffness=stiffness,
        damping=damping,
        triangles=surface,
        meta=meta,
    )
    asset_dir.mkdir(parents=True, exist_ok=False)
    model_path = asset_dir / "mass_spring.json"
    model_io.save(model_path, model)
    config = replace(SolverConfig(), drag=settings["drag_damping"], self_collision=settings["self_collision"])
    sum_k = np.bincount(edges.ravel(), weights=np.repeat(stiffness, 2), minlength=particle_count) / mass
    sum_d = np.bincount(edges.ravel(), weights=np.repeat(damping, 2), minlength=particle_count) / mass
    stability = float(2 * max(sum_k) * config.dt**2 + 4 * max(sum_d) * config.dt)
    audit = {
        "source": str(checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "phystwin_revision": receipt["revision"],
        "selected_epoch": receipt["winner"]["epoch"],
        "mean_calibration_mm": receipt["winner"]["mean_mm"],
        "solver": "Newton-backed SolverMassSpring",
        "particles": particle_count,
        "object_springs": edge_count,
        "removed_controller_springs": len(dropped),
        "rest_geometry": "source rest geometry with the checkpoint node identities and spring tangent stiffness",
        "max_rest_length_change_percent": float(100 * np.max(abs(rest / fitted_rest - 1))),
        "mass_scale": mass_scale,
        "source_dashpot_damping": source_damping,
        "stiffness_n_m_range": [float(stiffness.min()), float(stiffness.max())],
        "small_displacement_explicit_stability_bound": stability,
        "task_jaw_force_n": task.arm_gripper.GRASP_LIMIT_N,
        "render_triangles": len(surface),
    }
    return model_path, model, config, audit


def verify_live_springs(sim, entity, model):
    """Check the live mass-spring solver holds the transferred springs, damping and masses."""
    live = sim.pipeline.program.solver_for(entity.name).model
    spring_indices = live.spring_indices.numpy().reshape(-1, 2)
    offset = entity.particles[0]
    selected = np.isin(spring_indices[:, 0], entity.particles)
    np.testing.assert_array_equal(spring_indices[selected] - offset, model.springs)
    np.testing.assert_allclose(live.spring_rest_length.numpy()[selected], model.rest_length, rtol=1e-6)
    np.testing.assert_allclose(live.spring_stiffness.numpy()[selected], model.stiffness, rtol=1e-6)
    np.testing.assert_allclose(live.spring_damping.numpy()[selected], model.damping, rtol=1e-6)
    np.testing.assert_allclose(live.particle_mass.numpy()[entity.particles], model.mass, rtol=1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=task.DURATION)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    model_path, model, config, audit = transfer(args.fit, args.prepared, args.observations, args.out / "asset")
    audit_path = args.out / "material_provenance.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)
    if args.prepare_only:
        return
    build = task.build

    def checked_build(*a, **kw):
        built = build(*a, **kw)
        sim, entity = built[:2]
        verify_live_springs(sim, entity, model)
        audit["verified_in_live_solver"] = True
        audit_path.write_text(json.dumps(audit, indent=2) + "\n")
        return built

    # The task's own camera, rod, squeeze and tail height, as its command line sets them.
    camera = {"eye": (0.86, -0.26, 1.10), "look_at": (0.47, -0.04, 1.00), "fov_y": 50.0}
    with (
        patch.object(task, "asset", lambda _: model_path),
        patch.object(task, "build", checked_build),
        patch.object(task, "DURATION", args.duration),
        patch.object(task.hybrid, "TAIL_HOLE_DROP", task.hybrid.TAIL_HOLE_DROP - task.TAIL_LOWER),
    ):
        result = task.run(args.out, config, camera=camera, rod_radius=task.hybrid.ROD_RADIUS, squeeze=task.SQUEEZE)
    if "verified_in_live_solver" not in audit:
        raise RuntimeError("The rod task did not confirm the fitted springs in the solver")
    if result["nan"] or result["frames"] != round(args.duration * config.control_hz):
        raise RuntimeError("The Newton mass-spring rollout did not finish")
    print(json.dumps({"output": str(args.out), "success": result["success"]}), flush=True)


if __name__ == "__main__":
    main()
