"""Run the Clawhauser rod task with the exported winning hybrid calibration asset."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import clawhauser_on_rod as task
import clawhauser_scene
import numpy as np
from representations.hybrid_hetero import RigidPartSoftSpec
from representations.hybrid_hetero.physics import SOLVERS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=round(task.DURATION * task.CONTROL_HZ))
    parser.add_argument(
        "--grasp",
        choices=("tail", "loop"),
        default="tail",
        help="What the arm pinches. The mass-spring and MPM rod tasks pinch the tail",
    )
    args = parser.parse_args()
    receipt_path = args.fit / "result.json"
    receipt = json.loads(receipt_path.read_text())
    winner = receipt["winner"]
    if winner["model"] != "hybrid" or winner["status"] != "ok":
        raise ValueError("Expected a completed hybrid calibration winner")
    source = args.fit / "search/hybrid" / format(winner["value"], ".9g") / "asset"
    fitted = json.loads((source / "model.json").read_text())
    np.testing.assert_allclose(fitted["value"], winner["value"], rtol=1e-12)
    digests = {
        name: hashlib.sha256((source / name).read_bytes()).hexdigest()
        for name in ("final_mesh.mesh", "heterogeneous_params.npz", "inferred_params.json")
    }
    # The task measures the hole, the grasp and the rod height on its own copy of the mesh.
    if digests["final_mesh.mesh"] != clawhauser_scene.SOURCE_HASHES["final_mesh.mesh"]:
        raise ValueError("The rod task and the calibration recordings use different meshes")
    settings = fitted["solver"]
    if task.SUBSTEPS != settings["physics_substeps"] or task.CONTROL_HZ != settings["control_hz"]:
        raise ValueError("The rod task step schedule differs from the hybrid calibration schedule")
    SOLVERS["chebyshev"][1]["chebyshev_rho"] = settings["chebyshev_rho"]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    folder = out / "asset"
    shutil.copytree(source, folder)
    (folder / "asset.json").write_text(json.dumps({"rigid_groups": fitted["groups"]}))
    (folder / "SOURCE.md").write_text("\n".join(f"- `{name}`: `{digest}`" for name, digest in digests.items()) + "\n")
    groups = tuple(tuple(group) if len(group) > 1 else group[0] for group in fitted["groups"])
    rigid_labels = [label for group in fitted["groups"] for label in group]
    provenance = {
        "fit_receipt": str(receipt_path.resolve()),
        "asset_sha256": digests,
        "plush_young_pa": fitted["value"],
        "rigid_groups": fitted["groups"],
        "solver": settings,
        "grasp": args.grasp,
        "task_contact_radius_m": task.PHYSICS.particle_radius,
        "task_jaw_force_n": task.arm_gripper.GRASP_LIMIT_N,
    }

    def fitted_toy(scene_settings, *, pose, quat, rigid_body_parts=()):
        # Materials, rigid groups and damping are the calibration's. The rod scene keeps its own contact settings.
        if tuple(rigid_body_parts) != groups:
            raise ValueError("The rod task was not built with the calibrated rigid groups")
        return RigidPartSoftSpec(
            name="clawhauser",
            mesh_path=str(folder / "final_mesh.mesh"),
            params_path=str(folder / "heterogeneous_params.npz"),
            materials_path=str(folder / "inferred_params.json"),
            pose=pose,
            quat=quat,
            rigid_parts=groups,
            damping=fitted["damping_pa_s"],
            attach_stiffness=fitted["attach_stiffness_n_m"],
            attach_damping=fitted["attach_damping_n_s_m"],
            part_stiffness_scale=fitted["hard_skin_stiffness_fraction"],
            contact_ke=scene_settings.contact_ke,
            contact_kd=scene_settings.contact_kd,
            contact_mu=scene_settings.soft_mu,
            particle_radius=scene_settings.particle_radius,
        )

    build_scene = task.build_scene

    def checked_build(*a, **kw):
        built = build_scene(*a, **kw)
        sim, entity = built[0], built[1].entity
        labels = entity.tet_part_labels
        skins = np.isin(labels, rigid_labels)
        with np.load(folder / "heterogeneous_params.npz") as saved:
            np.testing.assert_array_equal(labels, saved["tet_part_labels"])
            elastic = saved["tet_E_nu"]
            elastic[skins, 0] *= fitted["hard_skin_stiffness_fraction"]
            np.testing.assert_allclose(entity.elastic, elastic, rtol=1e-7)
            np.testing.assert_allclose(entity.density, saved["tet_density"], rtol=1e-7)
        np.testing.assert_allclose(entity.damping[~skins], fitted["damping_pa_s"])
        tet_start, tet_end = entity.tet_range
        live = sim.model.tet_materials.numpy()[tet_start:tet_end][~skins]
        nu = np.asarray(fitted["poisson_ratio"])[labels[~skins]]
        np.testing.assert_allclose(live[:, 0], fitted["value"] / (2 * (1 + nu)), rtol=1e-6)
        np.testing.assert_allclose(live[:, 1], fitted["value"] * nu / ((1 + nu) * (1 - 2 * nu)), rtol=1e-6)
        # A rigid group's body carries the mass its skin nodes gave up.
        mass = entity.mass.sum() + sum(part.body_mass for part in entity.rigid_parts)
        np.testing.assert_allclose(mass, fitted["total_mass_kg"], rtol=1e-5)
        provenance["verified_in_live_solver"] = True
        (out / "material_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        return built

    with patch.object(task, "toy_spec", fitted_toy), patch.object(task, "build_scene", checked_build):
        result = task.run(
            out,
            steps=args.steps,
            render_every=2,
            solver_name="chebyshev",
            iterations=settings["iterations"],
            rigid_body_parts=groups,
            grasp=args.grasp,
        )
    if "verified_in_live_solver" not in provenance:
        raise RuntimeError("The rod task did not confirm the fitted materials in the solver")
    if result["video_error"] is not None or result["steps"] != args.steps:
        raise RuntimeError("The hybrid rod task did not produce the complete render")
    print(json.dumps({"output": str(out), "success": result["success"]}), flush=True)


if __name__ == "__main__":
    main()
