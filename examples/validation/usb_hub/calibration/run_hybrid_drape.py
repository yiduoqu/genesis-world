"""Run the rod task with the exported winning hybrid calibration asset."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import cable_hang_stick as task
import numpy as np
from representations.hybrid_hetero.config import HeteroAsset
from representations.hybrid_hetero.physics import SOLVERS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=840)
    args = parser.parse_args()
    receipt_path = args.fit / "result.json"
    receipt = json.loads(receipt_path.read_text())
    winner = receipt["winner"]
    if winner["model"] != "hybrid" or winner["status"] != "ok":
        raise ValueError("Expected a completed hybrid calibration winner")
    source = args.fit / "search/hybrid" / format(winner["value"], ".9g") / "asset"
    fitted = json.loads((source / "model.json").read_text())
    np.testing.assert_allclose(fitted["value"], winner["value"], rtol=1e-12)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    folder = out / "asset"
    shutil.copytree(source, folder)
    (folder / "asset.json").write_text(json.dumps({"rigid_groups": fitted["groups"]}))
    digests = {
        name: hashlib.sha256((source / name).read_bytes()).hexdigest()
        for name in ("final_mesh.mesh", "heterogeneous_params.npz", "inferred_params.json")
    }
    (folder / "SOURCE.md").write_text("\n".join(f"- `{name}`: `{digest}`" for name, digest in digests.items()) + "\n")
    asset = HeteroAsset(
        folder=str(folder),
        quat=task.hetero_scene.TURN_Z,
        cable_young=fitted["value"],
        cable_damping=fitted["damping_pa_s"],
        plug_end_mass=None,
        attach_damping=fitted["attach_damping_n_s_m"],
    )
    settings = fitted["solver"]
    if task.SUBSTEPS != settings["physics_substeps"] or task.CONTROL_HZ != settings["control_hz"]:
        raise ValueError("The rod task step schedule differs from the hybrid calibration schedule")
    SOLVERS["chebyshev"][1]["chebyshev_rho"] = settings["chebyshev_rho"]
    provenance = {
        "fit_receipt": str(receipt_path.resolve()),
        "asset_sha256": digests,
        "cable_young_pa": fitted["value"],
        "solver": settings,
        "task_contact_radius_m": task.REFERENCE.particle_radius,
        "task_jaw_force_n": 50.0,
    }
    build_scene = task.build_scene

    def checked_build(*a, **kw):
        sim, obj, camera, geometry, labels = build_scene(*a, **kw)
        entity = obj.entity
        with np.load(folder / "heterogeneous_params.npz") as saved:
            np.testing.assert_array_equal(labels, saved["tet_part_labels"])
            elastic = saved["tet_E_nu"]
            skins = np.isin(labels, [label for group in fitted["groups"] for label in group])
            elastic[skins, 0] *= fitted["hard_skin_stiffness_fraction"]
            np.testing.assert_allclose(entity.elastic, elastic, rtol=1e-7)
            np.testing.assert_allclose(entity.density, saved["tet_density"], rtol=1e-7)
        cable = labels == 1
        np.testing.assert_allclose(entity.damping[cable], fitted["damping_pa_s"])
        tet_start, tet_end = entity.tet_range
        live = sim.model.tet_materials.numpy()[tet_start:tet_end][cable]
        nu = fitted["poisson_ratio"][1]
        np.testing.assert_allclose(live[:, 0], fitted["value"] / (2 * (1 + nu)), rtol=1e-6)
        np.testing.assert_allclose(live[:, 1], fitted["value"] * nu / ((1 + nu) * (1 - 2 * nu)), rtol=1e-6)
        provenance["verified_in_live_solver"] = True
        (out / "material_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        return sim, obj, camera, geometry, labels

    with patch.object(task, "build_scene", checked_build):
        result = task.run(
            out,
            asset,
            steps=args.steps,
            render_every=2,
            config=provenance,
            solver="chebyshev",
            iterations=settings["iterations"],
            mu=0.5,
            grip_mu=2.0,
            rod_mu=task.ROD_MU,
            force_limit=50.0,
            self_contact=True,
        )
    if result["video_error"] is not None or result["steps"] != args.steps:
        raise RuntimeError("The hybrid drape did not produce the complete render")


if __name__ == "__main__":
    main()
