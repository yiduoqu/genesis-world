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


class FittedHybrid:
    """The winning hybrid calibration asset and the rod scene settings it needs.

    Construction only reads and checks the fit. ``export`` copies the asset next to a run, and the
    rod scene is built with ``toy_spec`` in place of the task's own and with ``build_kwargs``.
    """

    def __init__(self, fit: Path):
        self.receipt_path = fit / "result.json"
        winner = json.loads(self.receipt_path.read_text())["winner"]
        if winner["model"] != "hybrid" or winner["status"] != "ok":
            raise ValueError("Expected a completed hybrid calibration winner")
        self.source = fit / "search/hybrid" / format(winner["value"], ".9g") / "asset"
        self.fitted = json.loads((self.source / "model.json").read_text())
        np.testing.assert_allclose(self.fitted["value"], winner["value"], rtol=1e-12)
        self.digests = {
            name: hashlib.sha256((self.source / name).read_bytes()).hexdigest()
            for name in ("final_mesh.mesh", "heterogeneous_params.npz", "inferred_params.json")
        }
        # The task measures the hole, the grasp and the rod height on its own copy of the mesh.
        if self.digests["final_mesh.mesh"] != clawhauser_scene.SOURCE_HASHES["final_mesh.mesh"]:
            raise ValueError("The rod task and the calibration recordings use different meshes")
        self.settings = self.fitted["solver"]
        if task.SUBSTEPS != self.settings["physics_substeps"] or task.CONTROL_HZ != self.settings["control_hz"]:
            raise ValueError("The rod task step schedule differs from the hybrid calibration schedule")
        self.groups = tuple(tuple(group) if len(group) > 1 else group[0] for group in self.fitted["groups"])
        self.rigid_labels = [label for group in self.fitted["groups"] for label in group]
        self.folder = None
        self.provenance = {
            "fit_receipt": str(self.receipt_path.resolve()),
            "asset_sha256": self.digests,
            "plush_young_pa": self.fitted["value"],
            "rigid_groups": self.fitted["groups"],
            "solver": self.settings,
            "task_contact_radius_m": task.PHYSICS.particle_radius,
            "task_jaw_force_n": task.arm_gripper.GRASP_LIMIT_N,
        }

    @property
    def build_kwargs(self) -> dict:
        """The calibration's solver, iteration count and rigid groups, as ``task.build_scene`` takes them."""
        return {"solver_name": "chebyshev", "iterations": self.settings["iterations"], "rigid_body_parts": self.groups}

    def export(self, folder: Path) -> None:
        """Copy the asset to ``folder`` and point the solver at the calibration's Chebyshev rho."""
        SOLVERS["chebyshev"][1]["chebyshev_rho"] = self.settings["chebyshev_rho"]
        shutil.copytree(self.source, folder)
        (folder / "asset.json").write_text(json.dumps({"rigid_groups": self.fitted["groups"]}))
        (folder / "SOURCE.md").write_text("\n".join(f"- `{name}`: `{digest}`" for name, digest in self.digests.items()) + "\n")
        self.folder = folder

    def toy_spec(self, scene_settings, *, pose, quat, rigid_body_parts=()):
        # Materials, rigid groups and damping are the calibration's. The rod scene keeps its own contact settings.
        if tuple(rigid_body_parts) != self.groups:
            raise ValueError("The rod task was not built with the calibrated rigid groups")
        return RigidPartSoftSpec(
            name="clawhauser",
            mesh_path=str(self.folder / "final_mesh.mesh"),
            params_path=str(self.folder / "heterogeneous_params.npz"),
            materials_path=str(self.folder / "inferred_params.json"),
            pose=pose,
            quat=quat,
            rigid_parts=self.groups,
            damping=self.fitted["damping_pa_s"],
            attach_stiffness=self.fitted["attach_stiffness_n_m"],
            attach_damping=self.fitted["attach_damping_n_s_m"],
            part_stiffness_scale=self.fitted["hard_skin_stiffness_fraction"],
            contact_ke=scene_settings.contact_ke,
            contact_kd=scene_settings.contact_kd,
            contact_mu=scene_settings.soft_mu,
            particle_radius=scene_settings.particle_radius,
        )

    def total_mass(self, entity) -> float:
        """The toy's mass in the solver [kg]: a rigid group's body carries the mass its skin nodes gave up."""
        return float(entity.mass.sum() + sum(part.body_mass for part in entity.rigid_parts))

    def verify(self, sim, entity, provenance_path: Path) -> None:
        """Check the live solver holds the fitted materials and mass, and record that in ``provenance_path``."""
        labels = entity.tet_part_labels
        skins = np.isin(labels, self.rigid_labels)
        with np.load(self.folder / "heterogeneous_params.npz") as saved:
            np.testing.assert_array_equal(labels, saved["tet_part_labels"])
            elastic = saved["tet_E_nu"]
            elastic[skins, 0] *= self.fitted["hard_skin_stiffness_fraction"]
            np.testing.assert_allclose(entity.elastic, elastic, rtol=1e-7)
            np.testing.assert_allclose(entity.density, saved["tet_density"], rtol=1e-7)
        np.testing.assert_allclose(entity.damping[~skins], self.fitted["damping_pa_s"])
        tet_start, tet_end = entity.tet_range
        live = sim.model.tet_materials.numpy()[tet_start:tet_end][~skins]
        nu = np.asarray(self.fitted["poisson_ratio"])[labels[~skins]]
        np.testing.assert_allclose(live[:, 0], self.fitted["value"] / (2 * (1 + nu)), rtol=1e-6)
        np.testing.assert_allclose(live[:, 1], self.fitted["value"] * nu / ((1 + nu) * (1 - 2 * nu)), rtol=1e-6)
        np.testing.assert_allclose(self.total_mass(entity), self.fitted["total_mass_kg"], rtol=1e-5)
        self.provenance["verified_in_live_solver"] = True
        provenance_path.write_text(json.dumps(self.provenance, indent=2) + "\n")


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
    fitted = FittedHybrid(args.fit)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    fitted.export(out / "asset")
    fitted.provenance["grasp"] = args.grasp

    build_scene = task.build_scene

    def checked_build(*a, **kw):
        built = build_scene(*a, **kw)
        fitted.verify(built[0], built[1].entity, out / "material_provenance.json")
        return built

    with patch.object(task, "toy_spec", fitted.toy_spec), patch.object(task, "build_scene", checked_build):
        result = task.run(out, steps=args.steps, render_every=2, grasp=args.grasp, **fitted.build_kwargs)
    if "verified_in_live_solver" not in fitted.provenance:
        raise RuntimeError("The rod task did not confirm the fitted materials in the solver")
    if result["video_error"] is not None or result["steps"] != args.steps:
        raise RuntimeError("The hybrid rod task did not produce the complete render")
    print(json.dumps({"output": str(out), "success": result["success"]}), flush=True)


if __name__ == "__main__":
    main()
