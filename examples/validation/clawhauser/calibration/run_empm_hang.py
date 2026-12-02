"""Run the established Clawhauser-on-rod task with the selected EMPM plush parameters."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from representations.mpm import loader, model_path
from representations.mpm.tasks import clawhauser_on_rod as task
from robosimstudio_materials.mpm.spec import NEWTON_MPM_STRESS_SCALE

# The homogeneous fit sets the tail and the body. The loop and clasp keep the task model's
# values, as the housing and the plug do in the USB hub task.
PLUSH = (0, 1)


def with_plush_material(model, young_pa, poisson):
    plush = np.isin(model.label, PLUSH)
    if not plush.any() or plush.all():
        raise ValueError("The rod task model must have a loop material separate from the plush")
    return replace(
        model,
        young_modulus=np.where(plush, young_pa, model.young_modulus),
        poisson_ratio=np.where(plush, poisson, model.poisson_ratio),
        meta={
            **model.meta,
            "parts": [
                dict(part, young_modulus=young_pa, poisson_ratio=poisson) if part["label"] in PLUSH else part
                for part in model.meta["parts"]
            ],
        },
    )


def verify_live_material(sim, body, material):
    expected_young = material.young_modulus * NEWTON_MPM_STRESS_SCALE
    expected_poisson = material.poisson_ratio
    np.testing.assert_allclose(sim.model.mpm.young_modulus.numpy()[body.particles], expected_young, rtol=1e-6)
    np.testing.assert_allclose(sim.model.mpm.poisson_ratio.numpy()[body.particles], expected_poisson, rtol=1e-6)
    solver = sim.pipeline.program.solver_for(body.name)
    native = solver._mpm_model.material_parameters
    np.testing.assert_allclose(native.young_modulus.numpy(), expected_young, rtol=1e-6)
    np.testing.assert_allclose(native.poisson_ratio.numpy(), expected_poisson, rtol=1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--duration", type=float, default=task.DURATION, help="Simulated seconds including all task phases by default"
    )
    args = parser.parse_args()
    frames = round(args.duration * 60)
    if frames < 1:
        parser.error("Duration must cover at least one control frame")

    source_fit = args.fit.read_bytes()
    receipt = json.loads(source_fit)
    if receipt["status"] != "complete" or receipt["method"] != "offline_adamw":
        raise ValueError("The rod task needs the completed offline EMPM fit")
    best = receipt["winner"]
    young_pa, poisson = best["young_pa"], best["poisson_ratio"]
    if not (np.isfinite(young_pa) and young_pa > 0 and 0 < poisson < 0.5):
        raise ValueError("The fitted material is out of bounds")

    original_path = model_path(task.NAME)
    original = loader.load(original_path)
    result_dir = args.out.resolve()
    result_dir.mkdir(parents=True, exist_ok=False)
    material_path = loader.write(result_dir / "asset", with_plush_material(original, young_pa, poisson))
    material = loader.load(material_path)
    plush = np.isin(material.label, PLUSH)
    np.testing.assert_allclose(material.young_modulus[plush], young_pa)
    np.testing.assert_allclose(material.poisson_ratio[plush], poisson)
    np.testing.assert_array_equal(material.young_modulus[~plush], original.young_modulus[~plush])
    np.testing.assert_array_equal(material.poisson_ratio[~plush], original.poisson_ratio[~plush])
    np.testing.assert_array_equal(material.mass, original.mass)

    audit = {
        "fit_receipt": str(args.fit.resolve()),
        "fit_receipt_sha256": hashlib.sha256(source_fit).hexdigest(),
        "empm_revision": receipt["empm_revision"],
        "selected_iteration": receipt["selected_iteration"],
        "task_solver": "Newton SolverImplicitMPM",
        "task_base_model": str(original_path),
        "plush_labels": list(PLUSH),
        "plush_particles": int(plush.sum()),
        "young_pa": young_pa,
        "poisson_ratio": poisson,
    }
    audit_path = result_dir / "material_provenance.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    original_watch = task.Watch

    def checked_watch(sim, body, residuals):
        verify_live_material(sim, body, material)
        audit["verified_in_live_solver"] = True
        audit["native_stress_scale"] = NEWTON_MPM_STRESS_SCALE
        audit_path.write_text(json.dumps(audit, indent=2) + "\n")
        return original_watch(sim, body, residuals)

    # The solver settings of the planner's MPM rod tasks. The jaw force is the task's own cap.
    args = [
        str(Path(task.__file__).name),
        "--name",
        str(material_path.parent),
        "--out",
        str(result_dir),
        "--duration",
        str(args.duration),
        "--steps-per-frame",
        "16",
        "--max-iterations",
        "250",
        "--strain-basis",
        "P1d",
        "--collider-basis",
        "Q1",
        "--rod-margin",
        "-0.0025",
        "--grid-cap",
        "1024",
    ]
    with patch.object(task, "Watch", checked_watch), patch.object(sys, "argv", args):
        task.main()
    if "verified_in_live_solver" not in audit:
        raise RuntimeError("The rod task did not confirm the fitted material in the solver")
    result = json.loads((result_dir / "result.json").read_text())
    with np.load(result_dir / "trajectory.npz") as track:
        if (
            result["nan"]
            or result["frames"] != frames
            or not all(np.isfinite(track[key]).all() for key in track.files if track[key].dtype.kind in "fc")
        ):
            raise RuntimeError("The rod task produced an incomplete or nonfinite simulation")
    subprocess.run(
        ["ffmpeg", "-xerror", "-v", "error", "-i", str(result_dir / "overview.mp4"), "-f", "null", "-"],
        check=True,
    )
    print(json.dumps({"output": str(result_dir), "success": result["success"]}), flush=True)


if __name__ == "__main__":
    main()
