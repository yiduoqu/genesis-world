"""Export the Clawhauser hybrid replay model from shared geometry, measured mass and generic material priors."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
# The calibration modules of the USB hub handoff. This directory replaces only the object-specific ones.
HUB = Path(os.environ.get("USB_HUB_CALIBRATION", HERE.parent / "usb-hub-calibration"))


def hub_module(name):
    """One of the USB hub handoff's modules, loaded under its own name so that it cannot shadow this directory's."""
    key = f"usb_hub_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, HUB / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


_hub = hub_module("replay_model")
NEWTON_BASE = _hub.NEWTON_BASE
NEWTON_HOOK_REVISION = _hub.NEWTON_HOOK_REVISION
PLANNING_REVISION = _hub.PLANNING_REVISION
# The step schedule of the planner's Clawhauser rod task (`clawhauser_on_rod`), which runs the fitted model.
SOLVER_PRESETS = {"hybrid": {**_hub.SOLVER_PRESETS["hybrid"], "physics_substeps": 20, "iterations": 160}}
PAD_CONTACT = _hub.PAD_CONTACT
SOFT_RADIUS = _hub.SOFT_RADIUS
read_json, write_json, read_geometry = _hub.read_json, _hub.write_json, _hub.read_geometry

NAMES = ["tail", "body", "loop_and_clasp"]
COLORS = [[141, 211, 199], [255, 255, 179], [190, 186, 218]]
# Class densities for stuffed plush and a plastic loop. Only their ratio matters, because the
# export rescales them together to the measured mass.
DENSITY_PRIOR = np.array([250.0, 250.0, 1050.0])
POISSON = np.array([0.40, 0.40, 0.32])
# The loop and clasp are one dynamic body. Its residual skin uses the hub's generic plastic stiffness.
RIGID_GROUPS = [[2]]
HARD_SKIN_PA = 1.0e8


def prepare(asset_root: Path, obs: Path, model: str, value: float, out: Path):
    """Export the exact model parameters and rest topology used subsequently by replay."""
    if model != "hybrid":
        raise ValueError("Only the hybrid Clawhauser model is exported here")
    if value <= 0 or not np.isfinite(value):
        raise ValueError("Stiffness must be positive and finite")
    out.mkdir(parents=True, exist_ok=True)
    geometry = obs / "geometry"
    mesh = geometry / "final_mesh.mesh"
    x, tet = read_geometry(mesh)
    with np.load(geometry / "rest.npz") as archive:
        label = archive["tet_part_labels"].astype(int)
    if np.unique(label).tolist() != list(range(len(NAMES))) or len(label) != len(tet):
        raise ValueError("Inconsistent tet labels")
    volume = np.abs(np.linalg.det(x[tet[:, 1:]] - x[tet[:, :1]])) / 6
    part_volume = np.bincount(label, weights=volume)
    observed_mass = read_json(obs / "apparatus.json")["mass_kg"]
    density = DENSITY_PRIOR * observed_mass / (DENSITY_PRIOR @ part_volume)
    part_mass = density * part_volume
    com = np.average(x[tet].mean(1), weights=volume * density[label], axis=0)
    # The fitted scalar is the modulus shared by the two plush parts.
    young = np.array([value, value, HARD_SKIN_PA])
    np.savez(
        out / "heterogeneous_params.npz",
        tet_part_labels=label,
        tet_E_nu=np.column_stack((young[label], POISSON[label])),
        tet_density=density[label],
    )
    write_json(
        out / "inferred_params.json",
        {
            "predictions": [
                {
                    "part_index": i,
                    "part_name": name,
                    "part_color_rgb": COLORS[i],
                    "youngs_modulus_pa": young[i],
                    "poisson_ratio": POISSON[i],
                    "density_kg_m3": density[i],
                }
                for i, name in enumerate(NAMES)
            ]
        },
    )
    shutil.copyfile(mesh, out / "final_mesh.mesh")
    shutil.copytree(geometry / "appearance", out / "appearance", dirs_exist_ok=True)
    receipt = {
        "model": model,
        "format_version": 3,
        "planning_revision": PLANNING_REVISION,
        "newton_base_revision": NEWTON_BASE,
        "newton_revision": NEWTON_HOOK_REVISION,
        "solver": SOLVER_PRESETS[model],
        "replay_contact": "surface",
        "value": value,
        "parameter": "plush_E_pa",
        "part_names": NAMES,
        "nominal_density_kg_m3": DENSITY_PRIOR.tolist(),
        "total_mass_kg": float(observed_mass),
        "normalized_density_kg_m3": density.tolist(),
        "region_mass_kg": part_mass.tolist(),
        "volume_center_of_mass_m": com.tolist(),
        "center_of_mass_m": com.tolist(),
        "source_mesh_sha256": hashlib.sha256(mesh.read_bytes()).hexdigest(),
        "shared_pad_contact": PAD_CONTACT,
        "visual_mesh": "appearance/visual_mesh.glb",
        "groups": RIGID_GROUPS,
        "poisson_ratio": POISSON.tolist(),
        # The remaining values are those of the USB hub export.
        "damping_pa_s": 1500.0,
        "attach_stiffness_n_m": 10000.0,
        "attach_damping_n_s_m": 100.0,
        "hard_skin_stiffness_fraction": 0.001,
        "particle_radius_m": SOFT_RADIUS,
    }
    write_json(out / "model.json", receipt)
    return receipt
