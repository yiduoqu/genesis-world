"""Write part-wise parameters through the normal Newton representation formats."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def part_volumes(source):
    from representations.hybrid_hetero import load_labelled_tets

    vertices, tets, labels, _, _ = load_labelled_tets(source / "final_mesh.mesh", source / "heterogeneous_params.npz")
    corners = vertices[tets]
    volume = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6
    return {int(p): float(volume[labels == p].sum()) for p in np.unique(labels)}


def write_hybrid(seed, destination, parameters, scalar_part):
    if scalar_part not in parameters:
        raise ValueError("The hybrid profile must select a parameter label for its scalar runtime settings")
    shutil.copytree(seed, destination)
    with np.load(seed / "heterogeneous_params.npz") as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    materials = json.loads((seed / "inferred_params.json").read_text())
    for prediction in materials["predictions"]:
        label = int(prediction["part_index"])
        row = parameters[str(label)]
        selected = arrays["tet_part_labels"] == label
        arrays["tet_E_nu"][selected, 0] = row["young_pa"]
        arrays["tet_density"][selected] = row["density_kg_m3"]
        prediction["youngs_modulus_pa"] = row["young_pa"]
        prediction["density_kg_m3"] = row["density_kg_m3"]
    np.savez_compressed(destination / "heterogeneous_params.npz", **arrays)
    save_json(destination / "inferred_params.json", materials)
    meta = json.loads((seed / "model.json").read_text())
    meta.update(value=parameters[scalar_part]["young_pa"], damping_pa_s=parameters[scalar_part]["damping_pa_s"])
    meta["scalar_part"] = scalar_part
    volumes = part_volumes(destination)
    masses = [volumes[p] * parameters[str(p)]["density_kg_m3"] for p in sorted(volumes)]
    meta.update(
        total_mass_kg=sum(masses),
        region_mass_kg=masses,
        normalized_density_kg_m3=[parameters[str(p)]["density_kg_m3"] for p in sorted(volumes)],
        vlm_parameters=parameters,
    )
    save_json(destination / "model.json", meta)
    provenance = destination / "SOURCE.md"
    if provenance.exists():
        text = provenance.read_text()
        text = re.sub(
            r"- `([^`]+)`: `([0-9a-f]{64})`",
            lambda match: f"- `{match[1]}`: `{digest(destination / match[1])}`",
            text,
        )
        provenance.write_text(text)
    return {"parts_mass_kg": dict(zip(map(str, sorted(volumes)), masses)), "total_mass_kg": sum(masses)}


def write_springs(seed, destination, parameters):
    from representations.mass_spring import model_io
    from representations.mass_spring.config import SolverConfig

    model = model_io.load(seed / "mass_spring.json")
    model.meta = copy.deepcopy(model.meta)
    model.mass = model.mass.copy()
    for label in np.unique(model.label):
        selected = model.label == label
        # Fixed within-part weights preserve the seed's particle quadrature.
        weights = model.mass[selected] / model.mass[selected].sum()
        model.mass[selected] = parameters[str(label)]["mass_kg"] * weights
    i, j = model.springs.T
    scale = np.array([parameters[str(p)]["stiffness_scale"] for p in model.label])
    damping = np.array([parameters[str(p)]["damping_scale"] for p in model.label])
    requested = model.stiffness * (2 * scale[i] * scale[j] / (scale[i] + scale[j]))
    requested_damping = model.damping * np.sqrt(damping[i] * damping[j])
    degree = np.bincount(model.springs.ravel(), minlength=len(model.positions))
    maximum_degree = np.maximum(degree[i], degree[j])
    minimum_mass = np.minimum(model.mass[i], model.mass[j])
    config = SolverConfig()
    cap = 0.4 * minimum_mass / (config.dt**2 * maximum_degree)
    damping_cap = 0.5 * minimum_mass / (config.dt * maximum_degree)
    model.stiffness = np.minimum(requested, cap)
    model.damping = np.minimum(requested_damping, damping_cap)
    model.meta["solver"] = config.to_dict() | {"dt_inner_s": config.dt}
    masses = {}
    for part in model.meta["parts"]:
        label = int(part["label"])
        part["mass_kg"] = float(model.mass[model.label == label].sum())
        masses[str(label)] = part["mass_kg"]
    model.meta.update(total_mass_kg=float(model.mass.sum()), vlm_parameters=parameters)
    destination.mkdir(parents=True)
    model_io.save(destination / "mass_spring.json", model)
    return {
        "parts_mass_kg": masses,
        "total_mass_kg": float(model.mass.sum()),
        "stiffness_capped_fraction": float(np.mean(requested > cap)),
        "requested_stiffness_range_n_m": [float(requested.min()), float(requested.max())],
        "realized_stiffness_range_n_m": [float(model.stiffness.min()), float(model.stiffness.max())],
        "damping_capped_fraction": float(np.mean(requested_damping > damping_cap)),
    }


def write_mpm(seed, destination, parameters):
    from dataclasses import replace

    from representations.mpm import loader

    model = loader.load(seed / "mpm.json")
    fields = {key: np.array(getattr(model, key), copy=True) for key in ("density", "young_modulus", "damping")}
    meta = copy.deepcopy(model.meta)
    masses = {}
    for part in meta["parts"]:
        label = int(part["label"])
        rows = model.label == label
        row = parameters[str(label)]
        fields["density"][rows] = row["density_kg_m3"]
        fields["young_modulus"][rows] = row["young_pa"]
        fields["damping"][rows] = row["damping_s"]
        volume = float(model.volume[rows].sum())
        mass = volume * row["density_kg_m3"]
        masses[str(label)] = mass
        part.update(
            mass_kg=mass,
            volume_m3=volume,
            young_modulus=row["young_pa"],
            density_kg_m3=row["density_kg_m3"],
            damping_s=row["damping_s"],
        )
    total = sum(masses.values())
    volume = float(model.volume.sum())
    meta.update(total_mass_kg=total, total_volume_m3=volume, density=total / volume)
    meta["convert"]["damping"] = max(row["damping_s"] for row in parameters.values())
    meta["vlm_parameters"] = parameters
    loader.write(destination, replace(model, **fields, meta=meta))
    return {"parts_mass_kg": masses, "total_mass_kg": total}


def write_asset(representation, seed, destination, parameters, options):
    seed, destination = map(Path, (seed, destination))
    if destination.exists():
        raise FileExistsError(destination)
    writers = {
        "hybrid": lambda: write_hybrid(seed, destination, parameters, **options),
        "phystwin": lambda: write_springs(seed, destination, parameters, **options),
        "empm": lambda: write_mpm(seed, destination, parameters, **options),
    }
    receipt = writers[representation]()
    save_json(destination / "parameters.json", parameters)
    save_json(destination / "realized_parameters.json", receipt)
    return receipt
