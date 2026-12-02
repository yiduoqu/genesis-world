"""Build contact-only input from the synchronized Genesis load and landmark sensors."""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
from calibration_profile import load_profile
from prepare_data import checksum, farthest_indices, save_json, to_twin
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree


def fit_initial_mesh(vertices, tets, marker_ids, marker_weights, measured):
    """Warp the rest mesh with a smooth field fitted to the measured landmarks."""
    rest_markers = np.einsum("mnc,mn->mc", vertices[marker_ids], marker_weights)
    # Express the RBF sites in decimetres for a well scaled interpolation solve.
    warp = RBFInterpolator(10 * rest_markers, measured - rest_markers, smoothing=1e-3)
    initial = vertices + warp(10 * vertices)
    reconstructed = np.einsum("mnc,mn->mc", initial[marker_ids], marker_weights)
    residual = float(np.abs(reconstructed - measured).max())
    np.testing.assert_allclose(reconstructed, measured, atol=0.001, rtol=0)
    old_tets, new_tets = vertices[tets], initial[tets]
    jacobians = np.linalg.det(new_tets[:, 1:] - new_tets[:, :1]) / np.linalg.det(old_tets[:, 1:] - old_tets[:, :1])
    if not np.isfinite(jacobians).all() or jacobians.min() <= 0:
        raise ValueError("Reconstructed initial mesh contains inverted or invalid tetrahedra")
    return initial, float(jacobians.min()), residual


def read_mesh(path):
    tokens = path.read_text().split()

    def read(name, stride, dtype):
        offset = tokens.index(name) + 1
        count = int(tokens[offset])
        return np.array(tokens[offset + 1 : offset + 1 + count * stride], dtype=dtype).reshape(count, stride)[:, :-1]

    return read("Vertices", 4, float), read("Tetrahedra", 5, int) - 1


def export_clip(name, recordings, data_root, out, threshold, start_s):
    obs = recordings / name / "observations"
    source = data_root / name
    destination = out / name
    destination.mkdir(exist_ok=False)
    program = json.loads((obs / "recording.json").read_text())["program"]
    with (
        np.load(obs / "sensors.npz") as sensors,
        np.load(source / "source_measurements.npz") as measures,
    ):
        ticks = measures["source_ticks"]
        time = measures["time_s"]
        active = (time >= start_s) & (time < program["opening_start_s"])
        if active.sum() < 2:
            raise ValueError(f"No sustained pre-release window for {name}")
        first, last = ticks[active][[0, -1]]
        loads = sensors["pad_normal_load_n"][first : last + 1]
        if not (loads >= threshold).all():
            raise ValueError(f"A gripper loses contact in the selected window for {name}")
        selected = measures["marker_world_m"][active]
        np.savez_compressed(
            destination / "source_measurements.npz",
            time_s=time[active] - time[active][0],
            absolute_time_s=time[active],
            source_ticks=ticks[active],
            marker_world_m=selected,
            names=measures["names"],
            controller_world_m=measures["controller_world_m"][active],
            pad_normal_min_n=loads.min(),
        )
    mesh_path = obs / "geometry/final_mesh.mesh"
    vertices, tets = read_mesh(mesh_path)
    apparatus = json.loads((obs / "apparatus.json").read_text())
    vertices += apparatus["object_translation_m"]
    bindings = json.loads((obs / "landmarks.json").read_text())
    ids = np.array([marker["physics_vertices"] for marker in bindings])
    weights = np.array([marker["weights"] for marker in bindings])
    initial, min_j, residual = fit_initial_mesh(vertices, tets, ids, weights, selected[0])
    np.save(destination / "initial_vertices_world_m.npy", initial)
    with np.load(obs / "geometry/appearance/visual_to_physics.npz") as mesh_binding:
        surface_ids = np.unique(mesh_binding["surface_vertex_to_physics_vertex"])
    surface = initial[surface_ids]
    surface = surface[cKDTree(selected[0]).query(surface)[0] > 1e-4]
    with (source / "final_data.pkl").open("rb") as file:
        data = pickle.load(file)
    surface_count = len(data["surface_points"])
    for key in (
        "object_points",
        "object_colors",
        "object_visibilities",
        "object_motions_valid",
        "controller_points",
        "controller_points_dense",
    ):
        data[key] = data[key][active]
    data["surface_points"] = to_twin(surface[farthest_indices(surface, surface_count)])
    data["interior_points"] = to_twin(initial[np.setdiff1d(np.arange(len(initial)), surface_ids)])
    data["object_points"][0] = to_twin(np.einsum("mnc,mn->mc", initial[ids], weights))
    structure = np.concatenate((data["object_points"][0], data["surface_points"], data["interior_points"]))
    first_pad_points = data["controller_points"][0].reshape(loads[0].size, -1, 3)
    links = []
    anchor_separations = []
    for pad, points in enumerate(first_pad_points):
        distance, nearest = cKDTree(structure).query(points)
        order = np.argsort(distance, kind="stable")
        _, unique = np.unique(nearest[order], return_index=True)
        pick = order[np.sort(unique)[:2]]
        links.extend(pad * len(points) + pick)
        anchor_separations.extend(distance[pick].tolist())
    data["controller_points"] = data["controller_points"][:, links]
    with (destination / "final_data.pkl").open("wb") as file:
        pickle.dump(data, file, protocol=4)
    shutil.copyfile(source / "calibrate.pkl", destination / "calibrate.pkl")
    metadata = json.loads((source / "metadata.json").read_text())
    metadata.update(frame_num=len(selected), num_frames=len(selected))
    save_json(destination / "metadata.json", metadata)
    save_json(
        destination / "split.json",
        {
            "frame_len": len(selected),
            "train": [0, len(selected)],
            "test": [len(selected), len(selected)],
        },
    )
    receipt = {
        "clip": name,
        "frames": len(selected),
        "time_range_s": time[active][[0, -1]].tolist(),
        "minimum_pad_load_n": float(loads.min()),
        "threshold_n": threshold,
        "initial_geometry": "landmark-constrained reconstruction of Genesis rest mesh",
        "initial_min_tet_jacobian": min_j,
        "initial_max_landmark_component_error_m": residual,
        "anchor_separation_m": anchor_separations,
        "source_mesh_sha256": checksum(mesh_path),
        "source_sensor_sha256": checksum(obs / "sensors.npz"),
        "data_sha256": checksum(destination / "final_data.pkl"),
    }
    save_json(destination / "adapter_receipt.json", receipt)
    return data, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threshold-n", type=float, default=0.10)
    parser.add_argument("--start-s", type=float)
    args = parser.parse_args()
    profile = load_profile(args.profile)
    start_s = profile.grasp_start_s if args.start_s is None else args.start_s
    args.out.mkdir(parents=True, exist_ok=False)
    datasets, receipts = zip(
        *(
            export_clip(
                name,
                args.recordings,
                args.prepared,
                args.out,
                args.threshold_n,
                start_s,
            )
            for name in profile.clips
        )
    )
    merged = dict(datasets[0])
    for data in datasets[1:]:
        for key in ("surface_points", "interior_points"):
            np.testing.assert_array_equal(data[key], merged[key])
        np.testing.assert_array_equal(data["object_points"][0], merged["object_points"][0])
        np.testing.assert_allclose(
            data["controller_points"][0],
            merged["controller_points"][0],
            atol=2e-7,
            rtol=0,
        )
    for key in (
        "object_points",
        "object_colors",
        "object_visibilities",
        "object_motions_valid",
        "controller_points",
        "controller_points_dense",
    ):
        merged[key] = np.concatenate([data[key] for data in datasets])
    starts = np.cumsum([0] + [len(data["object_points"]) for data in datasets[:-1]]).tolist()
    merged["episode_starts"] = starts
    merged["object_motions_valid"][np.array(starts[1:], dtype=int) - 1] = False
    out = args.out / "all_training"
    out.mkdir()
    with (out / "final_data.pkl").open("wb") as file:
        pickle.dump(merged, file, protocol=4)
    manifest = {
        "clips": receipts,
        "episode_starts": starts,
        "total_frames": len(merged["object_points"]),
    }
    save_json(args.out / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
