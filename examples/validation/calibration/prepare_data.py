"""Adapt selected Genesis recordings to PhysTwin/EMPM tracked-point data.

Uses measured simulation landmarks, not predictions from a fitted model. No
depth maps or dense moving surfaces are inferred from the sparse landmarks.
The exact rest mesh supplies the additional untracked geometry prior.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import trimesh
from calibration_profile import load_profile
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

WORLD_TO_TWIN = np.diag([1.0, 1.0, -1.0, 1.0])


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def farthest_indices(points, count):
    count = min(count, len(points))
    selected = np.empty(count, dtype=np.int64)
    distance = np.full(len(points), np.inf)
    index = 0
    for i in range(count):
        selected[i] = index
        distance = np.minimum(distance, np.sum((points - points[index]) ** 2, axis=1))
        distance[selected[: i + 1]] = -1
        index = int(np.argmax(distance))
    return selected


def to_twin(points):
    return (points * [1, 1, -1]).astype(np.float32)


def controller_tracks(obs, sensors, ticks, points_per_pad):
    apparatus = json.loads((obs / "apparatus.json").read_text())
    tracks, local_samples = [], []
    for arm in range(sensors["pad_link_position_m"].shape[1]):
        for finger, cad in enumerate(apparatus["pad_collision_cad"]):
            path = obs / cad["file"]
            if checksum(path) != cad["sha256"]:
                raise ValueError(f"Gripper hash mismatch: {path}")
            mesh = trimesh.load(path, force="mesh", process=False)
            samples, _ = trimesh.sample.sample_surface(mesh, 12000, seed=42 + finger)
            samples *= cad["scale"]
            samples = Rotation.from_euler("xyz", cad["mesh_origin_rpy_rad"]).apply(samples)
            samples += cad["mesh_origin_xyz_m"]
            samples = samples[farthest_indices(samples, points_per_pad)]
            q = sensors["pad_link_quat_wxyz"][ticks, arm, finger]
            rotations = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
            world = np.einsum("tij,nj->tni", rotations, samples)
            world += sensors["pad_link_position_m"][ticks, arm, finger, None, :]
            tracks.append(world)
            local_samples.append(samples)
    return np.concatenate(tracks, axis=1), np.stack(local_samples)


def prepare_clip(recordings, out, name, surface_count, points_per_pad, profile):
    obs = recordings / name / "observations"
    out.mkdir(parents=True, exist_ok=False)
    sensors = np.load(obs / "sensors.npz")
    image_tracks = np.load(obs / "image_tracks.npz")
    ticks = image_tracks["tick"]
    times = sensors["time_s"][ticks]
    np.testing.assert_allclose(times, image_tracks["time_s"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(np.diff(times), 1 / profile.frame_hz, atol=1e-10, rtol=0)
    markers = sensors["marker_world_m"][ticks]
    if not np.isfinite(markers).all():
        raise ValueError("Simulation landmarks contain nonfinite measurements")
    rest = np.load(obs / "geometry/rest.npz")["observed_world_vertices_m"]
    binding = np.load(obs / "geometry/appearance/visual_to_physics.npz")
    surface_ids = np.unique(binding["surface_vertex_to_physics_vertex"])
    interior_ids = np.setdiff1d(np.arange(len(rest)), surface_ids)
    surface = rest[surface_ids]
    # Avoid duplicate nodes at the tracked landmarks, which are inserted first.
    surface = surface[cKDTree(markers[0]).query(surface)[0] > 1e-4]
    surface = surface[farthest_indices(surface, surface_count)]
    controllers, local_samples = controller_tracks(obs, sensors, ticks, points_per_pad)
    colors = np.broadcast_to([0.2, 0.7, 0.3], markers.shape).astype(np.float32).copy()
    data = {
        "object_points": to_twin(markers),
        "object_colors": colors,
        # These are simulation sensors, valid even when a camera is occluded.
        "object_visibilities": np.ones(markers.shape[:2], dtype=bool),
        "object_motions_valid": np.ones(markers.shape[:2], dtype=bool),
        "controller_points": to_twin(controllers),
        "controller_points_dense": to_twin(controllers),
        "surface_points": to_twin(surface),
        "interior_points": to_twin(rest[interior_ids]),
        "episode_starts": [0],
    }
    with (out / "final_data.pkl").open("wb") as file:
        pickle.dump(data, file, protocol=4)
    cameras = json.loads((obs / "cameras.json").read_text())
    views = [cameras[name] for name in profile.cameras]
    c2ws = [WORLD_TO_TWIN @ np.linalg.inv(v["world_to_camera_cv"]) for v in views]
    with (out / "calibrate.pkl").open("wb") as file:
        pickle.dump(c2ws, file, protocol=4)
    save_json(
        out / "metadata.json",
        {
            "fps": profile.frame_hz,
            "frame_num": len(times),
            "num_frames": len(times),
            "camera_count": len(views),
            "WH": views[0]["image_size"],
            "intrinsics": [v["K"] for v in views],
            "world_to_pipeline": WORLD_TO_TWIN.tolist(),
            "observation_source": "Genesis recorded 3D landmark sensors",
            "dense_motion_available": False,
            "depth_available": False,
        },
    )
    save_json(
        out / "split.json",
        {
            "frame_len": len(times),
            "train": [0, len(times)],
            "test": [len(times), len(times)],
        },
    )
    np.savez_compressed(
        out / "source_measurements.npz",
        time_s=times,
        marker_world_m=markers,
        camera_visible=np.logical_or.reduce([image_tracks[f"{camera}_visible"] for camera in profile.cameras]),
        controller_world_m=controllers,
        controller_local_m=local_samples,
        names=image_tracks["names"],
        source_ticks=ticks,
    )
    sources = [
        obs / n
        for n in (
            "sensors.npz",
            "image_tracks.npz",
            "cameras.json",
            "apparatus.json",
            "geometry/rest.npz",
            "geometry/appearance/visual_to_physics.npz",
        )
    ]
    receipt = {
        "clip": name,
        "frames": len(times),
        "duration_s": float(times[-1]),
        "tracked_points": len(markers[0]),
        "surface_prior_points": len(surface),
        "interior_prior_points": len(interior_ids),
        "controller_points": controllers.shape[1],
        "source_sha256": {str(p.relative_to(obs)): checksum(p) for p in sources},
        "data_sha256": checksum(out / "final_data.pkl"),
    }
    save_json(out / "adapter_receipt.json", receipt)
    return data, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--surface-points", type=int, default=512)
    parser.add_argument("--points-per-pad", type=int, default=256)
    args = parser.parse_args()
    profile = load_profile(args.profile)
    if args.surface_points < 1 or args.points_per_pad < 2:
        raise ValueError("Invalid sampling count")
    args.out.mkdir(parents=True, exist_ok=True)
    datasets, receipts = [], []
    for name in profile.clips:
        data, receipt = prepare_clip(
            args.recordings,
            args.out / name,
            name,
            args.surface_points,
            args.points_per_pad,
            profile,
        )
        datasets.append(data)
        receipts.append(receipt)
        print(json.dumps(receipt), flush=True)
    # PhysTwin resets at episode boundaries; EMPM replays each clip separately.
    merged = dict(datasets[0])
    for key in ("surface_points", "interior_points"):
        for data in datasets[1:]:
            np.testing.assert_array_equal(data[key], datasets[0][key])
    for data in datasets[1:]:
        np.testing.assert_array_equal(data["object_points"][0], datasets[0]["object_points"][0])
    for key in (
        "object_points",
        "object_colors",
        "object_visibilities",
        "object_motions_valid",
        "controller_points",
        "controller_points_dense",
    ):
        merged[key] = np.concatenate([data[key] for data in datasets])
    starts = np.cumsum([0] + [len(d["object_points"]) for d in datasets[:-1]]).tolist()
    merged["episode_starts"] = starts
    merged["object_motions_valid"][np.array(starts[1:], dtype=int) - 1] = False
    joined = args.out / "all_training"
    joined.mkdir(exist_ok=False)
    with (joined / "final_data.pkl").open("wb") as file:
        pickle.dump(merged, file, protocol=4)
    save_json(
        args.out / "manifest.json",
        {
            "clips": receipts,
            "episode_starts": starts,
            "total_frames": len(merged["object_points"]),
            "heldout_used": False,
        },
    )


if __name__ == "__main__":
    main()
