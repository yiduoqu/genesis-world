"""Surface instruments shared by the three fits. Solver state stays in the evaluator directory."""

import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

RESOLUTION = {
    "position_m": 0.001,
    "housing_width_m": 0.0001,
    "normal_load_n": 0.05,
    "image_px": 1,
    "time_s": 1 / 60,
    "joint_rad": 0.0001,
    "aperture_m": 0.0001,
}


def rounded(x, quantum):
    return np.rint(x / quantum) * quantum


def landmarks(asset):
    binding = np.load(asset / "appearance/visual_to_physics.npz")
    triangles = binding["visual_rest_vertices_m"][binding["visual_faces"]].astype(float)
    ids = binding["physics_vertex_indices"][binding["visual_faces"]]
    part_ids = binding["boundary_face_part_ids"]
    specs = [
        ("width_minus", 0, [0, -0.0175, 0]),
        ("width_plus", 0, [0, 0.0175, 0]),
        ("housing_left", 0, [-0.035, -0.01, 0.0075]),
        ("housing_right", 0, [0.035, -0.01, 0.0075]),
        ("housing_back", 0, [0, 0.012, 0.0075]),
        ("root", 1, [0.052, -0.002, 0.002]),
    ]
    for x in [0.08, 0.12, 0.17, 0.22, 0.27, 0.295, 0.32, 0.36, 0.39]:
        specs.append((f"jacket_{round(1000 * x):03d}", 1, [x, -0.0016, 0.0016]))
    specs.extend([("collar", 2, [0.415, -0.003, 0.005]), ("plug", 3, [0.44, -0.003, 0.003])])
    result = []
    for name, part, point in specs:
        selected = np.where(part_ids == part)[0]
        tri = triangles[selected]
        nearest = trimesh.triangles.closest_point(tri, np.broadcast_to(point, (len(tri), 3)))
        k = np.argmin(np.linalg.norm(nearest - point, axis=1))
        weights = trimesh.triangles.points_to_barycentric(tri[k : k + 1], nearest[k : k + 1])[0]
        result.append(
            {
                "name": name,
                "part_id": part,
                "surface_face": int(selected[k]),
                "physics_vertices": ids[selected[k]].tolist(),
                "weights": weights.tolist(),
            }
        )
    return result


def points(vertices, definitions):
    ids = np.array([d["physics_vertices"] for d in definitions])
    weights = np.array([d["weights"] for d in definitions])
    return np.einsum("...mjc,mj->...mc", vertices[..., ids, :], weights)


def housing_frame(markers):
    # Axes and origin defined by the three top housing marks.
    left, right, back = np.moveaxis(markers[..., 2:5, :], -2, 0)
    origin = (left + right) / 2

    def unit(a):
        return a / np.linalg.norm(a, axis=-1, keepdims=True)

    ex = unit(right - left)
    ez = unit(np.cross(ex, back - origin))
    ey = np.cross(ez, ex)
    return origin, np.stack((ex, ey, ez), axis=-1)


def signals(vertices, definitions):
    xyz = points(vertices, definitions)
    width = np.linalg.norm(xyz[..., 0, :] - xyz[..., 1, :], axis=-1)
    origin, axes = housing_frame(xyz)
    relative = np.einsum("...mj,...jk->...mk", xyz - origin[..., None, :], axes)
    return xyz, width, relative


def export(run, asset):
    ev, obs = run / "evaluator", run / "observations"
    cfg = json.loads((ev / "workcell.json").read_text())
    info = json.loads((ev / "run.json").read_text())
    frames = np.load(ev / "vertices_m.npy", mmap_mode="r")
    s = np.load(ev / "samples.npz")
    assert len(frames) == len(s["t"]) == json.loads((ev / "completed.json").read_text())["completed"] + 1
    definitions = landmarks(asset)
    xyz, width, relative = signals(frames, definitions)
    program_path = ev / "program.json"
    if program_path.exists():
        program = json.loads(program_path.read_text())
    else:
        program = dict(json.loads(Path(__file__).with_name("programs.json").read_text())["reference"], name="reference")
    command_sha = hashlib.sha256((obs / "commands.npz").read_bytes()).hexdigest()
    designation = {
        "program": program,
        "acquisition_commit": info["git_commit"],
        "command_archive_sha256": command_sha,
        "control_samples": len(s["t"]),
        "duration_s": float(s["t"][-1]),
        "command_columns": "six revolute rad, two prismatic m",
        "waypoint_columns": ["time_s", "lateral_y_m", "height_above_approach_tcp_m", "total_jaw_reference_m"],
        "waypoint_null": "continue the jacket pinch reference",
    }
    (obs / "recording.json").write_text(json.dumps(designation, indent=2) + "\n")
    (obs / "landmarks.json").write_text(json.dumps(definitions, indent=2))
    geom = obs / "geometry"
    geom.mkdir(exist_ok=True)
    shutil.copy2(asset / "final_mesh.mesh", geom)
    shutil.copytree(asset / "appearance", geom / "appearance", dirs_exist_ok=True)
    calibration = json.loads((ev / "geometry.json").read_text())
    scene = {
        k: cfg[k]
        for k in (
            "table_size_m",
            "table_center_m",
            "base_positions_m",
            "base_yaw_deg",
            "arm_kp",
            "arm_kv",
            "arm_effort_limit_nm",
            "finger_kp",
            "finger_kv",
            "finger_force_limits_n",
            "cameras",
            "image_size",
            "control_hz",
            "object_translation_m",
        )
    }
    gripper = geom / "gripper"
    gripper.mkdir(exist_ok=True)
    urdf = ET.parse(ev / "play_g2.pads.urdf")
    pad_cad = []
    for link in ("g2_left_link", "g2_right_link"):
        coll = urdf.find(f"./link[@name='{link}']/collision")
        mesh = coll.find("geometry/mesh")
        origin = coll.find("origin")
        source = Path(mesh.get("filename"))
        target = gripper / source.name
        shutil.copy2(source, target)
        pad_cad.append(
            {
                "link": link,
                "file": target.relative_to(obs).as_posix(),
                "scale": np.fromstring(mesh.get("scale", "1 1 1"), sep=" ").tolist(),
                "mesh_origin_xyz_m": np.fromstring(origin.get("xyz"), sep=" ").tolist(),
                "mesh_origin_rpy_rad": np.fromstring(origin.get("rpy"), sep=" ").tolist(),
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            }
        )
    scene["pad_collision_cad"] = pad_cad
    scene["pad_pose_convention"] = (
        "Measured G2 link origin in world; apply mesh scale, then URDF mesh origin, then the measured link transform."
    )
    scene["robot_source_repository"] = "https://github.com/ericchen321/HAG4R-MPC"
    scene["robot_source_urdf"] = "assets/robots/play_g2/urdf/play_g2.genesis.urdf"
    np.savez(
        geom / "rest.npz",
        observed_world_vertices_m=rounded(frames[0], RESOLUTION["position_m"]),
        tet_part_labels=np.load(asset / "heterogeneous_params.npz")["tet_part_labels"],
    )
    scene.update(
        {
            "mass_kg": calibration["mass_kg"],
            "world_frame": "right-handed metres, Z up, gravity [0,0,-9.81] m/s^2",
            "joint_order": [
                "joint1",
                "joint2",
                "joint3",
                "joint4",
                "joint5",
                "joint6",
                "g2_left_joint",
                "g2_right_joint",
            ],
            "role_order": ["housing", "cable"],
            "pad_order": ["left", "right"],
            "part_order": ["housing", "jacket_and_root", "distal_collar", "plug"],
            "dimensions_m": np.ptp(frames[0], axis=0).tolist(),
            "starting_rotation_wxyz": [1, 0, 0, 0],
            "resolution": RESOLUTION,
            "command_timing": "commands[k] is held on [k/60,(k+1)/60); sensor sample k+1 ends that interval",
            "video_timing": "Frame f displays control sample 2*f, time f/30 seconds; both videos share their first frame at initialization",
            "jaw_units": "two prismatic displacements in m; measured aperture is their sum",
            "pad_loads": "single-pad sum of native normal impulses over all physical substeps divided by the control interval; newtons",
            "mocap": "quantized synthetic surface-marker instruments; the video tracks have per-camera depth-tested visibility",
            "surface_marker_coordinates": "housing frame origin midway between housing_left and housing_right; +X from left to right, +Y toward housing_back",
            "wrist_link": "end_link",
            "quaternion_order": "wxyz",
            "robot_source_commit": "3624989aea2925f26166c33f1d09b109ed63aa80",
            "asset_source_commit": "737cb81a10f62d317c066b223e3385bc875b7569",
        }
    )
    (obs / "apparatus.json").write_text(json.dumps(scene, indent=2))
    wrist = np.stack([s["links"][:, i, info["link_names"][i].index("end_link")] for i in range(2)], axis=1)
    pads = np.stack(
        [
            s["links"][:, i, [names.index("g2_left_link"), names.index("g2_right_link")]]
            for i, names in enumerate(info["link_names"])
        ],
        axis=1,
    )
    # MOCAP tracks are a separate synthetic instrument from the cameras.
    resolution = RESOLUTION["position_m"]
    np.savez_compressed(
        obs / "sensors.npz",
        time_s=s["t"],
        joint_position=rounded(s["q"], 0.0001),
        joint_velocity=s["qd"],
        wrist_position_m=rounded(wrist[:, :, :3], 0.0001),
        pad_link_position_m=rounded(pads[..., :3], 0.0001),
        pad_link_quat_wxyz=pads[..., 3:],
        wrist_quat_wxyz=wrist[:, :, 3:],
        aperture_m=rounded(s["q"][:, :, 6:].sum(-1), 0.0001),
        pad_normal_load_n=rounded(s["loads"].sum(-1), RESOLUTION["normal_load_n"]),
        housing_width_m=rounded(width, RESOLUTION["housing_width_m"]),
        marker_world_m=rounded(xyz, resolution),
        marker_housing_m=rounded(relative, resolution),
        plug_displacement_housing_m=rounded(relative[:, -1] - relative[0, -1], resolution),
    )
