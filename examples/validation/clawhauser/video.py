"""Render the toy's bound appearance and the measured AIRBOT configurations with two calibrated Genesis RGB-D cameras."""

import argparse
import json
from pathlib import Path

import arm as robot
import imageio_ffmpeg
import numpy as np
import torch
import trimesh
from geometry import read_medit
from observations import landmarks, points
from PIL import Image
from record import ASSET, HERE, ROLES

import genesis as gs

GRIPPER_LINKS = ("g2_base_link", "g2_left_link", "g2_right_link")
GRIPPER_COLORS = ((0.86, 0.51, 0.12, 1.0), (0.14, 0.46, 0.69, 1.0))


def host(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def visual_binding(asset, mesh):
    """The textured surface mesh and, for each of its vertices, the physics vertex it follows."""
    visual = trimesh.load(str(asset / "appearance/visual_mesh.glb"), force="mesh", process=False)
    with np.load(asset / "appearance/visual_to_physics.npz", allow_pickle=False) as arrays:
        binding = arrays["physics_vertex_indices"]
        np.testing.assert_array_equal(np.asarray(visual.faces), arrays["visual_faces"])
    np.testing.assert_allclose(visual.vertices, mesh.vertices[binding], rtol=0, atol=2e-8)
    return visual, binding


def run(folder, preview):
    ev, obs = folder / "evaluator", folder / "observations"
    cfg = json.loads((ev / "workcell.json").read_text())
    if "cameras" not in cfg:
        # A run recorded before the cameras were defined takes them from the current workcell.
        current = json.loads((HERE / "workcell.json").read_text())
        cfg |= {key: current[key] for key in ("cameras", "image_size")}
    info = json.loads((ev / "run.json").read_text())
    vertices = np.load(ev / "vertices_m.npy", mmap_mode="r")
    with np.load(ev / "samples.npz") as archive:
        samples = dict(archive)
    robot.verify()
    gs.init(backend=gs.cuda, precision="64", seed=0, logging_level="warning")
    scene = gs.Scene(
        show_viewer=False,
        show_FPS=False,
        vis_options=gs.options.VisOptions(
            background_color=(0.16, 0.19, 0.21),
            ambient_light=(0.25, 0.25, 0.25),
            shadow=False,
            lights=[
                gs.options.vis.DirectionalLight(dir=(-0.4, 0.7, -1), color=(1, 0.98, 0.94), intensity=3.0),
                gs.options.vis.DirectionalLight(dir=(0.7, -0.3, -0.5), color=(0.9, 0.94, 1), intensity=1.3),
            ],
        ),
    )
    arms = []
    for i, role in enumerate(ROLES):
        entity = scene.add_entity(
            morph=gs.morphs.URDF(
                file=str(robot.DERIVED_URDF),
                fixed=True,
                collision=False,
                merge_fixed_links=False,
                requires_jac_and_IK=False,
                recompute_inertia=False,
                pos=cfg["base_positions_m"][i],
                euler=(0, 0, cfg["base_yaw_deg"][i]),
            ),
            material=gs.materials.Kinematic(),
            name=role,
        )
        for name in GRIPPER_LINKS:
            for geom in entity.get_link(name=name).vgeoms:
                geom.vmesh.set_color(GRIPPER_COLORS[i])
        arms.append(entity)
    scene.add_entity(
        morph=gs.morphs.Box(size=cfg["table_size_m"], pos=cfg["table_center_m"], fixed=True, collision=False),
        material=gs.materials.Kinematic(),
        surface=gs.surfaces.Rough(color=(0.49, 0.51, 0.52, 1.0)),
    )
    visual, binding = visual_binding(ASSET, read_medit(ASSET / "final_mesh.mesh"))
    overlay = scene.add_entity(
        morph=gs.morphs.MeshSet(files=(visual,), fixed=True, enable_custom_vverts=True),
        material=gs.materials.Kinematic(use_visual_raycasting=False),
    )
    w, h = cfg["image_size"]
    cams = {
        name: scene.add_camera(
            res=(w, h),
            pos=cam["eye"],
            lookat=cam["look_at"],
            fov=cam["vertical_fov_deg"],
            near=0.01,
            far=3.0,
            GUI=False,
        )
        for name, cam in cfg["cameras"].items()
    }
    scene.build(n_envs=1)
    dof_names = robot.ARM_JOINTS + robot.FINGER_JOINTS
    ids = [[int(a.get_joint(name=n).dofs_idx_local[0]) for n in dof_names] for a in arms]
    names = [[a.get_link(name=n).idx_local for n in info["link_names"][i]] for i, a in enumerate(arms)]
    definitions = landmarks(ASSET)
    destination = ev / "preview" if preview else obs
    destination.mkdir(exist_ok=True)
    calibration = {
        name: {
            "K": host(cam.intrinsics).reshape(3, 3).tolist(),
            "world_to_camera_cv": host(cam.extrinsics).reshape(4, 4).tolist(),
            "image_size": [w, h],
            "convention": "OpenCV +x right, +y down, +z forward; pixels (u,v) from top left",
        }
        | cfg["cameras"][name]
        for name, cam in cams.items()
    }
    (destination / "cameras.json").write_text(json.dumps(calibration, indent=2))
    writers = {}
    tracks = {name: [] for name in cams}
    visible = {name: [] for name in cams}
    ticks = preview if preview else np.arange(0, len(samples["t"]) - 1, 2)
    if not preview:
        assert len(ticks) * 2 == info["steps"] == json.loads((ev / "completed.json").read_text())["completed"]
    try:
        for name in cams:
            if not preview:
                writers[name] = imageio_ffmpeg.write_frames(
                    str(destination / f"{name}.mp4"),
                    (w, h),
                    fps=30,
                    codec="libx264",
                    quality=8,
                    macro_block_size=1,
                    output_params=["-movflags", "+faststart"],
                )
                writers[name].send(None)
        for k in ticks:
            for i, entity in enumerate(arms):
                entity.set_dofs_position(samples["q"][k, i : i + 1], dofs_idx_local=ids[i])
                np.testing.assert_allclose(
                    host(entity.get_links_pos())[0, names[i]], samples["links"][k, i, :, :3], atol=1e-8
                )
                measured_quat = samples["links"][k, i, :, 3:]
                rendered_quat = host(entity.get_links_quat())[0, names[i]]
                np.testing.assert_allclose(
                    np.abs(np.sum(measured_quat * rendered_quat, axis=-1)), 1.0, rtol=0.0, atol=1e-8
                )
            overlay.set_vverts(
                gs.tensor(np.asarray(vertices[k, binding])[None]), envs_idx=gs.tensor([0], dtype=gs.tc_int)
            )
            xyz = points(vertices[k], definitions)
            for name, cam in cams.items():
                rgb, depth, *_ = cam.render(rgb=True, depth=True, force_render=True)
                rgb = host(rgb).reshape(h, w, 3).astype(np.uint8)
                depth = host(depth).reshape(h, w)
                if preview:
                    Image.fromarray(rgb).save(destination / f"{name}_{k:04}.png")
                else:
                    writers[name].send(np.ascontiguousarray(rgb))
                ext = np.asarray(calibration[name]["world_to_camera_cv"])
                q = xyz @ ext[:3, :3].T + ext[:3, 3]
                projected = q @ np.asarray(calibration[name]["K"]).T
                uv = np.rint(projected[:, :2] / projected[:, 2:]).astype(int)
                mask = (q[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
                for j in np.where(mask)[0]:
                    u, v = uv[j]
                    # Compare camera-axis depth on the same raster, with a 0.8 mm tolerance.
                    mask[j] = depth[v, u] > 0 and abs(depth[v, u] - q[j, 2]) <= 0.0008
                uv[~mask] = -1
                tracks[name].append(uv)
                visible[name].append(mask)
            if k % 60 == 0:
                print("Rendered both cameras at tick", k, flush=True)
    finally:
        for writer in writers.values():
            writer.close()
    np.savez_compressed(
        destination / "image_tracks.npz",
        frame_index=np.arange(len(ticks)),
        tick=ticks,
        time_s=np.asarray(ticks) / cfg["control_hz"],
        names=[x["name"] for x in definitions],
        **{f"{name}_uv": v for name, v in tracks.items()},
        **{f"{name}_visible": v for name, v in visible.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--preview", type=int, nargs="+")
    args = parser.parse_args()
    run(args.run, args.preview)
