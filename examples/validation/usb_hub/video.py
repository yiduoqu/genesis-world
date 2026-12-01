"""Render the exact bound appearance and measured AIRBOT configurations with calibrated Genesis RGB-D cameras."""

import argparse
import json
import os
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
from hag4r_mpc.assets.deformable_object import _load_visual_binding
from hag4r_mpc.assets.medit import parse_medit_v1
from hag4r_mpc.assets.play_g2 import ARM_JOINTS, DERIVED_URDF, FINGER_JOINTS
from observations import landmarks, points
from PIL import Image
ASSET = Path(os.environ.get("USB_HUB_TASK_ROOT", Path(__file__).resolve().parents[4])) / "inputs/examples/10_heterogeneous/assets/usb_hub_gen_coarse"

import genesis as gs


def host(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def run(folder, preview):
    ev, obs = folder / "evaluator", folder / "observations"
    config = ev / "workcell.json"
    if not config.exists():
        config = obs / "workcell.json"
    cfg = json.loads(config.read_text())
    info = json.loads((ev / "run.json").read_text())
    settings = json.loads((ev / "settings.json").read_text()) if (ev/"settings.json").is_file() else {}
    pose_atol = 2e-6 if settings.get("precision") == "32" else 2e-8
    vertices = np.load(ev / "vertices_m.npy", mmap_mode="r")
    with np.load(ev / "samples.npz") as archive:
        samples = dict(archive)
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
    for i, role in enumerate(("housing", "cable")):
        arm = scene.add_entity(
            morph=gs.morphs.URDF(
                file=str(DERIVED_URDF),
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
        for name in ("g2_base_link", "g2_left_link", "g2_right_link"):
            for geom in arm.get_link(name=name).vgeoms:
                geom.vmesh.set_color((0.86, 0.51, 0.12, 1.0) if i == 0 else (0.14, 0.46, 0.69, 1.0))
        arms.append(arm)
    scene.add_entity(
        morph=gs.morphs.Box(size=cfg["table_size_m"], pos=cfg["table_center_m"], fixed=True, collision=False),
        material=gs.materials.Kinematic(),
        surface=gs.surfaces.Rough(color=(0.49, 0.51, 0.52, 1.0)),
    )
    # The second base is beyond the work surface. Show its immobile mounting column.
    for center in cfg["base_positions_m"][1:]:
        scene.add_entity(
            morph=gs.morphs.Cylinder(
                radius=0.083, height=0.24, pos=(center[0], center[1], -0.12), fixed=True, collision=False
            ),
            material=gs.materials.Kinematic(),
            surface=gs.surfaces.Rough(color=(0.49, 0.51, 0.52, 1.0)),
        )
    mesh = parse_medit_v1(ASSET / "final_mesh.mesh")
    visual, binding = _load_visual_binding(ASSET, mesh)
    np.testing.assert_allclose(visual.vertices, mesh.vertices[binding], rtol=0, atol=2e-8)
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
    ids = [[int(a.get_joint(name=n).dofs_idx_local[0]) for n in ARM_JOINTS + FINGER_JOINTS] for a in arms]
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
            for i, arm in enumerate(arms):
                arm.set_dofs_position(samples["q"][k, i : i + 1], dofs_idx_local=ids[i])
                np.testing.assert_allclose(
                    host(arm.get_links_pos())[0, names[i]], samples["links"][k, i, :, :3], atol=pose_atol
                )
                measured_quat = samples["links"][k, i, :, 3:]
                rendered_quat = host(arm.get_links_quat())[0, names[i]]
                np.testing.assert_allclose(
                    np.abs(np.sum(measured_quat * rendered_quat, axis=-1)), 1.0, rtol=0.0, atol=pose_atol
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
