"""Render a Genesis replay of a Newton SIMPACT plan from the Newton camera.

    render_replay.py REPLAY_OUT [--every 2] [--preview TICK ...]

The arm is posed from the recorded joint positions, the toy's textured surface follows the recorded FEM
vertices, and the rod, post and table are drawn where the replay simulated them. Output: ``replay.mp4``
(30 fps for every second control tick) and ``sheet.png`` (eight frames across the run) in REPLAY_OUT.
"""

import argparse
import json
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw

HERE = Path("/workspace/diagen/clawhauser-task/hanson-genesis/examples/validation/clawhauser/transfer")  # the hanson-genesis transfer dir (geometry helpers, task layout)
sys.path.insert(0, str(HERE.parent))
from geometry import read_medit  # noqa: E402

import genesis as gs  # noqa: E402

TASK = HERE.parents[4]
PANDA_MJCF = Path("/workspace/diagen/clawhauser-task/hybrid-v5/transfer/panda_render.xml")  # panda_standalone.xml without its 12 collision geoms
ARM_JOINTS = tuple(f"robot0_joint{k}" for k in range(1, 8))
FINGER_JOINTS = ("gripper0_finger_joint1", "gripper0_finger_joint2")
ASSET = TASK / "inputs/examples/10_heterogeneous/assets/clawhauser"
HZ = 60


def host(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def wxyz(xyzw):
    return (xyzw[3], xyzw[0], xyzw[1], xyzw[2])


def run(folder, every, preview):
    ev = folder / "evaluator"
    info = json.loads((ev / "run.json").read_text())
    newton = Path(info["newton_run"])
    ref = json.loads((newton / "transfer/scene.json").read_text())
    vertices = np.load(ev / "vertices_m.npy", mmap_mode="r")
    with np.load(ev / "samples.npz") as archive:
        samples = dict(archive)
    n = len(samples["t"])
    gs.init(backend=gs.cuda, precision="32", seed=0, logging_level="warning")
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
    base = ref["arm"]["base_body_world_xyz_xyzw"]
    arm = scene.add_entity(
        morph=gs.morphs.MJCF(file=str(PANDA_MJCF), collision=True, pos=tuple(base[:3]), quat=wxyz(base[3:])),
        material=gs.materials.Rigid(),  # never stepped: posed with set_dofs_position only
        surface=gs.surfaces.Default(vis_mode="visual"),
        name="arm",
    )
    statics = {s["key"]: s for s in ref["statics"]}
    table, top = statics["table"], float(ref["table_top_z_m"])
    scene.add_entity(
        morph=gs.morphs.Box(
            size=(2 * table["scale"][0], 2 * table["scale"][1], 0.055),
            pos=(table["transform_xyz_xyzw"][0], table["transform_xyz_xyzw"][1], top - 0.0275),
            fixed=True,
            collision=False,
        ),
        material=gs.materials.Kinematic(),
        surface=gs.surfaces.Rough(color=(0.49, 0.51, 0.52, 1.0)),
    )
    metal = gs.surfaces.Rough(color=(0.78, 0.74, 0.62, 1.0))
    for key in ("rod", "rod_post"):
        s = statics[key]
        scene.add_entity(
            morph=gs.morphs.Cylinder(
                radius=s["scale"][0],
                height=2 * s["scale"][1],
                pos=tuple(s["transform_xyz_xyzw"][:3]),
                quat=wxyz(s["transform_xyz_xyzw"][3:]),
                fixed=True,
                collision=False,
            ),
            material=gs.materials.Kinematic(),
            surface=metal,
        )
    s = statics["rod_elbow"]
    scene.add_entity(
        morph=gs.morphs.Sphere(radius=s["scale"][0], pos=tuple(s["transform_xyz_xyzw"][:3]), fixed=True, collision=False),
        material=gs.materials.Kinematic(),
        surface=metal,
    )
    s = statics["rod_base"]
    scene.add_entity(
        morph=gs.morphs.Box(
            size=tuple(2 * np.asarray(s["scale"])), pos=tuple(s["transform_xyz_xyzw"][:3]), fixed=True, collision=False
        ),
        material=gs.materials.Kinematic(),
        surface=metal,
    )
    visual = trimesh.load(str(ASSET / "appearance/visual_mesh.glb"), force="mesh", process=False)
    with np.load(ASSET / "appearance/visual_to_physics.npz", allow_pickle=False) as arrays:
        binding = arrays["physics_vertex_indices"]
    np.testing.assert_allclose(visual.vertices, read_medit(ASSET / "final_mesh.mesh").vertices[binding], atol=2e-8)
    overlay = scene.add_entity(
        spec=gs.entities.Kinematic(
            morph=gs.morphs.MeshSet(files=(visual,), pos=(0, 0, 0), fixed=True),
            dynamic_vertices=gs.surfaces.DynamicVertices(is_batched=True),
            use_visual_raycasting=False,
        ),
    )
    cam_cfg = ref["camera"]
    w, h = cam_cfg["width"], cam_cfg["height"]
    cam = scene.add_camera(
        res=(w, h), pos=cam_cfg["eye"], lookat=cam_cfg["look_at"], fov=cam_cfg["fov_y_deg"], near=0.01, far=4.0, GUI=False
    )
    scene.build(n_envs=1)
    dofs = [int(arm.get_joint(name=j).dofs_idx_local[0]) for j in ARM_JOINTS + FINGER_JOINTS]

    def frame(k):
        arm.set_dofs_position(samples["q"][k : k + 1], dofs_idx_local=dofs)
        overlay.set_vverts(torch.as_tensor(np.asarray(vertices[k, binding])[None], dtype=gs.tc_float, device=gs.device))
        rgb, *_ = cam.render(rgb=True)
        image = Image.fromarray(host(rgb).reshape(h, w, 3).astype(np.uint8))
        ImageDraw.Draw(image).text((12, 10), f"Genesis full-FEM replay (Panda)   t = {k / HZ:5.2f} s", fill=(240, 240, 240))
        return image

    frame(0)  # the first render precedes the overlay's first vertex upload; draw and discard it
    if preview:
        for k in preview:
            frame(k).save(folder / f"preview_{k:04}.png")
        return
    writer = imageio_ffmpeg.write_frames(
        str(folder / "replay.mp4"), (w, h), fps=HZ // every, codec="libx264", quality=8, macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    picks = set(np.linspace(0, n - 1, 8).round().astype(int).tolist())
    sheet = []
    try:
        for k in range(n):
            if k % every and k not in picks:
                continue
            image = frame(k)
            if k % every == 0:
                writer.send(np.ascontiguousarray(np.asarray(image)))
            if k in picks:
                sheet.append(image.resize((w // 2, h // 2)))
            if k % 120 == 0:
                print("rendered tick", k, flush=True)
    finally:
        writer.close()
    grid = Image.new("RGB", (w, h * 2))
    for i, image in enumerate(sheet[:8]):
        grid.paste(image, ((i % 2) * (w // 2), (i // 2) * (h // 2)))
    grid.save(folder / "sheet.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--every", type=int, default=2)
    parser.add_argument("--preview", type=int, nargs="+")
    args = parser.parse_args()
    run(args.run.resolve(), args.every, args.preview)
