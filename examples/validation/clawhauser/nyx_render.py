"""Kinematic Nyx re-render of an exported long-horizon run (see nyx_export.py). Runs in the Genesis 1.6 + gs-nyx env.

No physics is stepped: each frame poses the arm by its recorded joints, writes the recorded toy surface into an FEM
entity built from the same textured mesh, and path-traces the lab camera.
"""

import argparse
import json
import re
import time
from pathlib import Path

import gs_nyx.nyx_py_renderer as npr
import gs_nyx.nyx_py_sdk as nps
import imageio.v2 as iio
import numpy as np
from gs_nyx_plugin.nyx_camera_options import NyxCameraOptions
from scipy.spatial import cKDTree

import genesis as gs


def windows(path):
    return re.sub(r"^/mnt/([a-z])/", lambda m: f"{m[1].upper()}:/", path)


def recoloured_urdf(urdf, out):
    """Copy of the arm URDF with the lab colours (Nyx loads the file itself): white upper arm, black elsewhere."""
    text, meshes = Path(urdf).read_text(), Path(urdf).parent

    def link(m):
        rgba = "0.9 0.9 0.9 1" if m[1] == "link2" else "0.08 0.08 0.09 1"
        return re.sub(r'<color rgba="[^"]*"', f'<color rgba="{rgba}"', m[0])

    text = re.sub(r'<link name="([^"]+)".*?</link>', link, text, flags=re.S)
    text = re.sub(r'filename="([^"]+)"', lambda m: f'filename="{(meshes / m[1]).resolve().as_posix()}"', text)
    out.write_text(text)
    return str(out)


def breadboard(size, out, pitch=0.025, px=0.002):
    """Optical breadboard texture: light aluminium with a dark hole every `pitch` metres."""
    h, w = (np.array(size[:2]) / px).astype(int)
    y, x = np.mgrid[:h, :w] * px % pitch - pitch / 2
    img = np.where(np.hypot(x, y) < 0.003, 40, 165).astype(np.uint8)
    iio.imwrite(out, np.repeat(img[..., None], 3, 2))
    return str(out)


def lab_sky(out, multiplier):
    """Long-lat environment of a lit-from-above lab: bright ceiling, dim walls, dark floor."""
    elevation = np.linspace(np.pi / 2, -np.pi / 2, 256)[:, None]
    lum = np.where(elevation > 0, 0.1 + 0.9 * np.sin(elevation) ** 3, 0.04)
    iio.imwrite(out, np.repeat((255 * lum * np.ones((1, 512)))[..., None], 3, 2).astype(np.uint8))
    sky = nps.EnvironmentMapAsset()
    sky.texture, sky.layout, sky.multiplier = str(out), nps.EEnvMapLayout.LongLat, multiplier
    return sky


def camera_profile(fov_deg, height_px, out, exposure):
    """Pinhole camera with the lab camera's vertical FOV and an ACES tone curve (the default is flat)."""
    sensor_mm = 24.0
    focal_mm = sensor_mm / 2 / np.tan(np.radians(fov_deg) / 2)
    out.write_text(json.dumps({
        "version": 1,
        "description": "lab front camera",
        "lens": {"focal_length": focal_mm},
        "sensor": {"height": sensor_mm, "resolution_y": height_px, "exposure": {"exposure_compensation": exposure}},
        "color_management": {"tone_mapper": "aces_1_3"},
    }, indent=2))
    return str(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("export", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--spp", type=int, default=64)
    p.add_argument("--sun", type=float, default=5.0, help="overhead key light intensity (lux)")
    p.add_argument("--exposure", type=float, default=0.0, help="exposure compensation (EV)")
    p.add_argument("--sky", type=float, default=1.0, help="environment map multiplier")
    p.add_argument("--table-extend", type=float, nargs=2, default=(0.9, 0.4), help="metres added behind / image right")
    p.add_argument("--frames", type=int, help="render only the first N exported frames")
    args = p.parse_args()
    lab = json.loads((args.export / "lab.json").read_text())
    data = np.load(args.export / "frames.npz")
    n = len(data["ticks"]) if args.frames is None else args.frames

    gs.init(backend=gs.cuda, precision="32", logging_level="warning")
    scene = gs.Scene(show_viewer=False)
    arm = scene.add_entity(
        gs.morphs.URDF(
            file=recoloured_urdf(windows(lab["urdf"]), args.export / "arm.urdf"),
            fixed=True,
            collision=False,
            merge_fixed_links=False,
            pos=lab["arm_base_m"],
            euler=(0, 0, lab["arm_yaw_deg"]),
        ),
    )
    # The lab table runs much further back and to the right than the simulated one; the front-left corner stays.
    back, right = args.table_extend
    size = np.add(lab["table_size_m"], (back, right, 0))
    center = np.add(lab["table_center_m"], (-back / 2, right / 2, 0))
    scene.add_entity(
        gs.morphs.Box(size=tuple(size), pos=tuple(center), fixed=True, collision=False),
        surface=gs.surfaces.Rough(
            diffuse_texture=gs.textures.ImageTexture(image_path=breadboard(size, args.export / "breadboard.png"))
        ),
    )
    scene.add_entity(
        gs.morphs.Box(size=(6, 6, 0.05), pos=(0, 0, -0.75), fixed=True, collision=False),
        surface=gs.surfaces.Rough(color=(0.12, 0.12, 0.12, 1.0)),
    )
    # Dark lab behind the table instead of the default sky
    far = center[0] - size[0] / 2 - 0.3
    scene.add_entity(
        gs.morphs.Box(size=(0.05, 6, 3), pos=(far, 0, 1), fixed=True, collision=False),
        surface=gs.surfaces.Rough(color=(0.08, 0.08, 0.09, 1.0)),
    )
    scene.add_entity(
        gs.morphs.Box(size=(0.24, 0.24, 0.008), pos=(*lab["arm_base_m"][:2], 0.003), euler=(0, 0, lab["arm_yaw_deg"]), fixed=True, collision=False),
        surface=gs.surfaces.Rough(color=(0.06, 0.06, 0.07, 1.0)),
    )
    toy = scene.add_entity(
        gs.morphs.Mesh(file=str(args.export / "toy.obj")),
        material=gs.materials.FEM.Elastic(),
        surface=gs.surfaces.Rough(
            diffuse_texture=gs.textures.ImageTexture(image_path=str(args.export / "toy_albedo.png"))
        ),
    )
    w, h = lab["image_size"]
    c = lab["cameras"]["front"]
    cam = scene.add_sensor(
        NyxCameraOptions(
            res=(w, h),
            pos=c["eye"],
            lookat=c["look_at"],
            camera_profile=camera_profile(c["vertical_fov_deg"], h, args.export / "camera.json", args.exposure),
            spp=args.spp,
            near=0.01,
            far=5.0,
            render_mode=npr.ERenderMode.FastPathTracer,
            env_maps=(lab_sky(args.export / "lab_sky.png", args.sky),),
            lights=[
                {"type": "directional", "dir": (-0.25, 0.15, -1), "intensity": args.sun},
                {"type": "directional", "dir": (-1, 0.3, -0.4), "intensity": args.sun * 0.15, "shadow": False},
            ],
        )
    )
    scene.build(n_envs=1)

    ids = [int(arm.get_joint(name=str(nm)).dofs_idx_local[0]) for nm in data["dof_names"]]
    # Each FEM vertex follows the exported vertex at its rest position (Steiner points inside are never drawn).
    dist, follow = cKDTree(data["toy_vertices_m"][0]).query(toy.init_positions.cpu().numpy())
    print(f"FEM {len(follow)} verts; surface match median {np.median(dist):.1e} m", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    for f in range(n):
        start = time.time()
        arm.set_dofs_position(data["q"][f], dofs_idx_local=ids)
        toy.set_position(data["toy_vertices_m"][f][follow][None])
        cam._render_current_state()
        rgb = cam.read().rgb[0].cpu().numpy()
        iio.imwrite(args.out / f"{int(data['ticks'][f]):05d}.png", rgb)
        print(f"frame {f} tick {int(data['ticks'][f])} {time.time() - start:.2f} s", flush=True)


if __name__ == "__main__":
    main()
