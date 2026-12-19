"""Render a long-horizon run as the agent's observations: RGB-D per lab camera plus the arm's joint and link poses.

Only what a real rig records is written to `observations/`: RGB video, 16-bit depth frames, camera calibration
and the arm state (joints, jaw, link poses, commands) in the lab frame. No object state, masks or tracks.
"""

import argparse
import json
from pathlib import Path

import arm as robot
import imageio_ffmpeg
import numpy as np
import torch
from geometry import read_medit
from longhorizon import SPEC, Frame, Kinematics, lab_cfg
from PIL import Image
from record import ASSET, HERE
from scipy.spatial.transform import Rotation
from video import visual_binding

import genesis as gs


def host(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def build(lab):
    gs.init(backend=gs.cuda, precision="64", seed=0, logging_level="warning")
    scene = gs.Scene(
        show_viewer=False,
        show_FPS=False,
        vis_options=gs.options.VisOptions(
            background_color=(0.16, 0.19, 0.21),
            ambient_light=(0.3, 0.3, 0.3),
            shadow=False,
            lights=[
                gs.options.vis.DirectionalLight(dir=(-0.6, -0.2, -1), color=(1, 0.98, 0.94), intensity=3.0),
                gs.options.vis.DirectionalLight(dir=(0.3, 0.7, -0.5), color=(0.9, 0.94, 1), intensity=1.2),
            ],
        ),
    )
    arm = scene.add_entity(
        morph=gs.morphs.URDF(
            file=str(robot.DERIVED_URDF),
            fixed=True,
            collision=False,
            merge_fixed_links=False,
            requires_jac_and_IK=False,
            recompute_inertia=False,
            pos=lab["arm_base_m"],
            euler=(0, 0, lab["arm_yaw_deg"]),
        ),
        material=gs.materials.Kinematic(),
        name="arm",
    )
    for link in arm.links:  # the lab arm: white upper arm, black everything else
        for geom in link.vgeoms:
            geom.vmesh.set_color((0.9, 0.9, 0.9, 1.0) if link.name == "link2" else (0.08, 0.08, 0.09, 1.0))
    scene.add_entity(
        morph=gs.morphs.Box(size=lab["table_size_m"], pos=lab["table_center_m"], fixed=True, collision=False),
        material=gs.materials.Kinematic(),
        surface=gs.surfaces.Rough(color=(0.55, 0.56, 0.57, 1.0)),
    )
    scene.add_entity(  # the arm's black base plate (visual only)
        morph=gs.morphs.Box(size=(0.24, 0.24, 0.008), pos=(*lab["arm_base_m"][:2], 0.003), euler=(0, 0, lab["arm_yaw_deg"]), fixed=True, collision=False),
        material=gs.materials.Kinematic(),
        surface=gs.surfaces.Rough(color=(0.06, 0.06, 0.07, 1.0)),
    )
    visual, binding = visual_binding(ASSET, read_medit(ASSET / "final_mesh.mesh"))
    toy = scene.add_entity(
        morph=gs.morphs.MeshSet(files=(visual,), fixed=True, enable_custom_vverts=True),
        material=gs.materials.Kinematic(use_visual_raycasting=False),
    )
    w, h = lab["image_size"]
    cams = {
        name: scene.add_camera(
            res=(w, h), pos=c["eye"], lookat=c["look_at"], fov=c["vertical_fov_deg"], near=0.01, far=3.0, GUI=False
        )
        for name, c in lab["cameras"].items()
    }
    scene.build(n_envs=1)
    return scene, arm, toy, binding, cams


def run(args):
    lab = SPEC["lab"]
    w, h = lab["image_size"]
    unit = lab["depth_unit_m"]
    if args.run:
        ev = args.run / "evaluator"
        episode = json.loads((ev / "episode.json").read_text())
        info = json.loads((ev / "run.json").read_text())
        vertices = np.load(ev / "vertices_m.npy", mmap_mode="r")
        with np.load(ev / "samples.npz") as archive:
            samples = dict(archive)
        destination = args.out or args.run / "observations"
    else:  # a still of the episode's start: rest toy, arm at the park pose
        episode = SPEC["episodes"][args.scene]
        mesh = read_medit(ASSET / "final_mesh.mesh")
        cfg = lab_cfg(json.loads((HERE / "workcell.json").read_text()), Frame(*episode["toy_pose"]))
        vertices = (mesh.vertices + cfg["object_translation_m"])[None]
        kin = Kinematics(robot.DERIVED_URDF, cfg["base_positions_m"][0], cfg["base_yaw_deg"][0])
        q, _ = kin.solve(Frame(*episode["toy_pose"]).to_sim(lab["park_m"]), [0, 90, 180, 270], np.array([0.25, -1.3, 0.97, 1.55, -1.25, -0.5]))
        samples = {"q": np.r_[q, 0.03, 0.03][None], "t": np.zeros(1)}
        info = None
        destination = args.out
    frame = Frame(*episode["toy_pose"])
    robot.verify()
    scene, arm, toy, binding, cams = build(lab)
    dof_names = robot.ARM_JOINTS + robot.FINGER_JOINTS
    ids = [int(arm.get_joint(name=n).dofs_idx_local[0]) for n in dof_names]
    destination.mkdir(parents=True, exist_ok=True)
    calibration = {
        name: {
            "K": host(cam.intrinsics).reshape(3, 3).tolist(),
            "world_to_camera_cv": host(cam.extrinsics).reshape(4, 4).tolist(),
            "image_size": [w, h],
            "depth_unit_m": unit,
            "fps": lab["fps"],
            "convention": "OpenCV +x right, +y down, +z forward; world = lab frame (z up, arm base fixed); depth is camera-z, 0 = no return",
        }
        for name, cam in cams.items()
    }
    (destination / "cameras.json").write_text(json.dumps(calibration, indent=2))
    stride = max(1, round(60 / lab["fps"]))
    ticks = np.array(args.ticks) if args.ticks else np.arange(0, len(samples["q"]), stride)
    still = args.ticks is not None or not args.run
    writers = {}
    try:
        for name in cams:
            (destination / f"depth_{name}").mkdir(exist_ok=True)
            if not still:
                writers[name] = imageio_ffmpeg.write_frames(
                    str(destination / f"rgb_{name}.mp4"),
                    (w, h),
                    fps=lab["fps"],
                    codec="libx264",
                    quality=8,
                    macro_block_size=1,
                    output_params=["-movflags", "+faststart"],
                )
                writers[name].send(None)
        for f, k in enumerate(ticks):
            arm.set_dofs_position(samples["q"][k][None], dofs_idx_local=ids)
            x = frame.to_lab(np.asarray(vertices[k], float))
            toy.set_vverts(gs.tensor(x[binding][None]), envs_idx=gs.tensor([0], dtype=gs.tc_int))
            for name, cam in cams.items():
                rgb, depth, *_ = cam.render(rgb=True, depth=True, force_render=True)
                rgb = host(rgb).reshape(h, w, 3).astype(np.uint8)
                depth = host(depth).reshape(h, w)
                d16 = np.where((depth > 0) & (depth < 2.99), np.rint(depth / unit), 0).clip(0, 65535).astype(np.uint16)
                Image.fromarray(d16).save(destination / f"depth_{name}" / f"{f:06d}.png")
                if still:
                    Image.fromarray(rgb).save(destination / f"rgb_{name}_{k:05d}.png")
                else:
                    writers[name].send(np.ascontiguousarray(rgb))
            if f % 150 == 0:
                print("rendered frame", f, "of", len(ticks), flush=True)
    finally:
        for writer in writers.values():
            writer.close()
    if info:
        links = samples["links"]
        quat = Rotation.from_euler("z", frame.yaw, degrees=True) * Rotation.from_quat(links[..., 3:].reshape(-1, 4), scalar_first=True)
        np.savez_compressed(
            destination / "arm.npz",
            t=samples["t"],
            frame_ticks=ticks,
            frame_t=ticks / info["control_hz"],
            dof_names=info["dof_names"],
            q=samples["q"],
            qd=samples["qd"],
            command=samples["command"],
            jaw_opening_m=samples["q"][:, 6] + samples["q"][:, 7],
            link_names=info["link_names"],
            link_pos_m=frame.to_lab(links[..., :3]),
            link_quat_wxyz=quat.as_quat(scalar_first=True).reshape(links[..., 3:].shape),
            arm_base_m=lab["arm_base_m"],
            arm_yaw_deg=lab["arm_yaw_deg"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path, nargs="?")
    p.add_argument("--scene", choices=list(SPEC["episodes"]), help="render a still of an episode's start instead")
    p.add_argument("--out", type=Path)
    p.add_argument("--ticks", type=int, nargs="+", help="render only these ticks as PNG stills")
    run(p.parse_args())
