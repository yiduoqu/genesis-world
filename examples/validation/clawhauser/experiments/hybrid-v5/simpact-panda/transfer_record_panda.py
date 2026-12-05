"""Re-execute one SIMPACT plan on a calibrated Newton model and record what Genesis needs to replay it.

    transfer_record.py --model {mpm,mass_spring,hybrid} --parameters selected_parameters.json \
        worker --task-config task.json --plan plan.json --out DIR [--video]

The arguments after the model options are ``python -m part_aware_control``'s own, exactly as the
campaign's ``worker.py`` receives them. The model, scene, controller and gate are those of
``hanging_models.install``; nothing about the execution changes. In addition to the planner's
``rollout.json`` the run writes:

- ``DIR/transfer/commands.npz``: per physics frame (60 Hz) the arm and finger joint targets that were
  sent, the measured joint coordinates, the commanded tool-centre pose and pad half-gap the IK was
  solved for, the measured tool-centre pose and the finger collision-box corners;
- ``DIR/transfer/toy.npz``: the toy's particle positions every ``TOY_EVERY`` frames;
- ``DIR/transfer/scene.json``: the built scene -- arm base, static shapes, camera, the rigid transform
  that places the source tet mesh where the model's toy was built, and the hole's tet-vertex ids that
  the hanging gate reads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SIMPACT = Path(__file__).resolve().parent
for candidate in (SIMPACT, SIMPACT.parent / "simpact"):
    if (candidate / "hanging_models.py").is_file():
        SIMPACT = candidate
        break
sys.path[:0] = [str(SIMPACT), str(SIMPACT.parent / "calibration")]

sys.path.insert(1, "/workspace/diagen/clawhauser-task/genesis/examples/validation/clawhauser/calibration")
# The Panda variant, as worker.py: the Franka Panda module stands in for arm_gripper, and the per-part
# moduli / repaired-mesh checks of fitted_per_part are installed before the scene modules load.
import arm_gripper_panda  # noqa: E402

sys.modules["arm_gripper"] = arm_gripper_panda
import fitted_per_part  # noqa: E402,F401
import hanging_models  # noqa: E402

TOY_EVERY = 2


def rigid_fit(rest: np.ndarray, now: np.ndarray):
    """Least-squares rotation and translation with ``now ~= rest @ R.T + t``."""
    rc, nc = rest.mean(axis=0), now.mean(axis=0)
    u, _, vt = np.linalg.svd((rest - rc).T @ (now - nc))
    d = np.eye(3)
    d[2, 2] = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ d @ u.T
    translation = nc - rc @ rotation.T
    residual = np.linalg.norm(rest @ rotation.T + translation - now, axis=1)
    return rotation, translation, float(residual.max()), float(np.sqrt(np.mean(residual**2)))


class Recorder:
    def __init__(self):
        self.routes = {}
        self.command = None
        self.rows = []
        self.toy = []
        self.frame = 0
        self.sim = None
        self.particles = None
        self.out = None

    # ---- ArmControl hooks -------------------------------------------------------------------
    def planned(self, route, sample, capacity):
        tcp, quat, half = [], [], []
        for index in range(capacity):
            t, h, q = sample(index)
            tcp.append(t)
            half.append(h)
            quat.append(q)
        self.routes[id(route)] = (np.asarray(tcp), np.asarray(quat), np.asarray(half), route)

    def followed(self, route, frame):
        entry = self.routes.get(id(route))
        if entry is None:
            return
        tcp, quat, half, _ = entry
        frame = min(int(frame), len(tcp) - 1)
        self.command = (tcp[frame], quat[frame], half[frame])

    # ---- per physics frame --------------------------------------------------------------------
    def before_step(self):
        import arm_gripper

        sim = self.sim
        arm, hand = sim.arm(arm_gripper.ARM), sim.gripper(arm_gripper.ARM)
        coords = [*np.asarray(arm.arm_coords, dtype=int), *np.asarray(hand.coords, dtype=int)]
        targets = sim.pipeline.control.joint_target_q.numpy()[coords]
        joint_q = sim.pipeline.state_0.joint_q.numpy()[coords]
        position, orientation = arm.ee_pose(sim.pipeline.state_0)
        tcp, quat, half = self.command if self.command is not None else (np.full(3, np.nan), np.full(4, np.nan), np.nan)
        self.rows.append(
            {
                "time_s": float(sim.time),
                "target_q": np.asarray(targets, dtype=np.float64),
                "joint_q": np.asarray(joint_q, dtype=np.float64),
                "command_tcp": np.asarray(tcp, dtype=np.float64),
                "command_quat_xyzw": np.asarray(quat, dtype=np.float64),
                "command_half_gap": float(half),
                "tcp": np.asarray(position, dtype=np.float64),
                "tcp_quat_xyzw": np.asarray(orientation, dtype=np.float64),
                "pad_corners": np.asarray(arm_gripper.pad_corners(sim), dtype=np.float64),
            }
        )
        if self.frame % TOY_EVERY == 0:
            self.toy.append((float(sim.time), sim.pipeline.state_0.particle_q.numpy()[self.particles].astype(np.float32)))
        self.frame += 1

    def save(self):
        if self.out is None or not self.rows:
            return
        folder = self.out / "transfer"
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            folder / "commands.npz",
            control_hz=60,
            **{key: np.stack([np.asarray(r[key]) for r in self.rows]) for key in self.rows[0]},
            joints=np.asarray([*(f"joint{i}" for i in range(1, 7)), "endleft", "endright"]),
        )
        np.savez_compressed(
            folder / "toy.npz", time_s=np.asarray([t for t, _ in self.toy]), positions=np.stack([p for _, p in self.toy])
        )


REC = Recorder()


class RecordingSim:
    """The built simulator, with every ``run`` call recorded before it steps."""

    def __init__(self, sim):
        object.__setattr__(self, "_sim", sim)

    def __getattr__(self, name):
        return getattr(self._sim, name)

    def run(self, n=1):
        REC.before_step()
        return self._sim.run(n)


def export_scene(sim, obj, camera, geometry, folder: Path):
    import newton
    from part_aware_control.tasks import example

    import arm_gripper

    native = example("clawhauser_on_rod")
    scene_module = example("clawhauser_scene")
    from loop_geometry import ring_geometry

    model = sim.model
    body_keys = list(getattr(model, "body_key", []) or getattr(model, "body_label", []))
    body_q = sim.pipeline.state_0.body_q.numpy()
    shape_body = model.shape_body.numpy()
    shape_type = model.shape_type.numpy()
    shape_tf = model.shape_transform.numpy()
    shape_scale = model.shape_scale.numpy()
    shape_keys = list(getattr(model, "shape_key", []) or getattr(model, "shape_label", []))
    statics = []
    for s in np.flatnonzero(shape_body < 0):
        statics.append(
            {
                "index": int(s),
                "key": shape_keys[s] if s < len(shape_keys) else None,
                "type": newton.GeoType(int(shape_type[s])).name,
                "transform_xyz_xyzw": shape_tf[s].tolist(),
                "scale": shape_scale[s].tolist(),
            }
        )
    bodies = {key: body_q[i].tolist() for i, key in enumerate(body_keys)}

    def body(name):
        return next((pose for key, pose in bodies.items() if key.rsplit("/", 1)[-1] == name), None)

    arm = sim.arm(arm_gripper.ARM)

    # The source tet mesh where the model's toy was built: fit the model's own rest particle
    # positions (source-mesh frame) to the built particles.
    particles = REC.particles
    built = REC.built
    rest = np.asarray(hanging_models.MODEL.rest_local, dtype=np.float64)
    rotation, translation, fit_max, fit_rms = rigid_fit(rest, built)
    vertices, tets, labels = scene_module.load_toy()
    ring = ring_geometry(vertices, tets, labels)
    ring["inner_ids"] = native.hole_surface_ids(vertices, ring)
    world_vertices = vertices @ rotation.T + translation
    inner = np.asarray(ring["inner_ids"])
    local = vertices[inner, :2] - np.asarray(ring["hole_centre_local"][:2])
    bins = np.floor((np.arctan2(local[:, 1], local[:, 0]) + np.pi) / (2 * np.pi) * 72).astype(int) % 72
    groups = [inner[bins == sector].tolist() for sector in range(72) if np.any(bins == sector)]
    asset = Path(scene_module.__file__).resolve().parent / "assets" / "clawhauser"
    sha = {
        name: hashlib.sha256((asset / name).read_bytes()).hexdigest()
        for name in ("final_mesh.mesh", "heterogeneous_params.npz")
        if (asset / name).is_file()
    }
    spec = camera.spec
    scene = {
        "representation": hanging_models.MODEL.name,
        "geometry": hanging_models.plain(geometry),
        "camera": {
            "eye": list(hanging_models.CAMERA["eye"]),
            "look_at": list(hanging_models.CAMERA["look_at"]),
            "fov_y_deg": float(hanging_models.CAMERA["fov_y"]),
            "width": int(getattr(spec, "width", 640)),
            "height": int(getattr(spec, "height", 480)),
        },
        "arm": {
            "mount_surface_frame_xyz_xyzw": list(arm_gripper.MOUNT),
            "base_body_world_xyz_xyzw": body("arm_base") or body("robot0_base"),
            "link6_body_world_xyz_xyzw": body("link6"),
            "arm_coords": np.asarray(arm.arm_coords, dtype=int).tolist(),
            "tcp_body": "link6",
            "tcp_offset_m": [0.0, 0.0, 0.005],
            "grasp_quat_xyzw": list(arm_gripper.GRASP_QUAT),
            "close_axis_tool": list(arm_gripper.CLOSE_AXIS),
            "finger_effort_limit_n": float(arm_gripper.GRASP_LIMIT_N),
            "open_half_gap_m": float(arm_gripper.OPEN_HALF_GAP),
        },
        "bodies_world_xyz_xyzw": bodies,
        "statics": statics,
        "table_top_z_m": float(native.TABLE_Z),
        "rod": {
            "free_end_world_m": hanging_models.plain(geometry["rod_free_end_world_m"]),
            "axis_world": [0.0, 1.0, 0.0],
            "length_m": float(geometry["rod_length_m"]),
            "radius_m": float(geometry["rod_radius_m"]),
            "post_y_surface_m": float(native.POST_Y),
            "post_radius_m": float(native.POST_RADIUS),
        },
        "toy": {
            "source_asset": str(asset),
            "source_sha256": sha,
            "rotation_world_from_source": rotation.tolist(),
            "translation_world_m": translation.tolist(),
            "particle_fit_max_m": fit_max,
            "particle_fit_rms_m": fit_rms,
            "built_particle_min_z_m": float(built[:, 2].min()),
            "source_vertex_count": int(len(vertices)),
            "world_vertex_min_z_m": float(world_vertices[:, 2].min()),
            "hole_centre_local_m": np.asarray(ring["hole_centre_local"], dtype=float).tolist(),
            "loop_ids": np.asarray(ring["loop_ids"], dtype=int).tolist(),
            "inner_ids": inner.astype(int).tolist(),
            "contour_groups": groups,
            "model_radius_m": float(hanging_models.MODEL.radius),
            "model_mass_kg": float(hanging_models.MODEL.total_mass),
        },
        "gate": {
            "definition": hanging_models.GATE,
            "touch_m": hanging_models.TOUCH,
            "loop_x_tolerance_m": hanging_models.LOOP_X_TOLERANCE,
            "released_jaw_m": hanging_models.RELEASED_JAW,
        },
    }
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "source_mesh.npz", vertices=vertices, tets=tets, labels=labels)
    (folder / "scene.json").write_text(json.dumps(hanging_models.plain(scene), indent=2) + "\n")


def install_recorder(out: Path):
    import part_aware_control.rollout as rollout
    from part_aware_control.tasks import example

    arm_gripper = example("arm_gripper")
    REC.out = out
    plan = arm_gripper.ArmControl._plan
    follow = arm_gripper.ArmControl.follow
    start = arm_gripper.ArmControl.start

    def _plan(self, *, capacity, sample):
        route = plan(self, capacity=capacity, sample=sample)
        REC.planned(route, sample, capacity)
        return route

    def _follow(self, route, frame):
        REC.followed(route, frame)
        return follow(self, route, frame)

    def _start(self, route):
        REC.followed(route, 0)
        return start(self, route)

    arm_gripper.ArmControl._plan = _plan
    arm_gripper.ArmControl.follow = _follow
    arm_gripper.ArmControl.start = _start

    build = rollout.build_scene

    def build_scene(task):
        sim, obj, camera, geometry, hz, state = build(task)
        REC.sim = sim
        REC.particles = np.asarray(obj.entity.particles)
        REC.built = sim.pipeline.state_0.particle_q.numpy()[REC.particles].astype(np.float64)
        export_scene(sim, obj, camera, geometry, out / "transfer")
        return RecordingSim(sim), obj, camera, geometry, hz, state

    rollout.build_scene = build_scene
    run = rollout.Rollout.run

    def run_and_save(self, *a, **k):
        try:
            return run(self, *a, **k)
        finally:
            REC.save()

    rollout.Rollout.run = run_and_save


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=hanging_models.MODELS, required=True)
    parser.add_argument("--parameters", type=Path, required=True)
    parser.add_argument("--mpm-cuda-graph", action="store_true")
    args, rest = parser.parse_known_args()
    target = argparse.ArgumentParser(add_help=False)
    target.add_argument("--out", type=Path, required=True)
    out = target.parse_known_args(rest)[0].out.resolve()
    folder = out / "model"
    folder.mkdir(parents=True, exist_ok=False)
    selected = json.loads(args.parameters.read_text())
    (folder / "selected_parameters.json").write_text(json.dumps(selected, indent=2) + "\n")
    hanging_models.install(args.model, selected[args.model], folder, mpm_cuda_graph=args.mpm_cuda_graph)
    install_recorder(out)

    from part_aware_control.__main__ import main as planner_main

    sys.argv = ["part_aware_control", *rest]
    try:
        planner_main()
    except RuntimeError:
        hanging_models.reject_nonfinite(out)
        raise


if __name__ == "__main__":
    main()
