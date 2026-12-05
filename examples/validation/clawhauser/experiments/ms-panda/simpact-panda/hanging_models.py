"""The three calibrated Clawhauser models in the planner's hanging task, judged by one geometric gate.

The planner's ``clawhauser_hang`` worker (``part_aware_control``) builds the hybrid rod scene of
``examples/10_heterogeneous/clawhauser_on_rod.py`` and judges a rollout by that scene's contact
readings. ``install`` makes the same worker build the fitted hybrid, the PhysTwin mass-spring or the
EMPM MPM Clawhauser on that rod, under the same AIRBOT arm and camera, and judges all three by gates
read from particle positions, which every model has:

- lifted: the toy's lowest point rose at least ``Task.minimum_lift`` at some time;
- placed: throughout the final settling window the hole's material contour winds around the rod
  axis (|winding| >= 0.5), lies wholly between ``Task.minimum_rod_engagement`` inboard of the rod's
  free end and the post, and the loop's centre is within 10 mm of the rod in x;
- released: throughout the window the jaws are at least 60 mm open and no toy particle is within
  its contact radius plus 1 mm of a finger box (and the MPM grid grip, when present, holds nothing);
- supported: throughout the window the whole toy is ``Task.minimum_hang_clearance`` above the table,
  so a released, settled toy hangs from the rod;
- settled: over the window the toy's centroid drifts at most ``Task.max_settled_drift`` and moves at
  most ``Task.max_settled_speed``;
- valid: the model's own integrity check -- the hybrid's inverted or nonfinite tets and Jacobians,
  the mass-spring rod task's spring strain limits, the MPM rod task's torn neighbour pairs.

The hybrid's rollouts also carry the planner's native contact-based outcome, ``native_hybrid_outcome``.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

MODELS = ("hybrid", "mass_spring", "mpm")
GATE = "unified_geometric_v1"
TOUCH = 0.001
"""Gap under which a toy particle's surface counts as touching a finger box [m], as in the rod tasks."""
LOOP_X_TOLERANCE = 0.010
"""How far the loop's centre may sit from the rod in x [m], as in the planner's native gate."""
RELEASED_JAW = 0.060
"""Total jaw opening that counts as released [m], as in the planner's native gate."""
CAMERA = {"eye": (1.02, -0.36, 1.14), "look_at": (0.46, 0.06, 0.93), "fov_y": 45.0}
"""The hybrid rod scene's camera for the arm, given to the mass-spring and MPM scenes as well."""
GATE_SUMMARY = (
    "Success is measured from particle positions with the same gates for every object representation: "
    "the toy's lowest point rose >=0.03 m; throughout the final 0.5 s the hole contour has "
    "|rod_axis_winding| >=0.5, minimum_hole_engagement_m >=0.010 and maximum_hole_engagement_m <= "
    "rod_length_m, and loop_center_world_m is within 0.010 m of the rod in x; the jaws are >=0.060 m open "
    "and finger_proximity_particles is 0; the whole toy is >=0.020 m above the table; the centroid drifts "
    "<=0.003 m at <=0.01 m/s; and the representation's own integrity check passes."
)

MODEL = None
"""The built model the worker runs, set by the scene builders that ``install`` puts in place."""
NATIVE_HANGING = None
"""The planner's own ``HangingState``, kept for the hybrid's native contact readings."""


def plain(value):
    """``value`` with NumPy scalars and arrays as JSON types and nonfinite floats as strings."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else str(float(value))
    if value is None or isinstance(value, str):
        return value
    return repr(value)


def json_asdict(value):
    """The planner's ``asdict`` for the scene's physics arrangement, kept JSON-writable for every model."""
    try:
        return plain(asdict(value))
    except TypeError:
        return {"repr": repr(value)}


class Particles:
    """A mass-spring or MPM entity with the per-particle ``mass`` the planner's scene code reads."""

    def __init__(self, entity, mass):
        self._entity = entity
        self.mass = np.asarray(mass, dtype=np.float64)

    def __getattr__(self, name):
        return getattr(self._entity, name)


class Hybrid:
    name = "hybrid"

    def __init__(self, native, fitted, entity):
        self.radius = float(native.PHYSICS.particle_radius)
        self.rest_local = native.load_toy()[0]
        self.total_mass = fitted.total_mass(entity)
        self.description = {
            "physics": "clawhauser_on_rod.build_scene with the winning hybrid calibration asset (run_hybrid_hang.FittedHybrid)",
            "material": plain(fitted.provenance),
        }

    def observe(self, sim, all_points):
        return {}

    def validity(self, quality, samples, window):
        ok = bool(
            not sum(quality["inverted_tet_substeps_by_part"])
            and not sum(quality["nonfinite_tet_substeps_by_part"])
            and min(quality["minimum_J_by_part"]) > 0
        )
        return ok, {"check": "no inverted or nonfinite tet substeps and positive minimum Jacobian", **quality}


class MassSpring:
    name = "mass_spring"

    def __init__(self, sim, entity, model, task, audit):
        self.radius = float(sim.model.particle_radius.numpy()[entity.particles].max())
        self.rest_local = np.asarray(model.positions, dtype=np.float64)
        self.total_mass = float(np.sum(model.mass, dtype=np.float64))
        self.strain_limit, self.p99_limit = task.STRAIN_LIMIT, task.STRAIN_P99_LIMIT
        springs = sim.model.spring_indices.numpy().reshape(-1, 2)
        mine = np.isin(springs[:, 0], entity.particles)
        self.springs, self.rest = springs[mine], sim.model.spring_rest_length.numpy()[mine].astype(np.float64)
        self.strain_max = self.p99_max = 0.0
        self.description = {
            "physics": "representations.mass_spring rod task scene with the transferred PhysTwin springs (run_phystwin_hang.transfer)",
            "material": plain(audit),
        }

    def observe(self, sim, all_points):
        length = np.linalg.norm(all_points[self.springs[:, 0]] - all_points[self.springs[:, 1]], axis=1)
        strain = np.abs(length / self.rest - 1.0)
        top, p99 = float(strain.max()), float(np.percentile(strain, 99))
        self.strain_max, self.p99_max = max(self.strain_max, top), max(self.p99_max, p99)
        return {"spring_strain_max": top, "spring_strain_p99": p99}

    def quality(self):
        return {
            "representation": self.name,
            "inverted_tet_substeps_by_part": [],
            "nonfinite_tet_substeps_by_part": [],
            "spring_strain_max_so_far": self.strain_max,
            "spring_strain_p99_max_so_far": self.p99_max,
            "settled_strain_limit": self.strain_limit,
            "strain_p99_limit": self.p99_limit,
        }

    def validity(self, quality, samples, window):
        # The rod task's judge: the settled interval's strain, and the 99th percentile over the whole run.
        settled = max(s["hanging"]["spring_strain_max"] for s in window)
        p99 = max(s["hanging"]["spring_strain_p99"] for s in samples if "hanging" in s)
        ok = settled < self.strain_limit and p99 < self.p99_limit
        return bool(ok), {
            "check": "settled spring strain below the limit and 99th-percentile strain below its limit",
            "settled_strain_max": settled,
            "strain_p99_max": p99,
            **quality,
        }


class Mpm:
    name = "mpm"

    def __init__(self, sim, body, material, watch, audit, cuda_graph):
        from scipy.spatial import cKDTree

        self.watch = watch
        self.radius = 0.5 * watch.spacing
        self.rest_local = np.asarray(material.positions, dtype=np.float64)
        self.total_mass = float(np.sum(material.mass, dtype=np.float64))
        self.particles, self.labels, self.names = body.particles, body.labels, body.part_names
        # ``representations.mpm.check.broken`` with its neighbour pairs found once, at the built rest state.
        self.i, self.j = cKDTree(watch.rest).query_pairs(1.5 * watch.spacing, output_type="ndarray").T
        self.rest = np.linalg.norm(watch.rest[self.i] - watch.rest[self.j], axis=1)
        self.torn, self.first_tear = {}, None
        self.description = {
            "physics": "representations.mpm rod task scene with the EMPM plush material (run_empm_hang.write_model)",
            "material": plain({**audit, "cuda_graph": cuda_graph}),
        }

    def observe(self, sim, all_points):
        q = all_points[self.particles]
        torn = np.linalg.norm(q[self.i] - q[self.j], axis=1) > 2.0 * self.rest
        pairs = np.sort(np.stack([self.labels[self.i[torn]], self.labels[self.j[torn]]], axis=1), axis=1)
        keys, counts = np.unique(pairs, axis=0, return_counts=True)
        self.torn = {f"{self.names[a]}|{self.names[b]}": int(c) for (a, b), c in zip(keys, counts, strict=True)}
        if self.torn and self.first_tear is None:
            self.first_tear = {"time_s": float(sim.time), "torn_pairs": self.torn}
        return {"torn_pairs": self.torn, "grid_gripping": bool(self.watch.gripping())}

    def quality(self):
        return {
            "representation": self.name,
            "inverted_tet_substeps_by_part": [],
            "nonfinite_tet_substeps_by_part": [],
            "torn_pairs": self.torn,
            "first_tear": self.first_tear,
        }

    def validity(self, quality, samples, window):
        return not quality["torn_pairs"], {"check": "no neighbour pair past twice its rest length at the end", **quality}


class ModelQuality:
    """``MeshQuality``'s place for the particle models: their cumulative integrity readings."""

    def __init__(self, sim, entity):
        pass

    def read(self):
        return MODEL.quality()


class UnifiedHanging:
    """The planner's ``HangingState`` readings from particle positions, for any of the three models."""

    def __init__(self, sim, obj, rod, ring, geometry):
        from part_aware_control.tasks import example

        self.sim, self.ring = sim, ring
        self.arm = example("arm_gripper")
        self.native = NATIVE_HANGING(sim, obj, rod, ring, geometry) if MODEL.name == "hybrid" else None
        self.rod_origin = np.asarray(geometry["rod_free_end_world_m"], dtype=np.float64)
        self.rod_length = float(geometry["rod_length_m"])
        self.rod_radius = float(geometry["rod_radius_m"])
        self.inner = np.asarray(ring["inner_ids"])
        self.loop = np.asarray(ring["loop_ids"])
        # The hole's contour as the planner groups it: 72 angular sectors about the rest hole centre.
        local = MODEL.rest_local[self.inner, :2] - np.asarray(ring["hole_centre_local"][:2], dtype=np.float64)
        bins = np.floor((np.arctan2(local[:, 1], local[:, 0]) + np.pi) / (2 * np.pi) * 72).astype(int) % 72
        self.contour_groups = [self.inner[bins == sector] for sector in range(72) if np.any(bins == sector)]

    def read(self, all_points, points):
        from part_aware_control.hanging import threading_geometry

        reading = self.native.read(all_points, points) if self.native is not None else {}
        hole_points = points[self.inner]
        hole = hole_points.mean(axis=0)
        centered = hole_points - hole
        normal = np.linalg.eigh(centered.T @ centered)[1][:, 0]
        if normal[1] < 0:
            normal = -normal
        contour = np.asarray([points[group].mean(axis=0) for group in self.contour_groups])
        boxes = self.arm.pad_corners(self.sim).reshape(-1, 8, 3)
        gap = np.min(
            [np.linalg.norm(np.maximum(np.maximum(b.min(0) - points, points - b.max(0)), 0), axis=1) for b in boxes],
            axis=0,
        )
        loop = points[self.loop] - self.rod_origin
        along = (loop[:, 1] > 0.0) & (loop[:, 1] < self.rod_length)
        off_axis = np.hypot(loop[:, 0], loop[:, 2])
        reading.update(
            {
                **threading_geometry(contour, self.rod_origin),
                "loop_center_world_m": points[self.loop].mean(axis=0).tolist(),
                "hole_center_world_m": hole.tolist(),
                "hole_axis_world": normal.tolist(),
                "rod_engagement_m": float(hole[1] - self.rod_origin[1]),
                "finger_proximity_particles": int(np.count_nonzero(gap < MODEL.radius + TOUCH)),
                "rod_loop_proximity_particles": int(
                    np.count_nonzero(along & (off_axis < self.rod_radius + MODEL.radius + TOUCH))
                ),
                **MODEL.observe(self.sim, all_points),
            }
        )
        return plain(reading)


def measure(self, samples, control, geometry, quality):
    """``Rollout.measure`` for the hanging task under the unified geometric gate."""
    from part_aware_control.hanging import measure_hanging

    task = self.task
    name = task.name
    end = samples[-1]["time_s"]
    window = [s for s in samples if s["time_s"] >= end - task.settle_window_seconds]
    positions = np.asarray([s["objects"][name]["position"] for s in window])
    times = np.asarray([s["time_s"] for s in window])
    drift = float(np.linalg.norm(positions - positions[-1], axis=1).max())
    speed = (
        float((np.linalg.norm(np.diff(positions, axis=0), axis=1) / np.diff(times)).max())
        if len(window) > 1
        else float("inf")
    )
    readings = [s["hanging"] for s in window]
    rod_x = float(geometry["rod_free_end_world_m"][0])
    rod_length = float(geometry["rod_length_m"])
    loop_offsets = [abs(h["loop_center_world_m"][0] - rod_x) for h in readings]
    placed = all(
        abs(h["rod_axis_winding"]) >= 0.5
        and h["minimum_hole_engagement_m"] >= task.minimum_rod_engagement
        and h["maximum_hole_engagement_m"] <= rod_length
        and offset < LOOP_X_TOLERANCE
        for h, offset in zip(readings, loop_offsets, strict=True)
    )
    released = all(
        s["gripper"]["width"] >= RELEASED_JAW
        and s["hanging"]["finger_proximity_particles"] == 0
        and not s["hanging"].get("grid_gripping", False)
        for s in window
    )
    clearance = min(s["objects"][name]["minimum_z"] for s in window) - geometry["rest_surface_z_world_m"]
    lifted = max(s["objects"][name]["minimum_z"] for s in samples) - samples[0]["objects"][name]["minimum_z"]
    read = quality.read()
    valid, validity = MODEL.validity(read, samples, window)
    gates = {
        "valid": bool(valid),
        "lifted": bool(lifted >= task.minimum_lift),
        "placed": bool(placed),
        "released": bool(released),
        "supported": bool(clearance >= task.minimum_hang_clearance),
        "settled": bool(
            times[-1] - times[0] >= 0.45 and drift <= task.max_settled_drift and speed <= task.max_settled_speed
        ),
    }
    outcome = {
        "success": all(gates.values()),
        **gates,
        "gate_definition": GATE,
        "representation": MODEL.name,
        "lifted_m": lifted,
        "minimum_final_absolute_winding": min(abs(h["rod_axis_winding"]) for h in readings),
        "minimum_final_hole_engagement_m": min(h["minimum_hole_engagement_m"] for h in readings),
        "maximum_final_hole_engagement_m": max(h["maximum_hole_engagement_m"] for h in readings),
        "maximum_final_loop_x_offset_m": max(loop_offsets),
        "minimum_final_jaw_width_m": min(s["gripper"]["width"] for s in window),
        "maximum_final_finger_proximity_particles": max(h["finger_proximity_particles"] for h in readings),
        "minimum_final_rod_loop_proximity_particles": min(h["rod_loop_proximity_particles"] for h in readings),
        "final_clearance_m": clearance,
        "final_position_world_m": positions[-1].tolist(),
        "final_drift_m": drift,
        "final_peak_speed_m_s": speed,
        "model_validity": validity,
        "mesh_quality": read,
        "reason": ", ".join(k for k, v in gates.items() if not v) or "all measured hanging gates passed",
    }
    if MODEL.name == "hybrid":
        outcome["native_hybrid_outcome"] = measure_hanging(task, samples, geometry, read)
    return plain(outcome)


def shared_geometry(native, task_geometry: dict) -> dict:
    """The hybrid scene's loop-grasp geometry for a particle model on the same rod.

    The planner reads the loop's grasp point, reach and rod height from the hybrid scene's geometry;
    these are its formulas, on the same source mesh. The particle model's own rod task geometry,
    which aims at the tail, is kept under ``model_task_geometry`` after checking it puts the rod in
    the same place.
    """
    from loop_geometry import ring_geometry
    from parallel_gripper import ParallelGripperSpec

    vertices, tets, labels = native.load_toy()
    ring = ring_geometry(vertices, tets, labels)
    hole = ring["hole_centre_local"]
    rod_radius = float(task_geometry["rod_radius_m"])
    grip_z = float(ParallelGripperSpec.pad_half_height + native.PAD_CLEARANCE)
    hole_height = float(hole[1] - ring["base_local_y"])
    seat_drop = ring["hole_inradius"] - rod_radius
    rod_z = seat_drop + hole_height + native.ARM_CLEARANCE
    seat_height = rod_z - seat_drop
    thread_height = seat_height + native.THREAD_LIFT
    if not (
        math.isclose(rod_z, task_geometry["rod_z_m"], abs_tol=1e-9)
        and math.isclose(native.SOURCE_X + float(hole[0]), task_geometry["rod_x_m"], abs_tol=1e-9)
    ):
        raise ValueError("The particle model's rod task puts the rod elsewhere than the hybrid scene")
    return {
        "gripper": "arm",
        "hole_centre_local": np.round(hole, 4).tolist(),
        "hole_inradius_m": ring["hole_inradius"],
        "hole_inradius_median_m": ring["hole_inradius_median"],
        "reach_m": ring["side_reach"],
        "grasp": "loop",
        "pad_half_thickness_m": native.PAD_HALF_THICKNESS,
        "grip_squeeze_m": native.GRIP_SQUEEZE,
        "force_cap_n": native.arm_gripper.GRASP_LIMIT_N,
        "toy_height_m": float(vertices[:, 1].max() - ring["base_local_y"]),
        "hole_height_m": hole_height,
        "grip_z_m": grip_z,
        "loop_z_m": float(-vertices[:, 2].min() + 0.001 + hole[2]),
        "seat_drop_m": seat_drop,
        "rod_z_m": rod_z,
        "rod_free_y_m": native.ROD_FREE_Y,
        "lift_m": thread_height - grip_z + native.RIM_HANG,
        "slide_m": native.ROD_FREE_Y + rod_radius + ring["loop_half_thickness"] + 0.030,
        "engagement_m": rod_radius + ring["loop_half_thickness"] + 0.030,
        "rod_radius_m": rod_radius,
        "seat_z_m": seat_height,
        "thread_z_m": thread_height,
        "thread_lift_m": native.THREAD_LIFT,
        "withdraw_z_m": native.WITHDRAW_Z,
        "grip_centre_m": [native.SOURCE_X + float(hole[0]), 0.0, grip_z],
        "model_task_geometry": plain(task_geometry),
    }


def hybrid_scene(native, parameters: dict, folder: Path):
    from run_hybrid_hang import FittedHybrid

    original = native.build_scene

    def build_scene(**_):
        global MODEL
        fitted = FittedHybrid(Path(parameters["fit_dir"]))
        fitted.export(folder / "asset")
        with patch.object(native, "toy_spec", fitted.toy_spec):
            built = original(**fitted.build_kwargs)
        sim, obj = built[0], built[1]
        fitted.verify(sim, obj.entity, folder / "material_provenance.json")
        MODEL = Hybrid(native, fitted, obj.entity)
        return built

    return build_scene


def mass_spring_scene(native, parameters: dict, folder: Path):
    import run_phystwin_hang as runner

    task = runner.task

    def build_scene(**_):
        global MODEL
        model_path, model, config, audit = runner.transfer(
            Path(parameters["fit_dir"]), Path(parameters["prepared"]), Path(parameters["observations"]), folder / "asset"
        )
        if config.control_hz != native.CONTROL_HZ:
            raise ValueError("The mass-spring scene steps at a different control rate from the hybrid's")
        with patch.object(task, "asset", lambda _: model_path):
            sim, entity, rod, camera, g, ring, _ = task.build(config, CAMERA, task.hybrid.ROD_RADIUS, task.SQUEEZE)
        runner.verify_live_springs(sim, entity, model)
        audit["verified_in_live_solver"] = True
        (folder / "material_provenance.json").write_text(json.dumps(plain(audit), indent=2) + "\n")
        MODEL = MassSpring(sim, entity, model, task, audit)
        obj = SimpleNamespace(entity=Particles(entity, model.mass))
        return sim, obj, None, camera, rod, ring, shared_geometry(native, g)

    return build_scene


def mpm_scene(native, parameters: dict, folder: Path, cuda_graph: bool):
    import run_empm_hang as runner

    task = runner.task

    def build_scene(**_):
        global MODEL
        if native.CONTROL_HZ != 60:
            raise ValueError("The MPM rod task steps at 60 Hz, unlike the hybrid scene")
        fit = Path(parameters["result"])
        receipt, digest = runner.load_fit(fit)
        material_path, material, audit = runner.write_model(fit, receipt, digest, folder / "asset")
        name = str(material_path.parent)
        cfg = runner.task_config(name)
        g, ring, at = task.geometry(material, task.hybrid.ROD_RADIUS, task.SQUEEZE)
        scene, obj, camera = task.build(
            cfg, name, at, CAMERA, task.arm_gripper.GRASP_LIMIT_N, lambda s: task.add_rod(s, g)
        )
        sim = scene.build(device="cuda:0", warmup=False, use_cuda_graph=cuda_graph)
        sim.pipeline.invalidate_graph()
        runner.verify_live_material(sim, obj.entity, material)
        audit.update(verified_in_live_solver=True, native_stress_scale=runner.NEWTON_MPM_STRESS_SCALE)
        (folder / "material_provenance.json").write_text(json.dumps(plain(audit), indent=2) + "\n")
        watch = task.Watch(sim, obj.entity, False)
        MODEL = Mpm(sim, obj.entity, material, watch, audit, cuda_graph)
        return sim, SimpleNamespace(entity=Particles(obj.entity, material.mass)), None, camera, None, ring, shared_geometry(native, g)

    return build_scene


def install(model: str, parameters: dict, folder: Path, *, mpm_cuda_graph: bool = False) -> None:
    """Make the planner's hanging worker build ``model`` with ``parameters`` and judge it by the unified gate.

    ``folder`` receives the model's asset and ``material_provenance.json``.
    """
    global NATIVE_HANGING
    import part_aware_control.hanging as hanging
    import part_aware_control.rollout as rollout
    import part_aware_control.tasks as tasks
    import representations.hybrid_hetero.mesh_quality as mesh_quality

    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}")
    native = tasks.example("clawhauser_on_rod")
    scene = tasks.example("clawhauser_scene")
    if model == "hybrid":
        native.build_scene = hybrid_scene(native, parameters, folder)
    else:
        native.build_scene = (
            mass_spring_scene(native, parameters, folder)
            if model == "mass_spring"
            else mpm_scene(native, parameters, folder, mpm_cuda_graph)
        )
        mesh_quality.MeshQuality = ModelQuality
        tet_shift = scene.loop_shift

        def loop_shift(entity, rest, now, part=2):
            # A particle model labels its particles rather than its tets.
            if hasattr(entity, "source_tets"):
                return tet_shift(entity, rest, now, part)
            ids = np.flatnonzero(entity.labels == part)
            shift = now[ids].mean(axis=0) - rest[ids].mean(axis=0)
            return np.array((shift[0], shift[1], 0.0))

        scene.loop_shift = loop_shift
    NATIVE_HANGING = hanging.HangingState
    hanging.HangingState = UnifiedHanging
    tasks.asdict = json_asdict
    rollout.Rollout.measure = measure
    build = tasks.build_scene

    def build_scene(task):
        sim, obj, camera, geometry, hz, state = build(task)
        geometry.update(
            {
                "representation": MODEL.name,
                "physics": MODEL.description["physics"],
                "material_settings": MODEL.description["material"],
                "weight_n": MODEL.total_mass * 9.81,
                "rest_surface_z_world_m": native.TABLE_Z + MODEL.radius,
                "toy_contact_radius_m": MODEL.radius,
                "success_gate": GATE_SUMMARY,
            }
        )
        return sim, obj, camera, geometry, hz, state

    rollout.build_scene = build_scene
    commit = rollout.revision

    def revision(path):
        # The planner checkout on the pod is an archive of a commit of the private repository.
        stamp = Path(path) / "ARCHIVE_COMMIT"
        return stamp.read_text().strip() if stamp.is_file() else commit(path)

    rollout.revision = revision


def reject_nonfinite(out: Path) -> None:
    """Record a rollout the simulation lost to nonfinite state as a rejected execution.

    The planner turns a worker's ``InvalidPlan`` into a rejected rollout and goes on; any other worker
    error stops the trial. A plan that drives the model to nonfinite state is a failed plan, so its
    error record is relabelled with the original kept.
    """
    path = out / "error.json"
    if not path.is_file():
        return
    error = json.loads(path.read_text())
    if error.get("type") == "RuntimeError" and "nonfinite" in error.get("message", ""):
        error.update(
            type="InvalidPlan",
            original_type="RuntimeError",
            physical_failure=True,
            message=f"physical failure, the simulation became nonfinite: {error['message']}",
        )
        path.write_text(json.dumps(error, indent=2) + "\n")
