"""Fit EMPM's native MPM simulator to Genesis training rollouts."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import trimesh
from calibration_profile import landmark_part_errors, load_profile
from prepare_contact import read_mesh
from prepare_data import checksum, save_json
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    import warp as wp
    from empm_contact import RecordedContact
    from warp_mpm.warp_mpm_wrapper import WarpMPMWrapper

UPSTREAM_GRID_DAMPING = 0.98
UPSTREAM_STEP_S = 0.001
UPSTREAM_CONTACT_HALF_WIDTH_M = 0.015
MAX_ELASTIC_COURANT = 0.45
POISSON_BOUNDS = (0.15, 0.42)
UPSTREAM = "https://github.com/rai-opensource/empm.git"


class ReplayFailure(FloatingPointError):
    def __init__(self, message, frame, frame_count):
        super().__init__(message)
        self.frame = frame
        self.frame_count = frame_count


def rest_geometry(obs):
    vertices, tets = read_mesh(obs / "geometry/final_mesh.mesh")
    apparatus = json.loads((obs / "apparatus.json").read_text())
    vertices += apparatus["object_translation_m"]
    local = vertices[tets]
    tet_volumes = np.abs(np.linalg.det(local[:, 1:] - local[:, :1])) / 6
    markers = json.loads((obs / "landmarks.json").read_text())
    ids = np.array([m["physics_vertices"] for m in markers])
    weights = np.array([m["weights"] for m in markers])
    return vertices, tets, tet_volumes, ids, weights, apparatus


def material_points(vertices, tets, tet_volumes, fine_grid):
    volume = np.bincount(tets.ravel(), np.repeat(tet_volumes / 4, 4), minlength=len(vertices))
    if fine_grid:
        # Give each tet vertex 1/20 and its centroid 4/5 of its volume.
        # These weights integrate quadratic fields exactly in the rest tet.
        centroids = vertices[tets].mean(axis=1)
        vertices = np.concatenate((vertices, centroids))
        volume = np.concatenate((0.2 * volume, 0.8 * tet_volumes))
    if not (volume > 0).all():
        raise ValueError("Every EMPM particle must carry positive material volume")
    return vertices, volume


def sample_markers(pos, ids, weights):
    return np.einsum("mnc,mn->mc", pos[ids], weights)


@dataclass
class ReplayInputs:
    engine: WarpMPMWrapper
    contact: RecordedContact
    meshes: list[wp.Mesh]
    particles: np.ndarray
    ids: np.ndarray
    weights: np.ndarray
    measurements: np.ndarray
    times: np.ndarray
    initial_markers: np.ndarray
    shift: np.ndarray
    lower_bound: float
    upper_bound: np.ndarray
    per_tick: int
    contact_window: bool


def check_checkout(repo):
    def git(*arguments):
        return subprocess.check_output(["git", "-C", str(repo), *arguments], text=True).strip()

    if git("remote", "get-url", "origin") != UPSTREAM or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Use a clean checkout of the official EMPM repository")
    return git("rev-parse", "HEAD")


def build_replay(
    recordings,
    prepared,
    name,
    young,
    poisson,
    per_tick,
    frame_limit,
    fine_grid,
    profile,
    *,
    device,
    stability_parameters=None,
):
    import warp as wp
    from empm_contact import RecordedContact, apply_recorded_contact
    from warp_mpm.warp_mpm_wrapper import WarpMPMWrapper

    obs = recordings / name / "observations"
    grid = profile.empm.fine_grid if fine_grid else profile.empm.grid
    grid_shape = grid.shape
    shift = np.array(grid.shift_m)
    vertices, tets, tet_volumes, ids, weights, apparatus = rest_geometry(obs)
    initial_mesh = prepared / name / "initial_vertices_world_m.npy"
    contact_window = initial_mesh.is_file()
    if contact_window:
        vertices = np.load(initial_mesh, allow_pickle=False)
    with (
        np.load(prepared / name / "source_measurements.npz") as target,
        np.load(obs / "sensors.npz") as sensors,
    ):
        frames = len(target["time_s"]) if frame_limit is None else min(frame_limit, len(target["time_s"]))
        times = target["time_s"][:frames]
        measurements = target["marker_world_m"][:frames]
        ticks = target["source_ticks"][:frames]
        np.testing.assert_array_equal(ticks - ticks[0], np.arange(frames) * profile.ticks_per_frame)
        source_interval = slice(ticks[0], ticks[-1] + 1)
        quats = sensors["pad_link_quat_wxyz"][source_interval]
        arm_count = quats.shape[1]
        pad_count = arm_count * quats.shape[2]
        quats = quats.reshape(-1, pad_count, 4)[..., [1, 2, 3, 0]]
        quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
        translations = sensors["pad_link_position_m"][source_interval].reshape(-1, pad_count, 3) + shift

    initial_markers = sample_markers(vertices, ids, weights)
    np.testing.assert_allclose(initial_markers, measurements[0], atol=0.0015, rtol=0)
    # Reject rollouts where the stock solver's grid clamp changes the motion.
    # Table contact is handled separately using the measured apparatus.
    spacing = grid.extent_m / grid_shape[0]
    lower_bound, upper_bound = 2 * spacing, spacing * (np.array(grid_shape) - 2)
    particles, volume = material_points(vertices, tets, tet_volumes, fine_grid)
    grid_positions = particles + shift
    if (grid_positions <= lower_bound).any() or (grid_positions >= upper_bound).any():
        raise ValueError(f"EMPM initial mesh reaches the grid boundary for {name}")
    meshes, radii = [], []
    for cad in apparatus["pad_collision_cad"]:
        mesh_path = obs / cad["file"]
        if checksum(mesh_path) != cad["sha256"]:
            raise ValueError(f"Pad geometry hash mismatch: {mesh_path}")
        mesh = trimesh.load(mesh_path, force="mesh")
        points = Rotation.from_euler("xyz", cad["mesh_origin_rpy_rad"]).apply(mesh.vertices * cad["scale"])
        points += cad["mesh_origin_xyz_m"]
        radii.append(float(np.linalg.norm(points, axis=1).max()))
        meshes.append(
            wp.Mesh(
                points=wp.array(points, dtype=wp.vec3, device=device),
                indices=wp.array(mesh.faces.ravel(), dtype=int, device=device),
            )
        )
    contact = RecordedContact()
    if len(meshes) * arm_count != pad_count:
        raise ValueError("Recorded gripper geometry does not match pad poses")
    contact.meshes = wp.array([mesh.id for mesh in meshes] * arm_count, dtype=wp.uint64, device=device)
    contact.positions = wp.array(translations, dtype=wp.vec3, device=device)
    contact.orientations = wp.array(quats, dtype=wp.quat, device=device)
    contact.radii = wp.array(radii * arm_count, dtype=float, device=device)
    contact.pad_count = pad_count
    anchor_local = np.zeros((pad_count, 3))
    contact.anchor_half_width = 0.0
    if contact_window:
        with (prepared / name / "final_data.pkl").open("rb") as file:
            points = pickle.load(file)["controller_points"][0]
        world_points = points.reshape(pad_count, -1, 3) * [1.0, 1.0, -1.0]
        _, nearest = cKDTree(vertices).query(world_points)
        centers = vertices[nearest].mean(axis=1) + shift
        anchor_local = Rotation.from_quat(quats[0]).inv().apply(centers - translations[0])
        contact.anchor_half_width = UPSTREAM_CONTACT_HALF_WIDTH_M
    contact.anchor_local = wp.array(anchor_local, dtype=wp.vec3, device=device)
    contact.step = wp.zeros(1, dtype=int, device=device)
    table_center = np.array(apparatus["table_center_m"]) + shift
    table_half_size = 0.5 * np.array(apparatus["table_size_m"])
    contact.table_lower = wp.vec3(*(table_center - table_half_size))
    contact.table_upper = wp.vec3(*(table_center + table_half_size))
    contact.table_friction = profile.empm.table_friction
    contact.pad_friction = profile.empm.pad_friction
    contact.padding = profile.empm.pad_padding_m

    density = float(apparatus["mass_kg"] / volume.sum())
    stable_young, stable_poisson = (young, poisson) if stability_parameters is None else stability_parameters
    stable_young, stable_poisson = max(stable_young, young), max(stable_poisson, poisson)
    wave_speed = math.sqrt(
        stable_young * (1 - stable_poisson) / (density * (1 + stable_poisson) * (1 - 2 * stable_poisson))
    )
    per_tick = max(per_tick, math.ceil(wave_speed / (profile.control_hz * spacing * MAX_ELASTIC_COURANT)))
    if (per_tick * profile.ticks_per_frame) % 2:
        per_tick += 1
    contact.steps_per_tick = per_tick
    dt = 1 / (profile.control_hz * per_tick)
    engine = WarpMPMWrapper(
        grid_size=grid_shape[0], grid_lim=grid.extent_m, frame_dt=1 / profile.frame_hz, sim_dt=dt, device=device
    )
    engine.material_params = {
        "material": "jelly",
        # Match the official trainer's damping over the same elapsed time.
        "grid_v_damping_scale": UPSTREAM_GRID_DAMPING ** (dt / UPSTREAM_STEP_S),
    }
    engine.gravity = [0.0, 0.0, -9.81]
    engine.add_particles(
        grid_positions,
        vol=volume,
        E=float(young),
        nu=poisson,
        rho=density,
    )
    engine.initialize()
    solver = engine.mpm_solver
    solver.grid_postprocess.append(apply_recorded_contact)
    solver.collider_params.append(contact)
    solver.modify_bc.append(None)
    engine.mpm_model.grid_dim_x, engine.mpm_model.grid_dim_y, engine.mpm_model.grid_dim_z = grid_shape
    return ReplayInputs(
        engine,
        contact,
        meshes,
        particles,
        ids,
        weights,
        measurements,
        times,
        initial_markers,
        shift,
        lower_bound,
        upper_bound,
        per_tick,
        contact_window,
    )


def replay(recordings, prepared, name, young, poisson, per_tick, smoke, fine_grid, profile):
    import warp as wp
    from empm_contact import apply_recorded_contact, enforce_grid_domain, increment_step

    device = "cuda:0"
    inputs = build_replay(
        recordings, prepared, name, young, poisson, per_tick, 2 if smoke else None, fine_grid, profile, device=device
    )
    engine = inputs.engine
    contact = inputs.contact
    particles, ids, weights = inputs.particles, inputs.ids, inputs.weights
    times, measurements, shift = inputs.times, inputs.measurements, inputs.shift
    lower_bound, upper_bound = inputs.lower_bound, inputs.upper_bound
    per_tick = inputs.per_tick
    steps_per_frame = per_tick * profile.ticks_per_frame
    frames = len(times)
    dt = engine.sim_dt
    solver = engine.mpm_solver
    a = engine.mpm_state
    b = a.partial_clone(requires_grad=False)
    if fine_grid:
        # The native transfers support distinct grid dimensions. Keep the cubic
        # stock upper clamp on x and guard the shorter axes between transfers.
        grid_shape = profile.empm.fine_grid.shape
        for state in (a, b):
            state.grid_m = wp.zeros(grid_shape, dtype=float, device=device)
            state.grid_v_in = wp.zeros(grid_shape, dtype=wp.vec3, device=device)
            state.grid_v_out = wp.zeros(grid_shape, dtype=wp.vec3, device=device)
        boundary_hit = wp.zeros(1, dtype=int, device=device)
        grid_upper = wp.vec3(*upper_bound)

    def step(src, dst):
        solver.p2g2p_differentiable(engine.mpm_model, src, dst, dt, device=device)
        if fine_grid:
            wp.launch(
                enforce_grid_domain,
                dim=len(particles),
                inputs=[dst.particle_x, lower_bound, grid_upper, boundary_hit],
                device=device,
            )
        wp.launch(increment_step, dim=1, inputs=[contact.step], device=device)

    # The original timing scopes synchronize CUDA, which is illegal during
    # graph capture. Disable these scopes only while recording the graph.
    wp.load_module(module=apply_recorded_contact.module, device=device)
    timer = wp.ScopedTimer

    def capture_timer(*args, **kwargs):
        kwargs["synchronize"] = False
        return timer(*args, **kwargs)

    with (
        patch.object(wp, "ScopedTimer", capture_timer),
        wp.ScopedCapture(device=device, force_module_load=True) as capture,
    ):
        for _ in range(steps_per_frame // 2):
            step(a, b)
            step(b, a)
    points = [inputs.initial_markers]
    grid_positions = particles + shift
    min_grid_margin = np.minimum(grid_positions - lower_bound, upper_bound - grid_positions).min()
    start = time.monotonic()
    for frame in range(1, frames):
        wp.capture_launch(capture.graph)
        grid_positions = a.particle_x.numpy()
        if not np.isfinite(grid_positions).all():
            raise ReplayFailure(
                f"EMPM nonfinite particle positions at {name} frame {frame}",
                frame,
                frames,
            )
        to_boundary = np.minimum(grid_positions - lower_bound, upper_bound - grid_positions)
        margin = to_boundary.min()
        min_grid_margin = min(min_grid_margin, margin)
        if margin <= 1e-6:
            particle, axis = np.unravel_index(to_boundary.argmin(), to_boundary.shape)
            current = (grid_positions[particle] - shift).round(4).tolist()
            origin = particles[particle].round(4).tolist()
            velocity = a.particle_v.numpy()[particle].round(3).tolist()
            raise ReplayFailure(
                f"EMPM reached the grid clamp at {name} frame {frame}: "
                f"particle {particle}, axis {'xyz'[axis]}, initial {origin} m, "
                f"current {current} m, velocity {velocity} m/s",
                frame,
                frames,
            )
        if fine_grid and boundary_hit.numpy()[0]:
            raise ReplayFailure(
                f"EMPM reached the grid clamp during {name} frame {frame}",
                frame,
                frames,
            )
        points.append(sample_markers(grid_positions - shift, ids, weights))
        if frame % 60 == 0:
            print(
                f"{name} frame {frame}/{frames - 1} elapsed {time.monotonic() - start:.1f} s",
                flush=True,
            )
    if int(contact.step.numpy()[0]) != (frames - 1) * steps_per_frame:
        raise RuntimeError("EMPM step clock is out of sync with the recording")
    error = 1000 * np.linalg.norm(np.array(points) - measurements, axis=-1)
    if smoke or inputs.contact_window:
        phases = [error]
    else:
        program = json.loads((recordings / name / "observations/recording.json").read_text())["program"]
        cutoffs = [profile.score_start_s, program["main_motion_start_s"], program["opening_start_s"]]
        phase = np.searchsorted(cutoffs, times, side="right")
        phases = [error[phase == i] for i in (1, 2, 3)]
    part_errors = landmark_part_errors(phases, profile.parts)
    return (
        {
            "frame_count": frames,
            "mean_mm": mean(part_errors.values()),
            "parts_mm": part_errors,
            "grid_boundary_frames": 0,
            "min_grid_margin_mm": 1000 * float(min_grid_margin),
            "particle_count": len(particles),
            "substeps_per_tick": per_tick,
            "elapsed_s": time.monotonic() - start,
        },
        np.array(points),
        times,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empm", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--substeps-per-tick", type=int, default=200, help="Minimum substeps per tick")
    parser.add_argument("--cma-generations", type=int, default=2)
    parser.add_argument("--young-seeds-pa", type=float, nargs="+", metavar="PA")
    parser.add_argument("--fine-grid", action="store_true", help="Use the profile's fine grid")
    parser.add_argument(
        "--cma-start",
        type=float,
        nargs=2,
        metavar=("YOUNG_PA", "POISSON"),
        help="Start CMA-ES from an earlier trial and skip the initial bracket",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed trials from an interrupted fit",
    )
    args = parser.parse_args()
    profile = load_profile(args.profile)
    profile_digest = checksum(args.profile)
    grid = profile.empm.fine_grid if args.fine_grid else profile.empm.grid
    seeds = args.young_seeds_pa or profile.empm.young_seeds_pa
    lower_log, upper_log = profile.empm.log_young_bounds
    if args.resume and args.smoke:
        parser.error("--resume requires a full fit")
    prior = None
    if args.cma_start:
        young, poisson = args.cma_start
        if (
            args.smoke
            or args.cma_generations < 1
            or not 10**lower_log <= young <= 10**upper_log
            or not POISSON_BOUNDS[0] <= poisson <= POISSON_BOUNDS[1]
        ):
            parser.error("--cma-start requires a full fit and parameters in bounds")
        prior = [math.log10(young), poisson]
    sys.path.insert(0, str(args.empm.resolve() / "phys_sim/diff_simulator"))
    if not args.resume:
        args.out.mkdir(parents=True, exist_ok=False)

    revision = check_checkout(args.empm)
    trials = []
    settings = {
        "repository": UPSTREAM,
        "empm_revision": revision,
        "grid_size": grid.shape[0],
        "grid_extent_m": grid.extent_m,
        "grid_shape": list(grid.shape),
        "grid_spacing_m": grid.spacing_m,
        "particle_sampling": "vertices_and_tet_centroids" if args.fine_grid else "vertices",
        "grid_shift_m": list(grid.shift_m),
        "minimum_substeps_per_tick": args.substeps_per_tick,
        "max_initial_elastic_courant": MAX_ELASTIC_COURANT,
        "grid_damping_per_millisecond": UPSTREAM_GRID_DAMPING,
        "contact_half_width_m": UPSTREAM_CONTACT_HALF_WIDTH_M,
        "cma_start": args.cma_start,
        "smoke_only": args.smoke,
    }
    saved_trials = []
    if args.resume:
        receipt = json.loads((args.out / "result.json").read_text())
        if receipt["status"] != "running" or any(receipt.get(key) != value for key, value in settings.items()):
            raise ValueError("Resume requires a running receipt with identical fit settings")
        if receipt.get("cma_generations", args.cma_generations) != args.cma_generations:
            raise ValueError("Resume requires the same number of CMA generations")
        if receipt.get("profile_sha256", profile_digest) != profile_digest:
            raise ValueError("Resume requires the same calibration profile")
        saved_trials = receipt["trials"]

    def save_receipt(status):
        best = min(
            (trial for trial in trials if "mean_mm" in trial),
            key=lambda row: row["mean_mm"],
            default=None,
        )
        save_json(
            args.out / "result.json",
            {
                **settings,
                "profile_sha256": profile_digest,
                "status": status,
                "cma_generations": args.cma_generations,
                "trials": trials,
                "winner": best,
            },
        )

    def trial_cost(row):
        if "mean_mm" in row:
            return row["mean_mm"]
        # Prefer longer valid replays among failed proposals. Only candidates
        # that complete every clip get a fit score or enter winner selection.
        progress = len(row["clips"]) + row["failed_frame"] / row["failed_frame_count"]
        return 1e6 + len(profile.clips) - progress

    def evaluate(proposal):
        young, poisson = 10 ** float(proposal[0]), float(proposal[1])
        index = len(trials)
        case = args.out / f"trial-{index + 1:02}"
        metrics_path = case / "metrics.json"
        if args.resume and metrics_path.is_file():
            row = json.loads(metrics_path.read_text())
            if index < len(saved_trials) and row != saved_trials[index]:
                raise ValueError(f"Inconsistent saved EMPM trial: {case}")
            np.testing.assert_allclose([row["young_pa"], row["poisson_ratio"]], [young, poisson], rtol=1e-12)
            if not all((case / f"{clip}.npz").is_file() for clip in row["clips"]):
                raise ValueError(f"Missing saved EMPM predictions: {case}")
            trials.append(row)
            if index >= len(saved_trials):
                save_receipt("running")
            print(f"Reusing completed EMPM trial {index + 1} from {case}", flush=True)
            return trial_cost(row)
        if index < len(saved_trials):
            raise ValueError(f"Missing saved EMPM trial: {case}")
        case.mkdir(exist_ok=args.resume)
        row = {"young_pa": young, "poisson_ratio": poisson, "clips": {}}
        try:
            for name in profile.clips[:1] if args.smoke else profile.clips:
                metrics, predictions, times = replay(
                    args.recordings,
                    args.prepared,
                    name,
                    young,
                    poisson,
                    args.substeps_per_tick,
                    args.smoke,
                    args.fine_grid,
                    profile,
                )
                row["clips"][name] = metrics
                np.savez_compressed(case / f"{name}.npz", marker_world_m=predictions, time_s=times)
            row["mean_mm"] = mean(m["mean_mm"] for m in row["clips"].values())
        except ReplayFailure as error:
            row["failure"] = str(error)
            row["failed_clip"] = name
            row["failed_frame"] = error.frame
            row["failed_frame_count"] = error.frame_count
        trials.append(row)
        save_json(metrics_path, row)
        save_receipt("running")
        print(json.dumps(row), flush=True)
        return trial_cost(row)

    if prior is None:
        values = seeds[:1] if args.smoke else seeds
        starts = [[np.log10(young), 0.30] for young in values]
        errors = [evaluate(proposal) for proposal in starts]
        prior = starts[int(np.argmin(errors))]
    if not args.smoke and args.cma_generations:
        import cma

        search = cma.CMAEvolutionStrategy(
            prior,
            0.20,
            {
                "bounds": [
                    [lower_log, POISSON_BOUNDS[0]],
                    [upper_log, POISSON_BOUNDS[1]],
                ],
                "seed": 42,
                "popsize": 4,
                "CMA_stds": [1.0, 0.25],
                "verbose": -9,
            },
        )
        for _ in range(args.cma_generations):
            proposals = search.ask()
            search.tell(proposals, [evaluate(proposal) for proposal in proposals])
    if len(trials) < len(saved_trials):
        raise ValueError("Resume did not reproduce every saved EMPM proposal")
    if not any("mean_mm" in trial for trial in trials):
        save_receipt("failed")
        raise RuntimeError("EMPM produced no valid rollout across all training clips")
    save_receipt("complete")


if __name__ == "__main__":
    main()
