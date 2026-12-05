"""Mass-spring rod hang with the hybrid route up to the hang, then a closed-loop thread.

Diagnostic only (not part of the fixed protocol). Identical to run_phystwin_hang.py + the mass-spring
task until ARM_HANG_END. There the hybrid script plans one straight 3 s slide from a single hole
measurement. Here instead:
  1. approach: move the hole to the rod axis but stop APPROACH_SHORT short of the free end, then hold;
  2. re-measure the hole and correct x/z, hold, re-measure ... (at most MAX_CORRECTIONS, until within TOL);
  3. slide on to TAIL_ENGAGE past the free end (x/z correction folded in), open, withdraw up.
Usage: python hang_reaim.py --fit ... --prepared ... --observations ... --out ...
"""

import argparse
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, "/workspace/diagen/clawhauser-task/genesis/examples/validation/clawhauser/calibration")
import run_phystwin_hang as rph  # noqa: E402

task = rph.task
hybrid = task.hybrid
arm_gripper = task.arm_gripper
smooth = hybrid.smooth

APPROACH_SHORT = 0.030
APPROACH = (2.0, 3.0)  # move, then hold until [s]
CORRECT = (0.6, 1.2)
MAX_CORRECTIONS = 3
TOL = 0.003
FINAL = {"slide": 1.5, "open": (2.3, 2.8), "withdraw": (3.0, 3.6)}
TURN_X_DEG = 0.0
QUAT = None  # the hand's current orientation (xyzw); GRASP_QUAT until a turn


def plan(control, g, dt, delta, move_s, capacity_s, final=False, turn_deg=0.0):
    """Move by ``delta`` over ``move_s``; with ``turn_deg``, also turn the hand about world X around
    the pads' midpoint (as the hybrid's arm_turn_route does) over the same time."""
    global QUAT
    tcp = np.asarray(control.tcp(), dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    held = float(g["reach_m"]) - float(g["grip_squeeze_m"])
    base = np.asarray(arm_gripper.GRASP_QUAT if QUAT is None else QUAT, dtype=np.float64)
    offset = hybrid.quat_to_mat(base) @ np.linalg.solve(hybrid.quat_to_mat(arm_gripper.GRASP_QUAT), np.array((0.0, 0.0, arm_gripper.PAD_RISE)))
    pivot = tcp + offset
    angle = np.radians(turn_deg)

    def part(t):
        return arm_gripper.axis_angle_quat((1.0, 0.0, 0.0), angle * smooth(t, 0.0, move_s))

    def quat_at(t):
        return arm_gripper.quat_multiply(part(t), base)

    def tcp_at(t):
        p = pivot - hybrid.quat_to_mat(part(t)) @ offset + delta * smooth(t, 0.0, move_s)
        if final:
            p = p + np.array((0.0, 0.0, hybrid.WITHDRAW_Z)) * smooth(t, *FINAL["withdraw"])
        return p

    def half_gap_at(t):
        if not final:
            return held
        return held + (hybrid.OPENED_HALF_GAP - held) * smooth(t, *FINAL["open"])

    route = control.plan(
        quat=quat_at if turn_deg else base, capacity=int(np.ceil(capacity_s / dt)) + 2, dt=dt, tcp_at=tcp_at, half_gap_at=half_gap_at
    )
    if turn_deg:
        QUAT = quat_at(move_s)
    return route


def run(out: Path, config, *, camera, rod_radius, squeeze):
    from robosimstudio.core.render.video import VideoSet

    rss = task.rss
    sim, entity, _, cam, g, ring, _ = task.build(config, camera, rod_radius, squeeze)
    surface = np.asarray(rss.get_cell(arm_gripper.CELL).surface_frame[:3], dtype=np.float64)
    rod_world = surface + np.array((g["rod_x_m"], hybrid.ROD_FREE_Y, g["rod_z_m"]))
    hz, dt = config.control_hz, 1.0 / config.control_hz
    frames, thread_frame = round(task.DURATION * hz), round(hybrid.ARM_HANG_END * hz)
    control, route = hybrid.arm_route(sim, g, thread_frame + 2, dt)
    control.start(route)
    route_start = 0

    particles, labels = entity.particles, entity.labels
    springs = sim.model.spring_indices.numpy().reshape(-1, 2)
    mine = np.isin(springs[:, 0], particles)
    springs, rest = springs[mine], sim.model.spring_rest_length.numpy()[mine]
    radius = float(sim.model.particle_radius.numpy()[particles].max())
    q0 = entity.positions(sim.pipeline.state_0)
    rows, nan, info, trajectory = [], False, {"reaim": []}, task.export.recorder(sim)
    out.mkdir(parents=True, exist_ok=True)
    next_check, corrections, stage = None, 0, "route"
    started = time.perf_counter()

    def measure(owned):
        hole = owned[ring["inner_ids"]].mean(axis=0)
        return hole, rod_world - hole

    with VideoSet(str(out), fps=60, holds=2) as videos:
        for frame in range(frames):
            control.follow(route, frame - route_start)
            sim.run(1).sync()
            state = sim.pipeline.state_0
            q = state.particle_q.numpy()
            owned = q[particles]
            if not np.isfinite(owned).all():
                nan = True
                break
            trajectory.add((frame + 1) * dt, owned, state.body_q.numpy())
            strain = np.abs(np.linalg.norm(q[springs[:, 0]] - q[springs[:, 1]], axis=1) / rest - 1.0)
            loop = owned[labels == task.LOOP]
            rows.append(
                {
                    "time_s": (frame + 1) * dt,
                    "loop_centre_m": (loop.mean(axis=0) - surface).tolist(),
                    "hole_centre_m": (owned[ring["inner_ids"]].mean(axis=0) - surface).tolist(),
                    "min_z_m": float(owned[:, 2].min() - surface[2]),
                    "strain_max": float(strain.max()),
                    "strain_p99": float(np.percentile(strain, 99)),
                    "speed_max_m_s": float(np.linalg.norm(state.particle_qd.numpy()[particles], axis=1).max()),
                    "finger_contacts": task.near_pads(sim, q, radius),
                    "rod_loop_contacts": task.near_rod(loop, rod_world, g, radius),
                    "rod_contacts": task.near_rod(owned, rod_world, g, radius),
                    "aperture_m": control.aperture(),
                    "stage": stage,
                }
            )
            if frame + 1 == round(task.ARM_AIM[0] * hz):  # the task's own re-aim of the pads at the settled tail
                tail = labels == task.TAIL
                shift = owned[tail].mean(axis=0) - q0[tail].mean(axis=0)
                shift = np.array((shift[0], shift[1], 0.0))
                control, route = hybrid.arm_route(sim, g, thread_frame + 2, dt, shift)
                info["aim_shift_mm"] = np.round(1000.0 * shift, 1).tolist()
            t = frame + 1
            if t == thread_frame or (next_check is not None and t == next_check):
                hole, gap = measure(owned)
                axis = hybrid.hole_axis(owned[ring["inner_ids"]])
                entry = {"t_s": round(t * dt, 3), "stage": stage, "hole_minus_rod_mm": np.round(-1000 * gap, 1).tolist(),
                         "hole_axis_off_rod_deg": round(float(np.degrees(np.arccos(min(1.0, abs(axis[1]))))), 1)}
                off = float(np.hypot(gap[0], gap[2]))
                if t == thread_frame:
                    stage = "approach"
                    delta = (gap[0], gap[1] - APPROACH_SHORT, gap[2])
                    route = plan(control, g, dt, delta, APPROACH[0], APPROACH[1], turn_deg=TURN_X_DEG)
                    next_check = t + round(APPROACH[1] * hz)
                elif off > TOL and corrections < MAX_CORRECTIONS:
                    stage = f"correct{corrections + 1}"
                    corrections += 1
                    delta = (gap[0], 0.0, gap[2])
                    route = plan(control, g, dt, delta, CORRECT[0], CORRECT[1])
                    next_check = t + round(CORRECT[1] * hz)
                else:
                    stage = "final"
                    delta = (gap[0], gap[1] + hybrid.TAIL_ENGAGE, gap[2])
                    route = plan(control, g, dt, delta, FINAL["slide"], (frames - t) * dt, final=True)
                    next_check = None
                entry.update(next_stage=stage, command_mm=np.round(1000 * np.asarray(delta), 1).tolist(),
                             route_error_m=route.worst_position_error_m)
                info["reaim"].append(entry)
                route_start = t
                print(json.dumps(entry), flush=True)
            if frame % 2 == 0:
                videos.append_frames({cam.name: sim.render(cam)})
            if frame % 30 == 0:
                print(json.dumps({k: v for k, v in rows[-1].items() if "centre" not in k}), flush=True)
    wall = time.perf_counter() - started
    task.save_trajectory(out, trajectory, entity, cam, hz)
    for r in rows:
        r.pop("stage", None)
    return task.judge(out, rows, g, info, nan=nan, wall=wall, frames=frames, config=config,
                      rod_world=rod_world - surface, squeeze=squeeze)


def contact_radius(model, mode):
    """Per-particle contact radius. ``orig`` keeps the borrowed 1.5 mm; ``nn`` closes the gaps
    between neighbours: half the mean distance to the 3 nearest particles, within [1.5, 5] mm."""
    if mode == "orig":
        return model
    from dataclasses import replace

    from scipy.spatial import cKDTree

    d = cKDTree(model.positions).query(model.positions, k=4)[0][:, 1:].mean(axis=1)
    radius = np.clip(0.5 * d * RADIUS_SCALE, 0.0015, 0.005).astype(np.float32)
    return replace(model, radius=radius)


RADIUS_SCALE = 1.0


def main():
    global RADIUS_SCALE
    p = argparse.ArgumentParser()
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--route", choices=("hanson", "reaim"), default="reaim")
    p.add_argument("--radius", choices=("orig", "nn"), default="orig")
    p.add_argument("--radius-scale", type=float, default=1.0)
    p.add_argument("--self-collision", action="store_true")
    p.add_argument("--final-slide", type=float, default=1.5)
    p.add_argument("--turn-x", type=float, default=0.0, help="turn the hand about world X during the approach [deg]")
    a = p.parse_args()
    RADIUS_SCALE = a.radius_scale
    global TURN_X_DEG
    TURN_X_DEG = a.turn_x
    s_ = a.final_slide
    FINAL.update(slide=s_, open=(s_ + 0.8, s_ + 1.3), withdraw=(s_ + 1.5, s_ + 2.1))
    model_path, model, config, audit = rph.transfer(a.fit, a.prepared, a.observations, a.out / "asset")
    model = contact_radius(model, a.radius)
    if a.self_collision:
        from dataclasses import replace as _replace

        config = _replace(config, self_collision=True)
    rph.model_io.save(model_path, model)
    audit.update(route=a.route, radius_mode=a.radius, radius_scale=a.radius_scale, self_collision=config.self_collision, final_slide=a.final_slide, turn_x_deg=a.turn_x,
                 radius_mm_p10_p50_p90=np.round(1000 * np.percentile(model.radius, [10, 50, 90]), 2).tolist())
    (a.out / "material_provenance.json").write_text(json.dumps(audit, indent=2) + "\n")
    build = task.build

    def checked_build(*args, **kw):
        built = build(*args, **kw)
        rph.verify_live_springs(built[0], built[1], model)
        return built

    camera = {"eye": (0.86, -0.26, 1.10), "look_at": (0.47, -0.04, 1.00), "fov_y": 50.0}
    with (
        patch.object(task, "asset", lambda _: model_path),
        patch.object(task, "build", checked_build),
        patch.object(task, "DURATION", a.duration or ((19.0 + max(0.0, a.final_slide - 1.5)) if a.route == "reaim" else task.DURATION)),
        patch.object(hybrid, "TAIL_HOLE_DROP", hybrid.TAIL_HOLE_DROP - task.TAIL_LOWER),
    ):
        if a.route == "reaim":
            result = run(a.out, config, camera=camera, rod_radius=hybrid.ROD_RADIUS, squeeze=task.SQUEEZE)
        else:
            result = task.run(a.out, config, camera=camera, rod_radius=hybrid.ROD_RADIUS, squeeze=task.SQUEEZE)
    keys = ("nan", "released", "on_rod", "hanging", "success", "hole_off_axis_m", "hole_engagement_m",
            "settled_finger_contacts", "settled_rod_loop_contacts", "settled_clearance_m", "strain_p99_max", "settled_strain_max")
    print(json.dumps({k: result[k] for k in keys}), flush=True)


if __name__ == "__main__":
    main()
