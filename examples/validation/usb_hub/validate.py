"""Measure the grasp and compare independent runs using the declared sensor resolutions."""

import argparse
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from observations import RESOLUTION, export, housing_frame, landmarks, signals
from pad_overlap import measure as pad_overlap
from scipy.spatial.transform import Rotation

ASSET = Path(os.environ.get("USB_HUB_TASK_ROOT", Path(__file__).resolve().parents[4])) / "inputs/examples/10_heterogeneous/assets/usb_hub_gen_coarse"
PAD_LINKS = ["g2_left_link", "g2_right_link"]


def read_json(path):
    return json.loads(path.read_text())


def load(run, definitions):
    ev = run / "evaluator"
    completed = read_json(ev / "completed.json")["completed"]
    info = read_json(ev / "run.json")
    with np.load(ev / "samples.npz") as archive:
        s = dict(archive)
    assert completed == len(s["t"]) - 1 == info["steps"]
    v = np.load(ev / "vertices_m.npy", mmap_mode="r")
    s["xyz"], s["width"], s["relative"] = signals(v, definitions)
    s["info"] = info
    programs = read_json(Path(__file__).with_name("programs.json"))
    s["program"] = (
        read_json(ev / "program.json")
        if (ev / "program.json").exists()
        else dict(programs["reference"], name="reference")
    )
    s["cfg"] = read_json(ev / "workcell.json")
    s["geometry"] = read_json(ev / "geometry.json")
    s["health"] = [json.loads(line) for line in (ev / "solver.jsonl").read_text().splitlines()]
    assert len(s["health"]) == completed * info["physics_substeps"]
    np.testing.assert_array_equal(s["t"], np.arange(completed + 1) / s["cfg"]["control_hz"])
    s["pad"] = s["loads"].sum(axis=-1)
    s["wrist"] = np.stack(
        [s["links"][:, i, names.index("end_link")] for i, names in enumerate(info["link_names"])], axis=1
    )
    s["events"] = []
    for i in range(2):
        # Two consecutive intervals with one quantum on each pad to identify a sustained grasp.
        opposition = (s["loads"][:, i, :, i] >= RESOLUTION["normal_load_n"]).all(axis=1)
        hits = np.flatnonzero(opposition[:-1] & opposition[1:])
        s["events"].append(int(hits[0]) if len(hits) else None)
    occupied = np.any(s["loads"][:, 1, :, 1] >= RESOLUTION["normal_load_n"] / 2, axis=1)
    held = np.flatnonzero(occupied)
    s["events"].append(int(held[-1] + 1) if len(held) and held[-1] + 1 < len(occupied) else None)
    return s


def pad_clearance(run, data):
    # CAD vertices of both actual finger collision meshes, transformed by the measured link poses.
    tree = ET.parse(run / "evaluator/play_g2.pads.urdf")
    cfg = data["cfg"]
    top = cfg["table_center_m"][2] + cfg["table_size_m"][2] / 2
    center = np.array(cfg["table_center_m"][:2])
    half = np.array(cfg["table_size_m"][:2]) / 2
    lowest = np.full((2, 2), np.inf)
    binding = np.load(ASSET / "appearance/visual_to_physics.npz")
    all_faces = binding["physics_vertex_indices"][binding["visual_faces"]]
    states = np.load(run / "evaluator/vertices_m.npy", mmap_mode="r")
    plug_ids = np.unique(all_faces[binding["boundary_face_part_ids"] == 3])
    plug_points = states[:, plug_ids]
    plug_lo = plug_points.min(axis=1)
    plug_hi = plug_points.max(axis=1)
    gap_bound = np.inf
    for j, name in enumerate(PAD_LINKS):
        collision = tree.find(f"./link[@name='{name}']/collision")
        origin = collision.find("origin")
        mesh = collision.find("geometry/mesh")
        v = np.asarray(trimesh.load(mesh.get("filename"), process=False).vertices)
        v = np.unique(v, axis=0) * np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
        v = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).apply(v) + np.fromstring(
            origin.get("xyz"), sep=" "
        )
        for i, names in enumerate(data["info"]["link_names"]):
            poses = data["links"][:, i, names.index(name)]
            for tick, pose in enumerate(poses):
                world = Rotation.from_quat(pose[[4, 5, 6, 3]]).apply(v) + pose[:3]
                separation = np.maximum(
                    np.maximum(world.min(axis=0) - plug_hi[tick], plug_lo[tick] - world.max(axis=0)), 0.0
                )
                gap_bound = min(gap_bound, np.linalg.norm(separation))
                over = np.all(np.abs(world[:, :2] - center) <= half, axis=1)
                if np.any(over):
                    lowest[i, j] = min(lowest[i, j], world[over, 2].min() - top)
    return lowest, float(gap_bound)


def excursion(track, mask):
    a = track[mask]
    return float(np.linalg.norm(a - a[0], axis=-1).max())


def describe(run, s, defs):
    t, pad, xyz, relative = s["t"], s["pad"], s["xyz"], s["relative"]
    housing = t >= 3.9
    program = s["program"]
    end_hold = program["peak_hold_end_s"]
    opening = program["opening_start_s"]
    cable = (t >= 5.25) & (t <= opening)
    rest = (t >= 0.8) & (t <= 1)
    bent = (t >= end_hold - 0.25) & (t <= end_hold)
    pause = (t >= program["main_motion_end_s"]) & (t <= end_hold)
    starting = (t >= 5.15) & (t <= 5.35)
    index = [d["name"] for d in defs].index("jacket_295")
    site = xyz[:, index]
    rel = relative[:, index]
    post = t >= (t[s["events"][2]] if s["events"][2] is not None else opening + 0.25)
    after = np.flatnonzero(post & (s["table_loads"][:, 2:].sum(axis=1) > 0.001))
    bad = s["health"]
    abs_width = s["width"] - np.median(s["width"][rest])
    centroid_split = np.abs(np.diff(s["contact_points"][:, :, :, 1], axis=2))[:, :, 0]
    binding = np.load(ASSET / "appearance/visual_to_physics.npz")
    jacket_ids = np.unique(binding["visual_faces"][binding["boundary_face_part_ids"] == 1])
    station = s["cfg"]["jacket_grasp_x_m"] - s["cfg"]["object_translation_m"][0]
    station += program["grasp_offset_m"]
    if program["grasp_offset_m"] != 0:
        target = np.array([station, -0.0016, 0.0016])
        nearest = jacket_ids[np.argmin(np.linalg.norm(binding["visual_rest_vertices_m"][jacket_ids] - target, axis=1))]
        source_id = int(binding["physics_vertex_indices"][nearest])
        site = np.load(run / "evaluator/vertices_m.npy", mmap_mode="r")[:, source_id]
        origin, axes = housing_frame(xyz)
        rel = np.einsum("tj,tjk->tk", site - origin, axes)
    wr = s["wrist"][:, 1]
    grip = Rotation.from_quat(wr[:, [4, 5, 6, 3]]).inv().apply(site - wr[:, :3])
    selected = jacket_ids[np.abs(binding["visual_rest_vertices_m"][jacket_ids, 0] - station) <= 0.012]
    span_states = np.load(run / "evaluator/vertices_m.npy", mmap_mode="r")[
        :, np.unique(binding["physics_vertex_indices"][selected])
    ]
    table_top = s["cfg"]["table_center_m"][2] + s["cfg"]["table_size_m"][2] / 2
    span_z = span_states[:, :, 2].min(axis=1) - table_top
    jacket_impact = np.flatnonzero(post & (s["table_loads"][:, 1] > 0.001))
    plug_impact = np.flatnonzero(post & (s["table_loads"][:, 3] > 0.001))
    local_pad_centroids = []
    for i, (names, mask) in enumerate(zip(s["info"]["link_names"], [housing, cable])):
        bounds = []
        for j, link in enumerate(PAD_LINKS):
            valid = mask & (pad[:, i, j] >= RESOLUTION["normal_load_n"])
            if not np.any(valid):
                bounds.append(None)
                continue
            pose = s["links"][valid, i, names.index(link)]
            local = (
                Rotation.from_quat(pose[:, [4, 5, 6, 3]]).inv().apply(s["contact_points"][valid, i, j] - pose[:, :3])
            )
            bounds.append([local.min(axis=0).tolist(), local.max(axis=0).tolist()])
        local_pad_centroids.append(bounds)
    clearance, plug_gap = pad_clearance(run, s)
    normal_alignment = {}
    if "contact_normal_resultant_n" in s:
        for i, (role, mask) in enumerate([("housing", housing), ("jacket", cable)]):
            # Both wrists hold their closing axes along world Y. Check the actual
            # rigid triangle normals carrying load, independently of link identity.
            loads = pad[mask, i]
            y = s["contact_normal_resultant_n"][mask, i, :, 1]
            valid = np.all(loads > 0, axis=1)
            if np.any(valid):
                fraction = y[valid] / loads[valid]
                normal_alignment[role] = {
                    "min_abs_axis_fraction": np.abs(fraction).min(axis=0).tolist(),
                    "signed_median": np.median(fraction, axis=0).tolist(),
                    "opposing_at_all_ticks": bool(np.all(np.prod(fraction, axis=1) < 0)),
                }
    movement = (t >= program["main_motion_start_s"]) & (t <= program["main_motion_end_s"] + 0.1)
    before_open = (t >= opening - 0.1) & (t <= opening)
    finger_ids = [s["info"]["link_names"][1].index(link) for link in PAD_LINKS]
    fingers = s["links"][:, 1, finger_ids, :3]
    velocity = np.gradient(fingers, t, axis=0)
    return {
        "station_rest_x_m": station,
        "closeup_marker_name": defs[index]["name"] if program["grasp_offset_m"] == 0 else "jacket_270",
        "pad_peak_translation_speed_mps": np.linalg.norm(velocity[movement], axis=-1).max(axis=0).tolist(),
        "pad_peak_lateral_speed_mps": np.max(np.abs(velocity[movement, :, 1]), axis=0).tolist(),
        "pad_peak_vertical_speed_mps": np.max(np.abs(velocity[movement, :, 2]), axis=0).tolist(),
        "measured_finger_centers_at_release_m": np.median(fingers[before_open], axis=0).tolist(),
        "site_world_change_xyz_m": (np.median(site[bent], axis=0) - np.median(site[starting], axis=0)).tolist(),
        "plug_world_z_at_peak_hold_m": float(np.median(xyz[bent, -1, 2])),
        "plug_world_z_change_to_peak_hold_m": float(np.median(xyz[bent, -1, 2]) - np.median(xyz[starting, -1, 2])),
        "unload_world_z_m": float(np.median(site[bent, 2]) - np.median(site[before_open, 2])),
        "final_quarter_second_hold_excursion_m": excursion(xyz[:, 5:], bent),
        "pad_normal_alignment": normal_alignment,
        "native_contact_centroid_bounds_in_pad_frame_m": local_pad_centroids,
        "jacket_supported_at_release": bool(s["table_loads"][np.flatnonzero(post)[0], 1] > 0.001),
        "minimum_grasp_span_skin_height_after_release_m": float(span_z[post].min()),
        "minimum_grasp_span_skin_height_during_pause_m": float(span_z[pause].min()),
        "first_jacket_table_contact_after_release_s": float(t[jacket_impact[0]]) if len(jacket_impact) else None,
        "first_plug_table_contact_after_release_s": float(t[plug_impact[0]]) if len(plug_impact) else None,
        "full_run_plug_table_peak_n": float(s["table_loads"][:, 3].max()),
        "pad_peak_post_withdrawal_n": float(pad[t >= program["withdrawal_end_s"], 1].max()),
        "jacket_centroid_separation_median_m": float(np.nanmedian(centroid_split[cable, 1])),
        "cable_marker_wrist_distance_at_pinch_m": float(np.linalg.norm(grip[np.flatnonzero(cable)[0]])),
        "free_sag_local_jacket_and_plug_z_m": np.median(
            (relative - relative[0])[(t >= 4) & (t <= 4.4)][:, [index, -1], 2], axis=0
        ).tolist(),
        "events_tick": s["events"],
        "events_s": [None if k is None else float(t[k]) for k in s["events"]],
        "housing_hold_range_n": [pad[housing, 0].min(axis=0).tolist(), pad[housing, 0].max(axis=0).tolist()],
        "housing_hold_median_n": np.median(pad[housing, 0], axis=0).tolist(),
        "cable_hold_range_n": [pad[cable, 1].min(axis=0).tolist(), pad[cable, 1].max(axis=0).tolist()],
        "cable_hold_median_n": np.median(pad[cable, 1], axis=0).tolist(),
        "max_wrong_part_n": float(
            max(s["loads"][:, 0, :, 1:].sum(axis=-1).max(), s["loads"][:, 1, :, [0, 2, 3]].max())
        ),
        "peak_pad_n": pad.max(axis=0).tolist(),
        "min_opposing_pad_centroid_y_separation_m": [
            float(np.nanmin(centroid_split[housing, 0])),
            float(np.nanmin(centroid_split[cable, 1])),
        ],
        "min_pad_table_clearance_m": clearance.tolist(),
        "minimum_finger_plug_distance_lower_bound_m": plug_gap,
        "peak_effective_pad_penetration_m": s["penetration"].max(axis=0).tolist(),
        "unloaded_width_m": float(np.median(s["width"][rest])),
        "squeeze_width_change_m": float(np.median(abs_width[(t >= 2.97) & (t <= 3.1)])),
        "peak_squeeze_width_change_m": float(np.max(np.abs(abs_width[(t >= 1) & (t <= 3.1)]))),
        "held_wrist_excursion_m": excursion(s["wrist"][:, 0, :3], housing),
        "local_jacket_bend_xyz_m": (np.median(rel[bent], axis=0) - np.median(rel[starting], axis=0)).tolist(),
        "material_point_slip_in_gripper_m": excursion(grip, cable),
        "local_plug_motion_after_release_m": excursion(relative[:, -1], post),
        "plug_table_peak_after_release_n": float(s["table_loads"][post, 3].max()),
        "first_distal_table_contact_after_release_s": float(t[after[0]]) if len(after) else None,
        "minimum_j": float(min(h["min_j"] for h in bad)),
        "substeps": len(bad),
        "unconverged": sum(not h["converged"] for h in bad),
        "nonfinite": sum(not h["finite"] for h in bad),
        "overflow": sum(h["overflow"] for h in bad),
        "unknown_contact": sum(h["unknown_mode"] or h["unexpected_link"] for h in bad),
    }


def difference(a, b, mask):
    events = [None if x is None or y is None else abs(x - y) for x, y in zip(a["events"], b["events"])]

    def norm(key, selection):
        return float(np.max(np.linalg.norm(a[key][mask][:, selection] - b[key][mask][:, selection], axis=-1)))

    result = {
        "max_width_m": float(np.max(np.abs(a["width"][mask] - b["width"][mask]))),
        "per_pad_max_error_n": np.max(np.abs(a["pad"][mask] - b["pad"][mask]), axis=0).tolist(),
        "max_pad_n": float(np.max(np.abs(a["pad"][mask] - b["pad"][mask]))),
        "max_world_landmark_m": norm("xyz", slice(None)),
        "max_local_cable_m": norm("relative", slice(5, -2)),
        "max_local_plug_m": norm("relative", -1),
        "event_differences_ticks": events,
    }
    result["within_resolution"] = bool(
        result["max_width_m"] <= RESOLUTION["housing_width_m"]
        and result["max_pad_n"] <= RESOLUTION["normal_load_n"]
        and max(result[k] for k in ["max_world_landmark_m", "max_local_cable_m", "max_local_plug_m"])
        <= RESOLUTION["position_m"]
        and all(d is not None and d <= 1 for d in events)
    )
    return result


def plot(s, defs, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = s["t"]
    program = s["program"]
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8.2, 8.2), layout="constrained")
    mask = (t >= 1) & (t <= 3.0)
    for j, label in enumerate(("left housing pad", "right housing pad")):
        ax1.plot(s["pad"][mask, 0, j], 1e3 * s["width"][mask], label=label)
    quantum = RESOLUTION["housing_width_m"]
    ax1.plot(
        s["pad"][mask, 0, 0],
        1e3 * quantum * np.rint(s["width"][mask] / quantum),
        linestyle="--",
        color="black",
        label="width sensor (0.1 mm resolution)",
    )
    ax1.set(xlabel="Pad normal load (N)", ylabel="Housing width (mm)")
    ax1.ticklabel_format(useOffset=False, style="plain")
    ax1.legend()
    for i, name in enumerate(("Housing", "Jacket")):
        for j, side in enumerate(("left", "right")):
            ax2.plot(t, s["pad"][:, i, j], label=f"{name} {side}")
    ax2.set(ylabel="Pad normal load (N)")
    ax2.legend(ncols=2)
    for name in ["root", "jacket_170", "jacket_295", "plug"]:
        i = [d["name"] for d in defs].index(name)
        p = s["relative"][:, i]
        ax3.plot(t, np.linalg.norm(p - p[0], axis=1) * 1e3, label=name)
    ax3.set(xlabel="Time (s)", ylabel="Displacement in housing frame (mm)")
    ax3.legend(ncols=2)
    for ax in (ax2, ax3):
        ax.axvspan(1, 3, color="#b7b7b7", alpha=0.14)
        ax.axvspan(program["main_motion_start_s"], program["main_motion_end_s"], color="#1a84a2", alpha=0.10)
        ax.axvline(program["opening_start_s"], color="#a94b3b", lw=1)
    ax2.set_title(
        f"Housing squeeze 1–3 s     •     Cable motion {program['main_motion_start_s']:g}–{program['main_motion_end_s']:.2f} s     •     Opening {program['opening_start_s']:g} s",
        fontsize=10,
    )
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main(capture, replay, refined):
    defs = landmarks(ASSET)
    runs = [capture, replay, refined]
    s, r, f = [load(run, defs) for run in runs]
    assert s["info"]["physics_substeps"] == r["info"]["physics_substeps"] < f["info"]["physics_substeps"]
    reference = (capture / "observations/commands.npz").read_bytes()
    assert all((run / "observations/commands.npz").read_bytes() == reference for run in runs)
    metrics = [describe(run, data, defs) for run, data in zip(runs, [s, r, f])]
    rep = difference(s, r, s["t"] >= 0)
    program = s["program"]
    fine = difference(s, f, (s["t"] >= 3) & (s["t"] <= program["opening_start_s"] + 0.25))
    m = metrics[0]
    requirements = {
        "healthy": all(
            d["minimum_j"] > 0 and not any(d[k] for k in ["unconverged", "nonfinite", "overflow", "unknown_contact"])
            for d in metrics
        ),
        "regions": all(d["max_wrong_part_n"] == 0 for d in metrics),
        "pad_faces": all(
            set(d["pad_normal_alignment"]) == {"housing", "jacket"}
            and all(
                v["opposing_at_all_ticks"] and min(v["min_abs_axis_fraction"]) > 0.65
                for v in d["pad_normal_alignment"].values()
            )
            for d in metrics
        ),
        "plug_free": all(
            d["full_run_plug_table_peak_n"] == 0 and d["minimum_finger_plug_distance_lower_bound_m"] > 0
            for d in metrics
        ),
        "housing_hold": min(m["housing_hold_range_n"][0]) >= RESOLUTION["normal_load_n"],
        "cable_hold": min(m["cable_hold_range_n"][0]) >= RESOLUTION["normal_load_n"],
        "wrist_still": m["held_wrist_excursion_m"] <= 0.001,
        "release": m["events_tick"][2] is not None and m["local_plug_motion_after_release_m"] > 0.001,
        "pad_table_clearance": np.min(m["min_pad_table_clearance_m"]) > 0,
        "replay": rep["within_resolution"],
        "refinement": fine["within_resolution"],
    }
    dy, dz = m["site_world_change_xyz_m"][1:]
    name = program["name"]
    if name in ("reference", "faster"):
        requirements["cable_sweep"] = m["local_jacket_bend_xyz_m"][1] > 0.015
    elif name == "vertical":
        requirements["vertical_lift"] = dz > 0.025 and abs(dy) < 0.002
        requirements["settled_clear_hold"] = (
            m["final_quarter_second_hold_excursion_m"] <= 0.001
            and m["minimum_grasp_span_skin_height_during_pause_m"] > 0.001
        )
        requirements["unload"] = m["unload_world_z_m"] > 0.006
    else:
        requirements["diagonal_lift"] = dz > 0.012 and dy > 0.012
        requirements["proximal_station"] = abs(m["station_rest_x_m"] - 0.25) < 1e-8
    if name == "faster":
        reference_dir = capture.parent / "calibration-1-reference"
        baseline = read_json(reference_dir / "validation/validation.json")["capture"]
        with (
            np.load(reference_dir / "observations/commands.npz") as orig,
            np.load(capture / "observations/commands.npz") as fast,
        ):
            c0, c1 = orig["commands"], fast["commands"]
            np.testing.assert_allclose(c0[:361], c1[:361], rtol=0, atol=1e-12)
            np.testing.assert_allclose(c0[:, 0], c1[:, 0], rtol=0, atol=1e-12)
            np.testing.assert_allclose(c0[426:], c1[426:], rtol=0, atol=1e-12)
            np.testing.assert_allclose(c0[360:427:3], c1[360:405:2], rtol=0, atol=1e-12)
        ratios = np.array(m["pad_peak_lateral_speed_mps"]) / baseline["pad_peak_lateral_speed_mps"]
        m["measured_speed_ratio_to_reference"] = ratios.tolist()
        m["peak_displacement_difference_to_reference_m"] = abs(dy - baseline["site_world_change_xyz_m"][1])
        m["release_pose_error_to_reference_m"] = float(
            np.max(
                np.linalg.norm(
                    np.array(m["measured_finger_centers_at_release_m"])
                    - baseline["measured_finger_centers_at_release_m"],
                    axis=1,
                )
            )
        )
        requirements["faster_measured_path"] = (
            np.all((ratios > 1.45) & (ratios < 1.55))
            and max(m["peak_displacement_difference_to_reference_m"], m["release_pose_error_to_reference_m"]) <= 0.001
        )
    if not min(m["cable_hold_range_n"][0]) >= RESOLUTION["normal_load_n"]:
        # Retain an inspectable diagnostic receipt if an attempted pinch fails.
        for values in metrics:
            for key in ["jacket_centroid_separation_median_m", "min_opposing_pad_centroid_y_separation_m"]:
                arr = np.atleast_1d(values[key])
                if not np.all(np.isfinite(arr)):
                    values[key] = None
    report = {
        "accepted": all(requirements.values()),
        "requirements": {k: bool(v) for k, v in requirements.items()},
        "measurement_resolution": RESOLUTION,
        "program": program,
        "geometry": s["geometry"],
        "capture": m,
        "overlap_at_native_load_centroid": pad_overlap(capture, ASSET),
        "replay": rep,
        "smaller_step_loaded": fine,
        "smaller_step_full": difference(s, f, s["t"] >= 0),
        "run_diagnostics": metrics,
        "run_paths": [str(run.resolve()) for run in runs],
    }
    dest = capture / "validation"
    dest.mkdir(exist_ok=True)
    (dest / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot(s, defs, dest / "signals.png")
    export(capture, ASSET)
    print(json.dumps(report, indent=2))
    return report["accepted"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("capture", "replay", "refined"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if main(args.capture, args.replay, args.refined) else 1)
