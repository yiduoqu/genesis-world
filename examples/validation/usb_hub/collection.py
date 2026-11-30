"""Verify the frozen split, common apparatus and individual clip receipts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from observations import signals


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refinement_phases(clip, report, times):
    """Locate peak errors before grasp, across loading and after jacket release."""
    markers = read(clip / "observations/landmarks.json")
    coarse, fine = (
        signals(np.load(folder / "evaluator/vertices_m.npy", mmap_mode="r"), markers)
        for folder in (clip, clip / "validation/half-step")
    )
    world_mm = 1000 * np.linalg.norm(coarse[0] - fine[0], axis=-1)
    local_mm = 1000 * np.linalg.norm(coarse[2] - fine[2], axis=-1)
    masks = {
        "all": times >= 0,
        "preload": times < 3,
        "loaded": (times >= 3) & (times <= report["program"]["opening_start_s"] + 0.25),
        "free": times >= report["capture"]["events_s"][2],
    }
    result = {}
    for phase, mask in masks.items():
        peaks = {}
        for channel, values, selection in (
            ("world", world_mm, slice(None)),
            ("cable", local_mm, slice(5, -2)),
            ("plug", local_mm, slice(-1, None)),
        ):
            difference = values[mask, selection]
            t, marker = np.unravel_index(np.argmax(difference), difference.shape)
            peaks[channel] = {
                "max_mm": float(difference[t, marker]),
                "time_s": float(times[mask][t]),
                "marker": markers[selection][marker]["name"],
            }
        result[phase] = peaks
    return result


def check(root):
    lock = read(Path(__file__).with_name("collection-lock.json"))
    assert lock == read(root / "split.json")
    reference = root / lock["calibration"][0]["id"]
    base_app = read(reference / "observations/apparatus.json")
    base_camera = read(reference / "observations/cameras.json")
    base_obs = reference / "observations"
    with np.load(base_obs / "sensors.npz") as data:
        base_preload = np.median(data["pad_normal_load_n"][309:322], axis=0)
        base_pose = np.median(data["pad_link_position_m"][309:322], axis=0)
    result = {}
    cmd_ids = set()
    for split in ["calibration", "held_out"]:
        for entry in lock[split]:
            clip = root / entry["id"]
            obs, ev, val = clip / "observations", clip / "evaluator", clip / "validation"
            meta = read(obs / "recording.json")
            report = read(val / "validation.json")
            media = read(val / "media.json")
            info = read(ev / "run.json")
            cfg = read(ev / "workcell.json")
            cfg["substeps"] = info["physics_substeps"]
            signature = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            assert signature == lock["physical_config_sha256"]
            assert read(obs / "apparatus.json") == base_app and read(obs / "cameras.json") == base_camera
            assert (obs / "landmarks.json").read_bytes() == (base_obs / "landmarks.json").read_bytes()
            assert digest(obs / "geometry/final_mesh.mesh") == lock["mesh_sha256"]
            assert digest(ev / "play_g2.pads.urdf") == digest(reference / "evaluator/play_g2.pads.urdf")
            with np.load(ev / "material.npz") as material, np.load(reference / "evaluator/material.npz") as base:
                assert set(material.files) == set(base.files)
                for key in material.files:
                    np.testing.assert_array_equal(material[key], base[key])
            assert meta["program"]["designation"] == ("calibration" if split == "calibration" else "held-out")
            with np.load(obs / "commands.npz") as data:
                commands = data["commands"].astype("<f8", copy=False)
                assert commands.shape == (entry["ticks"], 2, 8)
                h = hashlib.sha256(commands.tobytes()).hexdigest()
                assert h == entry["commands_f64_sha256"] and h not in cmd_ids
                cmd_ids.add(h)
            assert report["accepted"] and all(report["requirements"].values())
            assert (
                info["physics_substeps"] == 12 and read(val / "half-step/evaluator/run.json")["physics_substeps"] == 24
            )
            assert read(val / "same-step/evaluator/run.json")["physics_substeps"] == 12
            assert (clip / "replay.sh").stat().st_mode & 0o111
            assert digest(clip / "common-observations.tar.gz") == (val / "archive.sha256").read_text().split()[0]
            with np.load(obs / "sensors.npz") as data:
                preload = np.median(data["pad_normal_load_n"][309:322], axis=0)
                pose = np.median(data["pad_link_position_m"][309:322], axis=0)
                phases = refinement_phases(clip, report, data["time_s"])
            (val / "refinement-phases.json").write_text(json.dumps(phases, indent=2) + "\n")
            if split == "calibration":
                assert np.max(np.abs(preload - base_preload)) <= base_app["resolution"]["normal_load_n"] + 1e-12
                assert np.max(np.linalg.norm(pose - base_pose, axis=-1)) <= base_app["resolution"]["position_m"]
            m = report["capture"]
            result[clip.name] = {
                "designation": meta["program"]["designation"],
                "duration_s": meta["duration_s"],
                "control_ticks": entry["ticks"],
                "frames_per_camera": media["overview"]["frames"],
                "events_s": m["events_s"],
                "preload_per_pad_n": preload.tolist(),
                "housing_hold_median_n": m["housing_hold_median_n"],
                "jacket_hold_median_n": m["cable_hold_median_n"],
                "site_travel_xyz_m": m["site_world_change_xyz_m"],
                "site_station_x_m": m["station_rest_x_m"],
                "plug_hold_height_m": m["plug_world_z_at_peak_hold_m"],
                "plug_release_excursion_m": m["local_plug_motion_after_release_m"],
                "housing_width_squeeze_change_m": m["squeeze_width_change_m"],
                "jacket_marker_excursion_in_gripper_m": m["material_point_slip_in_gripper_m"],
                "grasp_span_clearance_at_peak_hold_m": m["minimum_grasp_span_skin_height_during_pause_m"],
                "pre_release_unload_m": m["unload_world_z_m"],
                "hold_last_quarter_second_excursion_m": m["final_quarter_second_hold_excursion_m"],
                "pad_lateral_speed_mps": m["pad_peak_lateral_speed_mps"],
                "pad_vertical_speed_mps": m["pad_peak_vertical_speed_mps"],
                "speed_ratio_to_reference": m.get("measured_speed_ratio_to_reference"),
                "replay": report["replay"],
                "half_step": report["smaller_step_loaded"],
                "half_step_full_recording": report["smaller_step_full"],
                "min_pad_clearance_m": float(np.min(m["min_pad_table_clearance_m"])),
                "acquisition_commit": info["git_commit"],
                "command_array_sha256": h,
                "observation_archive_sha256": digest(clip / "common-observations.tar.gz"),
            }
    assert len(cmd_ids) == 4
    (root / "collection-receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path)
    print(json.dumps(check(parser.parse_args().collection), indent=2))
