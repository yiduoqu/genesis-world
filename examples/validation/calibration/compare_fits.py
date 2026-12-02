"""Verify saved rollouts and compare all models on the same Genesis frames."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from calibration_profile import landmark_part_errors, load_profile
from fit_newton import landmark_error
from prepare_data import save_json


def read_receipt(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def grasp_error(measured, predicted, groups):
    if predicted.shape != measured.shape or not np.isfinite(predicted).all():
        raise ValueError(f"Invalid landmark rollout with shape {predicted.shape}")
    distance_mm = 1000 * np.linalg.norm(predicted - measured, axis=-1)
    parts = landmark_part_errors([distance_mm], groups)
    return {"frames": len(measured), "mean_mm": mean(parts.values()), "parts_mm": parts}


def measure_fit(prepared, paths, clock, groups, expected=None):
    clips = {}
    for clip, path in paths.items():
        with (
            np.load(prepared / clip / "source_measurements.npz") as source,
            np.load(path) as saved,
        ):
            positions = saved["marker_world_m"]
            times = saved["time_s"]
            if clock == "full":
                ticks = source["source_ticks"]
                positions, times = positions[ticks], times[ticks]
            reference_clock = "time_s" if clock == "relative" else "absolute_time_s"
            np.testing.assert_allclose(times, source[reference_clock], atol=1e-8, rtol=0)
            clips[clip] = grasp_error(source["marker_world_m"], positions, groups)
        if expected is not None:
            np.testing.assert_allclose(clips[clip]["mean_mm"], expected[clip]["mean_mm"])
    return summarize(clips)


def summarize(clips):
    return {
        "clips": clips,
        "mean_mm": mean(clip["mean_mm"] for clip in clips.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--phystwin", type=Path, required=True)
    parser.add_argument("--empm", type=Path, required=True)
    parser.add_argument("--newton", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    profile = load_profile(args.profile)
    report = {"grasp_windows": {}, "newton_full_recordings": None}
    grasp = report["grasp_windows"]
    stationary = {}
    for clip in profile.clips:
        with np.load(args.prepared / clip / "source_measurements.npz") as source:
            markers = source["marker_world_m"]
            stationary[clip] = grasp_error(markers, np.broadcast_to(markers[0], markers.shape), profile.parts)
    grasp["stationary"] = summarize(stationary)

    phys = read_receipt(args.phystwin / "result.json")
    if winner := phys.get("winner"):
        if phys["smoke_only"]:
            raise ValueError("A PhysTwin smoke run cannot be compared on full grasp windows")
        paths = {clip: args.phystwin / f"{clip}.npz" for clip in profile.clips}
        grasp["phystwin"] = measure_fit(args.prepared, paths, "absolute", profile.parts, winner["clips"])
        grasp["phystwin"].update(
            revision=phys["revision"],
            completed_epochs=len(phys["epochs"]),
            selected_epoch=winner["epoch"],
            status=phys["status"],
        )

    empm = read_receipt(args.empm / "result.json")
    if winner := empm.get("winner"):
        if empm["smoke_only"]:
            raise ValueError("An EMPM smoke run cannot be compared on full grasp windows")
        scores = {}
        for trial, row in enumerate(empm["trials"], start=1):
            if "mean_mm" not in row:
                continue
            if any(row["clips"][clip]["grid_boundary_frames"] for clip in profile.clips):
                raise ValueError(f"EMPM trial {trial} reached the numerical boundary")
            paths = {clip: args.empm / f"trial-{trial:02}" / f"{clip}.npz" for clip in profile.clips}
            result = measure_fit(args.prepared, paths, "relative", profile.parts, row["clips"])
            np.testing.assert_allclose(result["mean_mm"], row["mean_mm"])
            scores[trial] = result
        selected = empm["trials"].index(winner) + 1
        if selected != min(scores, key=lambda trial: scores[trial]["mean_mm"]):
            raise ValueError("Selected EMPM trial does not have the lowest verified score")
        grasp["empm"] = scores[selected]
        grasp["empm"].update(
            revision=empm["empm_revision"],
            status=empm["status"],
            attempted=len(empm["trials"]),
            selected_trial=selected,
            young_pa=winner["young_pa"],
            poisson_ratio=winner["poisson_ratio"],
            candidate_scores_mm={trial: result["mean_mm"] for trial, result in scores.items()},
        )

    newton = read_receipt(args.newton / "result.json")
    if winner := newton.get("winner"):
        scores = {}
        for row in newton["attempts"]:
            if row["status"] != "ok":
                continue
            value = format(row["value"], ".9g")
            candidate = args.newton / "search/hybrid" / value
            scored = {
                clip: landmark_error(
                    candidate / clip / "predictions.npz",
                    args.recordings / clip / "observations",
                    profile,
                )
                for clip in profile.clips
            }
            result = summarize(scored)
            np.testing.assert_allclose(result["mean_mm"], row["mean_mm"])
            scores[value] = result
        selected = format(winner["value"], ".9g")
        if selected != min(scores, key=lambda value: scores[value]["mean_mm"]):
            raise ValueError("Selected Newton candidate does not have the lowest verified score")
        candidate = args.newton / "search/hybrid" / selected
        paths = {clip: candidate / clip / "predictions.npz" for clip in profile.clips}
        grasp["newton"] = measure_fit(args.prepared, paths, "full", profile.parts)
        full = scores[selected].copy()
        full.update(
            attempted=len(newton["attempts"]),
            young_pa=winner["value"],
            target_mm=newton["target_mm"],
            target_met=all(row["mean_mm"] <= newton["target_mm"] for row in full["clips"].values()),
            candidate_scores_mm={value: result["mean_mm"] for value, result in scores.items()},
        )
        report["newton_full_recordings"] = full
    else:
        candidates = {}
        for path in sorted((args.newton / "search/hybrid").glob("*/*/predictions.npz")):
            clip, candidate = path.parent.name, path.parent.parent.name
            if clip in profile.clips:
                candidates.setdefault(candidate, {})[clip] = path
        report["newton_partial_candidates"] = {
            value: {
                "grasp_windows": measure_fit(args.prepared, paths, "full", profile.parts)["clips"],
                "full_recordings": {
                    clip: landmark_error(path, args.recordings / clip / "observations", profile)
                    for clip, path in paths.items()
                },
            }
            for value, paths in candidates.items()
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.out, report)
    for model, scores in grasp.items():
        print(f"{model}: {scores['mean_mm']:.2f} mm on {len(profile.clips)} synchronized grasp windows")
    if full := report["newton_full_recordings"]:
        print(f"newton: {full['mean_mm']:.2f} mm on full recordings ({full['attempted']} attempts)")


if __name__ == "__main__":
    main()
