"""Calibrate the hybrid Newton replay on the handoff's training recordings."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
from calibration_profile import landmark_part_errors, load_profile
from prepare_data import checksum


def landmark_error(prediction, observation, profile):
    with (
        np.load(prediction) as simulated,
        np.load(observation / "sensors.npz") as recorded,
    ):
        np.testing.assert_allclose(simulated["time_s"], recorded["time_s"], atol=1e-8, rtol=0)
        displacement = simulated["marker_world_m"] - recorded["marker_world_m"]
    if not np.isfinite(displacement).all():
        raise ValueError("Nonfinite landmark displacement")
    error = 1000 * np.linalg.norm(displacement, axis=-1)
    program = json.loads((observation / "recording.json").read_text())["program"]
    boundaries = np.array([profile.score_start_s, program["main_motion_start_s"], program["opening_start_s"]])
    phase = np.searchsorted(boundaries, np.arange(len(error)) / profile.control_hz, side="right")
    parts = landmark_part_errors([error[phase == i] for i in (1, 2, 3)], profile.parts)
    return {
        "mean_mm": mean(parts.values()),
        "parts_mm": parts,
        "p95_mm": float(np.percentile(error[phase > 0], 95)),
    }


def next_value(attempts, prior):
    initial = [prior, prior / 10, prior * 10]
    if len(attempts) < len(initial):
        return initial[len(attempts)]
    valid = sorted((r for r in attempts if r["status"] == "ok"), key=lambda r: r["mean_mm"])
    if not valid:
        return (prior / 3, prior * 10 / 3)[len(attempts) - len(initial)]
    tried = sorted(row["value"] for row in attempts)
    best = valid[0]["value"]
    index = tried.index(best)
    low = tried[index - 1] if index > 0 else best / 10
    high = tried[index + 1] if index < len(tried) - 1 else best * 10
    return math.sqrt(best * (high if high / best >= best / low else low))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--planner", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--target-mm", type=float, default=5)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    profile = load_profile(args.profile)
    handoff, planner, out = (path.resolve() for path in (args.handoff, args.planner, args.out))
    code = handoff / "code"
    paths = [
        code / "newton",
        code / "planner",
        code / "calibration",
        planner,
        planner / "examples/10_heterogeneous",
    ]
    sys.path[:0] = list(map(str, paths))
    os.environ["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    import fit_campaign as fit

    if tuple(fit.TRAIN) != profile.clips:
        raise ValueError("Handoff training split does not match the profile")
    out.mkdir(parents=True, exist_ok=True)
    campaign = SimpleNamespace(run=out, repo=planner, recordings=handoff / "recordings", device=args.device)
    if args.smoke:
        clip = campaign.recordings / profile.clips[0]
        fit.command(
            out / "export.log",
            "backend.py",
            "export",
            "--asset-root",
            planner,
            "--clip-dir",
            clip,
            "--model",
            "hybrid",
            "--param",
            profile.newton_young_prior_pa,
            "--model-dir",
            out / "asset",
        )
        fit.command(
            out / "simulation.log",
            "backend.py",
            "replay",
            "--asset-root",
            planner,
            "--clip-dir",
            clip,
            "--model-dir",
            out / "asset",
            "--device",
            args.device,
            "--limit-ticks",
            2,
            "--out",
            out / "predictions.npz",
        )
        with np.load(out / "predictions.npz") as data, np.load(clip / "observations/sensors.npz") as recorded:
            if (
                data["marker_world_m"].shape != recorded["marker_world_m"][:3].shape
                or not np.isfinite(data["marker_world_m"]).all()
            ):
                raise ValueError("Invalid Newton smoke trajectory")
        print("Hybrid Newton smoke passed (two control ticks)", flush=True)
        return
    attempts = []
    for _ in range(5):
        value = next_value(attempts, profile.newton_young_prior_pa)
        fit.train(campaign, "hybrid", value)
        case = fit.case_dir(campaign, "hybrid", value)
        row = json.loads((case / "training.json").read_text())
        if row["status"] == "ok":
            clips = {
                clip: landmark_error(
                    case / clip / "predictions.npz",
                    campaign.recordings / clip / "observations",
                    profile,
                )
                for clip in profile.clips
            }
            row.update(
                landmarks=clips,
                mean_mm=mean(c["mean_mm"] for c in clips.values()),
                target_met=all(c["mean_mm"] <= args.target_mm for c in clips.values()),
            )
        attempts.append(row)
        valid = [result for result in attempts if result["status"] == "ok"]
        winner = min(valid, key=lambda result: result["mean_mm"], default=None)
        fit.save(
            out / "result.json",
            {
                "attempts": attempts,
                "winner": winner,
                "target_mm": args.target_mm,
                "heldout_used": False,
                "landmark_sources": {
                    clip: checksum(campaign.recordings / clip / "observations/sensors.npz") for clip in profile.clips
                },
            },
        )
        print(json.dumps(row, allow_nan=False), flush=True)
        if row.get("target_met", False):
            break
    if winner is None:
        raise RuntimeError("All Newton parameter attempts failed")


if __name__ == "__main__":
    main()
