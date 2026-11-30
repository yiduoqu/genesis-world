"""Compare independently initialized command replays, keeping the archived sensor resolutions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from observations import landmarks
from validate import ASSET, describe, difference, load


def read(p):
    return json.loads(p.read_text())


def pixel_errors(a, b, defs):
    """Intersect depth-tested visibility before comparing measured pixel positions."""
    result = {}
    roles = np.asarray([v["part_id"] for v in defs])
    for camera in ("overview", "closeup"):
        np.testing.assert_array_equal(a["tick"], b["tick"])
        np.testing.assert_array_equal(a["names"], b["names"])
        av, bv = a[camera + "_visible"], b[camera + "_visible"]
        delta = np.abs(a[camera + "_uv"].astype(float) - b[camera + "_uv"])
        camera_result = {}
        for name, window in (
            ("settling", a["time_s"] < 2.35),
            ("loaded", (a["time_s"] >= 3) & (a["time_s"] <= 7.75)),
            ("post_release", a["time_s"] >= 7.62),
            ("all", a["time_s"] >= 0),
        ):
            channels = {}
            for part, index in (("jacket", 1), ("plug", 3)):
                mask = window[:, None] & (roles == index)[None, :]
                shared = mask & av & bv
                n = int(shared.sum())
                channels[part] = {
                    "shared_visible_count": n,
                    "reference_visible": int((mask & av).sum()),
                    "candidate_visible": int((mask & bv).sum()),
                    "visibility_disagreements": int((mask & (av != bv)).sum()),
                    "max_error_in_either_axis_px": float(delta[shared].max()) if n else None,
                    "mean_euclidean_error_px": float(np.linalg.norm(delta[shared], axis=-1).mean()) if n else None,
                    "fraction_within_one_pixel_per_axis": float((delta[shared].max(axis=-1) <= 1).mean())
                    if n
                    else None,
                }
            camera_result[name] = channels
        result[camera] = camera_result
    return result


def report(reference, candidate, output):
    df = landmarks(ASSET)
    ref, test = (load(folder, df) for folder in [reference, candidate])
    np.testing.assert_array_equal(ref["t"], test["t"])
    cmd = Path("observations/commands.npz")
    assert (reference / cmd).read_bytes() == (candidate / cmd).read_bytes()
    t = ref["t"]
    phases = {
        "all": t >= 0,
        "initial_settling": t < 2.35,
        "squeeze": (t >= 1) & (t <= 3),
        "loaded": (t >= 3) & (t <= 7.75),
        "post_release": t >= 7.62,
    }
    phases_result = {}
    for phase, mask in phases.items():
        d = difference(ref, test, mask)
        d["rms_per_pad_n"] = np.sqrt(np.mean((ref["pad"][mask] - test["pad"][mask]) ** 2, axis=0)).tolist()
        d["rms_local_plug_m"] = float(
            np.sqrt(np.mean(np.linalg.norm(ref["relative"][mask, -1] - test["relative"][mask, -1], axis=-1) ** 2))
        )
        phases_result[phase] = d
    metrics = describe(candidate, test, df)
    keep = (
        "events_tick",
        "events_s",
        "housing_hold_median_n",
        "cable_hold_median_n",
        "housing_hold_range_n",
        "cable_hold_range_n",
        "local_jacket_bend_xyz_m",
        "material_point_slip_in_gripper_m",
        "local_plug_motion_after_release_m",
        "unloaded_width_m",
        "squeeze_width_change_m",
        "minimum_j",
        "nonfinite",
        "unconverged",
        "max_wrong_part_n",
        "full_run_plug_table_peak_n",
    )
    health = test["health"]
    duration = np.asarray([x["physics_s"] for x in health if x["warm_sample"]])
    checks = {
        "substeps": len(health),
        "fem_predictor_substeps": sum(r["fem_converged"] is not None for r in health),
        "fem_failed": sum(r["fem_converged"] is False for r in health),
        "fem_pcg_failed": sum(r["fem_pcg_active"] is True for r in health),
        "contact_solve_substeps": sum(r["contact_solve_executed"] for r in health),
        "sap_failed": sum(not r["sap_converged"] for r in health),
        "pcg_budget_exhausted": sum(any(r["pcg_budget_exhausted"]) for r in health),
        "linesearch_budget_exhausted": sum(any(r["linesearch_budget_exhausted"]) for r in health),
        "max_snap_rows": max(r["snap_rows"] for r in health),
        "max_fem_last_newton_rms_m": max(
            (r["fem_last_newton_rms_m"] for r in health if r["fem_last_newton_rms_m"] is not None),
            default=None,
        ),
    }
    pixels = None
    if (candidate / "observations/image_tracks.npz").exists() and (
        reference / "observations/image_tracks.npz"
    ).exists():
        with (
            np.load(reference / "observations/image_tracks.npz") as a,
            np.load(candidate / "observations/image_tracks.npz") as b,
        ):
            pixels = pixel_errors(a, b, df)
    data = {
        "reference": str(reference.resolve()),
        "candidate": str(candidate.resolve()),
        "commits": [ref["info"]["git_commit"], test["info"]["git_commit"]],
        "command_file_sha256": hashlib.sha256((candidate / cmd).read_bytes()).hexdigest(),
        "settings": read(candidate / "evaluator/settings.json"),
        "phases": phases_result,
        "measures": {k: metrics[k] for k in keep},
        "solver_health": checks,
        "visible_tracks": pixels,
        "synchronized_physics_wall_time": {
            "timed_substeps": len(duration),
            "median_ms": float(np.median(duration) * 1000),
            "mean_ms": float(duration.mean() * 1000),
            "p95_ms": float(np.quantile(duration, 0.95) * 1000),
            "total_s": float(duration.sum()),
            "wall_seconds_per_simulated_second": float(duration.mean() * 60 * test["info"]["physics_substeps"]),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "candidate", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report(args.reference, args.candidate, args.output)
