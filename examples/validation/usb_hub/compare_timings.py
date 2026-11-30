"""Compare post-warm-up physics costs and check the uninstrumented replay endpoint."""
import argparse
import json
from pathlib import Path

import numpy as np


def measurements(run):
    timed = run.with_name(run.name + "-timing") / "evaluator"
    raw = json.loads((timed / "physics-only.json").read_text())
    info = json.loads((run / "evaluator/run.json").read_text())
    assert info["physics_substeps"] == raw["substeps_per_tick"] and info["steps"] == raw["steps"]
    assert (timed.parent / "observations/commands.npz").read_bytes() == (run / "observations/commands.npz").read_bytes()
    last = np.load(run / "evaluator/vertices_m.npy", mmap_mode="r")[-1]
    with np.load(timed / "timing_endpoint.npz") as end:
        displacement = np.linalg.norm(end["vertices_m"] - last, axis=1)
    windows = {}
    for label, (begin, stop) in raw["windows_control_ticks"].items():
        wall = np.asarray(raw["window_tick_wall_s"][label])
        assert len(wall) == stop - begin and np.all(np.isfinite(wall) & (wall > 0))
        windows[label] = {
            "control_ticks": len(wall),
            "mean_ms_per_substep": float(wall.mean() * 1000 / raw["substeps_per_tick"]),
            "median_ms_per_control_tick": float(np.median(wall) * 1000),
            "p95_ms_per_control_tick": float(np.quantile(wall, 0.95) * 1000),
            "wall_seconds_per_simulated_second": float(wall.mean() * 60),
        }
    return {
        "gpu": raw["gpu"], "physics_hz": 60 * raw["substeps_per_tick"], "windows": windows,
        "endpoint_max_m": float(displacement.max()), "endpoint_rms_m": float(np.sqrt(np.mean(displacement**2))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = {name: measurements(args.runs / name) for name in ("direct64", "gx64", "gx64-fine", "gx32")}
    assert len({value["gpu"] for value in records.values()}) == 1
    for entry in records.values():
        for phase, metrics in entry["windows"].items():
            metrics["speedup_vs_direct64_720_per_simulated_second"] = (
                records["direct64"]["windows"][phase]["wall_seconds_per_simulated_second"]
                / metrics["wall_seconds_per_simulated_second"]
            )
    args.output.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
