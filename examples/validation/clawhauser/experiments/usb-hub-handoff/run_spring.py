"""Replay the delivered asset or repeat its three-clip stiffness search."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import mean

import fit_campaign as fit
import newton
import numpy as np
import warp as wp


ROOT = Path(__file__).resolve().parents[1]
MODEL = "mass_spring"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true", help="Replay two control ticks on CUDA")
    modes.add_argument("--cpu-smoke", action="store_true", help="Replay two control ticks on CPU")
    modes.add_argument("--refit", action="store_true", help="Repeat the original CUDA spring parameter search")
    parser.add_argument("--out", type=Path, help="New or empty output directory")
    a = parser.parse_args()
    a.repo, a.recordings = ROOT / "code/planner", ROOT / "recordings"
    a.device = "cpu" if a.cpu_smoke else "cuda:0"
    mode = "smoke" if a.smoke or a.cpu_smoke else ("refit" if a.refit else "selected")
    if not Path(newton.__file__).resolve().is_relative_to(ROOT / "code/newton"):
        raise RuntimeError("Run through run-gpu.sh to use the bundled Newton source")
    device = wp.get_device(a.device)
    if not a.cpu_smoke and not device.is_cuda:
        raise RuntimeError("This mode requires a visible CUDA GPU")
    asset = ROOT / "asset"
    metadata = json.loads((asset / "model.json").read_text())
    if metadata["model"] != MODEL or metadata["format_version"] != 3:
        raise ValueError("Expected the format-3 exported mass-spring model in asset/")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    a.run = a.out.resolve() if a.out else ROOT / "runs" / f"{mode}-{timestamp}"
    a.run.mkdir(parents=True, exist_ok=True)
    if any(a.run.iterdir()):
        raise ValueError(f"Use an empty output directory: {a.run}")
    print(f"{mode} on {a.device} ({device.name}), writing to {a.run}", flush=True)
    result = dict(mode=mode, device=a.device, device_name=device.name, warp_version=wp.__version__)
    if mode == "smoke":
        pred = a.run / "predictions.npz"
        fit.command(a.run/"simulation.log", "backend.py", "replay", "--asset-root", a.repo,
                    "--clip-dir", a.recordings/fit.TRAIN[0], "--model-dir", asset,
                    "--out", pred, "--device", a.device, "--limit-ticks", 2)
        with np.load(pred) as data:
            for key, shape in (("rgb_probe_world_m", (3, 71, 3)), ("pad_normal_load_n", (3, 2, 2))):
                if data[key].shape != shape or not np.isfinite(data[key]).all():
                    raise ValueError(f"Unexpected {key} in smoke replay")
        result.update(clip=fit.TRAIN[0], control_ticks=2, parameter=metadata["value"])
    elif mode == "refit":
        values = fit.coarse(MODEL)
        for value in values:
            fit.train(a, MODEL, value)
        extra = fit.refinements(a, MODEL)
        for value in extra:
            fit.train(a, MODEL, value)
        ranked = fit.ranking(a, MODEL, values + extra)
        result.update(tested_values=values + extra, successful_candidates=len(ranked),
                      winner=ranked[0], winning_asset=str(fit.case_dir(a, MODEL, ranked[0]["value"]) /
                                                         "asset"))
    else:
        scores = {}
        for clip in fit.TRAIN:
            print(f"Replaying {clip}", flush=True)
            scores[clip] = fit.replay(a, asset, clip, a.run / clip, a.device)
        loss = mean(scores.values())
        if not math.isfinite(loss):
            raise ValueError("Nonfinite mean RGB score")
        result.update(parameter=metadata["value"], model_sha256=fit.checksum(asset/"model.json"),
                      clips=scores, **{fit.SCORE:loss})
    fit.save(a.run / "result.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
