"""Training replays of the Clawhauser hybrid model for the shared workflow's `fit_newton.py`."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from replay_model import HUB

HERE = Path(__file__).parent
TRAIN = ("calibration-1-tail-bend", "calibration-2-loop-lift", "calibration-3-tail-squeeze")
HELDOUT = "held-out-tail-tip-diagonal"
# The part each arm's two pads hold: the loop arm the loop and clasp, the tail arm the tail.
HELD_PART = (2, 0)


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs_fingerprint():
    own = [HERE / name for name in ("backend.py", "replay_model.py", "fit_campaign.py", "rgb_probes.json")]
    shared = [HUB / name for name in ("backend.py", "replay_model.py", "replay_kernels.py", "surface_contact.py")]
    return {f"{file.parent.name}/{file.name}": checksum(file) for file in own + shared}


def command(log, script, *args):
    with log.open("w") as out:
        subprocess.run(
            [sys.executable, str(HERE / script), *map(str, args)], stdout=out, stderr=subprocess.STDOUT, check=True
        )


def case_dir(a, model, value):
    return a.run / "search" / model / format(value, ".9g")


def grip(prediction, observation):
    """Predicted load of every pad on the part it holds, from the main motion to the opening."""
    program = json.loads((observation / "recording.json").read_text())["program"]
    with np.load(prediction) as roll:
        t, forces = roll["time_s"], roll["pad_normal_by_region_n"]
    held = np.stack((forces[:, :2, HELD_PART[0]], forces[:, 2:, HELD_PART[1]]), axis=1)
    window = (t >= program["main_motion_start_s"]) & (t < program["opening_start_s"])
    return {
        "window_s": [program["main_motion_start_s"], program["opening_start_s"]],
        "median_per_pad_n": np.median(held[window], axis=0).tolist(),
        "minimum_per_pad_n": held[window].min(axis=0).tolist(),
        "all_pads_loaded_fraction": float((held[window] >= 0.05).all(axis=(1, 2)).mean()),
    }


def train(a, model, value):
    path = case_dir(a, model, value)
    path.mkdir(parents=True, exist_ok=True)
    input_sha = inputs_fingerprint()
    if (path / "training.json").exists():
        if json.loads((path / "training.json").read_text())["input_sha256"] != input_sha:
            raise ValueError(f"Use a new run directory for changed inputs: {path}")
        return
    receipt = {"model": model, "value": value, "device": a.device, "contact": {}, "input_sha256": input_sha}
    start = time.monotonic()
    try:
        command(
            path / "export.log",
            "backend.py",
            "export",
            "--asset-root",
            a.repo,
            "--clip-dir",
            a.recordings / TRAIN[0],
            "--model",
            model,
            "--param",
            value,
            "--model-dir",
            path / "asset",
        )
        for clip in TRAIN:
            (path / clip).mkdir(exist_ok=True)
            command(
                path / clip / "simulation.log",
                "backend.py",
                "replay",
                "--asset-root",
                a.repo,
                "--clip-dir",
                a.recordings / clip,
                "--model-dir",
                path / "asset",
                "--out",
                path / clip / "predictions.npz",
                "--device",
                a.device,
            )
            receipt["contact"][clip] = grip(path / clip / "predictions.npz", a.recordings / clip / "observations")
        receipt["status"] = "ok"
    except (subprocess.CalledProcessError, ValueError) as error:
        receipt.update(status="failed", error=str(error))
    receipt["runtime_s"] = time.monotonic() - start
    save(path / "training.json", receipt)
    print(model, value, receipt["status"], flush=True)
