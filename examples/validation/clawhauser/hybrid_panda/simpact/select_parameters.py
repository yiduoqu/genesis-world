"""Record the calibrated parameters the SIMPACT hanging campaign runs each object model with.

Each model's parameters are its fit's own winner, as the three calibration runners read them:
the hybrid search's lowest-error Young's modulus and its exported asset, the PhysTwin checkpoint's
best epoch, and the offline EMPM fit's selected iteration. The output names the files and their
SHA-256 so every execution of the campaign can be traced to them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hybrid(fit: Path, attempts: int) -> dict:
    receipt = json.loads((fit / "result.json").read_text())
    winner = receipt["winner"]
    if winner is None or winner["model"] != "hybrid" or winner["status"] != "ok":
        raise ValueError("The hybrid fit has no completed winner")
    # fit_newton.py tries five values and stops early once one meets the target on every clip.
    if len(receipt["attempts"]) < attempts and not any(row.get("target_met") for row in receipt["attempts"]):
        raise ValueError(f"The hybrid fit has tried {len(receipt['attempts'])} of {attempts} values")
    asset = fit / "search/hybrid" / format(winner["value"], ".9g") / "asset"
    return {
        "fit_dir": str(fit.resolve()),
        "receipt_sha256": digest(fit / "result.json"),
        "asset_dir": str(asset.resolve()),
        "asset_sha256": {p.name: digest(p) for p in sorted(asset.iterdir()) if p.is_file()},
        "plush_young_pa": winner["value"],
        "mean_calibration_mm": winner.get("mean_mm"),
        "tried_young_pa": sorted(row["value"] for row in receipt["attempts"]),
    }


def mass_spring(fit: Path, prepared: Path, observations: Path) -> dict:
    receipt = json.loads((fit / "result.json").read_text())
    if receipt["status"] != "complete" or receipt["smoke_only"] or not receipt.get("winner"):
        raise ValueError("The PhysTwin fit is not complete")
    return {
        "fit_dir": str(fit.resolve()),
        "prepared": str(prepared.resolve()),
        "observations": str(observations.resolve()),
        "receipt_sha256": digest(fit / "result.json"),
        "checkpoint_sha256": digest(fit / "best_model.npz"),
        "selected_epoch": receipt["winner"]["epoch"],
        "mean_calibration_mm": receipt["winner"]["mean_mm"],
    }


def mpm(result: Path) -> dict:
    receipt = json.loads(result.read_text())
    if receipt["status"] != "complete" or receipt["method"] != "offline_adamw" or not receipt.get("winner"):
        raise ValueError("The offline EMPM fit is not complete")
    return {
        "result": str(result.resolve()),
        "receipt_sha256": digest(result),
        "young_pa": receipt["winner"]["young_pa"],
        "poisson_ratio": receipt["winner"]["poisson_ratio"],
        "selected_iteration": receipt["selected_iteration"],
        "mean_calibration_mm": receipt["winner"].get("mean_mm"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--calibration", type=Path, required=True, help="The calibration results directory")
    parser.add_argument("--hybrid", default="newton/fit01")
    parser.add_argument("--hybrid-attempts", type=int, default=5, help="Values the hybrid search must have tried")
    parser.add_argument("--phystwin", default="phystwin/official-fit")
    parser.add_argument("--empm", default="empm/offline-fit-20-frames/result.json")
    parser.add_argument("--prepared", default="contact-data", help="PhysTwin's prepared training data")
    parser.add_argument("--observations", type=Path, help="The first training clip's observations, for PhysTwin")
    parser.add_argument("--models", nargs="+", choices=("hybrid", "mass_spring", "mpm"), default=["hybrid", "mass_spring", "mpm"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if "mass_spring" in args.models and args.observations is None:
        parser.error("the mass-spring model needs --observations")
    root = args.calibration
    readers = {
        "hybrid": lambda: hybrid(root / args.hybrid, args.hybrid_attempts),
        "mass_spring": lambda: mass_spring(root / args.phystwin, root / args.prepared, args.observations),
        "mpm": lambda: mpm(root / args.empm),
    }
    selected = {
        "schema": "clawhauser-simpact-parameters-v1",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **{model: readers[model]() for model in args.models},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(selected, indent=2) + "\n")
    print(json.dumps({k: {"young_pa": v.get("plush_young_pa", v.get("young_pa")), "mean_mm": v.get("mean_calibration_mm")} for k, v in selected.items() if isinstance(v, dict)}))


if __name__ == "__main__":
    main()
