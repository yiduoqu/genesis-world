"""Fit homogeneous EMPM elastic parameters by offline trajectory backpropagation."""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
from contextlib import nullcontext
from math import sqrt
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np
import torch
from calibration_profile import load_profile
from prepare_data import checksum, save_json
from run_empm import POISSON_BOUNDS, UPSTREAM, build_replay, check_checkout, replay

STOP_LR = 1e-5
ADAM_BETAS = (0.9, 0.999)


def material_ceiling(young_pa, poisson, max_iterations, lr, young_limit, poisson_limit):
    """Upper bound on values reachable by the configured AdamW updates."""
    beta1, beta2 = ADAM_BETAS
    ratio = beta1 * beta1 / beta2
    # Cauchy-Schwarz bounds the ratio of the bias-corrected first moment
    # to the square root of the second moment for any gradient history.
    travel = 0.0
    for step in range(1, max_iterations + 1):
        weights = (1 - beta1) / (1 - beta1**step)
        geometric_sum = (1 - ratio**step) / (1 - ratio)
        travel += lr * weights * sqrt((1 - beta2**step) * geometric_sum / (1 - beta2))
    # The scheduler can only lower lr. Allow for float32 accumulation in
    # the optimizer and for rounding on each write of the parameters.
    young_mpa = young_pa / 1e6
    scale = max(1.0, abs(young_mpa), abs(poisson)) + travel
    margin = (max_iterations + 1) * 2**-23 * scale
    distance = 1.01 * travel + margin
    return min(young_limit, (young_mpa + distance) * 1e6), min(poisson_limit, poisson + distance)


def input_digests(prepared, recordings, clips):
    digests = {}
    for clip in clips:
        inputs = {
            "measurements": prepared / clip / "source_measurements.npz",
            "initial_mesh": prepared / clip / "initial_vertices_world_m.npy",
            "controllers": prepared / clip / "final_data.pkl",
        }
        observations = recordings / clip / "observations"
        for key, name in (
            ("sensors", "sensors.npz"),
            ("apparatus", "apparatus.json"),
            ("landmarks", "landmarks.json"),
            ("rest_mesh", "geometry/final_mesh.mesh"),
        ):
            inputs[key] = observations / name
        digests[clip] = {key: checksum(path) for key, path in inputs.items()}
    return digests


def save_checkpoint(out, receipt, parameters, optimizer, scheduler, pending):
    # Publish the optimizer and its receipt together. A restart rebuilds
    # result.json from this checkpoint if it was interrupted during publication.
    temporary = out / "checkpoint.pt.tmp"
    torch.save(
        {
            "receipt": receipt,
            "parameters": parameters.detach().cpu(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "pending": pending,
        },
        temporary,
    )
    temporary.replace(out / "checkpoint.pt")
    save_json(out / "result.json", receipt)


def main(device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empm", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--frames", type=int, default=35, help="Training prefix per clip (including its initial state)")
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate in MPa and dimensionless units")
    parser.add_argument("--initial-young-pa", type=float, help="Default is the profile's first Young's modulus prior")
    parser.add_argument("--initial-poisson", type=float, default=0.30)
    parser.add_argument("--resume", action="store_true", help="Continue the same fit from its saved optimizer state")
    args = parser.parse_args()
    profile = load_profile(args.profile)
    revision = check_checkout(args.empm)
    profile_digest = checksum(args.profile)
    young_bounds_pa = tuple(10**value for value in profile.empm.log_young_bounds)
    start_young_pa = profile.empm.young_seeds_pa[0] if args.initial_young_pa is None else args.initial_young_pa
    if args.epochs < 1 or args.frames < 2 or not 0 < args.lr < float("inf"):
        parser.error("Need positive epochs and learning rate and at least two frames")
    if not young_bounds_pa[0] <= start_young_pa <= young_bounds_pa[1]:
        parser.error("Initial Young's modulus must be in the profile's bounds")
    if not POISSON_BOUNDS[0] <= args.initial_poisson <= POISSON_BOUNDS[1]:
        parser.error("Initial Poisson ratio must be in the supported bounds")
    stable_young_pa, stable_poisson = material_ceiling(
        start_young_pa, args.initial_poisson, args.epochs, args.lr, young_bounds_pa[1], POISSON_BOUNDS[1]
    )
    manifest = json.loads((args.prepared / "manifest.json").read_text())
    if [clip["clip"] for clip in manifest["clips"]] != list(profile.clips):
        parser.error("Prepared grasp windows do not match the calibration profile")
    checkpoint_path = args.out / "checkpoint.pt"
    if args.resume and not checkpoint_path.is_file():
        parser.error("--resume requires an existing fit checkpoint")
    if not args.resume and args.out.exists():
        parser.error("Use a fresh output directory or --resume")

    sys.path.insert(0, str(args.empm.resolve() / "phys_sim/diff_simulator"))
    # Load the official dependency path only after validating the supplied checkout.
    import warp as wp
    from empm_adjoint import OfflineRollout

    settings = {
        "repository": UPSTREAM,
        "empm_revision": revision,
        "profile_sha256": profile_digest,
        "prepared_manifest_sha256": checksum(args.prepared / "manifest.json"),
        "input_sha256": input_digests(args.prepared, args.recordings, profile.clips),
        "method": "offline_adamw",
        "objective": "sparse_3d_chamfer_plus_squared_tracking",
        "selection_metric": "offline_training_objective",
        "initial_young_pa": start_young_pa,
        "initial_poisson_ratio": args.initial_poisson,
        "initial_lr": args.lr,
        "stop_lr": STOP_LR,
        "adam_betas": list(ADAM_BETAS),
        "integration_stability_parameters": {"young_pa": stable_young_pa, "poisson_ratio": stable_poisson},
        "training_frame_limit": args.frames,
        "max_training_iterations": args.epochs,
    }
    receipt = {
        **settings,
        "status": "training",
        "training_iterations": [],
        "substeps_per_tick": {},
        "smoke_only": False,
        "trials": [],
        "winner": None,
    }
    receipt_path = args.out / "result.json"
    if not args.resume:
        args.out.mkdir(parents=True)
    fit_lock = (args.out / ".fit.lock").open("a")
    fcntl.flock(fit_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    checkpoint = None
    if args.resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        receipt = checkpoint["receipt"]
        if any(receipt[key] != value for key, value in settings.items()):
            raise ValueError("Resume requires the same data, profile, official revision and fit options")
        if receipt["status"] == "complete":
            save_json(receipt_path, receipt)
            return

    parameters = torch.nn.Parameter(torch.tensor([start_young_pa / 1e6, args.initial_poisson], device=device))
    optimizer = torch.optim.AdamW([parameters], lr=args.lr, betas=ADAM_BETAS, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=5)
    pending = None
    if checkpoint is None:
        save_checkpoint(args.out, receipt, parameters, optimizer, scheduler, pending)
    else:
        with torch.no_grad():
            parameters.copy_(checkpoint["parameters"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        pending = checkpoint["pending"]
        save_json(receipt_path, receipt)
        print(f"Resuming EMPM at iteration {len(receipt['training_iterations'])}", flush=True)

    per_tick_by_clip = receipt["substeps_per_tick"]
    iterations = receipt["training_iterations"]
    best = min(iterations, key=lambda row: row["objective"], default=None)
    last_iteration = receipt.get("optimizer_stop_iteration", args.epochs)
    wp.init()
    stream = (
        wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))) if device != "cpu" else nullcontext()
    )
    with (
        stream,
        patch.object(wp.ScopedTimer, "enabled", False),
    ):
        for epoch in range(len(iterations), last_iteration + 1):
            backward = epoch < last_iteration
            young_mpa, poisson = parameters.tolist()
            clip_losses = {} if pending is None else pending["clip_losses"]
            gradient = torch.zeros_like(parameters) if pending is None else pending["gradient"].to(device)
            for name in profile.clips:
                if name in clip_losses:
                    continue
                print(f"EMPM iteration {epoch}, {name}: starting rollout", flush=True)
                # Keep dt fixed across the optimizer's reachable material range.
                inputs = build_replay(
                    args.recordings,
                    args.prepared,
                    name,
                    young_mpa * 1e6,
                    poisson,
                    200,
                    args.frames,
                    True,
                    profile,
                    device=device,
                    stability_parameters=(stable_young_pa, stable_poisson),
                )
                if not inputs.contact_window or len(inputs.times) < 2:
                    raise ValueError(f"Missing continuous-grasp observations for {name}")
                if name in per_tick_by_clip and per_tick_by_clip[name] != inputs.per_tick:
                    raise RuntimeError("EMPM training integration step changed")
                per_tick_by_clip[name] = inputs.per_tick
                rollout = OfflineRollout(
                    inputs.engine,
                    inputs.contact,
                    profile.ticks_per_frame * inputs.per_tick,
                    inputs.lower_bound,
                    inputs.upper_bound,
                )
                target = torch.as_tensor(inputs.measurements, dtype=parameters.dtype, device=device)
                ids = torch.as_tensor(inputs.ids, device=device)
                weights = torch.as_tensor(inputs.weights[..., None], dtype=parameters.dtype, device=device)
                shift = torch.as_tensor(inputs.shift, dtype=parameters.dtype, device=device)
                loss, clip_grad = rollout.loss_and_gradient(
                    young_mpa,
                    poisson,
                    target,
                    ids,
                    weights,
                    shift,
                    backward=backward,
                )
                clip_losses[name] = loss
                if clip_grad is not None:
                    gradient.add_(clip_grad)
                print(f"EMPM iteration {epoch}, {name}: {loss:.8g}", flush=True)
                del rollout, inputs
                receipt["partial_iteration"] = {"iteration": epoch, "clip_objectives": clip_losses}
                save_checkpoint(
                    args.out,
                    receipt,
                    parameters,
                    optimizer,
                    scheduler,
                    {"clip_losses": clip_losses, "gradient": gradient.cpu()},
                )

            objective = mean(clip_losses.values())
            row = {
                "iteration": epoch,
                "young_pa": young_mpa * 1e6,
                "poisson_ratio": poisson,
                "objective": objective,
                "clip_objectives": clip_losses,
            }
            iterations.append(row)
            if best is None or objective < best["objective"]:
                best = row
                receipt["selected_iteration"] = best["iteration"]
            if backward:
                optimizer.zero_grad()
                parameters.grad = gradient / len(profile.clips)
                optimizer.step()
                scheduler.step(objective)
                with torch.no_grad():
                    parameters[0].clamp_(young_bounds_pa[0] / 1e6, young_bounds_pa[1] / 1e6)
                    parameters[1].clamp_(*POISSON_BOUNDS)
                if optimizer.param_groups[0]["lr"] < STOP_LR:
                    # Score the final updated parameters before choosing a model.
                    last_iteration = epoch + 1
                    receipt["optimizer_stop_iteration"] = last_iteration
            pending = None
            del receipt["partial_iteration"]
            save_checkpoint(args.out, receipt, parameters, optimizer, scheduler, pending)
            if not backward:
                break

    receipt["status"] = "evaluating"
    save_checkpoint(args.out, receipt, parameters, optimizer, scheduler, None)
    selected = args.out / "trial-01"
    selected.mkdir(exist_ok=True)
    winner = {"young_pa": best["young_pa"], "poisson_ratio": best["poisson_ratio"], "clips": {}}
    for name in profile.clips:
        predictions_path = selected / f"{name}.npz"
        metrics_path = selected / f"{name}.json"
        if metrics_path.is_file():
            saved = json.loads(metrics_path.read_text())
            if checksum(predictions_path) != saved["predictions_sha256"]:
                raise ValueError(f"Saved EMPM replay changed for {name}")
            winner["clips"][name] = saved["metrics"]
            print(f"Reusing EMPM evaluation for {name}", flush=True)
            continue
        print(f"EMPM final evaluation, {name}", flush=True)
        metrics, predictions, times = replay(
            args.recordings,
            args.prepared,
            name,
            winner["young_pa"],
            winner["poisson_ratio"],
            per_tick_by_clip[name],
            False,
            True,
            profile,
        )
        winner["clips"][name] = metrics
        temporary = selected / f"{name}.tmp.npz"
        np.savez_compressed(temporary, marker_world_m=predictions, time_s=times)
        temporary.replace(predictions_path)
        save_json(metrics_path, {"metrics": metrics, "predictions_sha256": checksum(predictions_path)})
    winner["mean_mm"] = mean(clip["mean_mm"] for clip in winner["clips"].values())
    save_json(selected / "metrics.json", winner)
    receipt.update(status="complete", trials=[winner], winner=winner)
    save_checkpoint(args.out, receipt, parameters, optimizer, scheduler, None)


if __name__ == "__main__":
    main()
