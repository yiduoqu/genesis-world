"""Fit original PhysTwin on the three continuous-grasp Genesis windows."""

from __future__ import annotations

import argparse
import importlib.machinery
import json
import os
import subprocess
import sys
import types
from itertools import pairwise
from pathlib import Path
from statistics import mean

import numpy as np
from prepare_data import CLIPS, checksum, save_json

UPSTREAM = "https://github.com/Jianghanxiao/PhysTwin.git"


def open_headless_package(name, path):
    """Discover upstream physics modules without importing the Gaussian viewer."""
    package = types.ModuleType(name)
    package.__path__ = [str(path)]
    package.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    sys.modules[name] = package


def check_checkout(repo):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    if git("remote", "get-url", "origin") != UPSTREAM or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Use a clean checkout of the official PhysTwin repository")
    return git("rev-parse", "HEAD")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phystwin", required=True, type=Path)
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="Continuous-grasp adapter output directory",
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--cma-generations", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    revision = check_checkout(args.phystwin)
    package = args.phystwin / "qqtt"
    open_headless_package("qqtt", package.resolve())
    open_headless_package("qqtt.engine", (package / "engine").resolve())
    os.environ["WANDB_MODE"] = "disabled"
    import cma
    import torch
    import warp as wp
    from qqtt.data import RealData
    from qqtt.engine.cma_optimize_warp import OptimizerCMA
    from qqtt.model.diff_simulator import SpringMassSystemWarp
    from qqtt.utils import cfg

    np.random.seed(42)
    torch.manual_seed(42)
    cfg.load_from_yaml(str(args.phystwin / "configs/real.yaml"))
    cfg.device = "cuda:0"
    cfg.dt = 1.0 / (cfg.FPS * cfg.num_substeps)
    # The available supervision is labeled 3D tracks. The untracked rest mesh
    # is a topology prior, so do not treat it as a per-frame target cloud.
    cfg.chamfer_weight = 0.0
    cfg.acc_weight = 0.0
    cfg.controller_radius = 0.005
    cfg.controller_max_neighbours = 1
    clip_manifest = json.loads((args.data / "manifest.json").read_text())
    if [clip["clip"] for clip in clip_manifest["clips"]] != list(CLIPS):
        raise ValueError("Expected the three contact-only training windows")
    source = args.data / "all_training/final_data.pkl"
    args.out.mkdir(parents=True, exist_ok=False)
    cfg.data_path = str(source)
    cfg.base_dir = str(args.out)
    data = RealData(visualize=False, save_gt=False)
    starts = clip_manifest["episode_starts"]
    boundaries = [*starts, data.frame_len]
    episodes = list(pairwise(boundaries))
    if args.smoke:
        episodes = [(start, start + 3) for start in starts]

    # Use the stock topology builder and stock Warp simulator. The native
    # single-clip training loop is lifted to reset state between episodes.
    x, edges, lengths, masses, n_object_springs = OptimizerCMA._init_start(
        None,
        data.structure_points,
        data.controller_points[0],
        object_radius=cfg.object_radius,
        object_max_neighbours=cfg.object_max_neighbours,
        controller_radius=cfg.controller_radius,
        controller_max_neighbours=cfg.controller_max_neighbours,
    )
    if len(edges) - n_object_springs != 8:
        raise ValueError("Expected one native PhysTwin attachment spring per selected pad point")
    if torch.unique(edges[:n_object_springs]).numel() != data.num_all_points:
        raise ValueError("Some PhysTwin structure points have no object springs")

    def simulator(young, damping, *, backward):
        return SpringMassSystemWarp(
            x,
            edges,
            lengths,
            masses,
            dt=cfg.dt,
            num_substeps=cfg.num_substeps,
            spring_Y=young,
            collide_elas=cfg.collide_elas,
            collide_fric=cfg.collide_fric,
            dashpot_damping=damping,
            drag_damping=cfg.drag_damping,
            collide_object_elas=cfg.collide_object_elas,
            collide_object_fric=cfg.collide_object_fric,
            collision_dist=cfg.collision_dist,
            num_object_points=data.num_all_points,
            num_surface_points=data.num_surface_points,
            num_original_points=data.num_original_points,
            controller_points=data.controller_points,
            reverse_z=cfg.reverse_z,
            spring_Y_min=cfg.spring_Y_min,
            spring_Y_max=cfg.spring_Y_max,
            gt_object_points=data.object_points,
            gt_object_visibilities=data.object_visibilities,
            gt_object_motions_valid=data.object_motions_valid,
            self_collision=cfg.self_collision,
            disable_backward=not backward,
        )

    measure = [np.load(args.data / name / "source_measurements.npz") for name in CLIPS]

    def rollout(sim, optimizer=None):
        errors, trajectories = {}, {}
        for name, (start, stop), target in zip(CLIPS, episodes, measure):
            sim.set_init_state(sim.wp_init_vertices, sim.wp_init_velocities)
            sim.set_acc_count(False)
            predictions = [sim.wp_init_vertices.numpy()[: data.num_original_points]]
            for frame in range(start + 1, stop):
                sim.set_controller_target(frame, pure_inference=optimizer is None)
                if sim.object_collision_flag:
                    sim.update_collision_graph()
                wp.capture_launch(sim.forward_graph if optimizer is None else sim.graph)
                if optimizer is not None:
                    loss = wp.to_torch(sim.loss, requires_grad=False)
                    if not torch.isfinite(loss).all():
                        raise FloatingPointError(f"Nonfinite PhysTwin loss at {name} frame {frame - start}")
                    optimizer.step()
                    sim.tape.zero()
                    sim.clear_loss()
                state = sim.wp_states[-1]
                points = state.wp_x.numpy()[: data.num_original_points]
                if not np.isfinite(points).all():
                    raise FloatingPointError(f"Nonfinite PhysTwin rollout at {name} frame {frame - start}")
                predictions.append(points)
                sim.set_init_state(state.wp_x, state.wp_v)
            world = np.array(predictions) * [1, 1, -1]
            measured = target["marker_world_m"][: len(world)]
            distance = 1000 * np.linalg.norm(world - measured, axis=-1)
            parts = {
                part: float(distance[:, indices].mean())
                for part, indices in (
                    ("housing", slice(0, 5)),
                    ("jacket", slice(5, 15)),
                    ("collar", slice(15, 16)),
                    ("plug", slice(16, 17)),
                )
            }
            errors[name] = {
                "frames": stop - start,
                "mean_mm": mean(parts.values()),
                "parts_mm": parts,
            }
            trajectories[name] = world
        return mean(row["mean_mm"] for row in errors.values()), errors, trajectories

    trials = []

    def evaluate(proposal):
        young = 10 ** float(proposal[0])
        damping = 200 * float(proposal[1])
        row = {"spring_y": young, "dashpot_damping": damping}
        try:
            loss, clips, _ = rollout(simulator(young, damping, backward=False))
            row.update(mean_mm=loss, clips=clips)
        except FloatingPointError as error:
            row["failure"] = str(error)
        trials.append(row)
        save_json(args.out / "cma_trials.json", trials)
        print(json.dumps({"stage": "initialization", **row}), flush=True)
        return row.get("mean_mm", 1e6)

    prior = [np.log10(cfg.init_spring_Y), cfg.dashpot_damping / 200]
    evaluate(prior)
    if not args.smoke and args.cma_generations:
        search = cma.CMAEvolutionStrategy(
            prior,
            0.2,
            {
                "bounds": [[3.0, 0.02], [5.0, 1.0]],
                "seed": 42,
                "popsize": 4,
                "verbose": -9,
            },
        )
        for _ in range(args.cma_generations):
            proposals = search.ask()
            search.tell(proposals, [evaluate(proposal) for proposal in proposals])
    selected = min((row for row in trials if "mean_mm" in row), key=lambda row: row["mean_mm"])
    sim = simulator(selected["spring_y"], selected["dashpot_damping"], backward=True)
    trainable = [
        sim.wp_spring_Y,
        sim.wp_collide_elas,
        sim.wp_collide_fric,
        sim.wp_collide_object_elas,
        sim.wp_collide_object_fric,
    ]
    adam = torch.optim.Adam([wp.to_torch(param) for param in trainable], lr=cfg.base_lr, betas=(0.9, 0.99))
    receipt = {
        "repository": UPSTREAM,
        "revision": revision,
        "data_sha256": checksum(source),
        "device": torch.cuda.get_device_name(0),
        "warp_version": wp.__version__,
        "torch_version": torch.__version__,
        "smoke_only": args.smoke,
        "settings": cfg.to_dict(),
        "initialization": selected,
        "epochs": [],
    }

    def save_winner(epoch, error, clips, predictions):
        receipt["winner"] = {"epoch": epoch, "mean_mm": error, "clips": clips}
        np.savez_compressed(
            args.out / "best_model.npz",
            vertices=x.cpu(),
            springs=edges.cpu(),
            rest_lengths=lengths.cpu(),
            masses=masses.cpu(),
            log_spring_y=sim.wp_spring_Y.numpy(),
            colliders=np.array([p.numpy().item() for p in trainable[1:]]),
            num_object_springs=n_object_springs,
            dashpot_damping=selected["dashpot_damping"],
        )
        for name, target in zip(CLIPS, measure):
            points = predictions[name]
            np.savez_compressed(
                args.out / f"{name}.npz",
                marker_world_m=points,
                time_s=target["absolute_time_s"][: len(points)],
            )

    initial_error, initial_clips, initial_predictions = rollout(sim)
    save_winner(None, initial_error, initial_clips, initial_predictions)
    save_json(args.out / "result.json", receipt)
    for epoch in range(1 if args.smoke else args.epochs):
        train_loss, _, _ = rollout(sim, adam)
        error, clips, predictions = rollout(sim)
        row = {
            "epoch": epoch,
            "updated_weights_mean_mm": error,
            "online_update_mean_mm": train_loss,
            "clips": clips,
        }
        receipt["epochs"].append(row)
        if error < receipt["winner"]["mean_mm"]:
            save_winner(epoch, error, clips, predictions)
        save_json(args.out / "result.json", receipt)
        print(json.dumps({"stage": "training", **row}), flush=True)
    receipt["status"] = "complete"
    save_json(args.out / "result.json", receipt)


if __name__ == "__main__":
    main()
