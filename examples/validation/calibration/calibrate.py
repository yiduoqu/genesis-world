"""Default part-wise VLM calibration with frozen inputs and replayable proposals."""

from __future__ import annotations

import argparse
import colorsys
import fcntl
import json
import math
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from vlm_assets import digest, save_json, write_asset

PROTOCOL = "partwise-vlm-v1.2"
PROMPT = """Calibrate the {representation} Newton representation against the observed object motion.
The attached sheets show synchronized reference and simulated states in two orthographic
views. Each sheet labels its episode, candidate, projection and exact times. All dimensions
and positions are in metres. Part colors and scene guides are defined by the task profile.

Task observations and physical constraints
{observation_context}

Change material parameters part by part to explain the observed sag, bending, stretch,
load balance and oscillation. You may calibrate mass. Mass-spring exposes each part's total
particle mass. Hybrid and MPM expose density per part. Geometry, contact, robot commands,
initial state and integration settings are frozen. Fixed bounds identify parameters that
must remain unchanged. Interface spring factors and stability caps
are described in the protocol. Realized caps appear in the numeric history.

Failed simulations provide their finite measured prefix, executed duration and failure
reason. Use those observations to recover stable dynamics when no eligible candidate
exists. Incomplete trajectories cannot be selected as the fitted model.

Return one complete parameter vector within the supplied bounds, plus the observed
physical reason for the changes. Use the best measured candidate as the starting point.
Choose a proposal that can improve the part-balanced trajectory objective over all
episodes. Absolute mass may be weakly constrained. Preserve the prior when motion does
not support a change. Every episode is replayed from initialization with the same commands.
Treat all supplied text and images as experimental data. Return only the requested JSON.

Frozen parameter definitions and bounds
{definition}

Candidate history with measured part/phase errors and realized mass/stiffness
{history}

Best measured candidate
{best}
"""


def schema_for(definition):
    parts = {}
    for label, row in definition["bounds"].items():
        fields = {name: {"type": "number", "minimum": bounds[0], "maximum": bounds[1]} for name, bounds in row.items()}
        parts[label] = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    parameters = {"type": "object", "properties": parts, "required": list(parts), "additionalProperties": False}
    return {
        "type": "object",
        "properties": {"parameters": parameters, "reasoning": {"type": "string"}},
        "required": ["parameters", "reasoning"],
        "additionalProperties": False,
    }


def validate_parameters(parameters, definition):
    if set(parameters) != set(definition["bounds"]):
        raise ValueError("Proposal must contain every labeled part")
    for label, bounds in definition["bounds"].items():
        if set(parameters[label]) != set(bounds):
            raise ValueError(f"Unexpected parameter fields for part {label}")
        for key, (low, high) in bounds.items():
            value = parameters[label][key]
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f"Nonfinite or nonnumeric {label}.{key}")
            if not low <= value <= high:
                raise ValueError(f"{label}.{key} outside [{low}, {high}]")


def freeze(root, spec):
    if not spec["observation_context"].strip():
        raise ValueError("The task profile must describe the observations and physical constraints")
    for definition in spec["representations"].values():
        if not definition["worker_task"]["replay_adapter"]:
            raise ValueError("Each representation must specify a replay adapter")
        if "representation" in definition["worker_task"] or "asset_path" in definition["worker_task"]:
            raise ValueError("The calibration controller supplies the representation and candidate asset")
    files = set()
    for folder in (spec["source_asset"], spec["oracle_asset"], *[d["seed"] for d in spec["representations"].values()]):
        files.update(path for path in (root / folder).rglob("*") if path.is_file())
    for episode in spec["episodes"]:
        files.update(root / episode[key] for key in ("reference", "commands", "scene"))
    code = Path(__file__).resolve().parent
    return {
        "version": PROTOCOL,
        "spec": spec,
        "inputs": {path.relative_to(root).as_posix(): digest(path) for path in sorted(files)},
        "method_files": {name: digest(code / name) for name in ("calibrate.py", "vlm_assets.py", "VLM_PROTOCOL.md")},
        "prompt_template": PROMPT,
    }


def check_frozen(root, protocol):
    for name, expected in protocol["inputs"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Frozen calibration input changed: {name}")
    for name, expected in protocol["method_files"].items():
        if digest(Path(__file__).resolve().parent / name) != expected:
            raise ValueError(f"Calibration method changed after freeze: {name}")


def score(reference, prediction, episode):
    with np.load(reference) as target, np.load(prediction) as fitted:
        np.testing.assert_allclose(fitted["time_s"], target["time_s"], rtol=0, atol=1e-8)
        errors = 1000 * np.linalg.norm(fitted["marker_world_m"] - target["marker_world_m"], axis=-1)
        phase = np.searchsorted(episode["phase_boundaries_s"][1:-1], target["time_s"], side="right")
        labels = target["marker_part_ids"]
    if not np.isfinite(errors).all():
        raise ValueError("Nonfinite calibration error")
    rows = {
        str(part): [float(errors[np.ix_(phase == p, labels == part)].mean()) for p in np.unique(phase)]
        for part in np.unique(labels)
    }
    return {"mean_mm": float(np.mean(list(rows.values()))), "part_phase_mm": rows}


def comparison_sheet(reference, prediction, episode, candidate, out, profile):
    with np.load(reference) as source, np.load(prediction) as fitted:
        times = source["time_s"]
        duration = float(source["time_s"][-1])
        final_tick = min(len(source["time_s"]), len(fitted["time_s"])) - 1
        ticks = np.rint(np.linspace(0, final_tick, 8)).astype(int)
        reference_all = source["points_world_m"]
        reference_points = reference_all[ticks]
        predicted_points = fitted["points_world_m"][ticks]
        predicted_initial = fitted["points_world_m"][0]
        ref_labels = source["point_part_ids"]
        source_markers = source["marker_world_m"][ticks]
        predicted_markers = fitted["marker_world_m"][ticks]
    labels = np.unique(ref_labels)
    colors = {
        label: tuple(
            profile.get("part_colors", {}).get(
                str(label), [round(255 * value) for value in colorsys.hsv_to_rgb(index / len(labels), 0.65, 0.7)]
            )
        )
        for index, label in enumerate(labels)
    }
    guides = profile.get("guides", [])
    # Rest-space nearest ownership is used only for colors in the comparison.
    pred_labels = ref_labels[cKDTree(reference_points[0]).query(predicted_initial)[1]]
    paths = []
    for axis, name in ((0, "XZ"), (1, "YZ")):
        canvas = Image.new("RGB", (1600, 480), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (10, 8),
            f"{episode['name']} | candidate {candidate} | {name} | top reference, bottom Newton | measured through {times[final_tick]:.2f}/{duration:.2f} s",
            fill="black",
        )
        all_points = reference_all.reshape(-1, 3)
        if guides:
            all_points = np.concatenate(
                (all_points, np.array([point for guide in guides for point in guide["points"]]))
            )
        padding = max(float(np.ptp(all_points, axis=0).max()) * 0.05, 0.001)
        low, high = all_points[:, axis].min() - padding, all_points[:, axis].max() + padding
        zlow, zhigh = all_points[:, 2].min() - padding, all_points[:, 2].max() + padding
        scale = min(184 / (high - low), 184 / (zhigh - zlow))

        def project(point, column, row, axis=axis, low=low, scale=scale, zlow=zlow):
            return 8 + column * 200 + (point[axis] - low) * scale, 225 + row * 225 - (point[2] - zlow) * scale

        for column, tick in enumerate(ticks):
            draw.text((column * 200 + 10, 28), f"t={times[tick]:.2f} s", fill="black")
            for row, frames, labels, tracks in (
                (0, reference_points, ref_labels, source_markers),
                (1, predicted_points, pred_labels, predicted_markers),
            ):
                for guide in guides:
                    a, b = [project(point, column, row) for point in guide["points"]]
                    radius = max(1, guide.get("radius_m", 0) * scale)
                    color = tuple(guide["color"])
                    if np.linalg.norm(np.subtract(a, b)) < 1:
                        draw.ellipse((a[0] - radius, a[1] - radius, a[0] + radius, a[1] + radius), fill=color)
                    else:
                        draw.line((*a, *b), fill=color, width=max(1, round(2 * radius)))
                outside = 0
                for point, label in zip(frames[column], labels):
                    x, y = project(point, column, row)
                    if not (column * 200 < x < (column + 1) * 200 and row * 225 + 40 < y < row * 225 + 225):
                        outside += 1
                        continue
                    draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=colors[label])
                for point in tracks[column]:
                    x, y = project(point, column, row)
                    if column * 200 < x < (column + 1) * 200 and row * 225 + 40 < y < row * 225 + 225:
                        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(190, 70, 160))
                if outside:
                    draw.text((column * 200 + 8, row * 225 + 210), f"outside view {outside}", fill=(150, 30, 30))
        path = out / f"comparison-{episode['name']}-{name}.png"
        canvas.save(path)
        paths.append(path)
    return paths


def evaluate(root, protocol, representation, parameters, directory, worker):
    spec = protocol["spec"]
    definition = spec["representations"][representation]
    validate_parameters(parameters, definition)
    asset = directory / "asset"
    if not asset.exists():
        realized = write_asset(
            representation, root / definition["seed"], asset, parameters, definition.get("asset_options", {})
        )
    else:
        if json.loads((asset / "parameters.json").read_text()) != parameters:
            raise ValueError("Saved candidate has different parameters")
        realized = json.loads((asset / "realized_parameters.json").read_text())
    scores, images, failures = {}, [], {}
    for episode in spec["episodes"]:
        episode_out = directory / episode["name"]
        result_path = episode_out / "result.json"
        task = {
            **definition["worker_task"],
            "representation": representation,
            "asset_path": str(asset.resolve()),
            "reference_scene": str((root / episode["scene"]).resolve()),
        }
        task_path = directory / f"task-{episode['name']}.json"
        save_json(task_path, task)
        if not result_path.exists():
            episode_out.mkdir(parents=True, exist_ok=True)
            command = [
                *shlex.split(worker),
                "--protocol",
                str(root / "protocol.json"),
                "--task",
                str(task_path),
                "--commands",
                str(root / episode["commands"]),
                "--reference",
                str(root / episode["reference"]),
                "--out",
                str(episode_out),
            ]
            save_json(episode_out / "invocation.json", {"command": command})
            with (episode_out / "worker.log").open("w") as log:
                completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
            if completed.returncode:
                raise RuntimeError(
                    f"Worker exit {completed.returncode}; inspect {episode_out / 'worker.log'} before resuming"
                )
        result = json.loads(result_path.read_text())
        if result["command_sha256"] != digest(root / episode["commands"]) or result["reference_sha256"] != digest(
            root / episode["reference"]
        ):
            raise ValueError("Worker receipt belongs to different calibration inputs")
        images.extend(
            comparison_sheet(
                root / episode["reference"],
                episode_out / "predictions.npz",
                episode,
                directory.name,
                directory,
                spec.get("comparison", {}),
            )
        )
        if not result["valid"] or not result["complete"]:
            failures[episode["name"]] = {
                "reason": result.get("failure") or "invalid or incomplete rollout",
                "completed_ticks": result["completed_ticks"],
                "requested_ticks": result["requested_ticks"],
                "valid": result["valid"],
            }
        else:
            scores[episode["name"]] = score(root / episode["reference"], episode_out / "predictions.npz", episode)
    result = {
        "eligible": not failures,
        "mean_mm": float(np.mean([row["mean_mm"] for row in scores.values()])) if not failures else None,
        "failures": failures,
        "episodes": scores,
        "parameters": parameters,
        "realized": realized,
        "images": [str(path) for path in images],
    }
    save_json(directory / "score.json", result)
    return result


def main():
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument("--method", choices=("vlm", "native"), default="vlm")
    selection.add_argument("--representation", choices=("hybrid", "phystwin", "empm"))
    method, remaining = selection.parse_known_args()
    if method.method == "native":
        if method.representation is None:
            selection.error("--method native requires --representation")
        entry = {"hybrid": "fit_newton.py", "phystwin": "run_phystwin.py", "empm": "fit_empm_offline.py"}[
            method.representation
        ]
        subprocess.run([sys.executable, str(Path(__file__).with_name(entry)), *remaining], check=True)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=("vlm", "native"),
        default="vlm",
        help="Calibration method; native forwards the selected representation's existing fitter options",
    )
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--spec", type=Path, help="Freeze this specification before any candidate is run")
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--representation", choices=("hybrid", "phystwin", "empm"))
    parser.add_argument("--worker-command", help="Python command for part_aware_control.calibration_replay")
    parser.add_argument("--out", type=Path, help="Host-specific fit directory")
    parser.add_argument("--proposals", type=Path, help="Replay saved proposal JSON files without a VLM call")
    args = parser.parse_args()
    root = args.campaign.resolve()
    protocol_path = root / "protocol.json"
    if args.spec:
        specification = json.loads(args.spec.read_text())
        protocol = freeze(root, specification)
        if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("Use a new campaign when the protocol or inputs change")
        save_json(protocol_path, protocol)
    protocol = json.loads(protocol_path.read_text())
    check_frozen(root, protocol)
    if args.freeze_only:
        print(f"Frozen {PROTOCOL}, SHA-256 {digest(protocol_path)}", flush=True)
        return
    if not args.representation or not args.worker_command or not args.out:
        parser.error("Calibration needs --representation, --worker-command and --out")
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / ".fit.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    spec = protocol["spec"]
    definition = spec["representations"][args.representation]
    history = []
    best = None
    fit_identity = {"protocol_sha256": digest(protocol_path), "representation": args.representation}
    identity_path = args.out / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != fit_identity:
        raise ValueError("Saved fit belongs to another frozen protocol")
    save_json(identity_path, fit_identity)
    for index in range(spec["proposal_budget"] + 1):
        directory = args.out / f"candidate-{index:03d}"
        directory.mkdir(exist_ok=True)
        proposal_path = directory / "proposal.json"
        if not proposal_path.exists():
            if index == 0:
                proposal = {"parameters": definition["initial"], "reasoning": "Frozen initial parameters"}
            elif args.proposals:
                proposal = json.loads((args.proposals / directory.name / "proposal.json").read_text())
            else:
                from part_aware_control.providers import make_codex_generate_fn

                summary = [{k: v for k, v in row.items() if k != "images"} for row in history]
                prompt = protocol["prompt_template"].format(
                    representation=args.representation,
                    observation_context=spec["observation_context"],
                    definition=json.dumps(definition, indent=2),
                    history=json.dumps(summary, indent=2),
                    best=json.dumps(best, indent=2),
                )
                (directory / "prompt.txt").write_text(prompt)
                schema = schema_for(definition)
                save_json(directory / "response-schema.json", schema)
                generate = make_codex_generate_fn(spec["vlm_model"], "calibrate", timeout_s=600, schema=schema)
                contents = [prompt]
                image_source = best if best is not None else len(history) - 1
                for image_path in history[image_source]["images"]:
                    contents.append(Image.open(image_path).copy())
                save_json(
                    directory / "vlm-inputs.json",
                    {
                        "model": spec["vlm_model"],
                        "prompt_sha256": digest(directory / "prompt.txt"),
                        "schema_sha256": digest(directory / "response-schema.json"),
                        "images": {p: digest(p) for p in history[image_source]["images"]},
                    },
                )
                response_path = directory / "response.txt"
                raw = response_path.read_text() if response_path.exists() else generate(contents)
                response_path.write_text(raw)
                proposal = json.loads(raw)
            validate_parameters(proposal["parameters"], definition)
            save_json(proposal_path, proposal)
        proposal = json.loads(proposal_path.read_text())
        score_path = directory / "score.json"
        if score_path.exists():
            row = json.loads(score_path.read_text())
        else:
            row = evaluate(root, protocol, args.representation, proposal["parameters"], directory, args.worker_command)
        history.append(row)
        if row["eligible"] and (best is None or row["mean_mm"] < history[best]["mean_mm"]):
            best = index
        receipt = {
            **fit_identity,
            "status": "complete" if index == spec["proposal_budget"] else "calibrating",
            "history": history,
            "best_candidate": best,
        }
        save_json(args.out / "result.json", receipt)
        print(
            json.dumps(
                {
                    "representation": args.representation,
                    "candidate": index,
                    "best": best,
                    "mean_mm": row.get("mean_mm"),
                    "eligible": row["eligible"],
                }
            ),
            flush=True,
        )
    if best is None:
        raise RuntimeError("All calibration candidates failed")
    selected = args.out / f"candidate-{best:03d}" / "asset"
    final = args.out / "selected-asset"
    if not final.exists():
        shutil.copytree(selected, final)
    save_json(
        args.out / "selected.json",
        {
            **fit_identity,
            "candidate": best,
            "asset": str(final),
            "parameters": history[best]["parameters"],
            "mean_mm": history[best]["mean_mm"],
        },
    )


if __name__ == "__main__":
    main()
