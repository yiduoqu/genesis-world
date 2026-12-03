"""Simulator worker for the planner's Clawhauser hanging task on one calibrated object model.

    worker.py --model {hybrid,mass_spring,mpm} --parameters selected_parameters.json [--mpm-cuda-graph] ARGS

ARGS are ``python -m part_aware_control``'s own: ``observe --task clawhauser_hang --out DIR`` for the
common initial observation, or what the planner appends to its ``--worker-command`` for an execution.
Run it in the planner checkout's simulator environment, with the checkout and its
``examples/10_heterogeneous`` on ``PYTHONPATH``. ``hanging_models`` says what changes from the
planner's own worker. Each run writes the model's asset and ``material_provenance.json`` to
``OUT/model``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "calibration")]

import hanging_models  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=hanging_models.MODELS, required=True)
    parser.add_argument("--parameters", type=Path, required=True, help="select_parameters.py output")
    parser.add_argument(
        "--mpm-cuda-graph",
        action="store_true",
        help="Capture the MPM step in a CUDA graph; the EMPM runner steps without one",
    )
    args, rest = parser.parse_known_args()
    target = argparse.ArgumentParser(add_help=False)
    target.add_argument("--out", type=Path, required=True)
    out = target.parse_known_args(rest)[0].out.resolve()
    folder = out / "model"
    folder.mkdir(parents=True, exist_ok=False)
    selected = json.loads(args.parameters.read_text())
    (folder / "selected_parameters.json").write_text(json.dumps(selected, indent=2) + "\n")
    hanging_models.install(args.model, selected[args.model], folder, mpm_cuda_graph=args.mpm_cuda_graph)

    from part_aware_control.__main__ import main as planner_main

    sys.argv = ["part_aware_control", *rest]
    try:
        planner_main()
    except RuntimeError:
        hanging_models.reject_nonfinite(out)
        raise


if __name__ == "__main__":
    main()
