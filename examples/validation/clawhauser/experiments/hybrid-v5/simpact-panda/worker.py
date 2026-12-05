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
GENESIS_CLAWHAUSER = Path("/workspace/diagen/clawhauser-task/genesis/examples/validation/clawhauser")
sys.path[:0] = [str(HERE), str(GENESIS_CLAWHAUSER / "calibration")]

# The Panda variant: every scene module imports arm_gripper by name, so the Franka Panda module
# stands in for the AIRBOT one before any of them load. Nothing else in the worker changes.
import arm_gripper_panda  # noqa: E402

sys.modules["arm_gripper"] = arm_gripper_panda

import fitted_per_part  # noqa: E402,F401  (per-part moduli in the live material check)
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
    import part_aware_control.rollout as rollout

    hybrid_build = rollout.build_scene

    def build_scene(task):
        # What the planner context states about the hand: the Pandas own, not the AIRBOTs
        # (part_aware_control.tasks writes the AIRBOT pad size as a literal).
        sim, obj, camera, geometry, hz, state = hybrid_build(task)
        geometry.update(
            {
                "embodiment": "Franka Panda, 7-DOF arm with the Franka hand (RoboSimStudio panda, robosuite export)",
                "arm_mount_world_m": [0.6 + arm_gripper_panda.MOUNT[0], arm_gripper_panda.MOUNT[1], 0.75 + arm_gripper_panda.MOUNT[2]],
                "arm_mount_quaternion_xyzw": list(arm_gripper_panda.MOUNT[3:]),
                "pad_size_tool_xyz_m": [2 * arm_gripper_panda.PAD_HALF_THICKNESS, 0.016, 0.016],
                "pad_extent_along_approach_from_tcp_m": [-0.0044, 0.0116],
                "finger_tip_below_tcp_m": arm_gripper_panda.FINGER_TIP_BELOW_TCP,
                "hand_body_bottom_above_tcp_m": arm_gripper_panda.HAND_BODY_ABOVE_TCP,
                "hand_body_half_extent_along_jaw_and_across_m": list(arm_gripper_panda.HAND_BODY_HALF_EXTENT),
            }
        )
        return sim, obj, camera, geometry, hz, state

    rollout.build_scene = build_scene

    from part_aware_control.__main__ import main as planner_main

    sys.argv = ["part_aware_control", *rest]
    try:
        planner_main()
    except RuntimeError:
        hanging_models.reject_nonfinite(out)
        raise


if __name__ == "__main__":
    main()
