"""The AIRBOT Play arm with G2 fingers, read from the task's `inputs/robots/play_g2` directory."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4] / "inputs/robots/play_g2"
DERIVED_URDF = ROOT / "urdf/play_g2.genesis.urdf"
ARM_JOINTS = tuple(f"joint{k}" for k in range(1, 7))
FINGER_JOINTS = ("g2_left_joint", "g2_right_joint")
FINGER_LINKS = ("g2_left_link", "g2_right_link")
# The kinematic chain and the two meshes that touch the toy. The finger meshes are those of the USB hub recordings.
SHA256 = {
    "urdf/play_g2.genesis.urdf": "c73593a809a66c5c56ee8a2ae03da77907edba90c4371168a1178a0aef544bcf",
    "meshes/g2_left_link.STL": "66d7c765dd1a8f5cc0469dc6a7382f3fd903225315d144246627563cdedd89a5",
    "meshes/g2_right_link.STL": "debf1b18d91c417e2de4cf1c4d835ab17317d30769d2a68f3cdb0e1bd1a3ecc6",
}


def verify():
    for name, expected in SHA256.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"robot model mismatch for {name}")
