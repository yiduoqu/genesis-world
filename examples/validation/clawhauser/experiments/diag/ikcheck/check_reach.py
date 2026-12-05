"""Which candidate tail-arm offsets the AIRBOT reaches, with the recorder's own IK (motion.py).

Usage: check_reach.py CLAWHAUSER_DIR URDF
"""

import json
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import motion  # noqa: E402

cfg = json.load(open(f"{sys.argv[1]}/workcell.json"))
urdf = sys.argv[2]
ring, tail = motion.stations(cfg)
span = np.linalg.norm(tail - ring)
print(f"grip span at rest {1000 * span:.0f} mm")
candidates = {
    "tail-bend (current)": (0.023, 0.0, 0.06),
    "raise 100 toward ring 30": (0.02, 0.03, 0.10),
    "raise 130 toward ring 70": (0.02, 0.07, 0.13),
    "raise 150 straight": (0.0, 0.0, 0.15),
    "swing +x 70": (0.07, 0.01, 0.02),
    "swing +x 90": (0.09, 0.02, 0.02),
    "swing -x 50": (-0.05, 0.01, 0.02),
    "diagonal 120 / +x 40": (0.04, 0.05, 0.12),
}
for name, off in candidates.items():
    program = {"mover": "tail", "waypoints": [[8.1, *off, None], [8.5, *off, None]]}
    target = tail + off
    try:
        motion.references(cfg, urdf, "record", program)
        ok = "reachable"
    except ValueError as error:
        ok = f"UNREACHABLE ({str(error)[:60]})"
    print(f"{name:28s} offset {off}  grip span {1000 * np.linalg.norm(target - ring):.0f} mm  {ok}")
