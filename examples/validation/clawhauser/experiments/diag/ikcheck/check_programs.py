"""Run the recorder's own IK over whole programs: every waypoint of each program in PROGRAMS_JSON must be reachable.

Usage: check_programs.py CLAWHAUSER_DIR URDF PROGRAMS_JSON NAME...
"""

import json
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import motion  # noqa: E402

base = json.load(open(f"{sys.argv[1]}/workcell.json"))
programs = json.load(open(sys.argv[3]))
for name in sys.argv[4:]:
    program = programs[name]
    cfg = dict(base) | program.get("workcell", {})
    ring, tail = motion.stations(cfg)
    spans = [np.linalg.norm(tail + np.array(w[1:4]) - ring) for w in program["waypoints"]]
    commands = motion.references(cfg, sys.argv[2], "record", program)
    print(f"{name}: reachable, {len(commands)} ticks = {len(commands) / cfg['control_hz']:.2f} s, "
          f"grip span {1000 * np.linalg.norm(tail - ring):.0f} -> {1000 * min(spans):.0f}..{1000 * max(spans):.0f} mm")
