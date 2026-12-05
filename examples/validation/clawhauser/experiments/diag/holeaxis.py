import json, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0, "/workspace/diagen/clawhauser-task/genesis/examples/validation/clawhauser/calibration")
import run_phystwin_hang as rph
task = rph.task; hybrid = task.hybrid
H = Path("/workspace/diagen/clawhauser-task/calibration-v4/hang")
for tag in sys.argv[1:]:
    d = H / tag
    with patch.object(task, "asset", lambda _: d / "asset" / "mass_spring.json"):
        g, ring, _ = task.geometry(hybrid.ROD_RADIUS, task.SQUEEZE)
    z = np.load(d / "trajectory.npz")
    t = z["time"]; q = z["particle_q"]
    res = json.loads((d / "result.json").read_text())
    out = []
    for ts in (5.9, 8.9, 10.1, 10.6):
        i = int(np.argmin(abs(t - ts)))
        pts = q[i][ring["inner_ids"]]
        n = hybrid.hole_axis(pts)
        ang = np.degrees(np.arccos(min(1.0, abs(n[1]))))
        # hole opening as seen along the rod: spread of inner points projected on x-z
        proj = pts[:, [0, 2]] - pts[:, [0, 2]].mean(0)
        sv = np.linalg.svd(proj, compute_uv=False) / np.sqrt(len(pts))
        out.append(f"t{ts}: axis={np.round(n,2).tolist()} off_rod={ang:.0f}deg xz_spread={np.round(1000*sv,1).tolist()}mm")
    print(tag, "on_rod" if res["on_rod"] else "miss", "|", " ; ".join(out))
