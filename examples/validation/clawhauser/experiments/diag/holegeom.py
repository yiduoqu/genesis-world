import json, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0, "/workspace/diagen/clawhauser-task/genesis/examples/validation/clawhauser/calibration")
import run_phystwin_hang as rph
task = rph.task; hybrid = task.hybrid
H = Path("/workspace/diagen/clawhauser-task/calibration-v4/hang")
tag = sys.argv[1]
d = H / tag
asset = d / "asset" / "mass_spring.json"
with patch.object(task, "asset", lambda _: asset):
    g, ring, _ = task.geometry(hybrid.ROD_RADIUS, task.SQUEEZE)
m = json.loads(asset.read_text()) if asset.suffix == ".json" else None
z = np.load(d / "trajectory.npz")
print(list(z.keys()))
t = z["time"]; q = z["particle_q"]
labels = None
for k in ("labels",):
    if k in z: labels = z[k]
print("ring keys", list(ring.keys()), "g keys", list(g.keys()))
for ts in [float(x) for x in sys.argv[2:]]:
    i = int(np.argmin(abs(t - ts)))
    pts = q[i][ring["inner_ids"]]
    n = hybrid.hole_axis(pts); n = n * np.sign(n[1] if abs(n[1])>1e-6 else 1)
    c = pts.mean(0)
    allc = q[i].mean(0)
    print(f"t={t[i]:.2f} n={np.round(n,3).tolist()} pitch(atan2 nz,ny)={np.degrees(np.arctan2(n[2],n[1])):.1f} yaw(atan2 nx,ny)={np.degrees(np.arctan2(n[0],n[1])):.1f} hole={np.round(c,3).tolist()} body_c={np.round(allc,3).tolist()}")
    if "body_q" in z:
        bq = z["body_q"][i]
        print("  bodies", np.round(bq[:, :3], 3).tolist()[-6:])
