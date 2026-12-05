import json, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0, "/workspace/diagen/clawhauser-task/genesis/examples/validation/clawhauser/calibration")
import run_phystwin_hang as rph
task = rph.task; hybrid = task.hybrid
rss = task.rss; arm_gripper = task.arm_gripper
H = Path("/workspace/diagen/clawhauser-task/calibration-v4/hang")
tag, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
d = H / tag
asset = d / "asset" / "mass_spring.json"
with patch.object(task, "asset", lambda _: asset):
    g, ring, _ = task.geometry(hybrid.ROD_RADIUS, task.SQUEEZE)
print("rod_r", g["rod_radius_m"], "hole_inr", g["hole_inradius_m"], "rod x z", g["rod_x_m"], g["rod_z_m"], "freeY", hybrid.ROD_FREE_Y)
z = np.load(d / "trajectory.npz"); t = z["time"]; q = z["particle_q"]
surf = np.asarray(rss.get_cell(arm_gripper.CELL).surface_frame[:3], dtype=float)
print("surface", surf)
rod = surf + np.array((g["rod_x_m"], hybrid.ROD_FREE_Y, g["rod_z_m"]))
for ts in np.arange(t0, t1, 0.1):
    i = int(np.argmin(abs(t - ts)))
    pts = q[i][ring["inner_ids"]]; c = pts.mean(0)
    n = hybrid.hole_axis(pts)
    # inner ring points: radial distance from rod axis (line along y through rod x,z)
    rad = np.hypot(pts[:,0]-rod[0], pts[:,2]-rod[2])
    print(f"t={t[i]:.1f} hole-rod(mm)={np.round(1000*(c-rod),1).tolist()} tilt={np.degrees(np.arccos(abs(n[1]))):.0f} inner_r_from_rodaxis min/med={1000*rad.min():.1f}/{1000*np.median(rad):.1f}  inner_y_span={1000*(pts[:,1].max()-pts[:,1].min()):.0f}")
