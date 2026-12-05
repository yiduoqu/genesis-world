import sys, numpy as np
z = np.load(sys.argv[1]); t = z["time"]; jq = z["joint_q"]; bq = z["body_q"]; q = z["particle_q"]
lab = z["joint_label"] if "joint_label" in z else None
print("joint_q shape", jq.shape, "labels", lab[:12] if lab is not None else None)
t0, t1 = float(sys.argv[2]), float(sys.argv[3])
idx = np.where((t >= t0) & (t <= t1))[0]
prev = None
for i in idx[::3]:
    d = np.abs(jq[i] - jq[i-3]).max() if i >= 3 else 0
    sp = np.linalg.norm(q[i] - q[i-3], axis=1).max() if i >= 3 else 0
    print(f"t={t[i]:.3f} max|dq| over 3 frames={d:.3f} rad  arm q={np.round(jq[i][:8],2).tolist()} max particle step={1000*sp:.1f}mm finite={np.isfinite(q[i]).all()}")
print("last t", t[-1])
