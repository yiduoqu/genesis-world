"""Loop/body/tail landmark error over the first seconds of a replay vs the recording."""
import sys, numpy as np
pred, sensors = sys.argv[1], sys.argv[2]
p, o = np.load(pred), np.load(sensors)
n = len(p["time_s"]); t = p["time_s"]
d = 1000 * (p["marker_world_m"] - o["marker_world_m"][:n])
out = []
for s in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 6.0):
    i = np.searchsorted(t, s)
    if i >= n: break
    e = np.linalg.norm(d[i], axis=-1)
    out.append(f"t={s:.2f} loop={e[:7].mean():5.1f}(dz {d[i,:7,2].mean():+5.1f}) body={e[7:19].mean():5.1f} tail={e[19:].mean():5.1f}")
print(" | ".join(out))
