"""Summarize probe_inversion.py output: which tets invert, when, and what kind of tets they are."""
import json
import sys
from collections import Counter

import numpy as np

d = np.load(sys.argv[1])
V, T, L = d["rest_vertices"], d["source_tets"], d["labels"]
steps, dt = int(d["steps"]), float(d["dt"][0])
tcount, tmin, tfirst, tlast = d["tcount"], d["tmin"], d["tfirst"], d["tlast"]
sc, sm = d["series_count"], d["series_min"]
part_ids = d["part_ids"]
print(f"substeps={steps} dt={dt:.6g}s -> {steps * dt:.2f}s sim; tets={len(T)} per part={dict(Counter(L.tolist()))}")

bad = np.flatnonzero(tcount > 0)
print(f"inverted tets: {len(bad)}; tet-substeps total {int(tcount.sum())} by part "
      f"{ {int(p): int(tcount[L == p].sum()) for p in np.unique(L)} }")

# Timeline: per 0.25 s bins of sim time
t = np.arange(len(sc)) * dt
active = np.flatnonzero(sc > 0)
if len(active):
    print(f"first inverted substep {active[0]} (t={t[active[0]]:.3f}s), last {active[-1]} (t={t[active[-1]]:.3f}s), "
          f"substeps with any inversion {len(active)}; max simultaneous {sc.max()}")
    edges = np.arange(0, t[-1] + 0.25, 0.25)
    idx = np.digitize(t, edges) - 1
    for b in np.unique(idx[active]):
        m = idx == b
        print(f"  t {edges[b]:6.2f}-{edges[b] + 0.25:5.2f}s  inverted tet-substeps {int(sc[m].sum()):6d}  "
              f"max simult {int(sc[m].max()):3d}  min J {sm[m].min():+.3f}")

# Rest-shape quality and topology of the inverted tets
P = V[T]
e = P[:, 1:] - P[:, :1]
vol = np.linalg.det(e) / 6
edges_len = np.stack([np.linalg.norm(P[:, i] - P[:, j], axis=1) for i in range(4) for j in range(i + 1, 4)], 1)
quality = 6 * np.sqrt(2) * np.abs(vol) / edges_len.max(1) ** 3  # 1 for regular tet
faces = np.sort(np.concatenate([T[:, [0, 1, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 3]], T[:, [1, 2, 3]]]), 1)
_, inv, cnt = np.unique(faces, axis=0, return_inverse=True, return_counts=True)
surface_faces = (cnt[inv.ravel()] == 1).reshape(4, -1).T.sum(1)
vert_parts = {}
for p in np.unique(L):
    vert_parts[int(p)] = np.zeros(len(V), bool)
    vert_parts[int(p)][T[L == p].ravel()] = True
interface = np.array([sum(vert_parts[int(p)][T[i]].any() for p in vert_parts if p != L[i]) > 0 for i in range(len(T))])
cen = P.mean(1)
lo, hi = V.min(0), V.max(0)

body = L == L[bad[0]] if len(bad) else None
print("\nquality (1=regular): all tets median %.3f p5 %.3f" % (np.median(quality), np.percentile(quality, 5)))
if len(bad):
    pb = L == L[bad[0]]
    print("  in the inverting part: median %.3f p5 %.3f" % (np.median(quality[pb]), np.percentile(quality[pb], 5)))
    print("  inverted tets: median %.3f min %.3f" % (np.median(quality[bad]), quality[bad].min()))
    print(f"  inverted tets on surface: {int((surface_faces[bad] > 0).sum())}/{len(bad)}; "
          f"on part interface: {int(interface[bad].sum())}/{len(bad)}; "
          f"interface share in the part: {interface[pb].mean():.3f}; surface share in the part: {(surface_faces[pb] > 0).mean():.3f}")
    order = bad[np.argsort(-tcount[bad])]
    print("\nworst tets (rest centroid as fraction of the toy bbox):")
    for i in order[:15]:
        f = (cen[i] - lo) / (hi - lo)
        print(f"  tet {i:6d} part {L[i]} substeps {tcount[i]:5d} minJ {tmin[i]:+.3f} first t={tfirst[i] * dt:6.2f}s "
              f"last t={tlast[i] * dt:6.2f}s q={quality[i]:.3f} surf={surface_faces[i]} iface={bool(interface[i])} "
              f"bbox_frac=({f[0]:.2f},{f[1]:.2f},{f[2]:.2f}) vol={vol[i] * 1e9:.2f}mm3")
    # Are the inverted tets clustered?
    c = cen[bad]
    print(f"\ninverted tets centroid spread (m): {np.ptp(c, 0).round(4).tolist()}  mean bbox frac {((c.mean(0) - lo) / (hi - lo)).round(2).tolist()}")
    # Part centroids for reference
    for p in np.unique(L):
        print(f"  part {p} centroid bbox frac {((cen[L == p].mean(0) - lo) / (hi - lo)).round(2).tolist()}")
json.dump({"bad": bad.tolist()}, open(sys.argv[1].replace(".npz", "_bad.json"), "w"))
