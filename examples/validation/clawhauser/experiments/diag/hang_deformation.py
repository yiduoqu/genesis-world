"""How a fixed-motion rod run's toy deforms: rigid motion vs bending, and where MPM tears.

Usage: hang_deformation.py RUN_DIR [MPM_PLY]
RUN_DIR holds trajectory.npz (particle_q per frame). With MPM_PLY (the run's asset), tears are located by part.
"""

import sys

import numpy as np
from scipy.spatial import cKDTree


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return (P - pc) @ R.T + qc, R


def labels_from_ply(path, n):
    raw = open(path, "rb").read()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode().splitlines()
    props, count = [], None
    for line in header:
        if line.startswith("element vertex"):
            count = int(line.split()[-1])
            props = []
        elif line.startswith("property") and count is not None and "list" not in line:
            props.append(line.split()[1:])
        elif line.startswith("element") and props:
            break
    types = {"float": "<f4", "double": "<f8", "int": "<i4", "uint": "<u4", "uchar": "u1", "int32": "<i4", "float32": "<f4"}
    dt = np.dtype([(name, types[t]) for t, name in props])
    v = np.frombuffer(raw, dt, count, end)
    assert count == n, (count, n)
    return v["label"].astype(int) if "label" in v.dtype.names else None


def main():
    run = sys.argv[1]
    d = np.load(f"{run}/trajectory.npz")
    t, q = d["time"], d["particle_q"]
    rest = q[0].astype(float)
    labels = labels_from_ply(sys.argv[2], len(rest)) if len(sys.argv) > 2 else None
    names = {0: "tail", 1: "body", 2: "loop"}
    print(f"{len(rest)} particles, {len(t)} frames, {t[-1]:.1f} s")
    for ts in (3.0, 5.0, 7.0, 9.0, 9.9, 12.0, t[-1]):
        i = int(np.argmin(abs(t - ts)))
        now = q[i].astype(float)
        fit, R = kabsch(rest, now)
        res = np.linalg.norm(fit - now, axis=1)
        angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        line = f"t={t[i]:5.2f}s rotation {angle:5.1f} deg, non-rigid mean {1000 * res.mean():5.1f} mm p95 {1000 * np.percentile(res, 95):5.1f} mm"
        if labels is not None:
            line += " | by part " + ", ".join(f"{names[l]} {1000 * res[labels == l].mean():.1f}" for l in (0, 1, 2))
        print(line)
    if labels is None:
        return
    spacing = np.median(cKDTree(rest).query(rest, k=2)[0][:, 1])
    pairs = cKDTree(rest).query_pairs(1.5 * spacing, output_type="ndarray")
    i, j = pairs.T
    rest_len = np.linalg.norm(rest[i] - rest[j], axis=1)
    for ts in (4.7, 6.0, 9.9, t[-1]):
        k = int(np.argmin(abs(t - ts)))
        now = q[k].astype(float)
        torn = np.linalg.norm(now[i] - now[j], axis=1) > 2.0 * rest_len
        if not torn.any():
            print(f"t={t[k]:5.2f}s no tears")
            continue
        mid = 0.5 * (rest[i[torn]] + rest[j[torn]])
        kinds = {}
        for a, b in zip(labels[i[torn]], labels[j[torn]]):
            key = "-".join(sorted((names[a], names[b])))
            kinds[key] = kinds.get(key, 0) + 1
        print(f"t={t[k]:5.2f}s torn pairs {torn.sum()} {kinds}; rest y of tears [mm] p10/50/90 "
              f"{np.round(1000 * np.percentile(mid[:, 1] - rest[:, 1].mean(), [10, 50, 90]), 0)} "
              f"(toy spans y {1000 * (rest[:, 1].min() - rest[:, 1].mean()):.0f}..{1000 * (rest[:, 1].max() - rest[:, 1].mean()):.0f} mm, tail at -y)")


if __name__ == "__main__":
    main()
