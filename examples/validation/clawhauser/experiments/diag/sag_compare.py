"""Linear static sag of the Clawhauser held at the tail end, under gravity (-z of the mesh frame, the rod scene's
lying pose): the transferred PhysTwin mass-spring network vs the recordings' ground-truth FEM material.

Usage: sag_compare.py MASS_SPRING_PLY FINAL_MESH MATERIAL_NPZ [GRIP_M]
Both models are in the same frame (the mass-spring asset is placed on final_mesh.mesh's rest pose).
"""

import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

G = 9.81


def read_ply(path):
    raw = open(path, "rb").read()
    head_end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:head_end].decode()
    counts = {}
    for line in header.splitlines():
        if line.startswith("element"):
            _, name, n = line.split()
            counts[name] = int(n)
    vdt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("mass", "<f4"), ("radius", "<f4"), ("label", "<i4")])
    edt = np.dtype([("a", "<i4"), ("b", "<i4"), ("rest", "<f4"), ("k", "<f4"), ("c", "<f4")])
    off = head_end
    v = np.frombuffer(raw, vdt, counts["vertex"], off)
    off += v.nbytes
    e = np.frombuffer(raw, edt, counts["edge"], off)
    return v, e


def read_mesh(path):
    lines = open(path).read().split("\n")
    i = lines.index("Vertices")
    n = int(lines[i + 1])
    verts = np.array([[float(x) for x in lines[i + 2 + j].split()[:3]] for j in range(n)])
    i = lines.index("Tetrahedra")
    m = int(lines[i + 1])
    tets = np.array([[int(x) for x in lines[i + 2 + j].split()[:4]] for j in range(m)]) - 1
    return verts, tets


def grip_nodes(x, tail_mask, grip):
    # The tail end: tail nodes within GRIP of the tail's farthest point from the toy's centre, along the long axis.
    centre = x.mean(0)
    axis = np.linalg.svd(x - centre)[2][0]
    tail_dir = np.sign(((x[tail_mask] - centre) @ axis).mean())
    s = (x - centre) @ axis * tail_dir
    end = s[tail_mask].max()
    return tail_mask & (s >= end - grip), axis


def solve(K, f, fixed):
    n = f.size
    free = np.setdiff1d(np.arange(n), np.concatenate([3 * fixed + d for d in range(3)]))
    u = np.zeros(n)
    u[free] = spla.spsolve(K[free][:, free].tocsc(), f[free])
    return u.reshape(-1, 3)


def spring_K(x, a, b, k):
    d = x[b] - x[a]
    n = d / np.linalg.norm(d, axis=1, keepdims=True)
    blocks = k[:, None, None] * n[:, :, None] * n[:, None, :]
    rows, cols, vals = [], [], []
    for (p, q, s) in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
        for r in range(3):
            for c in range(3):
                rows.append(3 * p + r)
                cols.append(3 * q + c)
                vals.append(s * blocks[:, r, c])
    N = 3 * len(x)
    return sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (N, N)).tocsr()


def fem_K(x, tets, E, nu):
    N = 3 * len(x)
    rows, cols, vals = [], [], []
    vol = np.zeros(len(tets))
    for t, (tet, e, v) in enumerate(zip(tets, E, nu)):
        X = x[tet]
        M = np.hstack([np.ones((4, 1)), X])
        V = abs(np.linalg.det(M)) / 6.0
        vol[t] = V
        grads = np.linalg.inv(M)[1:].T  # 4x3: dN_i/dx
        B = np.zeros((6, 12))
        for i in range(4):
            gx, gy, gz = grads[i]
            B[:, 3 * i:3 * i + 3] = [[gx, 0, 0], [0, gy, 0], [0, 0, gz], [gy, gx, 0], [0, gz, gy], [gz, 0, gx]]
        lam = e * v / ((1 + v) * (1 - 2 * v))
        mu = e / (2 * (1 + v))
        D = np.zeros((6, 6))
        D[:3, :3] = lam
        D[np.arange(3), np.arange(3)] += 2 * mu
        D[np.arange(3, 6), np.arange(3, 6)] = mu
        Ke = V * B.T @ D @ B
        dofs = (3 * tet[:, None] + np.arange(3)).ravel()
        rows.append(np.repeat(dofs, 12))
        cols.append(np.tile(dofs, 12))
        vals.append(Ke.ravel())
    K = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (N, N)).tocsr()
    return K, vol


def report(name, x, u, labels, mass, fixed):
    down = -u[:, 2]
    names = {0: "tail", 1: "body", 2: "loop"}
    parts = ", ".join(f"{names[l]} {1000 * down[labels == l].mean():.1f}" for l in (0, 1, 2))
    print(f"{name}: mass {1000 * mass:.1f} g, {len(fixed)} gripped nodes; sag mean by part [mm]: {parts}; "
          f"max {1000 * down.max():.1f} mm")
    return down


def main():
    ply, mesh, material = sys.argv[1:4]
    grip = float(sys.argv[4]) if len(sys.argv) > 4 else 0.02

    v, e = read_ply(ply)
    xs = np.stack([v["x"], v["y"], v["z"]], 1).astype(float)
    ls = v["label"]
    K = spring_K(xs, e["a"].astype(int), e["b"].astype(int), e["k"].astype(float))
    f = np.zeros(xs.size)
    f[2::3] = -G * v["mass"]
    fixed_s, axis = grip_nodes(xs, ls == 0, grip)
    fixed_s = np.flatnonzero(fixed_s)
    us = solve(K, f, fixed_s)
    print(f"long axis {np.round(axis, 3)}, grip zone {1000 * grip:.0f} mm at the tail end")
    print(f"mass-spring springs: k [N/m] median {np.median(e['k']):.0f}, rest [mm] median {1000 * np.median(e['rest']):.1f}")
    sag_s = report("PhysTwin mass-spring (transferred)", xs, us, ls, v["mass"].sum(), fixed_s)

    xf, tets = read_mesh(mesh)
    mat = np.load(material)
    E, nu = mat["tet_E_nu"][:, 0], mat["tet_E_nu"][:, 1]
    rho = mat["tet_density"]
    tl = mat["tet_part_labels"]
    Kf, vol = fem_K(xf, tets, E, nu)
    node_label = np.full(len(xf), 2)
    for lab in (2, 1, 0):  # a node takes the softest part it touches
        node_label[np.unique(tets[tl == lab])] = lab
    f = np.zeros(xf.size)
    np.add.at(f, 3 * tets.ravel() + 2, -G * np.repeat(rho * vol / 4, 4))
    fixed_f = np.flatnonzero(grip_nodes(xf, node_label == 0, grip)[0])
    uf = solve(Kf, f, fixed_f)
    sag_f = report("ground-truth FEM (recordings)", xf, uf, node_label, (rho * vol).sum(), fixed_f)

    # Same toy weight for both: scale the FEM sag to the mass-spring's total mass (linear).
    scale = v["mass"].sum() / (rho * vol).sum()
    print(f"FEM sag at the mass-spring's weight (x{scale:.2f}): loop {1000 * scale * sag_f[node_label == 2].mean():.1f} mm, "
          f"max {1000 * scale * sag_f.max():.1f} mm")
    print(f"stiffness ratio (loop sag, same weight): {scale * sag_f[node_label == 2].mean() / sag_s[ls == 2].mean():.1f}x")


if __name__ == "__main__":
    main()
