"""Copy a hybrid fit and remove named tetrahedra from its asset mesh.

    make_meshfix.py SRC_FIT DST_FIT TET [TET ...]

Vertices are untouched (every vertex of a removed tet must still belong to another tet), so the
particles, visual binding and the task's own mesh measurements stay the same. Per-tet arrays in
heterogeneous_params.npz drop the same rows; visual_to_physics.npz boundary-face owners are renumbered.
The asset records what was removed and why in mesh_repair.json.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
remove = sorted({int(t) for t in sys.argv[3:]})
winner = json.loads((src / "result.json").read_text())["winner"]
rel = Path("search/hybrid") / format(winner["value"], ".9g") / "asset"
if dst.exists():
    raise SystemExit(f"{dst} exists")
dst.mkdir(parents=True)
shutil.copy2(src / "result.json", dst / "result.json")
shutil.copytree(src / rel, dst / rel)
a, s = dst / rel, src / rel

sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
lines = (s / "final_mesh.mesh").read_text().split("\n")
nv = int(lines[lines.index("Vertices") + 1])
ti = lines.index("Tetrahedra")
nt = int(lines[ti + 1])
rows = lines[ti + 2: ti + 2 + nt]
T = np.array([[int(x) for x in r.split()[:4]] for r in rows]) - 1
keep = np.ones(nt, bool)
keep[remove] = False
used = np.zeros(nv, bool)
used[T[keep].ravel()] = True
if not used.all():
    raise SystemExit(f"removing {remove} orphans vertices {np.flatnonzero(~used).tolist()}")
new_rows = [r for r, k in zip(rows, keep) if k]
out = lines[: ti + 1] + [str(len(new_rows))] + new_rows + lines[ti + 2 + nt:]
(a / "final_mesh.mesh").write_text("\n".join(out))

with np.load(s / "heterogeneous_params.npz") as p:
    arrays = {k: (p[k][keep] if p[k].shape[:1] == (nt,) else p[k]) for k in p.files}
np.savez(a / "heterogeneous_params.npz", **arrays)

# Renumber boundary-face owners; a face owned by a removed tet goes to the kept tet sharing most of its vertices.
v2p = s / "appearance/visual_to_physics.npz"
with np.load(v2p) as b:
    binding = {k: b[k] for k in b.files}
new_index = np.cumsum(keep) - 1
owners = binding["boundary_face_tet_indices"].copy()
faces_phys = binding["physics_vertex_indices"][binding["visual_faces"]]
for f in np.flatnonzero(~keep[owners]):
    share = np.isin(T, faces_phys[f]).sum(1) * keep
    owners[f] = int(np.argmax(share))
binding["boundary_face_tet_indices"] = new_index[owners].astype(np.int64)
np.savez(a / "appearance/visual_to_physics.npz", **binding)

P = np.loadtxt([l for l in lines[lines.index("Vertices") + 2: lines.index("Vertices") + 2 + nv]])[:, :3][T[remove]]
vols = [abs(float(np.linalg.det(t[1:] - t[:1]) / 6)) for t in P]
labels = np.load(s / "heterogeneous_params.npz")["tet_part_labels"][remove]
dens = np.load(s / "heterogeneous_params.npz")["tet_density"][remove]
repair = {
    "original_mesh_sha256": sha(s / "final_mesh.mesh"),
    "repaired_mesh_sha256": sha(a / "final_mesh.mesh"),
    "removed_tets": [{"index": t, "part": int(l), "rest_volume_m3": v, "mass_kg": v * float(d)}
                     for t, l, v, d in zip(remove, labels, vols, dens)],
    "tets_before_after": [nt, int(keep.sum())],
    "vertices_unchanged": True,
    "reason": "Small surface tet at the body-loop neck that inverts (J down to -0.047) while the toy hangs by "
              "its loop; the only tet of 6,850 to invert in the SIMPACT Panda rollouts (probe_inversion.py).",
}
(a / "mesh_repair.json").write_text(json.dumps(repair, indent=2) + "\n")
print(json.dumps(repair, indent=2))
