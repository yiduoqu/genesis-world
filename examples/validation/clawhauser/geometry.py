import hashlib
import json
from types import SimpleNamespace

import numpy as np

SHA256 = {
    "final_mesh.mesh": "df3d1505d96d36fbfa76291e7ab94269a30500ba5e4b87516d0bf8f57f0c6458",
    "heterogeneous_params.npz": "7cfc8ca3cc7c08d261aa90b08832230801fec1ac62848d0e9239d9e2f318e8c6",
}
PARTS = ("tail", "body", "loop_and_clasp")
TETS_PER_PART = [2335, 2713, 1802]
INTERFACE_FACES = {"0-1": 200, "1-2": 167}
VERTICES = 1840
# The mass of the asset as it is on disk, before any part override.
ASSET_MASS_KG = 0.12506550861549387
# The fields a `(part, field, value)` override row may name, as the column of the archive's `tet_` and `part_` arrays.
FIELDS = {
    "youngs_modulus_pa": ("E_nu", 0),
    "poisson_ratio": ("E_nu", 1),
    "density_kg_m3": ("density", ...),
}


def read_medit(path):
    """Vertices, zero-based tetrahedra and their references from an ASCII Medit file."""
    tokens = path.read_text().split()

    def block(name, width):
        start = tokens.index(name)
        count = int(tokens[start + 1])
        return np.array(tokens[start + 2 : start + 2 + count * width]).reshape(count, width)

    tetrahedra = block("Tetrahedra", 5).astype(np.int64)
    return SimpleNamespace(
        vertices=block("Vertices", 4)[:, :3].astype(np.float64),
        tetrahedra=tetrahedra[:, :4] - 1,
        tetrahedron_references=tetrahedra[:, 4],
    )


def part_mass(mesh, material):
    """The mass of each material part in `PARTS` order."""
    corners = mesh.vertices[mesh.tetrahedra]
    volume = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6
    return np.bincount(material["tet_part_labels"], weights=volume * material["tet_density"], minlength=len(PARTS))


def read_source(root, overrides=()):
    """The asset's mesh and per-tet material, where each `(part, field, value)` row replaces one part's value."""
    for name, expected in SHA256.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"asset mismatch for {name}")
    mesh = read_medit(root / "final_mesh.mesh")
    with np.load(root / "heterogeneous_params.npz") as archive:
        material = {key: archive[key].copy() for key in archive.files}
    assert abs(part_mass(mesh, material).sum() - ASSET_MASS_KG) < 1e-12
    centroid = mesh.vertices[mesh.tetrahedra].mean(axis=1)
    for row in overrides:
        part, field, value = row[:3]
        key, column = FIELDS[field]
        rows = material["tet_part_labels"] == part
        if len(row) > 3:  # v9 GT: a region of the part, by tet centroid in the asset frame (metres)
            region = row[3]
            if "y_max_m" in region:
                rows &= centroid[:, 1] < region["y_max_m"]
            if "y_min_m" in region:
                rows &= centroid[:, 1] >= region["y_min_m"]
            if not rows.any() or not value > 0:
                raise ValueError(f"invalid region override {row}")
            material["tet_" + key][rows, column] = value
            continue
        if not rows.any() or not value > 0:
            raise ValueError(f"invalid part override {part, field, value}")
        material["tet_" + key][rows, column] = value
        material["part_" + key][material["part_indices"] == part, column] = value
    return mesh, material


def part_vertices(mesh, material):
    """Vertex indices of each material part, in `PARTS` order. Interface vertices belong to both neighbours."""
    labels = material["tet_part_labels"]
    return [np.unique(mesh.tetrahedra[labels == part]) for part in range(len(PARTS))]


def audit(entity, mesh, material, translation, destination):
    state = entity.get_state(track_grad=False)
    x = state.pos.cpu().numpy().reshape(-1, 3)
    solver = entity.solver
    info = solver.elements_i.to_numpy()
    active = state.active.cpu().numpy().reshape(-1)
    assert np.all(active) and len(active) == sum(TETS_PER_PART)
    assert len(x) == VERTICES and len(solver.entities) == 1
    np.testing.assert_allclose(x - translation, mesh.vertices, atol=2e-15, rtol=0)
    np.testing.assert_array_equal(info["el2v"], mesh.tetrahedra)
    # The Medit file carries one reference for every tetrahedron. The parts come from the material archive.
    labels = material["tet_part_labels"]
    np.testing.assert_array_equal(labels, entity._heterogeneous_material_np.labels)
    e, nu = material["tet_E_nu"].T
    np.testing.assert_allclose(info["mu"], e / (2 * (1 + nu)), rtol=1e-12)
    np.testing.assert_allclose(info["lam"], e * nu / ((1 + nu) * (1 - 2 * nu)), rtol=1e-12)
    mass = info["mass_scaled"] / solver.vol_scale
    np.testing.assert_allclose(mass / info["V"], material["tet_density"], rtol=2e-12)
    expected_mass = part_mass(mesh, material)
    assert abs(mass.sum() - expected_mass.sum()) < 1e-12
    counts = np.bincount(labels)
    assert list(counts) == TETS_PER_PART
    assert not solver._enable_vertex_constraints and entity.sim.coupler.rigid_fem_snap is None
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    boundary = {}
    adjacency = []
    interfaces = {}
    for i, tet in enumerate(mesh.tetrahedra):
        for face in ((0, 1, 2), (0, 2, 3), (0, 1, 3), (1, 2, 3)):
            face_key = tuple(sorted(tet[list(face)]))
            neighbor = boundary.pop(face_key, None)
            if neighbor is None:
                boundary[face_key] = i
            else:
                adjacency.append((neighbor, i))
                if labels[neighbor] != labels[i]:
                    pair = "-".join(map(str, sorted([labels[neighbor], labels[i]])))
                    interfaces[pair] = interfaces.get(pair, 0) + 1
    edges = np.array(adjacency).T
    graph = coo_matrix((np.ones(edges.shape[1]), edges), shape=(len(labels), len(labels)))
    components = connected_components(graph, directed=False, return_labels=False)
    assert components == 1 and interfaces == INTERFACE_FACES
    report = {
        "face_connected_components": components,
        "shared_interface_faces": interfaces,
        "mesh_sha256": SHA256["final_mesh.mesh"],
        "asset_files_verified": len(SHA256),
        "active_tets": int(active.sum()),
        "vertices": len(x),
        "part_order": list(PARTS),
        "tets_per_part": counts.tolist(),
        "rest_max_abs_error_m": float(abs(x - translation - mesh.vertices).max()),
        "connectivity_exact": True,
        "material_labels_exact": True,
        "per_tet_lame_and_density_verified": True,
        "mass_kg": float(mass.sum()),
        "part_mass_kg": expected_mass.tolist(),
        "toy_fem_entities": 1,
        "toy_rigid_entities": 0,
        "pins": 0,
        "snap_rows": 0,
        "before_gravity": True,
    }
    (destination / "geometry.json").write_text(json.dumps(report, indent=2))
    return x
