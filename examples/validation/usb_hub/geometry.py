import hashlib
import json
from pathlib import Path

import numpy as np
from hag4r_mpc.assets.medit import parse_medit_v1


def read_source(root):
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["final_mesh.mesh"] == "c9dd0e1264207d318aa14e718082289d8be7d8d1ca7a96b05b90290ac3a651fb"
    for name, expected in manifest.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"manifest mismatch for {name}")
    return parse_medit_v1(root / "final_mesh.mesh"), np.load(root / "heterogeneous_params.npz")


def audit(entity, mesh, material, translation, destination):
    state = entity.get_state(track_grad=False)
    x = state.pos.cpu().numpy().reshape(-1, 3)
    solver = entity.solver
    info = solver.elements_i.to_numpy()
    active = state.active.cpu().numpy().reshape(-1)
    assert np.all(active) and len(active) == 6974
    assert len(x) == 2462 and len(solver.entities) == 1
    np.testing.assert_allclose(x - translation, mesh.vertices, atol=2e-15, rtol=0)
    np.testing.assert_array_equal(info["el2v"], mesh.tetrahedra)
    labels = material["tet_part_labels"]
    np.testing.assert_array_equal(labels, mesh.tetrahedron_references - 1)
    np.testing.assert_array_equal(labels, entity._heterogeneous_material_np.labels)
    e, nu = material["tet_E_nu"].T
    np.testing.assert_allclose(info["mu"], e / (2 * (1 + nu)), rtol=1e-12)
    np.testing.assert_allclose(info["lam"], e * nu / ((1 + nu) * (1 - 2 * nu)), rtol=1e-12)
    mass = info["mass_scaled"] / solver.vol_scale
    np.testing.assert_allclose(mass / info["V"], material["tet_density"], rtol=2e-12)
    assert abs(mass.sum() - 0.06648708251185943) < 1e-12
    counts = np.bincount(labels)
    assert list(counts) == [2758, 1186, 1737, 1293]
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
    assert components == 1 and interfaces == {"0-1": 6, "1-2": 21, "2-3": 34}
    report = {
        "face_connected_components": components,
        "shared_interface_faces": interfaces,
        "mesh_sha256": "c9dd0e1264207d318aa14e718082289d8be7d8d1ca7a96b05b90290ac3a651fb",
        "manifest_files_verified": 9,
        "active_tets": int(active.sum()),
        "vertices": len(x),
        "tets_per_part": counts.tolist(),
        "rest_max_abs_error_m": float(abs(x - translation - mesh.vertices).max()),
        "connectivity_exact": True,
        "material_labels_exact": True,
        "per_tet_lame_and_density_verified": True,
        "mass_kg": float(mass.sum()),
        "hub_fem_entities": 1,
        "hub_rigid_entities": 0,
        "pins": 0,
        "snap_rows": 0,
        "before_gravity": True,
    }
    (destination / "geometry.json").write_text(json.dumps(report, indent=2))
    return x
