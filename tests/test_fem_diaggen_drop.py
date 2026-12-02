"""Heterogeneous FEM drop tests for DiagGen (HAG4R) style assets.

The asset layout DiagGen engineers its assets into - a TetGen ASCII volume (`final_mesh.mesh`) plus per-tet
material fields in `heterogeneous_params.npz` - is reproduced with synthetic meshes, so the tests run on any
machine without external data. Each test builds one heterogeneous FEM body, drops it under gravity, and asserts
physically measurable outcomes: free-fall displacement, landing at rest on the ground, and per-part material
integrity after landing.
"""

import numpy as np
import pytest

import genesis as gs
from genesis.utils.misc import qd_to_numpy, tensor_to_array

from .utils.assertions import assert_allclose

_CUBE_VERTS = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
        [0.5, 0.5, 0.5],
    ],
    dtype=np.float64,
)
_CUBE_TETS = np.array(
    [
        [3, 0, 2, 8],
        [2, 0, 1, 8],
        [5, 4, 6, 8],
        [6, 4, 7, 8],
        [1, 0, 5, 8],
        [5, 0, 4, 8],
        [7, 3, 6, 8],
        [6, 3, 2, 8],
        [4, 0, 7, 8],
        [7, 0, 3, 8],
        [2, 1, 6, 8],
        [6, 1, 5, 8],
    ],
    dtype=np.int64,
)

# Part layout shared by every asset-shaped fixture: the first half of the tet list forms a soft region, the
# second half a stiff one, one real soft-stiff interface running through the unit cube.
_SOFT_E, _STIFF_E = 5.0e6, 2.2e9
_SOFT_NU, _STIFF_NU = 0.45, 0.37
_DENSITY = 1100.0


def _write_heterogeneous_cube(asset_dir, *, soft_fraction):
    """Write a DiagGen-shaped asset into `asset_dir`: TetGen ASCII `final_mesh.mesh` + `heterogeneous_params.npz`.

    `soft_fraction` of the tetrahedra get the soft material, the rest the stiff one. libigl's `.mesh` reader
    scans exact per-row column counts (4 for Vertices, 5 for Tetrahedra), so the marker and region integers
    are always emitted.
    """
    asset_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = asset_dir / "final_mesh.mesh"
    with open(mesh_path, "w") as f:
        f.write(f"MeshVersionFormatted 1\nDimension 3\n\nVertices\n{len(_CUBE_VERTS)}\n")
        f.writelines(f"{v[0]:.9f} {v[1]:.9f} {v[2]:.9f} 1\n" for v in _CUBE_VERTS)
        f.write(f"\nTetrahedra\n{len(_CUBE_TETS)}\n")
        f.writelines(" ".join(str(i + 1) for i in t) + " 2\n" for t in _CUBE_TETS)
        f.write("\nEnd\n")

    n_tets = len(_CUBE_TETS)
    n_soft = round(n_tets * soft_fraction)
    labels = np.zeros(n_tets, dtype=np.int64)
    labels[n_soft:] = 1
    e_per_tet = np.where(labels == 0, _SOFT_E, _STIFF_E).astype(np.float64)
    nu_per_tet = np.where(labels == 0, _SOFT_NU, _STIFF_NU).astype(np.float64)
    material_path = asset_dir / "heterogeneous_params.npz"
    np.savez(
        material_path,
        part_indices=np.arange(2, dtype=np.int64),
        part_E_nu=np.asarray([[_SOFT_E, _SOFT_NU], [_STIFF_E, _STIFF_NU]], dtype=np.float64),
        part_density=np.full(2, _DENSITY, dtype=np.float64),
        part_colors=np.asarray([[141.0, 211.0, 199.0], [255.0, 255.0, 179.0]], dtype=np.float64),
        tet_E_nu=np.stack([e_per_tet, nu_per_tet], axis=1),
        tet_density=np.full(n_tets, _DENSITY, dtype=np.float64),
        tet_part_labels=labels,
    )
    return mesh_path, material_path, labels


def _build_drop_scene(mesh_path, material_path, *, dt, drop_height, n_envs, show_viewer):
    """One heterogeneous FEM body above the default floor: the DiagGen-parity scene recipe."""
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=dt,
            gravity=(0.0, 0.0, -9.81),
        ),
        fem_options=gs.options.FEMOptions(
            use_implicit_solver=True,
            enable_rigid_mode_deflation=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(3.0, -3.0, 2.0),
            camera_lookat=(0.5, 0.5, 0.5),
        ),
        show_viewer=show_viewer,
        profiling_options=gs.options.ProfilingOptions(
            show_FPS=False,
        ),
    )
    scene.add_entity(gs.morphs.Plane())
    entity = scene.add_entity(
        morph=gs.morphs.TetMesh(file=str(mesh_path), pos=(0.0, 0.0, drop_height)),
        material=gs.materials.FEM.Elastic(
            E=_SOFT_E,
            nu=_SOFT_NU,
            rho=_DENSITY,
            heterogeneous=gs.materials.FEM.HeterogeneousMaterial(
                file=str(material_path),
                e_nu_key="tet_E_nu",
                density_key="tet_density",
                labels_key="tet_part_labels",
            ),
        ),
    )
    if n_envs:
        scene.build(n_envs=n_envs)
    else:
        scene.build()
    return scene, entity


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("dt", [1e-3, 1e-2])
@pytest.mark.parametrize("n_envs", [0, 2])
def test_heterogeneous_free_fall_displacement(asset_tmp_path, dt, n_envs, show_viewer):
    """A mixed-stiffness body free-falls `0.5 * g * t^2` before contact, at both dt scales."""
    mesh_path, material_path, _ = _write_heterogeneous_cube(asset_tmp_path / f"dt{dt}", soft_fraction=0.5)
    drop_height = 0.5
    steps = int(0.25 / dt)  # same simulated free-fall duration at both dt scales
    scene, entity = _build_drop_scene(
        mesh_path, material_path, dt=dt, drop_height=drop_height, n_envs=n_envs, show_viewer=show_viewer
    )

    initial_pos = tensor_to_array(entity.get_verts_pos())
    for _ in range(steps):
        scene.step(update_visualizer=False)
    final_pos = tensor_to_array(entity.get_verts_pos())

    expected_displacement = 0.5 * 9.81 * (steps * dt) ** 2
    initial_com_z = initial_pos[..., 2].mean(axis=-1)
    final_com_z = final_pos[..., 2].mean(axis=-1)
    assert_allclose(final_com_z, initial_com_z - expected_displacement, tol=0.15 * expected_displacement)


@pytest.mark.required
@pytest.mark.precision("64")
@pytest.mark.parametrize("dt", [1e-3, 1e-2])
def test_heterogeneous_drop_comes_to_rest_on_ground(asset_tmp_path, dt, show_viewer):
    """After landing, the body rests on the plane within a contact tolerance and its velocity goes to zero."""
    mesh_path, material_path, _ = _write_heterogeneous_cube(asset_tmp_path / f"dt{dt}", soft_fraction=0.5)
    scene, entity = _build_drop_scene(
        mesh_path, material_path, dt=dt, drop_height=0.25, n_envs=0, show_viewer=show_viewer
    )

    steps = int(1.5 / dt)
    for _ in range(steps):
        scene.step(update_visualizer=False)

    pos = tensor_to_array(entity.get_verts_pos())
    assert pos[..., 2].min() > -1.0e-2
    vel = tensor_to_array(entity.get_verts_vel())
    assert_allclose(vel, 0.0, tol=0.02)


@pytest.mark.required
@pytest.mark.precision("64")
def test_heterogeneous_parts_share_one_entity_after_drop(asset_tmp_path, show_viewer):
    """After landing, every part of the single-Entity body keeps positive mass, welding the interface."""
    mesh_path, material_path, labels = _write_heterogeneous_cube(asset_tmp_path, soft_fraction=0.5)
    scene, entity = _build_drop_scene(
        mesh_path, material_path, dt=1e-2, drop_height=0.25, n_envs=0, show_viewer=show_viewer
    )

    steps = int(1.5 / 1e-2)
    for _ in range(steps):
        scene.step(update_visualizer=False)

    mass_scaled = qd_to_numpy(scene.fem_solver.fem_info.elements.mass_scaled)[
        entity.el_start : entity.el_start + len(labels)
    ]
    for part in (0, 1):
        assert mass_scaled[labels == part].sum() > 0.0
