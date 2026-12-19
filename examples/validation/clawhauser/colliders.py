"""Watertight collision shells for the AIRBOT links that can touch the toy.

The CAD meshes are assemblies of overlapping, partly open shells, so rigid--FEM contact sees internal faces and
sheets without an inside. Each link is voxelised (winding number, plus a band around open sheets), meshed with
marching cubes and decimated into one closed shell.
"""

from pathlib import Path

import igl
import numpy as np
import pymeshlab
import trimesh
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

import arm as robot

LINKS = ("link6", "eef_connect_base_link", "g2_base_link", *robot.FINGER_LINKS)
OUT = Path(__file__).resolve().parent / "colliders"
PITCH_M = 0.0005
FACES = 4000


def shell(src):
    m = trimesh.load(src, force="mesh")
    v, f = m.vertices.astype(np.float64), m.faces.astype(np.int64)
    lo, hi = v.min(0) - 3 * PITCH_M, v.max(0) + 3 * PITCH_M
    axes = [np.arange(a, b + PITCH_M, PITCH_M) for a, b in zip(lo, hi)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    inside = np.abs(igl.fast_winding_number(v, f, grid)) > 0.5
    inside |= igl.point_mesh_squared_distance(grid, v, f)[0] < (0.75 * PITCH_M) ** 2
    occ = gaussian_filter(inside.reshape([len(a) for a in axes]).astype(np.float32), 0.7)  # smooth field: manifold MC
    verts, faces, *_ = marching_cubes(occ, 0.5, spacing=(PITCH_M,) * 3)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(verts + lo, faces))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=FACES, preservetopology=True, qualitythr=0.5)
    out = trimesh.Trimesh(ms.current_mesh().vertex_matrix(), ms.current_mesh().face_matrix())
    out = max(out.split(only_watertight=False), key=lambda p: abs(p.volume))  # drop specks from stray windings
    if out.volume < 0:
        out.invert()
    if not out.is_watertight or out.volume <= 0:
        raise ValueError(f"collider for {src.name} is not a closed shell ({out.body_count} bodies, volume {out.volume})")
    return out


def build():
    OUT.mkdir(exist_ok=True)
    for name in LINKS:
        path = OUT / f"{name}.stl"
        if not path.exists():
            shell(robot.ROOT / f"meshes/{name}.STL").export(path)
    return {name: OUT / f"{name}.stl" for name in LINKS}


if __name__ == "__main__":
    for name, path in build().items():
        src, m = trimesh.load(robot.ROOT / f"meshes/{name}.STL"), trimesh.load(path)
        print(f"{name}: {len(m.faces)} faces, watertight {m.is_watertight}, extents {np.round(m.extents, 4)} "
              f"(CAD {np.round(src.extents, 4)})")
