"""Measure geometric finger/object overlap through native load centroids along the CAD closing axis."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


def axial_crossings(triangles, xy):
    # Intersections with the line through xy in local +Z, using triangle barycentrics in XY.
    lo = triangles[:, :, :2].min(axis=1)
    hi = triangles[:, :, :2].max(axis=1)
    tri = triangles[np.all((lo <= xy) & (xy <= hi), axis=1)]
    if not len(tri):
        return np.array([])
    a, b, c = tri.transpose(1, 0, 2)
    u = b - a
    v = c - a
    w = xy - a[:, :2]
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    keep = np.abs(det) > 1e-16
    a, u, v, w, det = (x[keep] for x in (a, u, v, w, det))
    f = (w[:, 0] * v[:, 1] - w[:, 1] * v[:, 0]) / det
    g = (u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / det
    inside = (f >= -1e-10) & (g >= -1e-10) & (f + g <= 1 + 1e-10)
    z = np.sort((a[:, 2] + f * u[:, 2] + g * v[:, 2])[inside])
    return z[np.r_[True, np.diff(z) > 1e-8]] if len(z) else z


def measure(run, asset):
    ev = run / "evaluator"
    tree = ET.parse(ev / "play_g2.pads.urdf")
    info = json.loads((ev / "run.json").read_text())
    binding = np.load(asset / "appearance/visual_to_physics.npz")
    faces = binding["physics_vertex_indices"][binding["visual_faces"]]
    regions = binding["boundary_face_part_ids"]
    x = np.load(ev / "vertices_m.npy", mmap_mode="r")
    s = dict(np.load(ev / "samples.npz"))
    results = {}
    for j, name in enumerate(["g2_left_link", "g2_right_link"]):
        coll = tree.find(f"./link[@name='{name}']/collision")
        mesh = coll.find("geometry/mesh")
        pad = trimesh.load(mesh.get("filename"), process=False)
        origin = coll.find("origin")
        vertices = pad.vertices * np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
        vertices = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).apply(
            vertices
        ) + np.fromstring(origin.get("xyz"), sep=" ")
        cad = vertices[pad.faces]
        for i, role in enumerate(["housing", "jacket"]):
            selected = faces[regions == i]
            ids, inverse = np.unique(selected, return_inverse=True)
            triangles = inverse.reshape(selected.shape)
            poses = s["links"][:, i, info["link_names"][i].index(name)]
            ticks = np.flatnonzero(s["loads"][:, i, j, i] >= 0.05)
            depths = []
            missing = 0
            for k in ticks:
                pose = poses[k]
                inv = Rotation.from_quat(pose[[4, 5, 6, 3]]).inv()
                centre = inv.apply(s["contact_points"][k, i, j] - pose[:3])
                xy = centre[:2]
                pad_z = axial_crossings(cad, xy)
                hub_z = axial_crossings(inv.apply(x[k, ids] - pose[:3])[triangles], xy)
                if not len(pad_z) or len(hub_z) < 2 or len(hub_z) % 2:
                    missing += 1
                    continue
                # The first CAD intersection is the inward face. Use the hub's occupied
                # interval closest to that face in case this line crosses several sections.
                z = pad_z[0]
                lo, hi = hub_z[::2], hub_z[1::2]
                ix = np.argmin(np.maximum(np.maximum(lo - z, z - hi), 0))
                depths.append(float(np.clip(hi[ix] - max(z, lo[ix]), 0, pad_z[-1] - z)))
            results[role + "_" + name] = {
                "loaded_ticks": len(ticks),
                "measured_ticks": len(depths),
                "missing_intersections": missing,
                "median_m": float(np.median(depths)) if depths else None,
                "maximum_m": float(np.max(depths)) if depths else None,
            }
    return results
