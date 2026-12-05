"""Diagnose how far the Clawhauser loop droops when the toy only rests on the table.

Use: diag_static.py NAME PLUSH_E LOOP_E RIGID(0|1) TICKS [genesis]
`genesis` uses the recorder's Poisson ratios and density classes instead of the hybrid export's.
"""

import json
import sys
from pathlib import Path

import numpy as np

T = Path("/workspace/diagen/clawhauser-task")
C = T / "clawhauser-handoff/code"
P = T / "planner-e0b8091"
sys.path[:0] = [str(C / "newton"), str(C / "planner"), str(C / "calibration"), str(P), str(P / "examples/10_heterogeneous")]

import backend  # noqa: E402
import replay_model  # noqa: E402

PARTS = {"loop": (0, 7), "body": (7, 19), "tail": (19, 30)}


def rotation(a, b):
    """Best rigid rotation taking points a to points b."""
    a0, b0 = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a0.T @ b0)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1, 1, d]) @ u.T


def angle(r):
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))


def droop(markers):
    start, end = markers[0].astype(float), markers[-1].astype(float)
    rot = {k: rotation(start[a:b], end[a:b]) for k, (a, b) in PARTS.items()}
    return {
        "body_turn_deg": round(angle(rot["body"]), 1),
        "loop_turn_deg": round(angle(rot["loop"]), 1),
        "loop_vs_body_deg": round(angle(rot["loop"] @ rot["body"].T), 1),
        "tail_vs_body_deg": round(angle(rot["tail"] @ rot["body"].T), 1),
        "loop_z_mm": [round(float(1000 * end[:5, 2].min()), 1), round(float(1000 * end[:5, 2].max()), 1)],
    }


def seam(obs):
    x, tet = replay_model.read_geometry(obs / "geometry/final_mesh.mesh")
    with np.load(obs / "geometry/rest.npz") as archive:
        label = archive["tet_part_labels"].astype(int)
    rows = label == 2
    nodes = np.unique(tet[rows])
    shared = nodes[np.isin(nodes, np.unique(tet[~rows]))]
    other = {int(k): int(np.isin(shared, np.unique(tet[label == k])).sum()) for k in (0, 1)}
    volume = np.abs(np.linalg.det(x[tet[:, 1:]] - x[tet[:, :1]])) / 6
    com = np.average(x[tet[rows]].mean(1), weights=volume[rows], axis=0)
    centre = x[shared].mean(0)
    spread = np.linalg.svd(x[shared] - centre, compute_uv=False) / np.sqrt(len(shared))
    faces = 0
    for t in tet[rows]:
        faces += sum(np.isin(np.delete(t, i), shared).all() for i in range(4))
    return {
        "loop_nodes": len(nodes),
        "seam_nodes": len(shared),
        "seam_nodes_shared_with_part": other,
        "loop_tet_faces_on_seam_nodes": int(faces),
        "seam_rms_extent_mm": (1000 * spread).round(2).tolist(),
        "seam_centre_mm": (1000 * centre).round(1).tolist(),
        "loop_com_mm": (1000 * com).round(1).tolist(),
        "lever_mm": round(float(1000 * np.linalg.norm(com - centre)), 1),
        "loop_volume_cm3": round(float(1e6 * volume[rows].sum()), 2),
    }


def main():
    name, plush, loop, rigid, ticks = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    clip = T / "recordings/calibration-1-tail-bend"
    obs = backend.hub.observations(clip)
    out = T / "diag" / name
    out.mkdir(parents=True, exist_ok=True)
    if name == "seam":
        print(json.dumps(seam(obs), indent=1))
        with np.load(obs / "sensors.npz") as recorded:
            print("recorded settle (2 s):", droop(recorded["marker_world_m"][:121]))
            print("recorded settle (4 s):", droop(recorded["marker_world_m"][:241]))
        return
    replay_model.HARD_SKIN_PA = loop
    replay_model.RIGID_GROUPS = [[2]] if rigid else []
    flags = sys.argv[6:]
    if "genesis" in flags or "gnu" in flags:
        replay_model.POISSON = np.array([0.45, 0.45, 0.49])
    if "genesis" in flags or "gdens" in flags:
        replay_model.DENSITY_PRIOR = np.array([300.0, 300.0, 1100.0])
    if "udens" in flags:
        replay_model.DENSITY_PRIOR = np.array([300.0, 300.0, 300.0])
    solver = dict(replay_model.SOLVER_PRESETS["hybrid"])
    for flag in flags:
        if flag.startswith("it="):
            solver["iterations"] = int(flag[3:])
        if flag.startswith("sub="):
            solver["physics_substeps"] = int(flag[4:])
    replay_model.SOLVER_PRESETS["hybrid"] = solver
    receipt = replay_model.prepare(P, obs, "hybrid", plush, out / "asset")
    backend.hub.run(out / "asset", P, obs, out / "predictions.npz", "cuda:0", ticks, None, False, True, None)
    with np.load(out / "predictions.npz") as data:
        markers = data["marker_world_m"]
    with np.load(obs / "sensors.npz") as recorded:
        target = recorded["marker_world_m"][: len(markers)]
    error = 1000 * np.linalg.norm(markers - target, axis=-1)[-1]
    result = {
        "name": name,
        "plush_E_pa": plush,
        "loop_E_pa": loop,
        "rigid_loop": bool(rigid),
        "poisson": receipt["poisson_ratio"],
        "region_mass_g": (1000 * np.array(receipt["region_mass_kg"])).round(2).tolist(),
        "ticks": ticks,
        "substeps_x_iterations": [solver["physics_substeps"], solver["iterations"]],
        "still_mm_last_10_ticks": round(float(1000 * np.linalg.norm(markers[-1] - markers[-11], axis=-1).max()), 3),
        **droop(markers),
        "error_vs_recorded_mm": {k: round(float(error[a:b].mean()), 2) for k, (a, b) in PARTS.items()},
        "runtime_s": round(json.loads((out / "predictions.json").read_text())["runtime_s"], 1),
    }
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print("RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
