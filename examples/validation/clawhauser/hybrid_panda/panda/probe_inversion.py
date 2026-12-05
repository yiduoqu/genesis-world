"""Find which hybrid tets invert, and when, by replaying the head of a SIMPACT plan in the Panda worker.

    probe_inversion.py PLAN_JSON N_ACTIONS OUT_DIR

Runs ``simpact-panda/worker.py`` exactly as the planner does, on the first N_ACTIONS actions of PLAN_JSON,
with ``MeshQuality`` extended to latch per tet: the smallest J, the number of inverted substeps and the
first inverted substep, plus a per-substep series of inverted-tet count and minimum J. Writes
OUT_DIR/inversion.npz with rest-shape tet data for the analysis.
"""
import atexit
import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import warp as wp

plan_path, n_actions, out_dir = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]).resolve()
out_dir.mkdir(parents=True, exist_ok=True)
plan = json.loads(plan_path.read_text())
plan["action_sequence"] = plan["action_sequence"][:n_actions]
(out_dir / "plan.json").write_text(json.dumps(plan, indent=2))

SERIES = wp.constant(400_000)


@wp.kernel
def _per_tet(
    q: wp.array[wp.vec3],
    tets: wp.array[wp.vec4i],
    rest_det: wp.array[float],
    step: wp.array[int],
    tmin: wp.array[float],
    tcount: wp.array[int],
    tfirst: wp.array[int],
    tlast: wp.array[int],
    series_count: wp.array[int],
    series_min: wp.array[float],
):
    t = wp.tid()
    tet = tets[t]
    a = q[tet[0]]
    j = wp.dot(q[tet[1]] - a, wp.cross(q[tet[2]] - a, q[tet[3]] - a)) / rest_det[t]
    if not wp.isfinite(j):
        return
    s = step[0]
    wp.atomic_min(tmin, t, j)
    if s < SERIES:
        wp.atomic_min(series_min, s, j)
    if j <= 0.0:
        wp.atomic_add(tcount, t, 1)
        wp.atomic_min(tfirst, t, s)
        wp.atomic_max(tlast, t, s)
        if s < SERIES:
            wp.atomic_add(series_count, s, 1)


@wp.kernel
def _tick(step: wp.array[int]):
    step[0] = step[0] + 1


import representations.hybrid_hetero.mesh_quality as mq  # noqa: E402

_init, _sample = mq.MeshQuality.__init__, mq.MeshQuality.sample
probe = {}


def __init__(self, sim, entity):
    d = sim.model.device
    n = len(entity.source_tets)
    probe.update(
        step=wp.zeros(1, dtype=int, device=d),
        tmin=wp.ones(n, dtype=float, device=d),
        tcount=wp.zeros(n, dtype=int, device=d),
        tfirst=wp.full(n, 2**31 - 1, dtype=int, device=d),
        tlast=wp.full(n, -1, dtype=int, device=d),
        series_count=wp.zeros(SERIES, dtype=int, device=d),
        series_min=wp.ones(SERIES, dtype=float, device=d),
        dt=[],
    )
    verts = entity.source_vertices * entity.spec.scale
    tets = np.asarray(entity.source_tets)
    probe["host"] = dict(
        rest_vertices=verts,
        source_tets=tets,
        labels=np.asarray(entity.tet_part_labels),
    )
    _init(self, sim, entity)
    probe["self"] = self


def sample(self, state, dt):
    _sample(self, state, dt)
    if not probe["dt"]:
        probe["dt"].append(float(dt))
    p = probe
    wp.launch(
        _per_tet,
        dim=len(self.tets),
        inputs=[state.particle_q, self.tets, self.rest_det, p["step"], p["tmin"], p["tcount"], p["tfirst"],
                p["tlast"], p["series_count"], p["series_min"]],
        device=self.device,
    )
    wp.launch(_tick, dim=1, inputs=[p["step"]], device=self.device)


mq.MeshQuality.__init__, mq.MeshQuality.sample = __init__, sample


def dump():
    if "self" not in probe:
        return
    p = probe
    steps = int(p["step"].numpy()[0])
    np.savez_compressed(
        out_dir / "inversion.npz",
        steps=steps,
        dt=np.asarray(p["dt"][:1] or [np.nan]),
        tmin=p["tmin"].numpy(),
        tcount=p["tcount"].numpy(),
        tfirst=p["tfirst"].numpy(),
        tlast=p["tlast"].numpy(),
        series_count=p["series_count"].numpy()[: min(steps, SERIES)],
        series_min=p["series_min"].numpy()[: min(steps, SERIES)],
        part_ids=p["self"].part_ids,
        **p["host"],
    )
    print(f"[probe] wrote {out_dir / 'inversion.npz'} steps={steps}", flush=True)


atexit.register(dump)

C = Path("/workspace/diagen/clawhauser-task")
T = C / "simpact-campaign-v5-hybrid-panda"
sys.argv = [
    str(C / "hybrid-v5/simpact-panda/worker.py"),
    "--model", "hybrid",
    "--parameters", os.environ.get("PROBE_PARAMS", str(T / "selected_parameters.json")),
    "worker", "--task", "clawhauser_hang",
    "--out", str(out_dir / "run"),
    "--plan", str(out_dir / "plan.json"),
    "--index", "0",
    "--task-config", os.environ.get("PROBE_TASK", str(T / "trials/hybrid/trial-1/task.json")),
]
os.chdir(C / "hybrid-v5")
runpy.run_path(sys.argv[0], run_name="__main__")
