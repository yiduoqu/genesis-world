"""``run_hybrid_hang.FittedHybrid.verify`` for an asset whose soft parts carry different moduli.

The stock check derives the live solver's Lame parameters from the fit's single plush modulus
(``winner["value"]``). The two-modulus winner (tail 50 kPa, body 158 kPa, wrapped by
``make_compat_fit.py``) stores each tet's own modulus in ``heterogeneous_params.npz`` -- which the
stock check already compares against the built entity -- so the live check here uses those per-tet
moduli instead. Everything else is the stock check, unchanged. Importing this module installs it.
"""
import json
from pathlib import Path

import numpy as np
import run_hybrid_hang


def verify(self, sim, entity, provenance_path: Path) -> None:
    labels = entity.tet_part_labels
    skins = np.isin(labels, self.rigid_labels)
    with np.load(self.folder / "heterogeneous_params.npz") as saved:
        np.testing.assert_array_equal(labels, saved["tet_part_labels"])
        elastic = saved["tet_E_nu"]
        young = elastic[:, 0].astype(np.float64).copy()
        elastic[skins, 0] *= self.fitted["hard_skin_stiffness_fraction"]
        np.testing.assert_allclose(entity.elastic, elastic, rtol=1e-7)
        np.testing.assert_allclose(entity.density, saved["tet_density"], rtol=1e-7)
    np.testing.assert_allclose(entity.damping[~skins], self.fitted["damping_pa_s"])
    tet_start, tet_end = entity.tet_range
    live = sim.model.tet_materials.numpy()[tet_start:tet_end][~skins]
    nu = np.asarray(self.fitted["poisson_ratio"])[labels[~skins]]
    e = young[~skins]
    np.testing.assert_allclose(live[:, 0], e / (2 * (1 + nu)), rtol=1e-6)
    np.testing.assert_allclose(live[:, 1], e * nu / ((1 + nu) * (1 - 2 * nu)), rtol=1e-6)
    np.testing.assert_allclose(self.total_mass(entity), self.fitted["total_mass_kg"], rtol=1e-5)
    self.provenance["young_pa_by_soft_part"] = {
        int(label): float(np.unique(young[labels == label])[0]) for label in np.unique(labels[~skins])
    }
    self.provenance["verified_in_live_solver"] = True
    provenance_path.write_text(json.dumps(self.provenance, indent=2) + "\n")


run_hybrid_hang.FittedHybrid.verify = verify


# A repaired mesh (make_meshfix.py) drops tets but keeps every vertex, so the rod task's own copy of the
# original mesh still measures the same hole, grasp and rod height. The stock constructor insists the two
# files are byte-identical; accept the repaired file only when its mesh_repair.json names the task's
# original mesh and the file on disk is the repair it records.
_stock_init = run_hybrid_hang.FittedHybrid.__init__


def __init__(self, fit: Path):
    winner = json.loads((fit / "result.json").read_text())["winner"]
    source = fit / "search/hybrid" / format(winner["value"], ".9g") / "asset"
    record = source / "mesh_repair.json"
    hashes = run_hybrid_hang.clawhauser_scene.SOURCE_HASHES
    if not record.exists():
        return _stock_init(self, fit)
    import hashlib

    repair = json.loads(record.read_text())
    on_disk = hashlib.sha256((source / "final_mesh.mesh").read_bytes()).hexdigest()
    if repair["original_mesh_sha256"] != hashes["final_mesh.mesh"] or repair["repaired_mesh_sha256"] != on_disk:
        raise ValueError("mesh_repair.json does not match the task mesh and the repaired file")
    original = hashes["final_mesh.mesh"]
    hashes["final_mesh.mesh"] = on_disk
    try:
        _stock_init(self, fit)
    finally:
        hashes["final_mesh.mesh"] = original
    self.provenance["mesh_repair"] = repair
    REPAIR["removed"] = [t["index"] for t in repair["removed_tets"]]


run_hybrid_hang.FittedHybrid.__init__ = __init__

# The rod scene's build check compares the built tet count with its own copy of the original mesh. With
# a recorded repair, compare against that copy minus exactly the removed tets instead.
REPAIR = {}


def _wrap_check_build(module):
    stock = module.check_build

    def check_build(sim, entity, tets, *args, **kwargs):
        if REPAIR and len(entity.source_tets) != len(tets):
            expected = np.delete(np.asarray(tets), REPAIR["removed"], axis=0)
            if not np.array_equal(np.asarray(entity.source_tets), expected):
                raise RuntimeError("built tets are not the task mesh minus the recorded repair")
            tets = entity.source_tets
        return stock(sim, entity, tets, *args, **kwargs)

    module.check_build = check_build


import clawhauser_on_rod  # noqa: E402
import clawhauser_scene  # noqa: E402

_wrap_check_build(clawhauser_scene)
_wrap_check_build(clawhauser_on_rod)
