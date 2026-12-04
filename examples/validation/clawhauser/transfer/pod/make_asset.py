"""Write clawhauser_v25: the task's MPM toy (clawhauser_coarse_e100) at a 2.5 mm voxel, 1.25 mm lattice.

Same converter, same source mesh and materials; only the resolution changes. The e100 asset differs from
clawhauser_coarse only in having no Young's-modulus cap and the loop at nu 0.49, so both are reproduced here.
"""
import json
import sys
from dataclasses import replace

import numpy as np
from representations.mpm import ASSETS, convert as c, loader

NAME, VOXEL = sys.argv[1], float(sys.argv[2])
c.OBJECTS[NAME] = c.OBJECTS["clawhauser_coarse"]
c.SOURCE[NAME] = "clawhauser"
cfg = replace(c.CONVERT, spacing=VOXEL / 2, young_modulus_cap=1e12)
print(json.dumps(c.convert(NAME, cfg, replace(c.SOLVER, voxel_size=VOXEL), {}, c.EMPM_SURFACE)))
ref = loader.load(ASSETS / "clawhauser_coarse_e100" / "mpm.json")
new = loader.load(ASSETS / NAME / "mpm.json")
# Match e100 per part (no cap; its loop at nu 0.49), then write it back.
by_label = {lab: (ref.young_modulus[ref.label == lab][0], ref.poisson_ratio[ref.label == lab][0]) for lab in range(3)}
parts = [dict(p, young_modulus=float(by_label[p["label"]][0]), poisson_ratio=float(by_label[p["label"]][1])) for p in new.meta["parts"]]
new = replace(new, young_modulus=np.array([by_label[k][0] for k in new.label]), poisson_ratio=np.array([by_label[k][1] for k in new.label]),
              meta={**new.meta, "parts": parts, "convert": {**new.meta["convert"], "young_modulus_cap": None}})
loader.write(ASSETS / NAME, new)
new = loader.load(ASSETS / NAME / "mpm.json")
for lab in range(3):
    r, n = ref.label == lab, new.label == lab
    print(lab, "E", set(ref.young_modulus[r]), set(new.young_modulus[n]), "nu", set(ref.poisson_ratio[r]), set(new.poisson_ratio[n]),
          "mass", ref.mass[r].sum(), new.mass[n].sum(), "count", r.sum(), n.sum())
print("solver", new.meta["solver"])
