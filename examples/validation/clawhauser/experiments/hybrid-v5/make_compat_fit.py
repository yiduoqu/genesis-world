"""Wrap one fit2d point as a fit_newton-shaped directory, so the unchanged rod runner and SIMPACT worker
(run_hybrid_hang.FittedHybrid, select_parameters.hybrid) can load it.

FittedHybrid keys the asset by a scalar `value`; here that is the tail modulus. The body modulus lives in
the asset's heterogeneous_params.npz / inferred_params.json and is recorded as `body_e_pa`.
Use: make_compat_fit.py FIT2D_DIR OUT_DIR [tail:body]   (default: the fit2d winner)
"""
import json, shutil, sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
res = json.loads((src / "result2d.json").read_text())
if len(sys.argv) > 3:
    tail, body = (float(x) for x in sys.argv[3].split(":"))
    row = next(r for r in res["attempts"] if (r["tail_e"], r["body_e"]) == (tail, body))
else:
    row = res["winner"]
assert row["status"] == "ok"
asset_src = src / "search" / f"{row['tail_e']:.9g}_{row['body_e']:.9g}" / "asset"
asset = out / "search/hybrid" / format(row["tail_e"], ".9g") / "asset"
if asset.exists():
    shutil.rmtree(asset)
shutil.copytree(asset_src, asset)
model = json.loads((asset / "model.json").read_text())
model.update(value=row["tail_e"], parameter="tail_E_pa (body_E_pa separate)", tail_e_pa=row["tail_e"], body_e_pa=row["body_e"])
(asset / "model.json").write_text(json.dumps(model, indent=2) + "\n")
winner = {"model": "hybrid", "status": "ok", "value": row["tail_e"], "body_e_pa": row["body_e"],
          "landmarks": row["landmarks"], "mean_mm": row["mean_mm"],
          "target_met": all(c["mean_mm"] <= 5 for c in row["landmarks"].values())}
(out / "result.json").write_text(json.dumps({"attempts": [winner], "winner": winner, "source": str(src / "result2d.json"),
                                             "note": "two-modulus fit; value = tail E, body_e_pa = body E"}, indent=2) + "\n")
print(json.dumps({"out": str(out), "tail_e": row["tail_e"], "body_e": row["body_e"], "mean_mm": row["mean_mm"]}))
