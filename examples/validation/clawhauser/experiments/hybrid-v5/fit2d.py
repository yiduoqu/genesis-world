"""Two-modulus (tail E, body E) hybrid fit on the v4 recordings.

Same replay (handoff backend.py) and same score (fit_newton.landmark_error, profile-v4) as the official
one-modulus fit; the only difference is that the tail and body moduli are exported separately.
The three clips of a point are replayed concurrently.
Use: fit2d.py --out DIR --points "tail:body,tail:body,..."
"""
import argparse, json, subprocess, sys, time
from pathlib import Path
from statistics import mean

T = Path("/workspace/diagen/clawhauser-task"); V5 = T / "hybrid-v5"
G = T / "hanson-genesis/examples/validation"
PY = str(T / "venv-newton/bin/python")
CLIPS = ["calibration-2-tail-swing", "calibration-4-tail-lift", "calibration-3-tail-squeeze"]
sys.path[:0] = [str(G / "calibration")]
import os
code = V5 / "handoff/code"
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=":".join(map(str, [
    code / "newton", code / "planner", code / "calibration", T / "planner-e0b8091", T / "planner-e0b8091/examples/10_heterogeneous"])))
from calibration_profile import load_profile  # noqa: E402
import fit_newton  # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("--out", type=Path, required=True); p.add_argument("--points", required=True)
a = p.parse_args()
profile = load_profile(G / "clawhauser/calibration/profile-v4.json")
assert tuple(profile.clips) == tuple(CLIPS)
a.out.mkdir(parents=True, exist_ok=True)
res_path = a.out / "result2d.json"
rows = json.loads(res_path.read_text())["attempts"] if res_path.exists() else []
done = {(r["tail_e"], r["body_e"]) for r in rows}
for pt in a.points.split(","):
    tail, body = (float(x) for x in pt.split(":"))
    if (tail, body) in done:
        continue
    case = a.out / "search" / f"{tail:.9g}_{body:.9g}"; case.mkdir(parents=True, exist_ok=True)
    row = {"tail_e": tail, "body_e": body}; start = time.monotonic()
    try:
        subprocess.run([PY, str(V5 / "export_variant.py"), "--handoff", str(V5 / "handoff"), "--planner", str(T / "planner-e0b8091"),
                        "--clip-dir", str(V5 / "handoff/recordings" / CLIPS[0]), "--out", str(case / "asset"),
                        "--tail-e", str(tail), "--body-e", str(body)], env=env, check=True,
                       stdout=open(case / "export.log", "w"), stderr=subprocess.STDOUT)
        procs = []
        for clip in CLIPS:
            (case / clip).mkdir(exist_ok=True)
            procs.append(subprocess.Popen([PY, str(code / "calibration/backend.py"), "replay", "--asset-root", str(T / "planner-e0b8091"),
                          "--clip-dir", str(V5 / "handoff/recordings" / clip), "--model-dir", str(case / "asset"),
                          "--out", str(case / clip / "predictions.npz"), "--device", "cuda:0"], env=env,
                          stdout=open(case / clip / "simulation.log", "w"), stderr=subprocess.STDOUT))
        codes = [q.wait() for q in procs]
        if any(codes):
            raise RuntimeError(f"replay exit codes {codes}")
        clips = {c: fit_newton.landmark_error(case / c / "predictions.npz", V5 / "handoff/recordings" / c / "observations", profile) for c in CLIPS}
        row.update(status="ok", landmarks=clips, mean_mm=mean(c["mean_mm"] for c in clips.values()))
    except Exception as e:  # noqa: BLE001
        row.update(status="failed", error=str(e))
    row["runtime_s"] = time.monotonic() - start
    rows.append(row)
    ok = [r for r in rows if r["status"] == "ok"]
    res_path.write_text(json.dumps({"attempts": rows, "winner": min(ok, key=lambda r: r["mean_mm"], default=None)}, indent=2))
    print(json.dumps({k: row.get(k) for k in ("tail_e", "body_e", "status", "mean_mm", "runtime_s", "error")}), flush=True)
