import numpy as np, json, sys
c = "/workspace/diagen/clawhauser-task/recordings-v4/calibration-4-tail-lift/observations"
o = np.load(c + "/sensors.npz")
lm = json.load(open(c + "/landmarks.json"))
names = [m.get("name", str(i)) if isinstance(m, dict) else str(m) for i, m in enumerate(lm.get("markers", lm) if isinstance(lm, dict) else lm)][:30]
for n in sys.argv[1:]:
    p = np.load(f"diag/{n}/predictions.npz"); i = np.searchsorted(p["time_s"], 1.0)
    print("==", n, "t=1.0")
    for k in list(range(0, 7)) + [7, 8, 18]:
        r0 = o["marker_world_m"][0, k] * 1000; r = o["marker_world_m"][i, k] * 1000; s = p["marker_world_m"][i, k] * 1000
        print(f"  {k:2d} {str(p['marker_names'][k])[:22]:22s} rest={np.round(r0,1).tolist()} recDz={r[2]-r0[2]:+6.1f} simD={np.round(s-r0,1).tolist()}")
