import json, glob, sys, math
for f in sorted(glob.glob(sys.argv[1] + "/trials/*/trial-*/proposals.json")):
    d = json.load(open(f))
    props = d.get("action_proposals", d) if isinstance(d, dict) else d
    rows = []
    for p in props:
        seq = p.get("action_sequence", [])
        cum = [0.0, 0.0, 0.0]; peak = [0.0, 0.0, 0.0]
        for a in seq:
            if a.get("type") == "move":
                for i, k in enumerate(("delta_roll", "delta_pitch", "delta_yaw")):
                    cum[i] += a.get(k, 0.0); peak[i] = max(peak[i], abs(cum[i]))
        rows.append("r%+.0f/p%+.0f/y%+.0f" % tuple(math.degrees(x) for x in cum) + (" peak%.0f" % math.degrees(max(peak))))
    print(f.split("/trials/")[1], len(props), "plans | cumulative turn deg:", "; ".join(rows))
