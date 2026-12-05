import glob, os, json, sys
for camp in sorted(glob.glob("/workspace/diagen/clawhauser-task/simpact-campaign-v4*")):
    for t in sorted(glob.glob(camp + "/trials/*/trial-*")):
        atts = sorted(glob.glob(t + "/rollouts/attempt_*"))
        if not atts: continue
        rows = []
        for a in atts:
            fs = [os.path.join(a, f) for f in os.listdir(a)]
            if not fs: continue
            m = [os.path.getmtime(f) for f in fs]
            rows.append((os.path.basename(a), min(m), max(m)))
        start = os.path.getmtime(t + "/observation.json") if os.path.exists(t + "/observation.json") else rows[0][1]
        res = t + "/result.json"
        end = os.path.getmtime(res) if os.path.exists(res) and "delegated" not in open(res).read() else max(r[2] for r in rows)
        sim = sum(r[2]-r[1] for r in rows)
        print(f"{camp.split('/')[-1][:45]:45s} {t.split('/')[-1]} n={len(rows):2d} total={(end-start)/60:6.1f}min per-attempt(file span) median={sorted(r[2]-r[1] for r in rows)[len(rows)//2]/60:5.1f}min")
