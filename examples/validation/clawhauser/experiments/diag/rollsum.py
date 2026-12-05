import json, glob, sys
def show(path):
    r = json.load(open(path))
    plan = r.get("plan") or {}
    acts = plan.get("actions") if isinstance(plan, dict) else plan
    ex = r.get("executed_actions") or []
    out = r.get("outcome") or {}
    v = r.get("verdict")
    err = (r.get("execution_error") or {}).get("message")
    o = json.dumps(out)[:500] if out else None
    return "%-9s acts %s/%s err=%s verdict=%s outcome=%s" % (r.get("execution_status", "keys:" + ",".join(list(r)[:8])), len(ex), len(acts) if acts else "?", err, json.dumps(v)[:200] if v else None, o)
for camp, model in (("simpact-campaign-v4b-mass_spring", "mass_spring"), ("simpact-campaign-v4b-mpm", "mpm")):
    for t in sorted(glob.glob(f"{camp}/trials/{model}/trial-*/")):
        rs = sorted(glob.glob(t + "rollouts/rollout_*.json"))
        if not rs:
            continue
        print("==", t)
        for p in rs:
            print("  ", p.rsplit("/", 1)[1], show(p))
