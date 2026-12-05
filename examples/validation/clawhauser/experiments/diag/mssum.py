import json, sys, glob, os
T = "/workspace/diagen/clawhauser-task"
for tag in sys.argv[1:]:
    d = f"{T}/calibration-v4/hang/ms-{tag}"
    ex = open(f"{T}/logs/ms-{tag}.exit").read().strip() if os.path.exists(f"{T}/logs/ms-{tag}.exit") else "?"
    try:
        r = json.load(open(d + "/result.json"))
    except Exception as e:
        print(tag, "exit", ex, "no result:", open(f"{T}/logs/ms-{tag}.log").read()[-400:]); continue
    rows = json.load(open(d + "/rows.json"))
    t59 = min(rows, key=lambda x: abs(x["time_s"] - 5.9))
    h = t59["hole_centre_m"]
    rd = json.load(open(d + "/material_provenance.json")).get("radius_mm_p10_p50_p90")
    print(f"{tag:16s} exit={ex} nan={r['nan']} success={r['success']} released={r['released']} on_rod={r['on_rod']} hanging={r['hanging']} "
          f"off_axis_mm={[round(1000*v,1) for v in r['hole_off_axis_m']]} engage_mm={round(1000*r['hole_engagement_m'],1)} "
          f"fingers={r['settled_finger_contacts']} rodloop={r['settled_rod_loop_contacts']} clear_mm={round(1000*(r['settled_clearance_m'] or 0),1)} "
          f"hole@5.9 dx={round((h[0]+0.1266613)*1000)} dz={round((h[2]-0.2666387)*1000)} ap@5.9={round(t59['aperture_m']*1000,1)} "
          f"strain_p99max={round(r['strain_p99_max'],3)} radius={rd} wall={round(r['wall_s'])}s")
