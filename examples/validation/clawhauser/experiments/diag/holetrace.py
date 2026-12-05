import json
ROD=(0.4733,0.03,1.0166)
for d in ["phystwin-final","empm-final"]:
    r=json.load(open(d+"/rows.json"))
    res=json.load(open(d+"/result.json"))
    print("=====",d)
    for k in ["thread","outcome","hung","released","align","phases"]:
        if k in res: print(k, json.dumps(res[k])[:600])
    print("result keys",list(res.keys()))
    step=max(1,len(r)//60)
    for row in r[::step]+[r[-1]]:
        h=row["hole_centre_m"]; 
        if h is None: continue
        dx=h[0]-ROD[0]; eng=h[1]-ROD[1]; dz=h[2]-ROD[2]
        print(f't={row["time_s"]:5.2f} hole dx={dx*1000:+6.0f}mm y-past={eng*1000:+6.0f}mm dz={dz*1000:+6.0f}mm minz={row["min_z_m"]:.3f} fing={row["finger_contacts"]} rodloop={row["rod_loop_contacts"]} ap={row["aperture_m"]:.3f}'+(f' torn={row.get("torn")}' if "torn" in row else ""))
