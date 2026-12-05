import sys, numpy as np
z = np.load(sys.argv[1]); t = z["time"]; q = z["particle_q"]; bq = z["body_q"]
labs = z["particle_labels"]; names = z["part_names"] if "part_names" in z else None
bl = z["body_label"]
print("part names", names, "label values", np.unique(labs))
for i in [len(t)-12, len(t)-6, len(t)-3, len(t)-1]:
    step = np.linalg.norm(q[i] - q[i-1], axis=1)
    top = np.argsort(step)[-8:]
    print(f"t={t[i]:.3f} top steps mm={np.round(1000*step[top],1).tolist()} labels={labs[top].tolist()}")
    c = q[i][top].mean(0)
    d = np.linalg.norm(bq[i][:, :3] - c, axis=1)
    near = np.argsort(d)[:4]
    print("   centre", np.round(c,3).tolist(), "nearest bodies", [(str(bl[j]).split('/')[-1], round(float(d[j]),3)) for j in near])
# strain: pairs of springs
sp = z["springs"]; rest = z["rest_positions"]
i = len(t)-1
L = np.linalg.norm(q[i][sp[:,0]] - q[i][sp[:,1]], axis=1); L0 = np.linalg.norm(rest[sp[:,0]] - rest[sp[:,1]], axis=1)
s = L/L0 - 1
w = np.argsort(np.abs(s))[-6:]
print("worst springs strain", np.round(s[w],2).tolist(), "labels", labs[sp[w,0]].tolist(), labs[sp[w,1]].tolist())
