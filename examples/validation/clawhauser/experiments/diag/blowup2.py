import sys, numpy as np
z = np.load(sys.argv[1]); t = z["time"]; q = z["particle_q"]; bq = z["body_q"]
bl = [str(b).split('/')[-1] for b in z["body_label"]]
L, R = bl.index("left"), bl.index("right")
sp = z["springs"]; rest = z["rest_positions"]
L0 = np.linalg.norm(rest[sp[:,0]] - rest[sp[:,1]], axis=1)
for i in range(len(t)-16, len(t)):
    Ls = np.linalg.norm(q[i][sp[:,0]] - q[i][sp[:,1]], axis=1); s = Ls/L0 - 1
    v = np.linalg.norm(q[i]-q[i-1], axis=1)*60
    pl, pr = bq[i][L,:3], bq[i][R,:3]
    w = np.argmax(v)
    print(f"t={t[i]:.3f} strain max={s.max():.2f} min={s.min():.2f} vmax={v.max():.2f}m/s at p{w} pos={np.round(q[i][w],3).tolist()} L={np.round(pl,3).tolist()} R={np.round(pr,3).tolist()} quatL={np.round(bq[i][L,3:],3).tolist()}")
