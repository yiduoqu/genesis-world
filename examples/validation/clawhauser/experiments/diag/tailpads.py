import sys, numpy as np
z = np.load(sys.argv[1]); t = z["time"]; q = z["particle_q"]; bq = z["body_q"]; lab = z["particle_labels"]
bl = [str(b).split('/')[-1] for b in z["body_label"]]
L, R = bl.index("left"), bl.index("right")
for ts in [float(x) for x in sys.argv[2:]]:
    i = int(np.argmin(abs(t - ts)))
    pl, pr = bq[i][L,:3], bq[i][R,:3]; mid = (pl+pr)/2
    tail = q[i][lab==0]; rel = tail - mid
    near = np.abs(rel[:,0]) < 0.03
    print(f"t={t[i]:.1f} pads L={np.round(pl,3).tolist()} R={np.round(pr,3).tolist()} tail y-range rel pads [{1000*rel[:,1].min():.0f},{1000*rel[:,1].max():.0f}]mm z-range [{1000*rel[:,2].min():.0f},{1000*rel[:,2].max():.0f}] x-range [{1000*rel[:,0].min():.0f},{1000*rel[:,0].max():.0f}]")
