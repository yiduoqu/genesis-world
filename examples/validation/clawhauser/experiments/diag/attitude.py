import sys, numpy as np
from scipy.spatial.transform import Rotation as Rot
z = np.load(sys.argv[1]); t = z["time"]; q = z["particle_q"]; lab = z["particle_labels"]
names = list(z["part_names"])
q0 = q[0]
for ts in [float(x) for x in sys.argv[2:]]:
    i = int(np.argmin(abs(t - ts)))
    out = []
    for k, nm in enumerate(names):
        m = lab == k
        A = q0[m] - q0[m].mean(0); B = q[i][m] - q[i][m].mean(0)
        U, S, Vt = np.linalg.svd(A.T @ B); d = np.sign(np.linalg.det(Vt.T @ U.T))
        R = Vt.T @ np.diag([1, 1, d]) @ U.T
        e = Rot.from_matrix(R).as_euler("xyz", degrees=True)
        out.append(f"{nm.split('_')[-1]}: rotX/Y/Z={np.round(e,0).tolist()} c={np.round(q[i][m].mean(0),3).tolist()}")
    print(f"t={t[i]:.1f}", " | ".join(out))
