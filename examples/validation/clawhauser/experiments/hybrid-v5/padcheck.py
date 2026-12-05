import numpy as np, json, sys
c = "/workspace/diagen/clawhauser-task/recordings-v4/calibration-4-tail-lift/observations"
o = np.load(c + "/sensors.npz"); t = o["time_s"]
print("REC pad loads (arm,pad) | aperture mm | wrist z")
for s in (0, 0.1, 0.5, 1, 3, 5.9, 6.2, 7, 8.5):
    i = np.searchsorted(t, s)
    print(f"  t={s:4.1f} load={np.round(o['pad_normal_load_n'][i],2).tolist()} ap={np.round(o['aperture_m'][i]*1000,1).tolist()} wz={np.round(o['wrist_position_m'][i,:,2],3).tolist()}")
print("rec loop z:", [round(1000*o["marker_world_m"][np.searchsorted(t,s),:7,2].mean(),1) for s in (0,0.5,3,6,8)])
for n in sys.argv[1:]:
    p = np.load(f"diag/{n}/predictions.npz"); tp = p["time_s"]
    for s in (0.05, 0.5, 1.5):
        i = np.searchsorted(tp, s)
        print(n, s, "regions loop-arm", np.round(p["pad_normal_by_region_n"][i][:2], 2).tolist(), "load", np.round(p["pad_normal_load_n"][i], 2).tolist())
r = json.load(open(c + "/recording.json"))
print(json.dumps({k: v for k, v in r.items() if k != "program"})[:1500])
a = json.load(open(c + "/apparatus.json")); print(json.dumps(a)[:1500])
