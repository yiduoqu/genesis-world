import sys, numpy as np
sys.path.insert(0, "/workspace/diagen/clawhauser-task/hybrid-v5/panda")
import newton
import probe_panda as PP, arm_gripper_panda as P
sim = PP.build(P.MOUNT); arm = sim.arm(P.ARM); m = sim.model
q0 = np.asarray(P.GRASP_QUAT, float)
pos = np.array((0.4705, -0.1729, 0.7554))  # tail pickup TCP
with arm.host_fk():
    q = arm.solve_q_full(sim.pipeline.state_0.joint_q.numpy().astype(np.float32), PP.COMMON, q0)
    q = PP.walk(arm, q, PP.COMMON, pos, q0)
sim.pipeline.state_0.joint_q.assign(np.asarray(q, np.float32))
newton.eval_fk(m, sim.pipeline.state_0.joint_q, sim.pipeline.state_0.joint_qd, sim.pipeline.state_0)
tcp, quat = arm.ee_pose(sim.pipeline.state_0)
print("tcp", np.round(tcp, 4))
bq = sim.pipeline.state_0.body_q.numpy(); names = list(getattr(m, "body_key", None) or getattr(m, "body_label", None) or [])
fingers = set(map(int, P.finger_shapes(sim)))
for s in range(m.shape_count):
    b = int(m.shape_body.numpy()[s])
    if b < 0: continue
    name = names[b] if names else str(b)
    pass
    t = int(m.shape_type.numpy()[s]); flags = int(m.shape_flags.numpy()[s])
    pass
    loc = m.shape_transform.numpy()[s]; sc = m.shape_scale.numpy()[s]
    src = m.shape_source[s]
    if hasattr(src, "vertices"): pts = np.asarray(src.vertices, float) * sc
    elif t == int(newton.GeoType.BOX): pts = np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)], float) * sc
    else: pts = np.zeros((1,3))
    w = bq[b][:3] + P._rotate(bq[b][3:], loc[:3] + P._rotate(loc[3:], pts))
    lo, hi = w.min(0), w.max(0)
    if lo[2] > 0.90: continue
    print("%-34s shape %3d type %2d particles=%d  x[%.3f %.3f] y[%.3f %.3f] z[%.3f %.3f]" % (name, s, t, bool(flags & int(newton.ShapeFlags.COLLIDE_PARTICLES)), lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
sim.close()
