import sys, json, numpy as np
sys.path.insert(0, "/workspace/diagen/clawhauser-task/hybrid-v5/panda")
import newton
import probe_panda as PP, arm_gripper_panda as P
sim = PP.build(P.MOUNT); arm = sim.arm(P.ARM); hand = sim.gripper(P.ARM)
q0 = np.asarray(P.GRASP_QUAT, float)
with arm.host_fk():
    q = arm.solve_q_full(sim.pipeline.state_0.joint_q.numpy().astype(np.float32), PP.COMMON, q0)
    for _ in range(3): q = arm.solve_q_full(q, PP.COMMON, q0)
m = sim.model
for label, qf in (("closed", (0.0, 0.0)), ("open", (0.04, -0.04))):
    qq = np.asarray(q, np.float32).copy(); qq[list(hand.coords)] = qf
    sim.pipeline.state_0.joint_q.assign(qq)
    newton.eval_fk(m, sim.pipeline.state_0.joint_q, sim.pipeline.state_0.joint_qd, sim.pipeline.state_0)
    tcp, quat = arm.ee_pose(sim.pipeline.state_0)
    closew = P._rotate(np.asarray(quat), np.asarray(P.CLOSE_AXIS))
    bq = sim.pipeline.state_0.body_q.numpy()
    for s in P.finger_shapes(sim):
        t = int(m.shape_type.numpy()[s]); flags = int(m.shape_flags.numpy()[s])
        loc = m.shape_transform.numpy()[s]; sc = m.shape_scale.numpy()[s]
        if t == int(newton.GeoType.MESH):
            pts = np.asarray(m.shape_source[s].vertices, float) * sc
        elif t == int(newton.GeoType.BOX):
            pts = np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)], float) * sc
        else:
            continue
        pts = loc[:3] + P._rotate(loc[3:], pts)
        fr = bq[int(m.shape_body.numpy()[s])]
        w = fr[:3] + P._rotate(fr[3:], pts)
        along = (w - tcp) @ closew
        print(label, s, "MESH" if t == int(newton.GeoType.MESH) else "BOX", "particles" if flags & int(newton.ShapeFlags.COLLIDE_PARTICLES) else "-",
              "below_tcp_m %.4f top %.4f" % (tcp[2] - w[:,2].min(), tcp[2] - w[:,2].max()),
              "close_axis [%.4f, %.4f]" % (along.min(), along.max()),
              "lateral_y [%.4f, %.4f]" % (w[:,1].min()-tcp[1], w[:,1].max()-tcp[1]))
sim.close()
