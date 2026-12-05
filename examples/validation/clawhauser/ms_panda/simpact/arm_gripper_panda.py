# SPDX-License-Identifier: Apache-2.0
"""The Franka Panda (7-DOF) with its Franka hand, as a drop-in for ``arm_gripper`` in the Clawhauser scenes.

Same public surface as ``examples/10_heterogeneous/arm_gripper.py`` (the AIRBOT Play module): the rod
scene, the planner's rollout and the hanging gates import ``arm_gripper`` by name, so the worker puts
this module in ``sys.modules["arm_gripper"]`` before any of them load and nothing else changes. The
arm is RoboSimStudio's registered ``panda`` embodiment (robosuite's export, ``panda_standalone.xml``)
with the hand it carries, ``franka_hand_robosuite``. Only what the hardware dictates differs from the
AIRBOT module:

- the hand's closing axis is its tool **x** (the AIRBOT's is y), so the downward grasp that closes
  the jaws along world x is a half turn about world x;
- the pad geometry (16 mm square pads, 8 mm thick) and the mirrored finger pair (joint1 opens +,
  joint2 opens -), measured on the built model by ``calibrate()`` below;
- the mount: the Panda stands on the bench top, at ``MOUNT``.

The grip is the AIRBOT scene's on purpose: the same 20 N finger clamp, servo gains and pad friction,
so the arm is the only variable between the two embodiments.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass

import newton
import numpy as np

import robosimstudio as rss
from robosimstudio.core.render.palette import GROUND
from robosimstudio.engines.pose import quat_rotate
from robosimstudio.robots.registry import get_embodiment
from robosimstudio.specs import ActuationSpec, CellSpec, StaticSpec

CELL = "bench_075_panda"
"""``bench_075``'s frame, its top extended behind and beside the toy so the Panda stands on it."""

rss.register_cell(
    CellSpec(
        name=CELL,
        ground_z=0.0,
        surface_z=0.75,
        center=(0.6, 0.0, 0.0),
        half=(0.62, 0.65, 0.375),
        statics=(
            StaticSpec(
                name="table",
                half_extents=(0.62, 0.65, 0.375),
                xform=(0.6, 0.0, 0.375, 0.0, 0.0, 0.0, 1.0),
                color=GROUND,
            ),
        ),
        provenance="bench_075 extended to x = -0.02 m (as the AIRBOT cell) so a Panda can stand on its top",
    )
)


def _env_floats(name: str, default):
    raw = os.environ.get(name)
    return tuple(float(v) for v in raw.split(",")) if raw else tuple(default)


def yaw_quat(degrees: float):
    half = np.radians(degrees) / 2.0
    return (0.0, 0.0, float(np.sin(half)), float(np.cos(half)))


MOUNT = _env_floats("PANDA_MOUNT", (-0.50, -0.10, 0.0, *yaw_quat(10.0)))
"""The Panda's base in the work-surface frame (xyz + xyzw): on the bench top, 0.37 m behind the toy
and 0.10 m to its tail side, turned 10 degrees toward it.

Chosen by ``probe_panda.py`` from the candidate mounts by the continuous-route wrist range at the
pickup height and at the rod's height; the probe's table is in ``PANDA_SCENE.md``.
"""

ARM = "right"
"""The arm's name in every scene: RoboSimStudio's Panda names its one arm ``right``."""

HOME_Q = (0.0, 0.19634954084936207, 0.0, -2.617993877991494, 0.0, 2.941592653589793, 0.7853981633974483)
"""The registered Panda's home (robosuite's ``robot_init_qpos``) [rad]."""

GRASP_QUAT = _env_floats("PANDA_GRASP_QUAT", (0.0, 1.0, 0.0, 0.0))
"""Tool frame facing down with the jaws closing along world x, xyzw: a half turn about world y.

Of the two such frames (half turns about x and about y), this one leaves joint 7 near the middle of
its range at the common initial pose (-26 degrees, against +143 for the other), so the wrist turns
freely both ways; ``probe_panda.py`` measured it.

The Franka hand closes along its tool x and approaches along tool z, so this maps tool z to -z and
keeps tool x on world x -- the AIRBOT's ``GRASP_QUAT`` does the same for a hand closing along tool y.
"""

GLOBAL_MU = 0.9
GRIP_MU = 2.83
"""Soft-contact friction for the toy and the pad-toy friction, the AIRBOT scene's values."""

FINGER_OPEN_Q = 0.04
"""One finger's travel at full open [m]; the MJCF's own range (joint1 0..0.04, joint2 -0.04..0)."""

PAD_INNER_OFFSET = float(os.environ.get("PANDA_PAD_INNER_OFFSET", "-0.0005"))
"""Each pad face's offset from its finger's slide coordinate [m]: the tip body sits 8.5 mm out, the
pad box 5 mm back in and 4 mm thick, so at q = 0 the faces overlap by 0.5 mm. ``calibrate`` measures it."""

PAD_HALF_THICKNESS = 0.004
"""Half a pad's thickness along the closing axis [m] (the MJCF box's 0.004)."""

OPEN_HALF_GAP = FINGER_OPEN_Q + PAD_INNER_OFFSET
CLOSED_HALF_GAP = PAD_INNER_OFFSET
SPAN = 2.0 * OPEN_HALF_GAP
"""Pad-face separation at full open [m]."""

GRASP_LIMIT_N = 20.0
"""The jaws' closing budget [N]: one finger's force, the AIRBOT scene's 20 N (and the Panda MJCF's
own ``forcerange``, which Newton's importer does not read)."""

CLOSE_TRAVEL = 0.016
CLOSE_AXIS = (1.0, 0.0, 0.0)
"""The jaws' closing axis in the hand's frame (``franka_hand_robosuite.close_axis``)."""

GRIP_TOLERANCE = 0.5
PUSH_LIMIT_N = 60.0

PAD_RISE = float(os.environ.get("PANDA_PAD_RISE", "-0.0033"))
"""Tool-centre offset that puts this hand's lowest geometry where the scenes' 12 mm claw pad's bottom is [m].

``tcp_for_pads(point) = point - (0, 0, PAD_RISE)`` with the hand pointing down. What reaches lowest is not
the pad box (4.4 mm below ``gripper0_eef``) but the finger mesh's convex hull, which collides with the toy
and the bench (``hull_colliders``) and reaches 9.3 mm below it. So the TCP stands 3.3 mm above the claw's
pad centre: finger tips 1 mm above the bench, pad boxes 5.6-21.6 mm above it.
Measured by ``probe_hand.py``; at +1.6 mm the finger hulls started 4 mm inside the bench.
"""

FINGER_TIP_BELOW_TCP = 0.0093
HAND_BODY_ABOVE_TCP = 0.031
HAND_BODY_HALF_EXTENT = (0.102, 0.032)
"""The Franka hand's own body (its collision hull): bottom 31 mm above the TCP, 204 mm long along the
jaw axis and 64 mm across it [m]. It collides with the toy like the fingers do."""


def tcp_for_pads(point) -> np.ndarray:
    return np.asarray(point, dtype=np.float64) - np.array((0.0, 0.0, PAD_RISE), dtype=np.float64)


def finger_command(half_gap: float) -> float:
    travel = OPEN_HALF_GAP - CLOSED_HALF_GAP
    return float(np.clip((OPEN_HALF_GAP - half_gap) / travel, 0.0, 1.0))


def half_gap_of(command: float) -> float:
    return OPEN_HALF_GAP - float(np.clip(command, 0.0, 1.0)) * (OPEN_HALF_GAP - CLOSED_HALF_GAP)


def grip_actuation(force_limit: float = GRASP_LIMIT_N) -> ActuationSpec:
    """The AIRBOT scene's finger servo: stiff enough that ``force_limit`` is what stops the fingers."""
    return ActuationSpec(target_ke=1.0e5, target_kd=20.0, effort_limit=force_limit, joint_damping=200.0)


ARM_KE = float(os.environ.get("PANDA_ARM_KE", "650.0"))
ARM_KD = float(os.environ.get("PANDA_ARM_KD", "100.0"))


def arm_embodiment(*, base_offset, name: str = "panda_clawhauser", home_q=HOME_Q, force_limit: float = GRASP_LIMIT_N):
    """The registered ``panda`` at ``base_offset`` with the AIRBOT scene's grip."""
    panda = get_embodiment("panda")
    arm = dataclasses.replace(panda.arms[0], home_q=tuple(home_q))
    return dataclasses.replace(
        panda,
        name=name,
        base_offset=tuple(base_offset),
        arms=(arm,),
        gripper_actuation=grip_actuation(force_limit),
        arm_actuation=ActuationSpec(target_ke=ARM_KE, target_kd=ARM_KD),
        gravcomp=True,
    )


def add_arm(scene, *, base_offset=None, name: str = "panda_clawhauser", home_q=HOME_Q, force_limit: float = GRASP_LIMIT_N):
    """Add the Panda to ``scene`` at ``MOUNT``.

    ``base_offset`` is accepted for the AIRBOT signature and ignored unless it is not the AIRBOT's
    mount, so the rod scene's ``ARM_BASE`` (read from this module) and a probe's explicit mount both work.
    """
    offset = MOUNT if base_offset is None else base_offset
    return scene.add(rss.robot(arm_embodiment(base_offset=offset, name=name, home_q=home_q, force_limit=force_limit)))


def vbd_solver(solver):
    return getattr(solver, "soft", solver)


def finger_shapes(sim, *, name: str = ARM) -> np.ndarray:
    arms = sim.handles.arms[name]
    return np.unique(
        np.array([int(s) for side in arms.finger_groups for _, shapes in side for s in shapes], dtype=np.int32)
    )


def mesh_fingers(model, shapes: np.ndarray) -> None:
    """Kept for the AIRBOT signature. The Franka fingers already collide by their own mesh and pad box."""


def pad_forces(sim, forces: np.ndarray, sides, *, name: str = ARM) -> tuple[list[float], list[float]]:
    _, quat = sim.arm(name).ee_pose(sim.pipeline.state_0)
    axis = quat_rotate(quat, np.asarray(CLOSE_AXIS, dtype=np.float64))
    total, squeeze = [], []
    for side in sides:
        force = forces[side].sum(axis=0)
        total.append(float(np.linalg.norm(force)))
        squeeze.append(float(abs(np.dot(force, axis))))
    return total, squeeze


def finger_touching(sim, contacts, q: np.ndarray, radius: float, touch: float, *, name: str = ARM) -> int:
    count = min(int(contacts.soft_contact_count.numpy()[0]), contacts.soft_contact_max)
    shape = contacts.soft_contact_shape.numpy()[:count]
    keep = np.isin(shape, finger_shapes(sim, name=name))
    particle = contacts.soft_contact_particle.numpy()[:count][keep]
    normal, local = contacts.soft_contact_normal.numpy()[:count][keep], contacts.soft_contact_body_pos.numpy()[:count][keep]
    frame = sim.pipeline.state_0.body_q.numpy()[sim.model.shape_body.numpy()[shape[keep]]]
    axis, w = frame[:, 3:6], frame[:, 6:7]
    point = frame[:, :3] + local + 2.0 * np.cross(axis, np.cross(axis, local) + w * local)
    gap = np.einsum("ij,ij->i", normal, q[particle] - point) - radius
    return int(len(np.unique(particle[gap < touch])))


def set_contact_friction(sim, *, global_mu: float = GLOBAL_MU, grip_mu: float = GRIP_MU, name: str = ARM) -> dict:
    solver = vbd_solver(sim.pipeline.program.solver)
    pads = finger_shapes(sim, name=name)
    pad_mu = float(grip_mu) ** 2 / float(global_mu)
    for model in {id(sim.model): sim.model, id(solver.model): solver.model}.values():
        model.soft_contact_mu = float(global_mu)
        mu = model.shape_material_mu.numpy()
        mu[pads] = pad_mu
        model.shape_material_mu.assign(mu)
    return {"global_soft_contact_mu": float(global_mu), "pad_shape_mu": pad_mu, "pad_toy_mu": float(grip_mu)}


def _rotate(quat: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    axis, w = np.asarray(quat[:3], dtype=np.float64), float(quat[3])
    vectors = np.asarray(vectors, dtype=np.float64)
    inner = np.cross(axis, vectors) + w * vectors
    return vectors + 2.0 * np.cross(axis, inner)


def axis_angle_quat(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    return np.append(axis * np.sin(0.5 * angle), np.cos(0.5 * angle))


def quat_multiply(a, b) -> np.ndarray:
    (ax, ay, az, aw), (bx, by, bz, bw) = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return np.array(
        (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        )
    )


def pad_bounds(sim, *, name: str = ARM) -> tuple[np.ndarray, np.ndarray]:
    points = pad_corners(sim, name=name)
    return points.min(axis=0), points.max(axis=0)


def pad_corners(sim, *, name: str = ARM) -> np.ndarray:
    """World-space corners of the two pad boxes [m, (N, 3)] (the fingers' only box shapes)."""
    model = sim.model
    shapes = finger_shapes(sim, name=name)
    shapes = shapes[model.shape_type.numpy()[shapes] == int(newton.GeoType.BOX)]
    local = model.shape_transform.numpy()[shapes]
    scale = model.shape_scale.numpy()[shapes]
    body = model.shape_body.numpy()[shapes]
    body_q = sim.pipeline.state_0.body_q.numpy()
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
    points = []
    for index in range(len(shapes)):
        corners = local[index, :3] + _rotate(local[index, 3:], signs * scale[index])
        frame = body_q[int(body[index])]
        points.append(frame[:3] + _rotate(frame[3:], corners))
    return np.concatenate(points)


def route_tip_feedback(sim) -> int:
    """Let contacts on the pad boxes push back on the finger slides, as they do on the AIRBOT.

    The one-way coupler's ``slide_feedback`` gives a soft contact's push to the prismatic joint of the
    body the contacted shape is on. The Franka pads are on ``gripper0_finger_joint*_tip`` bodies,
    welded to the fingers by fixed joints the Panda embodiment keeps (``collapse_fixed_joints=False``),
    so their table entry was -1: the pads squeezed the toy with no feedback and the fingers closed
    through it at servo stiffness, 97-108 N against the 20 N clamp (measured on the loop pinch). Each
    body welded to a slide body now inherits that slide, so a pad's push is felt by its finger and the
    20 N actuator ceiling is what stops it. Returns how many bodies were routed.
    """
    import newton as _newton

    solver = sim.pipeline.program.solver
    table = getattr(solver, "_body_slide", None)
    if table is None:
        return 0
    model = sim.model
    slide = table.numpy()
    kinds = model.joint_type.numpy()
    parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
    routed = 0
    changed = True
    while changed:
        changed = False
        for j in np.flatnonzero(kinds == int(_newton.JointType.FIXED)):
            c, p = int(child[j]), int(parent[j])
            if p >= 0 and slide[c] < 0 and slide[p] >= 0:
                slide[c] = slide[p]
                routed += 1
                changed = True
    table.assign(slide)
    slot = getattr(solver, "_body_slot", None)
    if slot is not None:
        joints = solver._slot_joint.numpy()
        slots = slot.numpy()
        for b in np.flatnonzero((slots < 0) & (slide >= 0)):
            slots[b] = int(np.flatnonzero(joints == slide[b])[0])
        slot.assign(slots)
    return routed


def check_arm(sim, *, limit: float = GRASP_LIMIT_N, name: str = ARM) -> dict:
    arm = sim.handles.arms[name]
    routed = route_tip_feedback(sim)
    if routed != 2:
        raise RuntimeError(f"expected the two Franka pad tip bodies routed to their finger slides, routed {routed}")
    effort = sim.model.joint_effort_limit.numpy()[list(arm.gripper_dofs)]
    if not np.allclose(effort, limit, rtol=0.0, atol=1e-6):
        raise RuntimeError(f"the arm's finger effort limits are {effort.tolist()}, not {limit}")
    solver = sim.pipeline.program.solver
    pipeline = getattr(solver, "collision", None) or getattr(sim.pipeline.program, "collision", None)
    mode = getattr(pipeline, "contact_matching", None)
    if mode != "sticky":
        raise RuntimeError(f"contact matching is {mode!r}, not 'sticky': pad friction would be per-pass drift")
    boxes = finger_shapes(sim, name=name)
    boxes = boxes[sim.model.shape_type.numpy()[boxes] == int(newton.GeoType.BOX)]
    if len(boxes) != 2:
        raise RuntimeError(f"expected the Franka hand's two pad boxes, found {len(boxes)}")
    return {
        "embodiment": "panda (RoboSimStudio, robosuite export) + franka_hand_robosuite",
        "mount_surface_frame": list(MOUNT),
        "grasp_quat_xyzw": list(GRASP_QUAT),
        "pad_rise_m": PAD_RISE,
        "pad_inner_offset_m": PAD_INNER_OFFSET,
        "finger_effort_limit_n": effort.tolist(),
        "close_travel_m": CLOSE_TRAVEL,
        "pad_faces_open_m": SPAN,
        "pad_faces_closed_m": 2.0 * CLOSED_HALF_GAP,
        "contact_matching": mode,
        "coupler": type(solver).__name__,
        "arm_gains": [ARM_KE, ARM_KD],
        "pad_tip_bodies_routed_to_finger_slides": routed,
    }


@dataclass(frozen=True)
class Route:
    joint_q: np.ndarray
    command: np.ndarray
    worst_position_error_m: float


class ArmControl:
    """One arm's planned route and the joint targets that follow it (the AIRBOT module's, unchanged
    except that the aperture reads a mirrored finger pair)."""

    def __init__(self, sim, *, name: str = ARM) -> None:
        self.sim = sim
        self.name = name
        self.arm = sim.arm(name)
        self.hand = sim.gripper(name)
        self.targets = sim.pipeline.control.joint_target_q
        self.coords = np.asarray(self.arm.arm_coords, dtype=int)

    def plan(self, *, quat, capacity: int, dt: float, tcp_at, half_gap_at) -> Route:
        def sample(index: int):
            time = index * dt
            at = quat(time) if callable(quat) else quat
            return np.asarray(tcp_at(time), dtype=np.float64), float(half_gap_at(time)), np.asarray(at, np.float64)

        return self._plan(capacity=capacity, sample=sample)

    def plan_poses(self, poses, *, quat, substeps: int, origin=0.0, pad_inset: float = 0.0) -> Route:
        poses = np.asarray(poses, dtype=np.float32)
        if poses.ndim != 3 or poses.shape[1:] != (2, 7):
            raise ValueError(f"poses must be [N, 2, 7], got {poses.shape}")
        frames = len(poses)
        capacity = -(-frames // substeps)
        shift = np.broadcast_to(np.asarray(origin, dtype=np.float64), (3,))
        fixed = np.asarray(quat, dtype=np.float64)

        def sample(index: int):
            frame = min(index * substeps, frames - 1)
            place = 0.5 * (poses[frame, 0, :3].astype(np.float64) + poses[frame, 1, :3].astype(np.float64))
            gap = 0.5 * float(np.linalg.norm(poses[frame, 1, :3] - poses[frame, 0, :3]))
            return tcp_for_pads(place + shift), gap - float(pad_inset), fixed

        return self._plan(capacity=capacity, sample=sample)

    def _plan(self, *, capacity: int, sample) -> Route:
        seed = self.sim.pipeline.state_0.joint_q.numpy().astype(np.float32)
        joint_q = np.empty((capacity, len(self.coords)), dtype=np.float32)
        command = np.empty(capacity, dtype=np.float32)
        worst = 0.0
        solved = seed
        last = None
        with self.arm.host_fk():
            for index in range(capacity):
                target, half_gap, quat = sample(index)
                if (
                    last is None
                    or np.linalg.norm(target - last[0]) > 1e-7
                    or abs(half_gap - last[1]) > 1e-9
                    or np.abs(quat - last[2]).max() > 1e-9
                ):
                    solved = self.arm.solve_q_full(seed, target, quat)
                    position_error, _ = self.arm.pose_errors(solved, target, quat)
                    worst = max(worst, float(position_error))
                    seed = solved
                    last = (target, half_gap, quat)
                joint_q[index] = solved[self.coords]
                command[index] = finger_command(half_gap)
        return Route(joint_q=joint_q, command=command, worst_position_error_m=worst)

    def start(self, route: Route) -> None:
        q = self.sim.pipeline.state_0.joint_q.numpy().copy()
        q[self.coords] = route.joint_q[0]
        self.hand.command = float(route.command[0])
        self.hand.apply(self.targets)
        targets = self.targets.numpy()
        q[list(self.hand.coords)] = targets[list(self.hand.coords)]
        for state in (self.sim.pipeline.state_0, self.sim.pipeline.state_1):
            state.joint_q.assign(q)
        self.targets.assign(q)

    def follow(self, route: Route, frame: int) -> None:
        frame = min(int(frame), len(route.joint_q) - 1)
        self.arm.set_joint_targets(route.joint_q[frame], self.targets)
        self.hand.command = float(route.command[frame])
        self.hand.apply(self.targets)

    def tcp(self) -> np.ndarray:
        return self.arm.ee_pose(self.sim.pipeline.state_0)[0]

    def aperture(self) -> float:
        """The measured pad-face half-gap [m]: joint1 opens +, joint2 opens -, so half their difference."""
        q = self.sim.pipeline.state_0.joint_q.numpy()[list(self.hand.coords)]
        return PAD_INNER_OFFSET + 0.5 * float(q[0] - q[1])
