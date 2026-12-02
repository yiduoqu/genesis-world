"""Grid contact against the recorded moving pad CAD for the EMPM replay."""

import warp as wp
from warp_mpm.mpm_solver_diff import MPMModelStruct, MPMStateStruct


@wp.struct
class RecordedContact:
    meshes: wp.array(dtype=wp.uint64)
    positions: wp.array2d(dtype=wp.vec3)
    orientations: wp.array2d(dtype=wp.quat)
    radii: wp.array(dtype=float)
    anchor_local: wp.array(dtype=wp.vec3)
    anchor_half_width: float
    grid_velocity_before_contact: wp.array3d(dtype=wp.vec3)
    step: wp.array(dtype=int)
    steps_per_tick: int
    table_lower: wp.vec3
    table_upper: wp.vec3
    table_friction: float
    pad_friction: float
    padding: float
    pad_count: int


@wp.func
def friction_velocity(velocity: wp.vec3, normal: wp.vec3, mu: float, min_normal_speed: float):
    normal_speed = wp.dot(velocity, normal)
    correction = wp.max(0.0, min_normal_speed - normal_speed)
    tangent = velocity - normal_speed * normal
    scale = wp.max(0.0, 1.0 - mu * correction / wp.max(1e-12, wp.length(tangent)))
    return scale * tangent + (normal_speed + correction) * normal


@wp.func
def table_velocity(
    point: wp.vec3,
    velocity: wp.vec3,
    lower: wp.vec3,
    upper: wp.vec3,
    margin: float,
    friction: float,
):
    to_lower = point - lower
    to_upper = upper - point
    nearest = to_lower[0]
    normal = wp.vec3(-1.0, 0.0, 0.0)
    for axis in range(3):
        if to_lower[axis] < nearest:
            nearest = to_lower[axis]
            normal = wp.vec3(0.0)
            normal[axis] = -1.0
        if to_upper[axis] < nearest:
            nearest = to_upper[axis]
            normal = wp.vec3(0.0)
            normal[axis] = 1.0
    if nearest >= -margin:
        return friction_velocity(velocity, normal, friction, 0.0)
    return velocity


@wp.func
def recorded_contact_velocity(
    dt: float,
    dx: float,
    point: wp.vec3,
    incoming: wp.vec3,
    sleeve: RecordedContact,
):
    velocity = table_velocity(
        point,
        incoming,
        sleeve.table_lower,
        sleeve.table_upper,
        0.5 * dx,
        sleeve.table_friction,
    )
    tick = sleeve.step[0] // sleeve.steps_per_tick
    alpha = float(sleeve.step[0] % sleeve.steps_per_tick + 1) / float(sleeve.steps_per_tick)
    tick_rate = 1.0 / (float(sleeve.steps_per_tick) * dt)
    limit = sleeve.anchor_half_width
    corner_distance_squared = 3.0 * limit * limit
    nearest_anchor = corner_distance_squared
    anchor_velocity = wp.vec3(0.0)
    for pad in range(sleeve.pad_count):
        start = sleeve.positions[tick, pad]
        end = sleeve.positions[tick + 1, pad]
        p = (1.0 - alpha) * start + alpha * end
        q0 = sleeve.orientations[tick, pad]
        q1 = sleeve.orientations[tick + 1, pad]
        q = wp.quat_slerp(q0, q1, alpha)
        # Move the upstream axis-aligned cuboid with each recorded pad.
        anchor = sleeve.anchor_local[pad]
        offset = point - p - wp.quat_rotate(q, anchor)
        anchor_distance = wp.dot(offset, offset)
        if (
            wp.abs(offset[0]) < limit
            and wp.abs(offset[1]) < limit
            and wp.abs(offset[2]) < limit
            and anchor_distance < nearest_anchor
        ):
            nearest_anchor = anchor_distance
            start_center = start + wp.quat_rotate(q0, anchor)
            end_center = end + wp.quat_rotate(q1, anchor)
            anchor_velocity = tick_rate * (end_center - start_center)
        if wp.length(point - p) >= sleeve.radii[pad] + sleeve.padding:
            continue
        local = wp.quat_rotate_inv(q, point - p)
        mesh = sleeve.meshes[pad]
        closest = wp.mesh_query_point_sign_normal(mesh, local, sleeve.radii[pad] + sleeve.padding)
        if closest.result:
            surface = wp.mesh_eval_position(mesh, closest.face, closest.u, closest.v)
            delta = local - surface
            distance = wp.length(delta)
            signed_distance = distance * closest.sign
            if signed_distance <= sleeve.padding:
                normal = wp.mesh_eval_face_normal(mesh, closest.face)
                if distance > 1e-8:
                    normal = delta * (closest.sign / distance)
                world_normal = wp.quat_rotate(q, normal)
                pad_velocity = tick_rate * (end - start + wp.quat_rotate(q1, surface) - wp.quat_rotate(q0, surface))
                separation_speed = wp.clamp(-signed_distance / dt, 0.0, 0.2)
                velocity = pad_velocity + friction_velocity(
                    velocity - pad_velocity,
                    world_normal,
                    sleeve.pad_friction,
                    separation_speed,
                )
    if nearest_anchor < corner_distance_squared:
        velocity = anchor_velocity
    return velocity


@wp.kernel
def apply_recorded_contact(
    time: float, dt: float, state: MPMStateStruct, model: MPMModelStruct, sleeve: RecordedContact
):
    i, j, k = wp.tid()
    if state.grid_m[i, j, k] > 1e-15:
        point = model.dx * wp.vec3(float(i), float(j), float(k))
        state.grid_v_out[i, j, k] = recorded_contact_velocity(dt, model.dx, point, state.grid_v_out[i, j, k], sleeve)


@wp.kernel
def cache_grid_velocity(time: float, dt: float, state: MPMStateStruct, model: MPMModelStruct, sleeve: RecordedContact):
    i, j, k = wp.tid()
    sleeve.grid_velocity_before_contact[i, j, k] = state.grid_v_out[i, j, k]


@wp.kernel
def apply_differentiable_contact(
    time: float, dt: float, state: MPMStateStruct, model: MPMModelStruct, sleeve: RecordedContact
):
    i, j, k = wp.tid()
    if state.grid_m[i, j, k] > 1e-15:
        point = model.dx * wp.vec3(float(i), float(j), float(k))
        velocity = sleeve.grid_velocity_before_contact[i, j, k]
        state.grid_v_out[i, j, k] = recorded_contact_velocity(dt, model.dx, point, velocity, sleeve)


@wp.kernel
def increment_step(step: wp.array(dtype=int)):
    step[0] += 1


@wp.kernel
def enforce_grid_domain(
    positions: wp.array(dtype=wp.vec3),
    lower: float,
    upper: wp.vec3,
    hit: wp.array(dtype=int),
):
    i = wp.tid()
    pos = positions[i]
    if (
        pos[0] <= lower
        or pos[1] <= lower
        or pos[2] <= lower
        or pos[0] >= upper[0]
        or pos[1] >= upper[1]
        or pos[2] >= upper[2]
    ):
        wp.atomic_max(hit, 0, 1)
        positions[i] = wp.vec3(
            wp.clamp(pos[0], lower, upper[0]),
            wp.clamp(pos[1], lower, upper[1]),
            wp.clamp(pos[2], lower, upper[2]),
        )
