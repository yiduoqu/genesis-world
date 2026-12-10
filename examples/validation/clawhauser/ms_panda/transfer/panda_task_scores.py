"""Score the Panda Clawhauser task on the Genesis full-FEM replay."""

from __future__ import annotations

import numpy as np

TASKS = ("hang", "hang_ring", "hang_tail", "lift_ring", "lift_tail", "pick_place")
PARTS = ("tail", "body", "loop_and_clasp (the ring)")
RADIUS_M = 0.020
MIN_POINTS = 3
MIN_FRACTION = 0.6
RELEASED_JAW_M = 0.060


def grip_counts(vertices, pad_midpoints, vertex_labels, ticks):
    return [
        np.bincount(
            vertex_labels[np.linalg.norm(vertices[tick] - pad_midpoints[tick], axis=1) < RADIUS_M],
            minlength=len(PARTS),
        )
        for tick in ticks
    ]


def holds_part(counts, part):
    return bool(counts[part] >= MIN_POINTS and counts[part] >= MIN_FRACTION * counts.sum())


def score(task, vertices, samples, labels, width, first_tick, hz, valid, hanging_outcome=None):
    """Apply the planner's pickup, lift or placement criteria to measured Genesis states."""
    ticks = np.arange(first_tick, len(vertices))
    z = vertices[:, :, 2].min(axis=1)
    lifted = float(np.max(z[ticks] - z[first_tick]))
    final = ticks[ticks >= ticks[-1] - round(0.5 * hz)]

    if task.startswith("hang_"):
        part = 2 if task == "hang_ring" else 0
        airborne = ticks[(width[ticks] < RELEASED_JAW_M) & (z[ticks] - z[first_tick] > 0.01)]
        counts = grip_counts(vertices, samples["pad_midpoint"], labels, airborne[:1])
        pickup = counts[0] if counts else np.zeros(len(PARTS), dtype=int)
        followed = holds_part(pickup, part)
        reason = hanging_outcome["reason"]
        if not followed:
            reason = "grasp_part_followed" if hanging_outcome["success"] else f"{reason}, grasp_part_followed"
        return {
            **hanging_outcome,
            "gate_definition": "unified_geometric_v2_named_pickup on Genesis FEM vertices",
            "success": hanging_outcome["success"] and followed,
            "required_grasp_part": PARTS[part],
            "pickup_grip_zone_particles_by_part": pickup.tolist(),
            "grasp_part_followed": followed,
            "reason": reason,
        }

    centres = vertices[final].mean(axis=1)
    drift = float(np.linalg.norm(centres - centres[-1], axis=1).max())
    speed = float(np.linalg.norm(np.diff(centres, axis=0), axis=1).max(initial=0.0) * hz)
    gates = {
        "valid": valid["valid"],
        "settled": bool((final[-1] - final[0]) / hz >= 0.45 and drift <= 0.003 and speed <= 0.010),
    }
    if task.startswith("lift_"):
        part = 2 if task == "lift_ring" else 0
        counts = grip_counts(vertices, samples["pad_midpoint"], labels, final)
        gates.update(
            lifted=bool(np.min(z[final] - z[first_tick]) >= 0.05),
            held_by_part=bool(np.all(width[final] < RELEASED_JAW_M) and all(holds_part(c, part) for c in counts)),
        )
    else:
        offset = np.abs(centres[:, :2] - (0.47, -0.31))
        gates.update(
            lifted=lifted >= 0.03,
            placed=bool(np.all(offset <= 0.04)),
            supported=bool(np.all(np.abs(z[final] - z[first_tick]) <= 0.005)),
            released=bool(np.all(width[final] >= RELEASED_JAW_M) and np.all(samples["finger_contacts"][final] == 0)),
        )
    return {
        **gates,
        "success": all(gates.values()),
        "gate_definition": f"clawtasks_{task}_v1 on Genesis FEM vertices",
        "representation": "genesis_full_fem_ground_truth",
        "lifted_m": lifted,
        "final_drift_m": drift,
        "final_peak_speed_m_s": speed,
        "model_validity": valid,
        "reason": ", ".join(key for key, passed in gates.items() if not passed) or "all measured task gates passed",
    }
