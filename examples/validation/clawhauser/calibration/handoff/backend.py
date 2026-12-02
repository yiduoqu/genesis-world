"""Replay the exported Clawhauser hybrid model under the four measured G2 pad trajectories."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from replay_model import HUB, hub_module, prepare

# The hub's replay loop imports its own kernels and surface contact by name.
sys.path.append(str(HUB))
hub = hub_module("backend")


def build_object(builder, model_dir, receipt, pos):
    from rigid_part_body import EntityRigidParts, RigidPartSoftSpec

    if receipt["model"] != "hybrid":
        raise ValueError("Only the hybrid Clawhauser model is replayed here")
    spec = RigidPartSoftSpec(
        name="clawhauser",
        pose=pos,
        quat=(0.0, 0.0, 0.0, 1.0),
        mesh_path=str(model_dir / "final_mesh.mesh"),
        params_path=str(model_dir / "heterogeneous_params.npz"),
        materials_path=str(model_dir / "inferred_params.json"),
        rigid_parts=tuple(group[0] if len(group) == 1 else tuple(group) for group in receipt["groups"]),
        damping=receipt["damping_pa_s"],
        attach_stiffness=receipt["attach_stiffness_n_m"],
        attach_damping=receipt["attach_damping_n_s_m"],
        part_stiffness_scale=receipt["hard_skin_stiffness_fraction"],
        particle_radius=receipt["particle_radius_m"],
        contact_mu=0.65,
    )
    obj = EntityRigidParts(spec)
    obj.build(builder, None)
    return obj


# Everything else is the hub's replay: prescribed pads, the table, surface contact, the solver and the probes.
hub.build_object = build_object


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("export", "replay"):
        p = sub.add_parser(name)
        p.add_argument("--asset-root", type=Path, required=True, help="Pinned part-aware-sim-control checkout")
        p.add_argument("--clip-dir", type=Path, required=True, help="Recording or observations directory")
        p.add_argument("--model-dir", type=Path, required=True, help="Portable exported model directory")
        if name == "export":
            p.add_argument("--model", choices=("hybrid",), required=True)
            p.add_argument("--param", type=float, required=True, help="Plush E in Pa")
        else:
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--device", default="cuda:0")
            p.add_argument("--limit-ticks", type=int)
            p.add_argument("--full-surface", action="store_true")
            p.add_argument("--rgb-probes", type=Path, default=Path(__file__).with_name("rgb_probes.json"))
            p.add_argument("--no-graph", action="store_true")
            p.add_argument("--contact", choices=("surface",), default=None)
    a = parser.parse_args()
    repo = a.asset_root.resolve()
    obs = hub.observations(a.clip_dir)
    sys.path[:0] = [str(repo), str(repo / "examples/10_heterogeneous")]
    if a.action == "export":
        print(prepare(repo, obs, a.model, a.param, a.model_dir))
    else:
        hub.run(
            a.model_dir,
            repo,
            obs,
            a.out,
            a.device,
            a.limit_ticks,
            a.rgb_probes,
            a.full_surface,
            not a.no_graph,
            a.contact,
        )


if __name__ == "__main__":
    main()
