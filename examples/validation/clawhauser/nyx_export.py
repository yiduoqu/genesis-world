"""Export what a kinematic Nyx re-render needs: lab-frame toy surface vertices and arm joints per frame.

The Nyx renderer needs Genesis 1.6 and Vulkan ray tracing, so it runs in a separate (Windows) env that reads this file.
"""

import argparse
import json
from pathlib import Path

import arm as robot
import numpy as np
from geometry import read_medit
from longhorizon import SPEC, Frame
from record import ASSET
from video import visual_binding


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ticks", type=int, nargs="+", help="60 Hz ticks; default every second tick (30 fps)")
    args = p.parse_args()
    ev = args.run / "evaluator"
    frame = Frame(*json.loads((ev / "episode.json").read_text())["toy_pose"])
    vertices = np.load(ev / "vertices_m.npy", mmap_mode="r")
    with np.load(ev / "samples.npz") as archive:
        q = archive["q"]
    ticks = np.array(args.ticks) if args.ticks else np.arange(0, len(q), 2)
    visual, binding = visual_binding(ASSET, read_medit(ASSET / "final_mesh.mesh"))
    toy = np.stack([frame.to_lab(np.asarray(vertices[k], float))[binding] for k in ticks]).astype(np.float32)
    args.out.mkdir(parents=True, exist_ok=True)
    # Textured surface posed at the first frame, so the renderer can match its vertices to the exported ones by position
    visual.vertices = toy[0]
    visual.visual.material.baseColorTexture.save(args.out / "toy_albedo.png")
    visual.export(args.out / "toy.obj")
    np.savez_compressed(
        args.out / "frames.npz",
        ticks=ticks,
        toy_vertices_m=toy,
        q=q[ticks],
        dof_names=robot.ARM_JOINTS + robot.FINGER_JOINTS,
    )
    (args.out / "lab.json").write_text(json.dumps(SPEC["lab"] | {"urdf": str(robot.DERIVED_URDF.resolve())}, indent=2))


if __name__ == "__main__":
    main()
