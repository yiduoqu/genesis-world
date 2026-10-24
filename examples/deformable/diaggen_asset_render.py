"""Render a DiagGen (HAG4R) asset's textured overlay video from recorded drop states. Rendering pass.

Consumes the state file written by `diaggen_asset_drop_test.py` (per-step physics vertex positions) and
the asset's appearance binding (`appearance/visual_to_physics.npz` + `albedo.png`, the same UV-mapped shell as
the GLB). Each visual vertex follows the physics vertex it is bound to, so the textured surface deforms with the
recorded FEM solution; frames render offscreen with pyrender (EGL headless, pyglet elsewhere).

Simulation and rendering are separate passes: this script runs no physics, so a later photoreal pass (e.g. Nyx)
can consume the same state file without re-simulating.

Usage:
    python examples/deformable/diaggen_asset_render.py \
        --asset /path/to/selected_assets_for_video_2026-09-15_v1/nailong \
        --states out/drop_states_nailong.npz -o results/drop_test_nailong.mp4
"""

import argparse
import os
import sys

import imageio.v2 as imageio
import numpy as np
import trimesh
from PIL import Image


def _assets_dir():
    """Path to the genesis assets directory, so the engine's checker floor texture can be reused."""
    try:
        from genesis.utils import path as gs_path

        return gs_path.get_assets_dir()
    except ImportError:
        # Fallback for environments where the pyrender package tree is bare (no genesis import).
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return os.path.join(repo, "genesis", "assets")


try:
    import genesis as gs
    from genesis.ext import pyrender
    from genesis.ext.pyrender.jit_render import JITRenderer
except ImportError:
    # Fallback path for environments where the pyrender package tree is bare (no genesis import).
    sys.path.insert(
        0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "genesis", "ext")
    )
    import pyrender
    from jit_render import JITRenderer
else:
    # pyrender logs through the genesis logger (e.g. EGL context creation), which is invalid until init.
    if not gs._initialized:
        gs.init(backend=gs.cpu, logging_level="error")

RENDER_FPS = 60.0


def _forward_basis(forward, up):
    """Orthonormal basis whose +Z axis is `forward`, matching the pyglTF/OpenGL camera convention."""
    z = np.asarray(forward, dtype=np.float32)
    z = z / np.linalg.norm(z)
    x = np.cross(np.asarray(up, dtype=np.float32), z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack((x, y, z)).astype(np.float32)


class TexturedOverlayRenderer:
    """Offscreen renderer drawing the asset's textured visual shell bound to physics vertex positions.

    The shell comes from the asset's appearance binding; each visual vertex carries both its 3D rest position and
    the index of the physics vertex it follows, so the textured surface deforms with the simulated body.
    """

    def __init__(
        self,
        appearance_dir,
        size=(960, 540),
        cam_pos=(0.45, -0.65, 0.65),
        cam_lookat=(0.0, 0.0, 0.08),
        fov=45.0,
    ):
        binding = np.load(os.path.join(appearance_dir, "visual_to_physics.npz"))
        self._physics_vertex_indices = np.asarray(binding["physics_vertex_indices"], dtype=np.int64)
        albedo = np.asarray(Image.open(os.path.join(appearance_dir, "albedo.png")), dtype=np.uint8)

        self._shell = trimesh.Trimesh(
            vertices=np.asarray(binding["visual_rest_vertices_m"], dtype=np.float32),
            faces=np.asarray(binding["visual_faces"], dtype=np.int64),
            process=False,
        )
        self._shell.visual = trimesh.visual.TextureVisuals(
            uv=np.asarray(binding["visual_uv"], dtype=np.float32).copy(),
            material=trimesh.visual.material.SimpleMaterial(
                image=Image.fromarray(albedo), diffuse=(1.0, 1.0, 1.0, 1.0)
            ),
        )

        self._scene = pyrender.Scene(bg_color=(1.0, 1.0, 1.0, 1.0), ambient_light=(0.4, 0.4, 0.4))
        light_pose = np.eye(4, dtype=np.float32)
        for direction, intensity in (((-1.0, -1.0, -1.0), 4.0), ((0.4, -0.5, -0.3), 3.0)):
            direction = np.asarray(direction, dtype=np.float32)
            # The light pose orients +Z along the emit direction, like the fork's static diagnostic renderer.
            light_pose[:3, :3] = _forward_basis(-direction / np.linalg.norm(direction), up=(0.0, 0.0, 1.0))
            self._scene.add(pyrender.DirectionalLight(color=(1.0, 1.0, 1.0), intensity=intensity), pose=light_pose)

        # Face winding builds an upward (+Z) normal, as the renderer back-face culls default meshes.
        ground = trimesh.Trimesh(
            vertices=[(-5.0, -5.0, 0.0), (5.0, -5.0, 0.0), (5.0, 5.0, 0.0), (-5.0, 5.0, 0.0)],
            faces=[(0, 1, 2), (0, 2, 3)],
            process=False,
        )
        ground.visual = trimesh.visual.TextureVisuals(
            # One texture tile per meter, matching the engine's create_plane tile_size=(1, 1).
            uv=np.asarray([(0, 0), (10, 0), (10, 10), (0, 10)], dtype=np.float32),
            material=trimesh.visual.material.SimpleMaterial(
                image=Image.open(os.path.join(_assets_dir(), "textures", "checker.png")),
                diffuse=(1.0, 1.0, 1.0, 1.0),
            ),
        )
        self._ground_node = self._scene.add(pyrender.Mesh.from_trimesh(ground, smooth=True, double_sided=False))

        camera_pose = np.eye(4, dtype=np.float32)
        forward = np.asarray(cam_pos, dtype=np.float32) - np.asarray(cam_lookat, dtype=np.float32)
        camera_pose[:3, :3] = _forward_basis(forward, up=(0.0, 0.0, 1.0))
        camera_pose[:3, 3] = np.asarray(cam_pos, dtype=np.float32)
        self._camera_node = self._scene.add(
            pyrender.PerspectiveCamera(
                yfov=np.deg2rad(fov),
                znear=1.0e-4,
                zfar=100.0,
                aspectRatio=size[0] / size[1],
            ),
            pose=camera_pose,
        )
        self._scene.main_camera_node = self._camera_node

        self._toy_node = None
        self._offscreen = pyrender.OffscreenRenderer(pyopengl_platform=os.environ.get("PYOPENGL_PLATFORM", "egl"))
        self._offscreen.make_current()
        self._jit = JITRenderer(self._scene, [], [])
        self._renderer = pyrender.Renderer(size[0], size[1], self._jit)
        self._offscreen.make_uncurrent()

    def render_frame(self, physics_positions):
        """Update the shell to follow the given physics vertex positions and render one RGB frame."""
        self._shell.vertices = np.ascontiguousarray(
            np.asarray(physics_positions, dtype=np.float32)[self._physics_vertex_indices]
        )
        # from_trimesh bakes vertex buffers at creation; swap the node each frame to follow the deformed shell.
        mesh = pyrender.Mesh.from_trimesh(self._shell, smooth=True, double_sided=True)
        if self._toy_node is None:
            self._toy_node = self._scene.add(mesh)
        else:
            self._scene.remove_node(self._toy_node)
            self._toy_node = self._scene.add(mesh)
        # OffscreenRenderer.render requires its GL context current on this thread while it draws.
        self._offscreen.make_current()
        try:
            result = self._offscreen.render(
                self._scene,
                self._renderer,
                rgb=True,
                camera_node=self._camera_node,
                shadow=False,
                active_nodes=[self._ground_node, self._toy_node],
                render_pass="rgb",
            )
        finally:
            self._offscreen.make_uncurrent()
        return np.asarray(result[0], dtype=np.uint8)

    def close(self):
        self._renderer.delete()
        # Each render_frame uncurrents the context in its finally block.
        self._offscreen.delete()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", type=str, required=True, help="Asset folder (appearance/ subfolder is read)")
    parser.add_argument("--states", type=str, required=True, help="npz state file from the simulation pass")
    parser.add_argument("-o", "--out", type=str, required=True, help="Output mp4 path")
    parser.add_argument("--fps", type=float, default=RENDER_FPS, help="Playback fps; playback duration = frames / fps")
    parser.add_argument(
        "--zoom", type=float, default=1.0, help="Camera magnification; the camera moves 1/zoom as far from the lookat"
    )
    parser.add_argument(
        "--slow", type=float, default=1.0,
        help="Playback slowdown factor; divides the playback fps and samples 3x more physics states",
    )
    parser.add_argument(
        "--auto-camera", action="store_true",
        help="Scale the camera by the recorded body height (for assets far from the ~0.22 m reference)",
    )
    args = parser.parse_args()

    states = np.load(args.states)
    positions = np.asarray(states["positions"])
    dt = float(states["dt"])
    playback_fps = args.fps / args.slow
    # Capture cadence stays on args.fps for smoothness; --slow only stretches playback.
    stride = max(1, int(round(1.0 / (args.fps * dt))))
    print(f"states: {positions.shape}, dt={dt}; rendering every {stride} steps at {playback_fps:.0f} fps (slow {args.slow}x, zoom {args.zoom}x)")

    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)
    # Canonical camera by default (this is what the good textured drop videos use); --auto-camera
    # scales it by the recorded body height (frame-0 vertical extent) for assets far from the
    # ~0.22 m reference.
    rig = max(float(positions[0][:, 2].max() - positions[0][:, 2].min()), 1e-6) / 0.22 if args.auto_camera else 1.0
    cam_dist = np.asarray((0.45, -0.65, 0.65), dtype=np.float64)
    lookat = np.asarray((0.0, 0.0, 0.08 * rig), dtype=np.float64)
    cam_pos = lookat + (cam_dist - lookat) * rig / args.zoom
    renderer = TexturedOverlayRenderer(
        os.path.join(args.asset, "appearance"),
        cam_pos=tuple(cam_pos),
    )
    frames = [renderer.render_frame(positions[i]) for i in range(0, positions.shape[0], stride)]
    renderer.close()

    imageio.mimwrite(args.out, frames, fps=int(round(playback_fps)), quality=8)
    print(f"Saved video to {args.out} ({len(frames)} frames, stride {stride} steps, duration {len(frames) / playback_fps:.1f}s)")


if __name__ == "__main__":
    main()
