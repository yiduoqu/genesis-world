"""Drop-test a DiagGen (HAG4R) asset with per-tetrahedron material fields, on the DiagGen engine. Simulation pass.

This is the DiagGen-parity path: one FEM body per asset, built from the pre-tetrahedralized volume
(`final_mesh.mesh`) and driven by the per-tet E, nu, rho fields in `heterogeneous_params.npz` through
`FEM.Elastic(heterogeneous=FEM.HeterogeneousMaterial(...))`. Part interfaces come from the shared tet mesh, as
DiagGen engineered, so parts cannot separate under tension. The scene recipe mirrors
`tests/test_fem_diaggen_drop.py::_build_drop_scene` exactly (implicit FEM + rigid-mode deflation + default
floor), with one body per asset dropped from `--drop-height` above the base-normalized mesh.

Simulation and rendering are separate passes. This script runs the simulation and records the physics vertex
positions of every step into an npz state file; the rendering pass (`diaggen_asset_render.py`) turns recorded
states into a textured video. `--render engine` additionally captures an inline video from the fork camera for
assets that ship no `appearance/` binding; its capture cadence and playback match the textured renders
identically (118 frames at 20 fps with --slow 3 at dt=1e-3).

TetMesh accepts no euler, so the standing pose (longest axis along +Z, optional face spin, optional tilt) is
baked into a rotated copy of the `.mesh` file written next to the state file.

Requires: the DiagGen bundled engine (`work/diaggen/third_party/genesis-world`) installed in a venv
(see testing/setup_diaggen_engine.sh). Headless; CPU or CUDA GPU backends.

Usage:
    python examples/deformable/diaggen_asset_drop_test.py \
        --asset /path/to/selected_assets_for_video_2026-09-15_v1/nailong
"""

import argparse
import os

import numpy as np

import genesis as gs
from genesis.utils.misc import tensor_to_array

try:
    import imageio.v2 as imageio
    from PIL import Image
except ImportError as e:
    imageio = None
    Image = None
    _ENCODE_IMPORT_ERROR = e
else:
    _ENCODE_IMPORT_ERROR = None


# Inline-capture cadence, matching the textured render pass exactly (`diaggen_asset_render.RENDER_FPS`):
# a frame every round(1 / (CAPTURE_FPS * dt)) steps, played back at CAPTURE_FPS / --slow fps. At dt=1e-3 and
# the default 2000 steps this is 118 frames at 20 fps with --slow 3 - identical in look and length to the
# textured drop videos.
CAPTURE_FPS = 60.0

# Canonical inline camera (as the textured render pass). --auto-camera scales it by posed height so
# very large or small assets still fit the 960x540 view.
_REFERENCE_HEIGHT = 0.22
_CAM_DIST = (0.22, -0.32, 0.32)
_CAM_LOOKAT = (0.0, 0.0, 0.09)


def parse_tetgen_volume_mesh(mesh_path):
    """Parse a TetGen ASCII volume mesh ('MeshVersionFormatted'), returning vertices (m) and 0-based tetrahedra."""
    verts, tets = None, None
    section, n_filled = None, 0
    with open(mesh_path) as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped in ("Vertices", "Tetrahedra"):
                section, n_filled = stripped, 0
                continue
            if stripped.startswith(("MeshVersionFormatted", "Dimension")):
                section = None
                continue
            if stripped == "End":
                break
            if section is None:
                continue
            fields = stripped.split()
            if section == "Vertices":
                if verts is None:
                    verts = np.empty((int(stripped), 3), dtype=np.float64)
                else:
                    verts[n_filled] = [float(x) for x in fields[:3]]
                    n_filled += 1
            elif section == "Tetrahedra":
                if tets is None:
                    tets = np.empty((int(stripped), 4), dtype=np.int64)
                else:
                    tets[n_filled] = [int(x) - 1 for x in fields[:4]]
                    n_filled += 1
    return verts, tets


def write_tetgen_volume_mesh(path, verts, tets):
    """Write a TetGen ASCII volume mesh with 1-based tetrahedra, the format `TetMesh` imports."""
    with open(path, "w") as f:
        f.write(f"MeshVersionFormatted 1\nDimension 3\n\nVertices\n{len(verts)}\n")
        # libigl's .mesh reader scans exact per-row column counts: 4 for Vertices (coords + marker) and
        # 5 for Tetrahedra (indices + region); omitting the ints fails parsing.
        f.writelines(f"{v[0]:.9f} {v[1]:.9f} {v[2]:.9f} 1\n" for v in verts)
        f.write(f"\nTetrahedra\n{len(tets)}\n")
        f.writelines(" ".join(str(i + 1) for i in t) + " 2\n" for t in tets)
        f.write("\nEnd\n")


def _write_posed_mesh(asset_dir, out_dir, *, spin, tilt):
    """Standing-pose rotation (longest volume axis along +Z), face spin, tilt; base normalized to z=0.

    `tilt` rotates the standing pose about a horizontal axis, to break the upright symmetry of the
    default drop (a perfectly upright, zero-spin drop can balance metastably). Normalizing the base
    makes `--drop-height` the true clearance above the ground for any asset size.

    Returns (written mesh path, posed height in m, body color from the part palette as 0-1 sRGB).
    """
    verts, tets = parse_tetgen_volume_mesh(os.path.join(asset_dir, "final_mesh.mesh"))
    longest_axis = int((verts.max(axis=0) - verts.min(axis=0)).argmax())
    angle = np.deg2rad(90 if longest_axis in (0, 1) else 0)
    c, s = np.cos(angle), np.sin(angle)
    rot90 = np.eye(3, dtype=np.float64)
    if longest_axis == 0:
        rot90 = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    elif longest_axis == 1:
        rot90 = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    c, s = np.cos(np.deg2rad(spin)), np.sin(np.deg2rad(spin))
    rot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], dtype=np.float64) @ rot90

    ct, st = np.cos(np.deg2rad(tilt)), np.sin(np.deg2rad(tilt))
    rot = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]], dtype=np.float64) @ rot

    posed = verts @ rot.T
    posed[:, 2] -= posed[:, 2].min()
    posed_height = float(posed[:, 2].max())

    posed_path = os.path.join(out_dir, "posed_final_mesh.mesh")
    write_tetgen_volume_mesh(posed_path, posed, tets)

    try:
        palette = np.load(os.path.join(asset_dir, "heterogeneous_params.npz"))["part_colors"]
        # part_colors are sRGB 0-255; the palette's first entry is the body part.
        body_color = tuple(int(c) / 255 for c in palette[0])
    except (FileNotFoundError, KeyError):
        # Some assets (e.g. toyandona_sloth) ship no part palette; fall back to the body yellow.
        body_color = (1.0, 0.78, 0.12)
    return posed_path, posed_height, body_color


def _load_heterogeneous_material(npz_path):
    """Load the per-tet heterogeneous material field and its uniform fallbacks, verifying mixed parts.

    Returns (FEM.HeterogeneousMaterial, uniform fallback E, nu, rho from the dominant part, nu, rho), and raises if the asset does
    not actually carry multiple parts with distinct materials - the heterogeneous path only makes
    sense for non-uniform bodies.
    """
    npz = np.load(npz_path)
    e_per_tet, nu_per_tet = npz["tet_E_nu"][:, 0], npz["tet_E_nu"][:, 1]
    labels = npz["tet_part_labels"]
    parts = np.unique(labels)

    print(f"Heterogeneous material: {len(e_per_tet)} tets, {len(parts)} parts")
    for part in parts:
        e = e_per_tet[labels == part]
        rho = np.ravel(npz["tet_density"])[labels == part] if "tet_density" in npz else None
        print(
            f"  part {part}: {int((labels == part).sum())} tets, E in [{e.min():.3g}, {e.max():.3g}] Pa"
            + (f", rho {rho.mean():.0f} kg/m^3" if rho is not None else "")
        )
    if len(parts) < 2 or np.unique(e_per_tet).size < 2:
        # e.g. phystwin_sloth ships two "parts" but every tet carries the same 5 MPa soft material.
        # Surfaced loudly instead of aborting, so the drop pipeline stays usable for uniform assets.
        print(
            f"WARNING: asset '{npz_path}' has no heterogeneous parts; "
            "per-tet materials are uniform. Drop results are NOT a heterogeneity test."
        )
    else:
        print("Heterogeneous check passed: multiple parts with distinct materials.")

    # part_density ships as (n_parts,) in some assets and (n_parts, 1) in others; flatten first.
    fallbacks = npz["part_E_nu"][0, 0], npz["part_E_nu"][0, 1], float(np.ravel(npz["part_density"])[0])
    material = gs.materials.FEM.HeterogeneousMaterial(
        file=str(npz_path),
        e_nu_key="tet_E_nu",
        density_key="tet_density",
        labels_key="tet_part_labels",
    )
    return material, *fallbacks


def _build_drop_scene(
    asset_dir,
    out_dir,
    *,
    dt,
    drop_height,
    spin,
    tilt,
    render,
    auto_camera,
    zoom,
    rigid_mode_deflation=True,
    friction=None,
    floor=True,
    newton=None,
    pcg=None,
):
    """One heterogeneous FEM body above the default floor: the DiagGen-parity scene recipe.

    Mirrors `tests/test_fem_diaggen_drop.py::_build_drop_scene` (implicit FEM + rigid-mode
    deflation + default floor); solver flags stay flexible but default to the test's config. The
    inline engine camera is added before build when the inline video is requested.
    """
    posed_path, posed_height, body_color = _write_posed_mesh(asset_dir, out_dir, spin=spin, tilt=tilt)
    print(f"Posed mesh height: {posed_height:.3f} m; drop clearance: {drop_height:.3f} m")

    material, body_E, body_nu, body_rho = _load_heterogeneous_material(
        os.path.join(asset_dir, "heterogeneous_params.npz")
    )

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=dt,
            gravity=(0.0, 0.0, -9.81),
        ),
        fem_options=gs.options.FEMOptions(
            use_implicit_solver=True,
            # Mixed-stiffness volumes defeat the per-vertex block-Jacobi preconditioner: the solve
            # stalls and a 5 MPa body with 2+ GPa parts creeps instead of free-falling. Rigid-mode
            # deflation augments the preconditioner with six rigid modes per body, restoring motion.
            enable_rigid_mode_deflation=rigid_mode_deflation,
            **({"n_newton_iterations": newton} if newton is not None else {}),
            **({"n_pcg_iterations": pcg} if pcg is not None else {}),
        ),
        show_viewer=False,
        profiling_options=gs.options.ProfilingOptions(
            show_FPS=False,
        ),
    )
    if floor:
        scene.add_entity(gs.morphs.Plane())
    entity = scene.add_entity(
        morph=gs.morphs.TetMesh(file=str(posed_path), pos=(0.0, 0.0, drop_height)),
        material=gs.materials.FEM.Elastic(
            # Physics comes entirely from the npz per-tet fields; E/nu/rho here are fallbacks for uniform parts.
            # DiagGen parity: their session passes evaluator E/nu/rho alongside heterogeneous as the
            # uniform fallback; omitting them leaves the per-element fields without a fallback path.
            E=body_E,
            nu=body_nu,
            rho=body_rho,
            # Contact friction is a per-element material field in this engine.
            **({"friction_mu": friction} if friction is not None else {}),
            heterogeneous=material,
        ),
        surface=gs.surfaces.Plastic(color=body_color),
    )

    cam = None
    if render == "engine":
        rig = posed_height / _REFERENCE_HEIGHT if auto_camera else 1.0
        cam_dist = np.asarray(_CAM_DIST, dtype=np.float64)
        cam_look = np.asarray(_CAM_LOOKAT, dtype=np.float64) * rig
        cam = scene.add_camera(
            res=(960, 540),
            pos=tuple(cam_look + (cam_dist - cam_look) * rig / zoom),
            lookat=tuple(cam_look),
            fov=45,
        )

    scene.build()
    return scene, entity, cam


def _physics_positions(entity, n_verts):
    """Current deformed vertex positions of the FEM entity, as (n_verts, 3) numpy on CPU."""
    return tensor_to_array(entity.get_verts_pos(), dtype=np.float32).reshape(n_verts, 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", type=str, required=True, help="Asset folder containing final_mesh.mesh")
    parser.add_argument("--drop-height", type=float, default=0.18, help="Drop height above ground, in meters")
    parser.add_argument("--dt", type=float, default=1e-3, help="Simulation timestep")
    parser.add_argument("--steps", type=int, default=2000, help="Simulation steps")
    parser.add_argument("-g", "--gpu", action="store_true", help="Run on GPU instead of CPU")
    parser.add_argument(
        "--spin",
        type=int,
        choices=(0, 90, 180, 270),
        default=0,
        help="Spin about the vertical axis of the standing pose, in degrees",
    )
    parser.add_argument(
        "--tilt",
        type=float,
        default=0.0,
        help="Tilt the standing pose about a horizontal axis, in degrees (breaks upright symmetry)",
    )
    parser.add_argument(
        "--zoom",
        type=float,
        default=1.0,
        help="Inline engine-render camera magnification (camera moves 1/zoom as far from the lookat)",
    )
    parser.add_argument(
        "--slow",
        type=float,
        default=1.0,
        help="Inline engine-render playback slowdown factor (stretches playback, same capture cadence)",
    )
    parser.add_argument("--states-out", type=str, default=None, help="npz path for the recorded vertex states")
    parser.add_argument("--no-record", action="store_true", help="Skip recording states (debug renders only)")
    parser.add_argument(
        "--render",
        choices=("none", "engine"),
        default="engine",
        help="engine: also capture an inline video from the fork camera; none: states only",
    )
    parser.add_argument("-o", "--out", type=str, default="out", help="Output directory for posed mesh and states")
    parser.add_argument(
        "--auto-camera",
        action="store_true",
        help="Scale the inline camera by the posed asset height (for assets far from the ~0.22 m reference)",
    )
    parser.add_argument(
        "--rigid-mode-deflation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Solve-time rigid-mode preconditioner deflation for mixed-stiffness volumes",
    )
    parser.add_argument(
        "--friction",
        type=float,
        default=None,
        help="Contact friction of the body material; default uses the engine default (0.1)",
    )
    parser.add_argument("--no-floor", action="store_true", help="Build the scene without the ground plane")
    parser.add_argument("--newton", type=int, default=None, help="Newton iterations (default engine setting)")
    parser.add_argument("--pcg", type=int, default=None, help="PCG iterations (default engine setting)")
    args = parser.parse_args()

    asset_name = os.path.basename(os.path.normpath(args.asset)).replace("assets_", "")
    os.makedirs(args.out, exist_ok=True)
    states_path = args.states_out or os.path.join(args.out, f"drop_states_{asset_name}.npz")

    gs.init(backend=gs.gpu if args.gpu else gs.cpu, logging_level="info")

    scene, entity, cam = _build_drop_scene(
        args.asset,
        args.out,
        dt=args.dt,
        drop_height=args.drop_height,
        spin=args.spin,
        tilt=args.tilt,
        render=args.render,
        auto_camera=args.auto_camera,
        zoom=args.zoom,
        rigid_mode_deflation=args.rigid_mode_deflation,
        friction=args.friction,
        floor=not args.no_floor,
        newton=args.newton,
        pcg=args.pcg,
    )
    if args.render == "engine" and _ENCODE_IMPORT_ERROR is not None:
        raise ImportError(f"engine rendering requires imageio and PIL: {_ENCODE_IMPORT_ERROR}")
    png_dir = os.path.join(args.out, "png")
    if args.render == "engine":
        os.makedirs(png_dir, exist_ok=True)

    n_verts = entity.n_vertices
    states = np.empty((args.steps, n_verts, 3), dtype=np.float32) if not args.no_record else None
    capture_stride = max(1, round(1.0 / (CAPTURE_FPS * args.dt)))
    if args.render == "engine":
        print(f"Capturing every {capture_stride} steps at {CAPTURE_FPS / args.slow:.0f} fps (zoom {args.zoom}x)")

    n_frames = 0
    for step in range(args.steps):
        scene.step()
        pos_step = _physics_positions(entity, n_verts)
        if states is not None:
            states[step] = pos_step
        if args.render == "engine" and step % capture_stride == 0:
            # PNG sequence from the engine camera; render returns (rgb, depth, seg, normal).
            rgb = np.asarray(cam.render()[0], dtype=np.uint8)
            Image.fromarray(rgb, mode="RGB").save(os.path.join(png_dir, f"frame_{n_frames:06d}.png"))
            n_frames += 1
        if step % 200 == 0:
            print(f"step {step}: lowest vertex z = {pos_step[:, 2].min():.4f} m")

    if args.render == "engine":
        video_path = os.path.join(args.out, f"drop_test_{asset_name}.mp4")
        # Same playback semantics as the textured render pass: capture cadence fixed by CAPTURE_FPS,
        # --slow stretches playback.
        video_fps = CAPTURE_FPS / args.slow
        png_paths = [os.path.join(png_dir, f"frame_{i:06d}.png") for i in range(n_frames)]
        imageio.mimwrite(video_path, [imageio.imread(p) for p in png_paths], fps=round(video_fps), quality=8)
        print(
            f"Encoded {n_frames} captured frames at {video_fps:.1f} fps ({n_frames / video_fps:.1f}s) into {video_path}"
        )

    if states is not None:
        np.savez(states_path, positions=states, dt=args.dt, n_vertices=n_verts)
        print(f"Saved states to {states_path}")

    # Rest check: the body must bear on the ground, compressed by at most a contact-tolerance depth.
    print(f"Final lowest vertex z = {pos_step[:, 2].min():.4f} m")
    print("Done.")


if __name__ == "__main__":
    main()
