"""Check the two encoded camera streams and seal the common fitting archive."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def one_page(run, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = report["capture"]
    g = report["geometry"]
    r = report["replay"]
    f = report["smaller_step_loaded"]
    overlap = report["overlap_at_native_load_centroid"]
    info = json.loads((run / "evaluator/run.json").read_text())
    nominal = info["physics_substeps"]
    finer = json.loads((Path(report["run_paths"][2]) / "evaluator/run.json").read_text())["physics_substeps"]
    d = run / "validation"
    fig = plt.figure(figsize=(8.5, 11), facecolor="white")
    fig.text(
        0.07,
        0.958,
        report["program"]["directory"].replace("-", " ").capitalize(),
        fontsize=21,
        weight="bold",
        color="#172b3b",
    )
    fig.text(
        0.07,
        0.928,
        f"Genesis full FEM    /    AIRBOT Play + G2    /    {info['steps'] / 60:g} seconds at 60 Hz    /    Two cameras at 30 fps",
        fontsize=9,
    )
    release = m["events_s"][2]
    impact = m["first_jacket_table_contact_after_release_s"]
    if m["jacket_supported_at_release"]:
        contact_text = f"Other jacket sections stayed supported at release. Grasp span stayed {m['minimum_grasp_span_skin_height_after_release_m'] * 1000:.1f} mm above the table."
    elif impact is None:
        contact_text = "The jacket stayed clear of the table after release."
    else:
        contact_text = f"Jacket/table contact resumed at t = {impact:.3f} s."

    def pair(values):
        return " / ".join(f"{x:.2f}" for x in values)

    rows = [
        (
            "Geometry",
            f"{g['vertices']:,} rest vertices and {g['active_tets']:,} active tets. All four material labels and ordered tets match.",
        ),
        (
            "",
            f"Mass {g['mass_kg'] * 1000:.3f} g. Maximum coordinate error {g['rest_max_abs_error_m']:.2g} m. One face-connected object.",
        ),
        (
            "Housing",
            f"Both pads engaged at {m['events_s'][0]:.3f} s. Held median left / right loads {pair(m['housing_hold_median_n'])} N.",
        ),
        (
            "",
            f"Unloaded width {m['unloaded_width_m'] * 1000:.3f} mm. Squeeze change {m['squeeze_width_change_m'] * 1e6:.2f} µm at 100 µm resolution.",
        ),
        (
            "Jacket",
            f"Both pads engaged at {m['events_s'][1]:.3f} s. Held median left / right loads {pair(m['cable_hold_median_n'])} N.",
        ),
        (
            "",
            f"Grasp travel Y / Z {m['site_world_change_xyz_m'][1] * 1000:.1f} / {m['site_world_change_xyz_m'][2] * 1000:.1f} mm. Marker excursion in gripper frame {m['material_point_slip_in_gripper_m'] * 1000:.2f} mm.",
        ),
        (
            "Contact",
            f"Minimum pad/table clearance {np.min(m['min_pad_table_clearance_m']) * 1000:.2f} mm. Maximum sampled jacket/pad overlap {max(v['maximum_m'] for k, v in overlap.items() if k.startswith('jacket')) * 1000:.2f} mm.",
        ),
        (
            "Release",
            f"Final pad load cleared at {release:.3f} s. Free plug excursion {m['local_plug_motion_after_release_m'] * 1000:.1f} mm.",
        ),
        ("", contact_text),
        (
            "Replay",
            f"All three events reproduced. Peak cable / plug error {r['max_local_cable_m'] * 1000:.3g} / {r['max_local_plug_m'] * 1000:.3g} mm.",
        ),
        (
            "Refinement",
            f"{60 * nominal} → {60 * finer} Hz. Loaded cable / plug errors {f['max_local_cable_m'] * 1000:.3f} / {f['max_local_plug_m'] * 1000:.3f} mm.",
        ),
        (
            "",
            f"Peak pad error {f['max_pad_n']:.3f} N. Limits 1 mm, 0.05 N and one control tick. All FEM and SAP substeps converged.",
        ),
    ]
    y = 0.895
    for label, value in rows:
        fig.text(0.07, y, label, fontsize=8.3, weight="bold", color="#23475b")
        fig.text(0.19, y, value, fontsize=8.2)
        y -= 0.0185
    ax = fig.add_axes([0.085, 0.055, 0.83, 0.61])
    ax.imshow(plt.imread(d / "signals.png"))
    ax.set_axis_off()
    fig.text(0.07, 0.025, f"Acquisition commit {info['git_commit']}", fontsize=7, color="#47535b")
    fig.savefig(d / "result.pdf", metadata={"Title": "USB hub bimanual calibration"})
    plt.close(fig)


def read_steps(run):
    return json.loads((run / "evaluator/run.json").read_text())["steps"]


def package(run):
    obs = run / "observations"
    validation = run / "validation"
    report = json.loads((validation / "validation.json").read_text())
    if not report["accepted"]:
        raise ValueError("Physics acceptance remains open")
    apparatus = json.loads((obs / "apparatus.json").read_text())
    with np.load(obs / "sensors.npz") as a:
        sensors = dict(a)
    with np.load(obs / "image_tracks.npz") as a:
        tracks = dict(a)
    with np.load(obs / "commands.npz") as a:
        commands = a["commands"]
    steps = len(commands)
    assert steps == read_steps(run) and commands.shape == (steps, 2, 8)
    assert sensors["joint_position"].shape == (steps + 1, 2, 8)
    assert sensors["pad_link_position_m"].shape == (steps + 1, 2, 2, 3)
    assert sensors["pad_normal_load_n"].shape == (steps + 1, 2, 2)
    assert all(np.all(np.isfinite(v)) for v in sensors.values())
    assert sensors["marker_world_m"].shape == (steps + 1, len(tracks["names"]), 3)
    np.testing.assert_array_equal(tracks["frame_index"], np.arange(steps // 2))
    np.testing.assert_array_equal(tracks["tick"], 2 * tracks["frame_index"])
    np.testing.assert_array_equal(tracks["time_s"], sensors["time_s"][tracks["tick"]])
    cameras = json.loads((obs / "cameras.json").read_text())
    videos = {}
    for name in cameras:
        visible = tracks[name + "_visible"]
        uv = tracks[name + "_uv"]
        w, h = apparatus["image_size"]
        assert np.all(uv[~visible] == -1)
        assert np.all((uv[visible] >= 0) & (uv[visible] < [w, h]))
        decoder = imageio_ffmpeg.read_frames(str(obs / f"{name}.mp4"), pix_fmt="rgb24")
        try:
            metadata = next(decoder)
            frame_count = 0
            for raw in decoder:
                assert len(raw) == w * h * 3
                frame_count += 1
        finally:
            decoder.close()
        assert frame_count == len(tracks["time_s"]) and metadata["fps"] == 30 and tuple(metadata["size"]) == (w, h)
        marker = report["capture"]["closeup_marker_name"]
        station_index = list(tracks["names"]).index(marker)
        assert np.any(visible[:, station_index])
        held = (tracks["time_s"] >= 5.25) & (tracks["time_s"] <= report["program"]["opening_start_s"])
        if name == "overview":
            assert np.any(visible[:, -1])
        videos[name] = {
            "frames": frame_count,
            "grasp_neighborhood_marker": marker,
            "visible_frames_while_pinched": {
                str(n): int(v) for n, v in zip(tracks["names"], visible[held].sum(axis=0))
            },
            "fps": metadata["fps"],
            "size": [w, h],
            "first_s": float(tracks["time_s"][0]),
            "last_s": float(tracks["time_s"][-1]),
            "visible_frames": {str(n): int(v) for n, v in zip(tracks["names"], visible.sum(axis=0))},
        }
    vertices = np.load(run / "evaluator/vertices_m.npy", mmap_mode="r")
    camera = cameras["overview"]
    ext = np.asarray(camera["world_to_camera_cv"])
    intrinsics = np.asarray(camera["K"])
    border = np.array([np.inf, np.inf])
    for tick in tracks["tick"]:
        point = vertices[tick] @ ext[:3, :3].T + ext[:3, 3]
        assert np.all(point[:, 2] > 0)
        image = point @ intrinsics.T
        uv = image[:, :2] / image[:, 2:]
        border = np.minimum(border, np.minimum(uv.min(axis=0), np.array(camera["image_size"]) - 1 - uv.max(axis=0)))
    assert np.all(border >= 0)
    videos["overview"]["minimum_whole_object_frame_margin_xy_px"] = border.tolist()
    (validation / "media.json").write_text(json.dumps(videos, indent=2) + "\n")
    files = sorted(p for p in obs.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    manifest = "".join(f"{sha256(p)}  {p.relative_to(obs)}\n" for p in files)
    (obs / "SHA256SUMS").write_text(manifest)
    archive = run / "common-observations.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=5) as stream:
        stream.add(obs, arcname="observations")
    # Verify extracted bytes against the individual source digests.
    with tarfile.open(archive, "r:gz") as stream:
        for p in files:
            archived = stream.extractfile("observations/" + p.relative_to(obs).as_posix())
            assert hashlib.sha256(archived.read()).hexdigest() == sha256(p)
    (validation / "archive.sha256").write_text(f"{sha256(archive)}  {archive.name}\n")
    replay = run / "replay.sh"
    replay.write_text("""#!/usr/bin/env bash
set -eu
clip=$(cd "$(dirname "$0")" && pwd)
task=$(cd "$clip/../.." && pwd)
exec "$task/genesis/examples/validation/usb_hub/replay-allocated.sh" "$clip" "${1:-$task/runs/replay-$(basename "$clip")}"
""")
    replay.chmod(0o755)
    one_page(run, report)
    print(f"{archive} contains {len(files)} files plus its checksum manifest")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    package(parser.parse_args().capture)
