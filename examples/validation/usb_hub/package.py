"""Check the two encoded camera streams and seal the common fitting archive."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import imageio_ffmpeg
import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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
    assert commands.shape == (600, 2, 8)
    assert sensors["joint_position"].shape == (601, 2, 8)
    assert sensors["pad_link_position_m"].shape == (601, 2, 2, 3)
    assert sensors["pad_normal_load_n"].shape == (601, 2, 2)
    assert all(np.all(np.isfinite(v)) for v in sensors.values())
    assert sensors["marker_world_m"].shape == (601, len(tracks["names"]), 3)
    np.testing.assert_array_equal(tracks["frame_index"], np.arange(300))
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
        assert np.any(visible[:, 11])
        if name == "overview":
            assert np.any(visible[:, -1])
        videos[name] = dict(
            frames=frame_count,
            fps=metadata["fps"],
            size=[w, h],
            first_s=float(tracks["time_s"][0]),
            last_s=float(tracks["time_s"][-1]),
            visible_frames={str(n): int(v) for n, v in zip(tracks["names"], visible.sum(axis=0))},
        )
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
    print(f"{archive} contains {len(files)} files plus its checksum manifest")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    package(parser.parse_args().capture)
