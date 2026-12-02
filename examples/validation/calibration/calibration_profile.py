"""Configuration for fitting a collection of Genesis observations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean


@dataclass(frozen=True)
class Grid:
    shape: tuple[int, int, int]
    spacing_m: float
    shift_m: tuple[float, float, float]

    @property
    def extent_m(self):
        return self.shape[0] * self.spacing_m


@dataclass(frozen=True)
class EMPMProfile:
    grid: Grid
    fine_grid: Grid
    table_friction: float
    pad_friction: float
    pad_padding_m: float
    young_seeds_pa: tuple[float, ...]
    log_young_bounds: tuple[float, float]


@dataclass(frozen=True)
class CalibrationProfile:
    clips: tuple[str, ...]
    parts: dict[str, slice]
    cameras: tuple[str, ...]
    control_hz: int
    frame_hz: int
    grasp_start_s: float
    score_start_s: float
    newton_young_prior_pa: float
    empm: EMPMProfile

    @property
    def ticks_per_frame(self):
        return self.control_hz // self.frame_hz


def load_grid(data, *, rectangular):
    shape = tuple(data["shape"])
    shift = tuple(data["shift_m"])
    spacing = data["spacing_m"]
    if (
        len(shape) != 3
        or min(shape) < 5
        or len(shift) != 3
        or spacing <= 0
        or max(shape) != shape[0]
        or (not rectangular and len(set(shape)) != 1)
    ):
        raise ValueError("Expected a uniform grid with three dimensions and the largest extent on x")
    return Grid(shape, spacing, shift)


def load_profile(path: Path):
    data = json.loads(path.read_text())
    clips = tuple(data["clips"])
    if not clips or len(set(clips)) != len(clips) or any(Path(clip).name != clip for clip in clips):
        raise ValueError("The profile must list distinct recording directory names")
    parts = {name: slice(start, end) for name, (start, end) in data["landmark_parts"].items()}
    if not parts or any(not 0 <= group.start < group.stop for group in parts.values()):
        raise ValueError("The profile must list nonempty landmark groups")
    control_hz, frame_hz = data["control_hz"], data["frame_hz"]
    if frame_hz <= 0 or control_hz < frame_hz or control_hz % frame_hz:
        raise ValueError("The control rate must be a positive integer multiple of the frame rate")
    cameras = tuple(data["cameras"])
    if not cameras:
        raise ValueError("The profile must list at least one camera")

    empm = data["empm"]
    return CalibrationProfile(
        clips,
        parts,
        cameras,
        control_hz,
        frame_hz,
        data["grasp_start_s"],
        data["score_start_s"],
        data["newton_young_prior_pa"],
        EMPMProfile(
            load_grid(empm["grid"], rectangular=False),
            load_grid(empm["fine_grid"], rectangular=True),
            empm["table_friction"],
            empm["pad_friction"],
            empm["pad_padding_m"],
            tuple(empm["young_seeds_pa"]),
            tuple(empm["log_young_bounds"]),
        ),
    )


def landmark_part_errors(phases, parts):
    marker_count = max(group.stop for group in parts.values())
    if any(phase.size == 0 or marker_count > phase.shape[1] for phase in phases):
        raise ValueError("The profile's landmark groups and phases must match the recording")
    return {part: mean(float(phase[:, group].mean()) for phase in phases) for part, group in parts.items()}
