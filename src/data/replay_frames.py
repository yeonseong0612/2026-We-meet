"""
replay_frames.py

Frame-exact accounting for weather replay (pure Python, no CARLA).

A replayed condition must hold exactly one rgb_left and one rgb_right image
for every frame id the canonical geometry declares. This module answers that
by FRAME ID, never by a file count alone:

    validate_replay_source   geometry/world_state vs what geometry declares
                             (COMPLETE / sequence.json / labels); run before
                             a condition directory is touched
    check_world_state_frame  a loaded world_state carries its own frame id
    check_condition_frames   frame ids actually on disk for one condition
    ReplayFrameTracker       per-run counters and the failing frame / stage
"""

import json
import os

from src.data.layout import COMPLETE_MARKER, CONDITION_SENSOR_EXTENSIONS, geometry_dir
from src.data.world_state import WORLD_STATE_DIRNAME, frame_name


# Missing / extra id lists are cut to this length in logs and JSON reports.
REPORT_ID_LIMIT = 50


class ReplayFrameError(RuntimeError):
    pass


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def list_frame_stems(directory, extension):
    """Sorted file stems with this extension; None when the directory is missing."""

    if not os.path.isdir(directory):
        return None

    return sorted(
        name[: -len(extension)]
        for name in os.listdir(directory)
        if name.endswith(extension)
    )


def missing_frame_ids(stems, expected_count):
    present = set(stems or [])

    return [i for i in range(int(expected_count)) if frame_name(i) not in present]


def declared_geometry_frames(geometry_root):
    """
    Frame counts geometry declares about itself. None for a source that does
    not exist or has no count (older datasets).
    """

    complete = _read_json(os.path.join(geometry_root, COMPLETE_MARKER)) or {}
    sequence = _read_json(os.path.join(geometry_root, "sequence.json")) or {}

    return {
        "complete": complete.get("num_frames"),
        "sequence": sequence.get("num_frames"),
    }


def expected_route_frames(route_path):
    """Frames a route's conditions must hold: declared by geometry, else world_state."""

    geometry = geometry_dir(route_path)
    declared = declared_geometry_frames(geometry)

    for value in (declared["complete"], declared["sequence"]):
        if value is not None:
            return int(value)

    stems = list_frame_stems(os.path.join(geometry, WORLD_STATE_DIRNAME), ".json")

    return None if stems is None else len(stems)


def validate_replay_source(geometry_root, world_state_count):
    """
    Raises ReplayFrameError when world_state does not cover every frame the
    geometry declares. WorldStateReader only proves its files are contiguous
    from 0, so a world_state that lost its tail (000000..001998 of 2000)
    passes it and would otherwise replay one frame short.
    """

    world_state_count = int(world_state_count)

    if world_state_count <= 0:
        raise ReplayFrameError(f"{geometry_root}: world_state has no frames.")

    declared = declared_geometry_frames(geometry_root)
    labels = list_frame_stems(os.path.join(geometry_root, "labels", "object_3d"), ".json")
    sources = dict(declared, labels=None if labels is None else len(labels))
    mismatched = {
        name: value
        for name, value in sources.items()
        if value is not None and int(value) != world_state_count
    }

    if mismatched:
        expected = max(int(value) for value in mismatched.values())
        missing = list(range(world_state_count, expected))

        raise ReplayFrameError(
            f"{geometry_root}: world_state has {world_state_count} frame(s) but "
            f"geometry declares {mismatched}; world_state ids missing: "
            f"{missing[:REPORT_ID_LIMIT]}"
        )

    return {"world_state_frames": world_state_count, "declared": sources}


def check_world_state_frame(frame_state, frame_id):
    recorded = frame_state.get("frame_id")

    if recorded != frame_id:
        raise ReplayFrameError(
            f"world_state file {frame_name(frame_id)}.json records frame_id={recorded}."
        )


def check_condition_frames(cond_dir, expected_count):
    """
    Frame-id report of one condition's RGB. "ok" requires every camera to
    hold exactly 000000..expected_count-1, with no empty file.
    """

    expected_count = int(expected_count)
    expected = {frame_name(i) for i in range(expected_count)}
    cameras = {}
    ok = True

    for camera, extension in CONDITION_SENSOR_EXTENSIONS.items():
        directory = os.path.join(cond_dir, camera)
        stems = list_frame_stems(directory, extension)
        present = set(stems or [])
        missing = missing_frame_ids(stems, expected_count)
        extra = sorted(present - expected)
        empty = sorted(
            stem for stem in present & expected
            if os.path.getsize(os.path.join(directory, stem + extension)) == 0
        )

        cameras[camera] = {
            "count": len(present),
            "missing_ids": missing[:REPORT_ID_LIMIT],
            "missing_count": len(missing),
            "extra": extra[:REPORT_ID_LIMIT],
            "empty": empty[:REPORT_ID_LIMIT],
        }
        ok = ok and not missing and not extra and not empty

    return {"expected_frames": expected_count, "cameras": cameras, "ok": ok}


class ReplayFrameTracker:
    """Counters of one replay_condition() run, by frame id and pipeline stage."""

    def __init__(self, condition, expected_frames, world_state_frames):
        self.condition = condition
        self.expected_frames = int(expected_frames)
        self.world_state_frames = int(world_state_frames)
        self.captured_frames = 0
        self.saved_frames = 0
        self.first_saved_frame_id = None
        self.last_saved_frame_id = None
        self.last_carla_frame = None
        self.current_frame_id = None
        self.stage = "setup"
        self.write_failures = 0
        self.failure = None

    def begin_frame(self, frame_id):
        self.current_frame_id = int(frame_id)
        self.stage = "apply"

    def note_captured(self, carla_frame):
        self.captured_frames += 1
        self.last_carla_frame = int(carla_frame)

    def note_saved(self, frame_id):
        frame_id = int(frame_id)

        if frame_id != self.saved_frames:
            raise ReplayFrameError(
                f"{self.condition}: saved frame {frame_id} out of order, "
                f"expected {self.saved_frames}."
            )

        if self.first_saved_frame_id is None:
            self.first_saved_frame_id = frame_id

        self.last_saved_frame_id = frame_id
        self.saved_frames += 1

    def note_failure(self, exc):
        if self.stage == "save":
            self.write_failures += 1

        self.failure = {
            "frame_id": self.current_frame_id,
            "stage": self.stage,
            "type": type(exc).__name__,
            "message": str(exc),
        }

    def summary(self, cond_dir=None, sync_stats=None):
        report = {
            "condition": self.condition,
            "expected_frames": self.expected_frames,
            "world_state_frames": self.world_state_frames,
            "captured_frames": self.captured_frames,
            "saved_frames": self.saved_frames,
            "first_saved_frame_id": self.first_saved_frame_id,
            "last_saved_frame_id": self.last_saved_frame_id,
            "last_carla_frame": self.last_carla_frame,
            "write_failures": self.write_failures,
            "sensor_sync": dict(sync_stats or {}),
            "failure": self.failure,
        }

        if cond_dir is not None:
            report["frame_check"] = check_condition_frames(cond_dir, self.expected_frames)
            report["complete_marker"] = os.path.isfile(os.path.join(cond_dir, COMPLETE_MARKER))

        return report

    def failure_line(self):
        failure = self.failure or {}

        return (
            f"[Replay frames] FAIL {self.condition}: expected={self.expected_frames} "
            f"world_state={self.world_state_frames} captured={self.captured_frames} "
            f"saved={self.saved_frames} last_saved={self.last_saved_frame_id} "
            f"last_carla={self.last_carla_frame} failed_frame={failure.get('frame_id')} "
            f"stage={failure.get('stage')} {failure.get('type')}: {failure.get('message')}"
        )
