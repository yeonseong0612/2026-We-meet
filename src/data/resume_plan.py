"""
resume_plan.py

Pure (no CARLA) decision of what work a route needs, so resume / rerender /
overwrite behaviour can be unit tested offline.

Semantics:

    geometry COMPLETE   canonical geometry AND the canonical source
                        condition's RGB (day_clear) finished -- both are
                        written by the single canonical run, so they are
                        only valid together.
    condition COMPLETE  that weather's stereo RGB finished.

The source condition (day_clear) is NEVER scheduled for replay: its RGB comes
from the canonical run itself. Only the other weathers are replayed.
"""

import json
import os

from src.data.layout import condition_dir, geometry_dir, is_complete
from src.data.radar_io import RADAR_FORMAT_LEGACY, radar_format
from src.data.replay_frames import check_condition_frames, expected_route_frames


def _check_recording_hz_compatibility(route_path, expected_recording_hz):
    """
    10 Hz-recording task (CLAUDE.md section 17): never silently resume a
    route directory whose canonical geometry was recorded at a different
    sample rate than the current cfg.RECORDING.FPS.

    Pre-this-task datasets have no "recording_hz" field at all -- they
    recorded every simulation tick (recording_hz == fps); a missing field
    is treated as that legacy value, not as "unknown/skip the check".
    """

    sequence_path = os.path.join(geometry_dir(route_path), "sequence.json")

    if not os.path.isfile(sequence_path):
        # geometry_ok already requires a COMPLETE marker; a missing
        # sequence.json alongside it is a different (pre-existing) failure
        # mode, not this check's job to diagnose.
        return

    with open(sequence_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    existing_hz = data.get("recording_hz", data.get("fps"))

    if existing_hz is None or abs(float(existing_hz) - float(expected_recording_hz)) > 1e-6:
        raise RuntimeError(
            f"Resume blocked: '{sequence_path}' was recorded at "
            f"recording_hz={existing_hz}, but the current config is "
            f"cfg.RECORDING.FPS={expected_recording_hz}. Mixing sampling "
            f"rates within one route directory is not allowed -- use a "
            f"different --output-root or --overwrite this route."
        )


LEGACY_COLLECTION_MODE = "canonical"


def _check_collection_mode_compatibility(route_path, expected_collection_mode):
    """
    Object-detection collection mode: a route directory holds exactly one
    collection mode. Any existing geometry/sequence.json whose
    "collection_mode" (missing -> legacy "canonical") differs from the
    requested mode blocks the run -- regardless of COMPLETE state or
    --overwrite -- so a detection run can never resume from, delete or
    overwrite a canonical route (and vice versa).
    """

    sequence_path = os.path.join(geometry_dir(route_path), "sequence.json")

    if not os.path.isfile(sequence_path):
        return

    with open(sequence_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    existing_mode = data.get("collection_mode", LEGACY_COLLECTION_MODE)

    if existing_mode != expected_collection_mode:
        raise RuntimeError(
            f"Resume blocked: '{sequence_path}' was collected with "
            f"collection_mode='{existing_mode}', but this run requests "
            f"collection_mode='{expected_collection_mode}'. Collection modes "
            f"are never mixed, resumed or overwritten within one route "
            f"directory -- use a different --output-root."
        )


def _check_geometry_format_compatibility(route_path):
    """
    A COMPLETE geometry in an earlier storage format is not a complete
    geometry for the current one:

        geometry/depth (metric depth PNG)  -> superseded by geometry/disparity
        geometry/lidar without lidar_channel (pre-64-channel LiDAR format)
        geometry/radar without radar_sensor_id (legacy per-sensor radar:
            radar/ radar_front_left/ radar_front_right/, sensor-local)
            -> superseded by the unified ego-frame radar/ + radar_sensor_id/

    ("geometry_sensors" missing altogether = legacy canonical run, which has
    both). Such a route is never silently resumed -- and never silently
    deleted either -- so the run is blocked instead.
    """

    sequence_path = os.path.join(geometry_dir(route_path), "sequence.json")

    if not os.path.isfile(sequence_path):
        return

    with open(sequence_path, "r", encoding="utf-8") as file:
        names = json.load(file).get("geometry_sensors")

    recorded = set(names) if names is not None else {"depth", "lidar", "radar"}
    outdated = []

    if "depth" in recorded:
        outdated.append("geometry/depth (metric depth) instead of geometry/disparity")

    if "lidar" in recorded and "lidar_channel" not in recorded:
        outdated.append("geometry/lidar without geometry/lidar_channel (pre-64-channel LiDAR)")

    if radar_format(recorded) == RADAR_FORMAT_LEGACY:
        outdated.append(
            "per-sensor sensor-local radar (geometry/radar, radar_front_left, "
            "radar_front_right) instead of unified geometry/radar + geometry/radar_sensor_id"
        )

    if outdated:
        raise RuntimeError(
            f"Resume blocked: '{sequence_path}' recorded "
            f"{'; '.join(outdated)}, so its geometry is incomplete for the "
            f"current storage format. Use a different --output-root or "
            f"--overwrite this route."
        )


def plan_route_work(
    route_path,
    conditions,
    source_condition,
    rerender_conditions=(),
    overwrite=False,
    expected_recording_hz=None,
    expected_collection_mode=None,
    require_current_geometry_format=False,
    verify_condition_frames=False,
):
    """
    Returns a dict:

        delete_route   remove the whole route directory before working
        run_canonical  run Stage 1 (geometry + source-condition RGB)
        replay         weathers to replay (RGB only), in order
        skip           weathers already COMPLETE and not re-requested
        invalid_complete  (condition, frame report) of COMPLETE weathers
                       whose frame ids do not match geometry; only with
                       verify_condition_frames. Neither skipped as good nor
                       replayed: replaying would delete them, which only an
                       explicit --rerender-conditions may do.

    --overwrite          -> route deleted, canonical re-run, every weather
                            replayed afterwards.
    geometry incomplete  -> same (a partial/stale geometry invalidates every
                            condition rendered from it).
    geometry complete    -> canonical is never re-run; only missing weathers
                            (or those in rerender_conditions) are replayed.
    rerender_conditions  -> replay exactly these (geometry untouched); the
                            source condition cannot be re-rendered by replay.

    expected_recording_hz: when given and geometry is COMPLETE (and
        --overwrite is not set), the existing geometry/sequence.json's
        recording_hz must match this value or a RuntimeError is raised --
        resuming a 20 Hz-recorded route under a 10 Hz config (or vice
        versa) fails loudly instead of silently mixing sample rates.

    expected_collection_mode: when given, any existing geometry/
        sequence.json must carry the same "collection_mode" (missing ->
        legacy "canonical"), checked before anything is skipped, resumed
        or deleted -- even with --overwrite or an incomplete geometry.

    require_current_geometry_format: when True and geometry is COMPLETE (and
        --overwrite is not set), a geometry in an earlier storage format
        (metric depth/ instead of disparity/, lidar/ without lidar_channel/)
        raises a RuntimeError instead of being resumed (only weather RGB
        would be replayed onto it). Replay itself never needs either.
    """

    rerender = set(rerender_conditions or [])

    if source_condition in rerender:
        raise ValueError(
            f"--rerender-conditions cannot include the canonical source "
            f"condition '{source_condition}': its RGB is produced by the "
            f"canonical run itself. Use --overwrite to regenerate the route."
        )

    unknown = rerender - set(conditions)

    if unknown:
        raise ValueError(
            f"--rerender-conditions {sorted(unknown)} are not among the "
            f"selected conditions {list(conditions)}."
        )

    replayable = [condition for condition in conditions if condition != source_condition]

    if expected_collection_mode is not None:
        _check_collection_mode_compatibility(route_path, expected_collection_mode)

    geometry_ok = (
        is_complete(geometry_dir(route_path))
        and is_complete(condition_dir(route_path, source_condition))
    )

    if geometry_ok and not overwrite and expected_recording_hz is not None:
        _check_recording_hz_compatibility(route_path, expected_recording_hz)

    if geometry_ok and not overwrite and require_current_geometry_format:
        _check_geometry_format_compatibility(route_path)

    if overwrite or not geometry_ok:
        return {
            "delete_route": bool(os.path.exists(route_path)),
            "run_canonical": True,
            "replay": list(replayable),
            "skip": [],
            "invalid_complete": [],
        }

    replay = []
    skip = []
    invalid_complete = []
    expected_frames = expected_route_frames(route_path) if verify_condition_frames else None

    for condition in replayable:
        if condition in rerender or not is_complete(condition_dir(route_path, condition)):
            replay.append(condition)
            continue

        if expected_frames is not None:
            report = check_condition_frames(condition_dir(route_path, condition), expected_frames)

            if not report["ok"]:
                invalid_complete.append((condition, report))
                continue

        skip.append(condition)

    return {
        "delete_route": False,
        "run_canonical": False,
        "replay": replay,
        "skip": skip,
        "invalid_complete": invalid_complete,
    }
