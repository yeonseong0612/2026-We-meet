"""
collect_dataset.py

Paired multi-condition CARLA dataset collection.

Core invariant (see CLAUDE.md): for a fixed (town, route, frame_id) the
scene geometry is identical across every weather condition; only the
appearance (RGB) changes.

Pipeline
--------
Town
  └─ Route
      ├─ Stage 1: canonical geometry generation (once per route, day_clear)
      │     ├─ Spawn ego / traffic / pedestrians, spawn sensors
      │     ├─ Run RouteController + canonical background traffic
      │     ├─ Record exact world state every frame   -> geometry/world_state
      │     ├─ Save shared geometry / GT              -> geometry/
      │     └─ Save the day_clear RGB from the same run -> conditions/day_clear
      │
      └─ Stage 2: deterministic weather replay (every OTHER condition)
            ├─ Read geometry/world_state (source of truth)
            ├─ Recreate the recorded actors, set every transform per frame
            │   (no BasicAgent / RouteController / Traffic Manager / Gamma)
            ├─ Apply weather, tick, save stereo RGB ONLY -> conditions/<weather>
            └─ Verify post-tick transforms == recorded transforms

What is stored where
--------------------
Canonical geometry and ALL GT sensors are collected ONCE (canonical run,
day_clear): RGB left/right, depth, semantic, optical flow, LiDAR, 3 radars,
labels, pose, calibration, world_state. Weather replay regenerates ONLY the
stereo RGB pair under the recorded geometry -- it does not replay, recreate
or save depth / semantic / optical flow / LiDAR / radar / labels / pose /
calibration (the replay sensor rig contains rgb_left + rgb_right only, see
src/sensors/sensor_rig.py REPLAY_SENSOR_PROFILE). day_clear is never
replayed: its RGB comes from the canonical run itself.

Wind is intentionally fixed to zero in every condition
(src/simulation/weather.py): paired conditions vary weather appearance while
preserving geometry as much as possible.

Output
------
dataset/{town}/route_{id}/
    geometry/                shared GT, stored once (+ COMPLETE)
    conditions/{weather}/    rgb_left/ rgb_right/ condition.json COMPLETE
    paired_validation.json   cross-condition correspondence report

Resume: geometry/ (canonical GT + day_clear RGB) and each
conditions/{weather}/ (that weather's RGB) carry their own COMPLETE marker; a
re-run replays only the missing weathers (src/data/resume_plan.py).

The script assumes:
- src.navigation.route / controller
- src.simulation.weather / replay / canonical_traffic
- src.sensors.sensor_rig
- src.data.collector / calibration / metadata / annotation / world_state
are already implemented.
"""

import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import carla


# ============================================================
# Python path
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Overridable via the CARLA_ROOT environment variable so the same source
# tree runs unmodified on a remote server whose CARLA install path differs
# from this machine's (kept as the fallback default for local continuity).
CARLA_ROOT = Path(os.environ.get("CARLA_ROOT", r"C:\CARLA"))
CARLA_PYTHONAPI = CARLA_ROOT / "PythonAPI" / "carla"

sys.path.insert(
    0,
    str(PROJECT_ROOT),
)

sys.path.insert(
    0,
    str(CARLA_PYTHONAPI),
)


# ============================================================
# Project imports
# ============================================================

from CFG.config import cfg

from src.navigation.route import (
    list_route_ids,
    load_route_from_xml,
    project_control_points,
    build_dense_route,
)

from src.navigation.controller import RouteController
from src.navigation.debug_start import (
    debug_start_banner,
    ego_spawn_candidates,
    route_arc_length_at,
    select_route_start,
    validate_debug_start_route_index,
)

from src.simulation.vehicle import destroy_vehicle

from src.simulation.environment import disable_static_traffic_objects

from src.simulation.median_streaming import (
    median_enabled,
    is_rpc_timeout,
    create_median_streamer,
    cleanup_median_streamer,
    cleanup_stale_actors,
)

from src.simulation.traffic import (
    configure_traffic_manager,
    destroy_traffic_vehicles,
    get_npc_ignore_lights_percentage,
)

from src.simulation.pedestrian import (
    destroy_pedestrians,
)

from src.simulation.spawn_policy import (
    DynamicSpawnManager,
    VEHICLE_LIKE_CATEGORIES,
    build_route_arc_length_table,
    spawn_actors_gamma_policy,
)
from src.simulation.canonical_traffic import (
    CanonicalBackgroundTraffic,
    get_annotation_candidate_count,
    scale_initial_category_counts,
)
from src.simulation.detection_spawn import DetectionSpawnManager
from src.simulation.detection_far_spawn import (
    DETECTION_FAR_POLICY,
    DetectionFarSpawnManager,
    apply_detection_far_overrides,
)
from src.simulation.detection_far_motion import (
    MOTION_STATS_FILENAME as DETECTION_FAR_MOTION_STATS_FILENAME,
    MOTION_VARIANT as DETECTION_FAR_MOTION_VARIANT,
    DetectionFarMotionManager,
)
from src.simulation.detection_far_refresh import (
    REFRESH_KEY as DETECTION_FAR_REFRESH_KEY,
    DetectionFarRefreshSchedule,
    count_camera_valid_vehicles as count_refresh_camera_valid,
    load_replay_holds as load_refresh_replay_holds,
)
from src.simulation.detection_far_simple import (
    SIMPLE_KEY as DETECTION_FAR_SIMPLE_KEY,
    DetectionFarSimpleManager,
)
from src.simulation.detection_settle import run_settle_ticks, validate_settle_ticks

from src.sensors.sensor_rig import (
    CANONICAL_SENSOR_PROFILE,
    DETECTION_SENSOR_PROFILE,
    REPLAY_SENSOR_PROFILE,
    SensorRig,
)
from src.data.collector import Collector
from src.data.calibration import build_calibration, save_calibration
from src.data.metadata import MetadataWriter
from src.data.annotation import AnnotationWriter
from src.data.layout import (
    clear_complete,
    geometry_modalities_for_sensors,
    geometry_sensor_extensions,
    condition_dir,
    geometry_dir,
    is_complete,
    mark_complete,
    route_root,
)
from src.data.disparity_io import disparity_path, load_disparity_png
from src.data.lidar_io import check_lidar_channel_dirs
from src.data.radar_io import RADAR_FORMAT_UNIFIED, RADAR_SENSOR_ORDER, check_radar_dirs
from src.data.paired_validation import (
    calibration_tolerance,
    compare_calibration,
    validate_route,
)
from src.data.replay_frames import (
    ReplayFrameTracker,
    check_condition_frames,
    check_world_state_frame,
    validate_replay_source,
)
from src.data.resume_plan import plan_route_work
from src.data.world_state import (
    TrafficLightRecorder,
    WorldStateReader,
    WorldStateRecorder,
)
from src.simulation.replay import (
    DEFAULT_POSITION_TOLERANCE_M,
    DEFAULT_ROTATION_TOLERANCE_DEG,
    NonVisiblePedestrianFilter,
    WorldStateReplayer,
    is_night_condition,
    weather_to_dict,
)
from src.simulation.route_watchdog import (
    RouteNoProgressError,
    RouteProgressWatchdog,
)
from src.simulation.street_lights import (
    STREET_LIGHT_POLICIES,
    STREET_LIGHT_POLICY_EXPLICIT,
    StreetLightController,
)
from src.simulation.timing import is_record_tick, record_stride_ticks
from src.simulation.generation_benchmark import GenerationBenchmark, format_report
from src.simulation.stall_diagnostics import (
    StallMonitor,
    StuckStateLogger,
    describe_vehicle,
    extract_stuck_state,
    format_stall_report,
    format_stuck_state,
    forward_vehicle_chain,
)
from src.simulation.weather import WEATHER_WIND_INTENSITY, apply_weather


# ============================================================
# Default collection configuration
# ============================================================

ROUTE_SAMPLING_RESOLUTION = 2.0

CRUISE_SPEED_KMH = 30.0
MIN_CURVE_SPEED_KMH = 12.0

# Canonical ego only (replay has no controller) -- see
# cfg.TRAFFIC.EGO_IGNORE_TRAFFIC_LIGHTS.
TRAFFIC_LIGHT_POLICY = (
    "ignore" if cfg.TRAFFIC.EGO_IGNORE_TRAFFIC_LIGHTS else "obey"
)

WARMUP_FRAMES = 20

# Safety guard.
# Normal collection should terminate by route completion.
MAX_FRAMES_PER_SEQUENCE = 60000

COLLECTOR_TIMEOUT = 10.0

FLUSH_INTERVAL = 100

EGO_BLUEPRINT = "vehicle.tesla.model3"

# Ego spawn fallback (see ego_spawn_candidates()): the first entry is the
# original single attempt (route start, +0.3 m). If the server rejects it,
# lift first, then step forward along the dense route by at most
# EGO_SPAWN_MAX_FORWARD_M (2 dense points at ROUTE_SAMPLING_RESOLUTION).
EGO_SPAWN_Z_OFFSETS_M = (0.3, 0.5, 0.8)
EGO_SPAWN_MAX_FORWARD_M = 4.0


# ============================================================
# CLI
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Collect paired multi-condition CARLA dataset: one canonical "
            "geometry sequence per (town, route), replayed under every "
            "weather condition."
        )
    )

    parser.add_argument(
        "--towns",
        nargs="+",
        default=None,
        help=(
            "Town names. "
            "Example: --towns Town01 Town02"
        ),
    )

    parser.add_argument(
        "--routes",
        nargs="+",
        default=None,
        help=(
            "Route IDs. "
            "If omitted, all routes in the XML are used."
        ),
    )
    parser.add_argument(
        "--tm-port",
        type=int,
        default=None,
        help="Traffic Manager port override (default: cfg.TRAFFIC_MANAGER.PORT)",
    )

    parser.add_argument(
        "--conditions",
        nargs="+",
        default=None,
        help=(
            "Weather conditions to render. "
            "If omitted, cfg.WEATHER.CONDITIONS is used. The canonical "
            "condition (cfg.WEATHER.DEFAULT, day_clear) is always rendered "
            "as part of geometry generation."
        ),
    )

    parser.add_argument(
        "--output-root",
        type=str,
        default=os.path.join(
            cfg.PROJECT.ROOT,
            "dataset",
        ),
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=MAX_FRAMES_PER_SEQUENCE,
        help=(
            "Maximum number of SAVED dataset samples (10 Hz), not "
            "simulation ticks. The world still ticks/controls/drives "
            "traffic at 20 Hz (cfg.SIMULATION.FPS); "
            "cfg.RECORDING.STRIDE_TICKS simulation ticks elapse per saved "
            "sample. E.g. --max-frames 100 bounds the run to ~10 "
            "simulation seconds (100 samples x 0.1 s), which used to be "
            "expressed as --max-frames 200 at the old 20 Hz recording "
            "rate -- divide any old --max-frames value by "
            "cfg.RECORDING.STRIDE_TICKS to get the equivalent under this "
            "flag."
        ),
    )

    parser.add_argument(
        "--truncate-ok",
        action="store_true",
        help=(
            "Treat --max-frames as an intended cap (smoke tests): reaching "
            "it finalizes a truncated canonical sequence instead of failing."
        ),
    )

    parser.add_argument(
        "--skip-initial-frames",
        type=int,
        default=0,
        help=(
            "Drive this many 10 Hz samples (x cfg.RECORDING.STRIDE_TICKS "
            "simulation ticks) of the canonical run WITHOUT saving any "
            "dataset file, then start recording at frame 000000. Ego "
            "control, Traffic Manager and the background policy "
            "(spawn/despawn) run normally during the skip. --max-frames "
            "counts saved samples AFTER the skip. Weather replay starts "
            "from the saved frame 0. Default 0 = previous behavior."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Delete the selected routes' existing output (geometry AND every "
            "condition) and regenerate the whole route from scratch. To "
            "re-render only some weather conditions without touching "
            "geometry use --rerender-conditions."
        ),
    )

    parser.add_argument(
        "--rerender-conditions",
        nargs="+",
        default=None,
        help=(
            "Re-render these weather conditions' RGB by replaying the "
            "existing canonical geometry (geometry is never deleted or "
            "regenerated). The canonical source condition (day_clear) cannot "
            "be re-rendered this way; use --overwrite."
        ),
    )

    parser.add_argument(
        "--replay-position-tolerance",
        type=float,
        default=DEFAULT_POSITION_TOLERANCE_M,
        help="Max post-tick position error (m) for replay verification.",
    )

    parser.add_argument(
        "--replay-rotation-tolerance",
        type=float,
        default=DEFAULT_ROTATION_TOLERANCE_DEG,
        help="Max post-tick rotation error (deg) for replay verification.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Single seed for every stochastic component of the canonical "
            "run: overrides cfg.RANDOM / TRAFFIC / PEDESTRIAN / SPAWN .SEED "
            "(Traffic Manager, pedestrians, Gamma spawn policy, canonical "
            "background traffic). Omit to keep the config values. Seeds "
            "are recorded in geometry/sequence.json; every weather is a "
            "replay of that one geometry, so traffic is identical across "
            "conditions. Use a separate --output-root per seed."
        ),
    )

    parser.add_argument(
        "--host",
        type=str,
        default=cfg.CARLA.HOST,
        help="CARLA server host (default: cfg.CARLA.HOST).",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=cfg.CARLA.PORT,
        help="CARLA server RPC port (default: cfg.CARLA.PORT).",
    )

    parser.add_argument(
        "--no-traffic",
        action="store_true",
        help="Disable background traffic (canonical run).",
    )

    parser.add_argument(
        "--no-pedestrians",
        action="store_true",
        help="Disable pedestrians (canonical run).",
    )

    parser.add_argument(
        "--background-policy",
        type=str,
        default="canonical",
        choices=["canonical", "dynamic", "detection", DETECTION_FAR_POLICY],
        help=(
            "Background traffic maintenance policy of the canonical run. "
            "'canonical' (default): actors are only ever spawned in a buffer "
            "zone ahead of the visible sensor ROI, never inside it (see "
            "src/simulation/canonical_traffic.py). 'dynamic': the earlier "
            "Phase 2/2.5 per-bin Gamma-deficit replenishment "
            "(src/simulation/spawn_policy.py DynamicSpawnManager), kept "
            "for reference/comparison, not the production default. "
            "'detection': object-detection collection mode -- no Traffic "
            "Manager traffic; static randomly oriented objects placed "
            "5-80 m ahead of ego against a camera-valid object-count "
            "target, no optical_flow (src/simulation/detection_spawn.py, "
            "cfg.DETECTION). Use a separate --output-root: route "
            "directories of another collection mode are never resumed or "
            "overwritten. 'detection_far': far-range vehicle detection "
            "mode -- static vehicles only, lane-center / lane-yaw "
            "placement 40-90 m ahead with per-distance-band camera-valid "
            "targets, persistent spawn / keep / despawn "
            "(src/simulation/detection_far_spawn.py, cfg.DETECTION_FAR "
            "applied on top of cfg.DETECTION). Replay never runs any "
            "policy."
        ),
    )

    parser.add_argument(
        "--detection-object-policy",
        type=str,
        default=None,
        choices=["persistent", "per_frame"],
        help=(
            "Detection mode only: override cfg.DETECTION.PER_FRAME_RANDOMIZATION. "
            "'persistent' = objects persist across frames (120-200 tick count "
            "target); 'per_frame' = an independent object configuration for "
            "every recorded canonical frame. Omit to keep the config value."
        ),
    )

    parser.add_argument(
        "--detection-settle-ticks",
        type=int,
        default=None,
        help=(
            "Detection per_frame policy only: override "
            "cfg.DETECTION.PER_FRAME_SETTLE_TICKS (hidden render-settle ticks "
            "between reconfigure and the next capture; never saved). "
            "Omit to keep the config value."
        ),
    )

    parser.add_argument(
        "--detection-far-motion",
        action="store_true",
        help=(
            "--background-policy detection_far only: vehicles drive along "
            "their lane at about the ego speed instead of standing still "
            "(src/simulation/detection_far_motion.py, "
            "cfg.DETECTION_FAR_MOTION). Off = the static detection_far "
            "policy, unchanged. A route directory holds one variant only."
        ),
    )

    parser.add_argument(
        "--detection-far-refresh",
        action="store_true",
        help=(
            "--background-policy detection_far --detection-far-motion only: "
            "Object Refresh -- every 30-50 saved frames (seeded draw per "
            "segment) the whole far-vehicle configuration is replaced, then "
            "hidden settle ticks run before the next saved frame "
            "(src/simulation/detection_far_refresh.py, "
            "cfg.DETECTION_FAR_REFRESH). Saved frame ids stay contiguous; "
            "simulation time is NOT continuous across a refresh boundary."
        ),
    )

    parser.add_argument(
        "--detection-far-refresh-min-frames",
        type=int,
        default=None,
        help="--detection-far-refresh: shortest segment in saved frames (default cfg: 30).",
    )

    parser.add_argument(
        "--detection-far-refresh-max-frames",
        type=int,
        default=None,
        help="--detection-far-refresh: longest segment in saved frames (default cfg: 50).",
    )

    parser.add_argument(
        "--detection-far-refresh-settle-ticks",
        type=int,
        default=None,
        help=(
            "--detection-far-refresh: hidden simulation ticks between a "
            "refresh and the next saved frame, rounded up to a multiple of "
            "the record stride (default cfg: 30)."
        ),
    )

    parser.add_argument(
        "--detection-far-simple",
        action="store_true",
        help=(
            "--background-policy detection_far only: simplified far policy "
            "on the detection candidate pipeline -- detection grid cells on "
            "driving lanes (junctions included), row-uniform draw, vehicles "
            "only, moving with the ego (implies --detection-far-motion) and "
            "kept only 40-90 m ahead (removed outside), at most 10 managed, "
            "no per-band targets; Object Refresh every 30-50 saved frames "
            "(implies --detection-far-refresh; its -min/-max/-settle "
            "options apply). src/simulation/detection_far_simple.py, "
            "cfg.DETECTION_FAR_SIMPLE. A route directory holds one variant only."
        ),
    )

    # --------------------------------------------------------
    # DEBUG-ONLY (stall root-cause diagnosis). Omitting both flags keeps
    # the production control flow unchanged.
    # --------------------------------------------------------

    parser.add_argument(
        "--debug-start-route-index",
        type=int,
        default=None,
        help=(
            "DEBUG ONLY -- NOT FOR PRODUCTION DATA. Spawn the ego at this "
            "dense-route index instead of the route start and continue the "
            "route from there (initial Gamma traffic / canonical buffer are "
            "placed relative to that position). Requires a single town/"
            "route and a non-default --output-root. Enables "
            "--debug-stall-diagnostics."
        ),
    )

    parser.add_argument(
        "--debug-stall-diagnostics",
        action="store_true",
        help=(
            "DEBUG ONLY: print read-only [STALL-DIAG] (ego stopped with "
            "target>5 km/h and no red light for 5 simulated s) and "
            "[STUCK-STATE] (RouteController stuck detector, 1 s cadence) "
            "logs. Never changes control, traffic or recording."
        ),
    )

    parser.add_argument(
        "--street-light-policy",
        choices=STREET_LIGHT_POLICIES,
        default=STREET_LIGHT_POLICY_EXPLICIT,
        help=(
            "Weather replay street lights. explicit: night_* conditions switch "
            "every carla.LightGroup.Street light on (day_* untouched). map: "
            "no LightManager call, lights follow CARLA's day-night cycle."
        ),
    )

    parser.add_argument(
        "--debug-replay-frames",
        action="store_true",
        help=(
            "Print per-condition replay frame accounting and write it to "
            "<route>/replay_diagnostics/<condition>.json."
        ),
    )

    return parser.parse_args()


# ============================================================
# Utilities
# ============================================================

def apply_seed_override(seed):
    """
    --seed: one value for every seeded component. Must run before the
    Traffic Manager is configured / anything is spawned (all of them read
    cfg at call time).
    """

    seed = int(seed)

    cfg.RANDOM.SEED = seed
    cfg.TRAFFIC.SEED = seed
    cfg.PEDESTRIAN.SEED = seed
    cfg.SPAWN.SEED = seed


def route_xml_path(town):
    return os.path.join(
        cfg.PROJECT.ROOT,
        "routes",
        f"{town}.xml",
    )


def resolve_carla_map_name(xml_path):
    """
    The route XML's declared town (the actual client.load_world()
    identifier, e.g. "Town10HD") can differ from the --towns key /
    routes/<town>.xml filename stem (e.g. "Town10"). Read it from the
    XML itself rather than guessing a naming suffix.
    """

    route_ids = list_route_ids(xml_path)

    if not route_ids:
        raise ValueError(f"No routes found in {xml_path}")

    town_names = {
        load_route_from_xml(xml_path, route_id)[0]
        for route_id in route_ids
    }

    if len(town_names) != 1:
        raise ValueError(
            f"Route XML {xml_path} declares multiple town values: "
            f"{sorted(town_names)}"
        )

    return next(iter(town_names))



def get_sensor_actors(rig):

    if hasattr(
        rig,
        "sensors",
    ):
        return rig.sensors

    if hasattr(
        rig,
        "actors",
    ):
        return rig.actors

    raise AttributeError(
        "SensorRig must expose sensor actors "
        "through rig.sensors or rig.actors."
    )


# ============================================================
# Ego
# ============================================================

def spawn_ego_at_route_start(
    world,
    dense_route,
    start_route_index=None,
):
    if not dense_route:
        raise RuntimeError(
            "Dense route is empty."
        )

    blueprint = (
        world
        .get_blueprint_library()
        .find(EGO_BLUEPRINT)
    )

    if blueprint.has_attribute(
        "role_name"
    ):
        blueprint.set_attribute(
            "role_name",
            "hero",
        )

    # start_route_index is DEBUG-ONLY (--debug-start-route-index); None
    # selects dense_route[0], the production spawn point.
    _waypoint, start_index = select_route_start(
        dense_route,
        start_route_index,
    )

    # Candidate 0 == the original single attempt; later candidates only run
    # when the server rejects the previous one (deterministic order).
    candidates = ego_spawn_candidates(
        dense_route,
        start_index,
        EGO_SPAWN_Z_OFFSETS_M,
        EGO_SPAWN_MAX_FORWARD_M,
    )

    failures = []

    for index, forward_m, z_offset in candidates:

        waypoint = dense_route[index][0]

        transform = carla.Transform(
            waypoint.transform.location,
            waypoint.transform.rotation,
        )

        transform.location.z += z_offset

        try:
            ego = world.spawn_actor(
                blueprint,
                transform,
            )
        except RuntimeError as exc:
            # An RPC time-out may have spawned the actor server-side:
            # retrying could leave two heroes, so stop here.
            if is_rpc_timeout(exc):
                raise
            failures.append(
                f"idx={index} fwd={forward_m:.1f}m z+{z_offset:.1f}: {exc}"
            )
            continue

        if failures:
            print(
                f"[Ego] spawn fallback used: idx={index} "
                f"fwd={forward_m:.1f}m z+{z_offset:.1f} after "
                f"{len(failures)} rejected candidate(s):"
            )
            for failure in failures:
                print(f"[Ego]   rejected {failure}")

        return ego

    location = dense_route[start_index][0].transform.location

    raise RuntimeError(
        "Failed to spawn ego vehicle "
        "at route start. "
        f"start=({location.x:.2f}, {location.y:.2f}, {location.z:.2f}); "
        f"{len(failures)} candidate(s) rejected: "
        + " | ".join(failures)
    )


# ============================================================
# Validation
# ============================================================

def count_files(directory, extension):

    if not os.path.isdir(
        directory
    ):
        return 0

    return len(
        [
            name
            for name in os.listdir(directory)
            if name.endswith(extension)
        ]
    )


def count_csv_rows(path):

    if not os.path.isfile(
        path
    ):
        return None

    with open(
        path,
        "r",
        encoding="utf-8",
        newline="",
    ) as file:

        rows = list(
            csv.reader(file)
        )

    return max(
        len(rows) - 1,
        0,
    )


def validate_geometry(
    geometry_root,
    condition_root,
    expected_frames,
    geometry_sensor_names=None,
    lidar_channels=None,
):
    """
    Structural validation of a freshly generated canonical run: shared
    geometry files under geometry_root plus the source condition's RGB.

    geometry_sensor_names: geometry modalities this run recorded (None ->
    every layout.GEOMETRY_SENSOR_EXTENSIONS entry; the detection profile has no
    optical_flow).

    When lidar_channel is among them, every lidar/ frame must also have a
    row-aligned lidar_channel/ frame (same stems, same N, uint8 ids <
    lidar_channels), so a frame with lidar but no lidar_channel never gets
    a COMPLETE geometry. Likewise radar/ + radar_sensor_id/ (unified
    radar: float32 (N,4) / uint8 (N,), same N, ids in 0..2).
    """
    errors = []

    # --------------------------------------------------------
    # Sequence-level files
    # --------------------------------------------------------

    required_files = [
        "calibration.json",
        "sequence.json",
        "actors.json",
        "timestamps.csv",
        "ego_state.csv",
        os.path.join("pose", "poses.csv"),
    ]

    for name in required_files:

        path = os.path.join(
            geometry_root,
            name,
        )

        if not os.path.isfile(
            path
        ):
            errors.append(
                f"Missing: {path}"
            )

    # --------------------------------------------------------
    # Per-frame file counts
    # --------------------------------------------------------

    file_checks = {
        os.path.join(geometry_root, "world_state"): ".json",
        os.path.join(geometry_root, "labels", "object_3d"): ".json",
        os.path.join(condition_root, "rgb_left"): ".png",
        os.path.join(condition_root, "rgb_right"): ".png",
    }

    for name, extension in geometry_sensor_extensions(geometry_sensor_names).items():
        file_checks[os.path.join(geometry_root, name)] = extension

    for directory, extension in (
        file_checks.items()
    ):

        count = count_files(
            directory,
            extension,
        )

        if count != expected_frames:

            errors.append(
                f"{directory}: "
                f"expected {expected_frames}, "
                f"found {count}"
            )

    # --------------------------------------------------------
    # CSV counts
    # --------------------------------------------------------

    for name, path in {
        "timestamps": os.path.join(geometry_root, "timestamps.csv"),
        "ego_state": os.path.join(geometry_root, "ego_state.csv"),
        "poses": os.path.join(geometry_root, "pose", "poses.csv"),
    }.items():

        count = count_csv_rows(
            path
        )

        if (
            count is not None
            and count != expected_frames
        ):
            errors.append(
                f"{name}: "
                f"expected {expected_frames}, "
                f"found {count}"
            )

    # --------------------------------------------------------
    # Disparity format (first / last frame: uint16 single channel)
    # --------------------------------------------------------

    if "disparity" in geometry_sensor_extensions(geometry_sensor_names) and expected_frames > 0:
        for frame_id in sorted({0, expected_frames - 1}):
            try:
                load_disparity_png(disparity_path(geometry_root, frame_id))
            except (OSError, ValueError) as exc:
                errors.append(f"disparity frame {frame_id:06d}: {exc}")

    # --------------------------------------------------------
    # LiDAR point / channel row alignment
    # --------------------------------------------------------

    if "lidar_channel" in geometry_sensor_extensions(geometry_sensor_names):
        errors.extend(
            check_lidar_channel_dirs(
                os.path.join(geometry_root, "lidar"),
                os.path.join(geometry_root, "lidar_channel"),
                num_channels=lidar_channels,
            )
        )

    # --------------------------------------------------------
    # Unified radar point / sensor-id row alignment
    # --------------------------------------------------------

    if "radar_sensor_id" in geometry_sensor_extensions(geometry_sensor_names):
        errors.extend(
            check_radar_dirs(
                os.path.join(geometry_root, "radar"),
                os.path.join(geometry_root, "radar_sensor_id"),
            )
        )

    return errors


# ============================================================
# Route preparation
# ============================================================

def prepare_route(
    world,
    xml_path,
    route_id,
):

    town, control_points = (
        load_route_from_xml(
            xml_path,
            route_id,
        )
    )

    carla_map = world.get_map()

    control_waypoints = (
        project_control_points(
            carla_map,
            control_points,
        )
    )

    dense_route = (
        build_dense_route(
            carla_map,
            control_waypoints,
            sampling_resolution=(
                ROUTE_SAMPLING_RESOLUTION
            ),
        )
    )

    if len(
        dense_route
    ) < 2:
        raise RuntimeError(
            f"Route {route_id} "
            "produced fewer than 2 "
            "dense waypoints."
        )

    return (
        town,
        control_points,
        dense_route,
    )




# ============================================================
# Runtime logging (observability only; no behaviour)
# ============================================================

def log_world_sensors(world, label):
    """Print every sensor actually alive in the CARLA world (id / type / parent)."""

    sensors = sorted(
        world.get_actors().filter("sensor.*"),
        key=lambda actor: actor.id,
    )

    print(
        f"[Sensors:{label}] {len(sensors)} sensor(s) alive in world"
    )

    for sensor in sensors:
        print(
            f"[Sensors:{label}]   id={sensor.id} type={sensor.type_id} "
            f"parent={sensor.parent.id if sensor.parent is not None else None}"
        )


def log_runtime_weather(world, label):
    """Print the weather the running world reports (world.get_weather())."""

    weather = world.get_weather()

    print(
        f"[Weather:{label}] runtime wind_intensity={weather.wind_intensity} "
        f"cloudiness={weather.cloudiness} precipitation={weather.precipitation} "
        f"fog_density={weather.fog_density} sun_altitude={weather.sun_altitude_angle}"
    )


def configure_traffic_lights(world, cfg):
    """
    Apply cfg.TRAFFIC_LIGHT.{GREEN,YELLOW,RED}_TIME_S to every traffic
    light in the just-loaded town, once. Only each state's duration is
    changed via CARLA's own set_green_time/set_yellow_time/set_red_time --
    group membership, state, and CARLA's own transition scheduling are
    untouched. A light that raises while being configured is counted and
    reported, not silently skipped.
    """

    lights = world.get_actors().filter("traffic.traffic_light")

    configured = 0
    failures = []

    for light in lights:
        try:
            light.set_green_time(cfg.TRAFFIC_LIGHT.GREEN_TIME_S)
            light.set_yellow_time(cfg.TRAFFIC_LIGHT.YELLOW_TIME_S)
            light.set_red_time(cfg.TRAFFIC_LIGHT.RED_TIME_S)
            configured += 1
        except RuntimeError as exc:
            failures.append((light.id, str(exc)))

    print(
        f"[TrafficLight] configured {configured} lights: "
        f"green={cfg.TRAFFIC_LIGHT.GREEN_TIME_S}s "
        f"yellow={cfg.TRAFFIC_LIGHT.YELLOW_TIME_S}s "
        f"red={cfg.TRAFFIC_LIGHT.RED_TIME_S}s"
    )

    if failures:
        print(f"[TrafficLight] failed to configure {len(failures)} lights:")

        for light_id, reason in failures:
            print(f"[TrafficLight]   id={light_id} reason={reason}")

    return {"configured": configured, "failed": len(failures)}


def log_traffic_light_policy(route_controller, cfg):
    """
    One-shot canonical-init log of the vehicle traffic-light driving
    policy. Signal state and light cycling are left to CARLA; this only
    reports whether vehicles use the signal for driving decisions.
    """
    npc_percentage = get_npc_ignore_lights_percentage(cfg)
    npc_mode = "IGNORE" if npc_percentage >= 100.0 else "OBEY"

    # BasicAgent keeps the flag set by ignore_traffic_lights() here; report
    # the agent's actual state rather than the requested policy.
    ego_ignores = getattr(route_controller.agent, "_ignore_traffic_lights", None)

    if ego_ignores is None:
        ego_mode = f"UNKNOWN (policy={route_controller.traffic_light_policy})"
    else:
        ego_mode = "IGNORE" if ego_ignores else "OBEY"

    print(f"[TrafficPolicy] NPC traffic lights: {npc_mode} ({npc_percentage:.0f}%)")
    print(f"[TrafficPolicy] Ego traffic lights: {ego_mode}")
    print(
        f"[TrafficPolicy] Vehicle collision avoidance: unchanged "
        f"(NPC ignore_vehicles={cfg.TRAFFIC.IGNORE_VEHICLES_PERCENTAGE:.0f}%, "
        f"ego ignore_vehicles="
        f"{getattr(route_controller.agent, '_ignore_vehicles', 'n/a')})"
    )


STATIONARY_SPEED_THRESHOLD_MPS = 0.5
STATIONARY_DIAGNOSTIC_FRAMES = (0, 1, 5, 10)


def log_stationary_vehicle_diagnostic(local_frame_id, managed_actors):
    """
    Diagnostic only (CLAUDE.md PART F): at a handful of early recorded
    frames, report how many managed vehicle-like actors are still below
    STATIONARY_SPEED_THRESHOLD_MPS, split into "stopped at a red light"
    (expected/normal) vs. "other" (candidate not-yet-initialized traffic).
    Never destroys or otherwise touches any actor.
    """

    if local_frame_id not in STATIONARY_DIAGNOSTIC_FRAMES:
        return

    total = 0
    moving = 0
    stationary_red_light = 0
    stationary_other = 0

    for managed in managed_actors:
        if managed["category"] not in VEHICLE_LIKE_CATEGORIES:
            continue

        actor = managed["actor"]

        if actor is None or not actor.is_alive:
            continue

        total += 1

        velocity = actor.get_velocity()
        speed = (velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2) ** 0.5

        if speed >= STATIONARY_SPEED_THRESHOLD_MPS:
            moving += 1
            continue

        is_red_light = False

        try:
            if actor.is_at_traffic_light():
                is_red_light = actor.get_traffic_light_state() == carla.TrafficLightState.Red
        except RuntimeError:
            is_red_light = False

        if is_red_light:
            stationary_red_light += 1
        else:
            stationary_other += 1

    stationary = stationary_red_light + stationary_other
    stationary_ratio = (stationary / total) if total else 0.0

    print(
        f"[StationaryDiagnostic] frame={local_frame_id} total={total} "
        f"moving={moving} stationary={stationary} "
        f"(red_light={stationary_red_light} other={stationary_other}) "
        f"stationary_ratio={stationary_ratio:.3f}"
    )


# ============================================================
# DEBUG-ONLY stall diagnostics / mid-route start guards
# ============================================================

PRODUCTION_OUTPUT_ROOT = os.path.join(
    cfg.PROJECT.ROOT,
    "dataset",
)


def check_debug_start_args(args, output_root):
    """
    --debug-start-route-index output must never be mistaken for a
    production route: refuse the default dataset root and multi-route
    runs (the index is specific to one dense route).
    """

    if os.path.normcase(output_root) == os.path.normcase(
        os.path.abspath(PRODUCTION_OUTPUT_ROOT)
    ):
        raise SystemExit(
            "--debug-start-route-index writes a DEBUG (not production) "
            "sequence: pass a separate --output-root, e.g. "
            "D:\\carla_stall_fasttest."
        )

    if (
        not args.towns or len(args.towns) != 1
        or not args.routes or len(args.routes) != 1
    ):
        raise SystemExit(
            "--debug-start-route-index requires exactly one --towns and "
            "one --routes value."
        )

    if args.debug_start_route_index < 0:
        raise SystemExit(
            "--debug-start-route-index must be >= 0."
        )

    bar = "!" * 64
    print(bar)
    print("DEBUG MID-ROUTE START requested -- NOT FOR PRODUCTION DATA")
    print(f"output_root={output_root} (keep separate from the dataset)")
    print(bar)


def log_stall_and_stuck_diagnostics(
    world,
    diag_map,
    ego,
    control,
    route_controller,
    route_status,
    stall_monitor,
    stuck_logger,
    timestamp,
    simulation_tick_idx,
    carla_frame,
    saved_frames,
    arc_length_table,
    spawn_manager,
    world_state_recorder,
):
    """
    Read-only (never applies control, spawns, destroys or reconfigures
    anything). Clocks: stall duration uses the simulation timestamp;
    the controller's own stuck timer is wall-clock and is only reported.
    """

    speed_kmh = route_status.get("speed_kmh", 0.0)
    target_kmh = route_status.get("target_speed_kmh", 0.0)
    red_light = route_status.get("waiting_red_light", False)

    stuck_state = extract_stuck_state(
        route_controller,
        route_controller.stuck_clock_now(),
    )

    if stuck_logger.should_print(timestamp, stuck_state):
        print(
            format_stuck_state(
                stuck_state,
                speed_kmh,
                stuck_logger.elapsed_sim_s(timestamp),
            )
        )

    if not stall_monitor.update(timestamp, speed_kmh, target_kmh, red_light):
        return

    route_index = route_status.get("route_index", 0)

    header = {
        "duration": f"{stall_monitor.duration_s:.1f}s (simulation)",
        "record_frame": max(saved_frames - 1, 0),
        "sim_tick": simulation_tick_idx,
        "carla_frame": carla_frame,
        "route_index": f"{route_index}/{route_status.get('route_length', 1) - 1}",
        "progress": f"{route_status.get('progress', 0.0):.2f}%",
        "ego_s": f"{arc_length_table[route_index]:.1f}m",
    }

    ego_transform = ego.get_transform()
    ego_waypoint = diag_map.get_waypoint(ego_transform.location)

    try:
        at_light = bool(ego.is_at_traffic_light())
        light_state = str(ego.get_traffic_light_state())
    except RuntimeError:
        at_light, light_state = "N/A", "N/A"

    ego_info = {
        "speed": f"{speed_kmh:.3f} km/h",
        "target_speed": f"{target_kmh:.1f} km/h",
        "throttle": round(control.throttle, 3),
        "brake": round(control.brake, 3),
        "steer": round(control.steer, 3),
        "hand_brake": control.hand_brake,
        "road_id": ego_waypoint.road_id if ego_waypoint else "N/A",
        "lane_id": ego_waypoint.lane_id if ego_waypoint else "N/A",
        "is_junction": ego_waypoint.is_junction if ego_waypoint else "N/A",
        "transform": (
            f"x={ego_transform.location.x:.2f} y={ego_transform.location.y:.2f} "
            f"yaw={ego_transform.rotation.yaw:.1f}"
        ),
        "traffic_light_state": light_state,
        "at_traffic_light": at_light,
        "waiting_red_light(controller)": red_light,
        "curve_angle": f"{route_status.get('curve_angle_deg', 0.0):.1f}",
    }

    managed_ids = {
        managed["actor"].id
        for managed in spawn_manager.managed_actors
        if managed["actor"] is not None
    }

    # Every live vehicle in the world (not only managed ones), so an
    # unmanaged leftover blocker is still found.
    vehicles = [
        actor
        for actor in world.get_actors().filter("vehicle.*")
        if actor.id != ego.id
    ]

    chain_infos = [
        (
            hit,
            describe_vehicle(
                actor,
                diag_map,
                logical_id=world_state_recorder.logical_id_for(actor.id),
                managed=actor.id in managed_ids,
            ),
        )
        for actor, hit in forward_vehicle_chain(ego, vehicles)
    ]

    print(
        format_stall_report(
            header,
            ego_info,
            chain_infos,
            stuck_state,
        )
    )


def log_route_watchdog_failure(
    town,
    route_id,
    route_watchdog,
    ego,
    ego_s,
    timestamp,
    simulation_tick_idx,
    saved_frames,
    route_status,
):
    """
    Diagnostic banner for a route no-progress watchdog failure. Uses the
    values already computed this tick; the ego traffic-light state is the
    only extra RPC, issued once on failure.
    """

    try:
        light_state = str(ego.get_traffic_light_state())
    except RuntimeError:
        light_state = "unavailable"

    route_index = route_status.get("route_index")
    route_last_index = route_status.get("route_length", 1) - 1

    print()
    print("=" * 72)
    print("[ROUTE NO-PROGRESS WATCHDOG]")
    print(f"Town: {town}")
    print(f"Route: {route_id}")
    print(f"Record frame: {saved_frames}")
    print(f"Simulation tick: {simulation_tick_idx}")
    print(f"Simulation time: {timestamp:.2f} s")
    print(
        "No meaningful progress for: "
        f"{route_watchdog.no_progress_duration(timestamp):.1f} "
        "simulation seconds"
    )
    print(f"Progress threshold: {route_watchdog.min_progress_m:.1f} m")
    print(f"Anchor ego_s: {route_watchdog.anchor_ego_s:.1f} m")
    print(f"Current ego_s: {ego_s:.1f} m")
    print(f"Delta s: {ego_s - route_watchdog.anchor_ego_s:.2f} m")
    print(f"Route index: {route_index}/{route_last_index}")
    print(f"Progress: {route_status.get('progress', 0.0):.1f}%")
    print(f"Speed: {route_status.get('speed_kmh', 0.0):.2f} km/h")
    print(f"Target speed: {route_status.get('target_speed_kmh', 0.0):.2f} km/h")
    print(f"Red light: {route_status.get('waiting_red_light', False)}")
    print(f"Traffic light state: {light_state}")
    print("=" * 72)


# ============================================================
# Condition / route metadata helpers
# ============================================================

GEOMETRY_REPLAY_VERSION = 1


# background policies that run the static-object detection pipeline
# (detection sensor profile, DetectionSpawnManager surface).
DETECTION_POLICIES = ("detection", DETECTION_FAR_POLICY)


def collection_mode_for(background_policy):
    """geometry/sequence.json "collection_mode" (resume guard key)."""

    if background_policy in DETECTION_POLICIES:
        return background_policy

    return "canonical"


def write_json(path, data):

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
        )


def write_condition_json(
    cond_dir,
    condition,
    source_condition,
    weather,
    num_frames,
    rendered_from,
    replay_validation=None,
    calibration_check=None,
):
    """
    Per-condition metadata: weather parameters (incl. the fixed wind), the
    geometry it was rendered from, frame count and replay validation result.

    rendered_from == "canonical_run": the source condition's RGB, produced by
        the canonical run itself (not a replay).
    rendered_from == "replay": RGB-only replay of the recorded geometry; no
        non-RGB sensor was spawned, replayed or saved.
    """

    is_replay = rendered_from == "replay"

    write_json(
        os.path.join(cond_dir, "condition.json"),
        {
            "condition": condition,
            "weather_parameters": weather_to_dict(weather),
            # Wind is intentionally fixed to zero for every condition so
            # paired conditions vary appearance while preserving geometry.
            "wind_intensity": float(weather.wind_intensity),
            "source_geometry": os.path.join("..", "..", "geometry").replace("\\", "/"),
            "geometry_source_condition": source_condition,
            "geometry_replay_version": GEOMETRY_REPLAY_VERSION,
            "rendered_from": rendered_from,
            "rendered_from_canonical_geometry": True,
            "rgb_only_replay": is_replay,
            "sensors_saved": list(REPLAY_SENSOR_PROFILE),
            "num_frames": num_frames,
            "recording_hz": float(cfg.RECORDING.FPS),
            "replay_validation": replay_validation,
            "calibration_check": calibration_check,
        },
    )


def recorded_collection_mode(geometry_root):
    """geometry/sequence.json "collection_mode" ("canonical" when absent)."""

    with open(os.path.join(geometry_root, "sequence.json"), "r", encoding="utf-8") as file:
        return json.load(file).get("collection_mode", "canonical")


DETECTION_FAR_MOTION_KEY = "detection_far_motion"


def check_detection_far_motion_compat(route_path, motion_enabled):
    """
    detection_far static vs --detection-far-motion: a route directory holds
    one variant only (both share collection_mode "detection_far", which the
    resume plan already guards). Raises on a mismatch with an existing
    geometry/sequence.json; nothing to check when there is none.
    """

    path = os.path.join(geometry_dir(route_path), "sequence.json")

    if not os.path.isfile(path):
        return

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if data.get("collection_mode") != DETECTION_FAR_POLICY:
        return

    existing = bool(data.get(DETECTION_FAR_MOTION_KEY))

    if existing != bool(motion_enabled):
        raise RuntimeError(
            f"Resume blocked: '{path}' is a detection_far "
            f"{'motion' if existing else 'static'} route, this run requests "
            f"{'motion' if motion_enabled else 'static'} -- use a different "
            "--output-root."
        )


def configure_detection_far_refresh(args):
    """
    --detection-far-refresh[-*] -> cfg.DETECTION_FAR_REFRESH. Only valid
    with --background-policy detection_far --detection-far-motion; the
    -min/-max/-settle options are rejected without --detection-far-refresh.
    No flag = cfg untouched (refresh disabled).
    """

    tuning = {
        "MIN_FRAMES": getattr(args, "detection_far_refresh_min_frames", None),
        "MAX_FRAMES": getattr(args, "detection_far_refresh_max_frames", None),
        "SETTLE_TICKS": getattr(args, "detection_far_refresh_settle_ticks", None),
    }

    if not getattr(args, "detection_far_refresh", False):
        if any(value is not None for value in tuning.values()):
            raise SystemExit(
                "--detection-far-refresh-min-frames / -max-frames / "
                "-settle-ticks require --detection-far-refresh."
            )
        return

    if (
        getattr(args, "background_policy", None) != DETECTION_FAR_POLICY
        or not getattr(args, "detection_far_motion", False)
    ):
        raise SystemExit(
            "--detection-far-refresh requires --background-policy "
            "detection_far --detection-far-motion."
        )

    for key, value in tuning.items():
        if value is not None:
            cfg.DETECTION_FAR_REFRESH[key] = int(value)

    refresh = cfg.DETECTION_FAR_REFRESH

    if not 1 <= int(refresh.MIN_FRAMES) <= int(refresh.MAX_FRAMES):
        raise SystemExit(
            "--detection-far-refresh: need 1 <= min-frames <= max-frames "
            f"(got {refresh.MIN_FRAMES}, {refresh.MAX_FRAMES})."
        )
    if int(refresh.SETTLE_TICKS) < 0:
        raise SystemExit("--detection-far-refresh-settle-ticks must be >= 0.")

    refresh.ENABLED = True
    print(
        f"[DetectionFarRefresh] segments={refresh.MIN_FRAMES}-{refresh.MAX_FRAMES} "
        f"saved frames, settle_ticks={refresh.SETTLE_TICKS}"
    )


def check_detection_far_refresh_compat(route_path, refresh_enabled):
    """
    Like check_detection_far_motion_compat(): a detection_far route
    directory recorded with / without --detection-far-refresh cannot be
    resumed by a run requesting the other mode.
    """

    path = os.path.join(geometry_dir(route_path), "sequence.json")

    if not os.path.isfile(path):
        return

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if data.get("collection_mode") != DETECTION_FAR_POLICY:
        return

    existing = bool((data.get(DETECTION_FAR_REFRESH_KEY) or {}).get("refresh_enabled"))

    if existing != bool(refresh_enabled):
        raise RuntimeError(
            f"Resume blocked: '{path}' was recorded "
            f"{'with' if existing else 'without'} --detection-far-refresh, "
            f"this run requests {'refresh' if refresh_enabled else 'no refresh'} "
            "-- use a different --output-root."
        )


def check_detection_far_simple_compat(route_path, simple_enabled):
    """
    Like check_detection_far_motion_compat(): a detection_far route
    directory recorded with / without --detection-far-simple cannot be
    resumed by a run requesting the other variant.
    """

    path = os.path.join(geometry_dir(route_path), "sequence.json")

    if not os.path.isfile(path):
        return

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if data.get("collection_mode") != DETECTION_FAR_POLICY:
        return

    existing = bool(data.get(DETECTION_FAR_SIMPLE_KEY))

    if existing != bool(simple_enabled):
        raise RuntimeError(
            f"Resume blocked: '{path}' was recorded "
            f"{'with' if existing else 'without'} --detection-far-simple, "
            f"this run requests {'simple' if simple_enabled else 'no simple'} "
            "-- use a different --output-root."
        )


def update_sequence_conditions(geometry_root, conditions):
    """Keep geometry/sequence.json's "conditions" equal to what is complete."""

    path = os.path.join(geometry_root, "sequence.json")

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    data["conditions"] = list(conditions)

    write_json(path, data)


# ============================================================
# Stage 1: canonical geometry generation
# ============================================================

def drive_skip_sample(
    collector,
    annotation_writer,
    world,
    ego,
    carla_frame,
    skip_sample_idx,
):
    """
    One --skip-initial-frames sensor sample: consume this tick's
    synchronized packet (keeps the sensor queues drained; its depth feeds
    camera-valid filtering) and compute the annotation the background
    policy reads (counts, last_frame_stats, last_frame_objects) WITHOUT
    writing any dataset file. Returns the annotation counts dict.
    """

    packet = collector.collect_frame(carla_frame)

    return annotation_writer.write_frame(
        skip_sample_idx,
        world,
        ego,
        depth_raw=packet["depth"],
        write=False,
    )


def generate_canonical_geometry(
    world,
    client,
    traffic_manager,
    town,
    route_id,
    dense_route,
    source_condition,
    planned_conditions,
    route_path,
    max_frames,
    truncate_ok=False,
    skip_initial_frames=0,
    no_traffic=False,
    no_pedestrians=False,
    background_policy="canonical",
    debug_start_route_index=None,
    debug_stall_diagnostics=False,
):
    """
    Run the production driving + traffic simulation ONCE for this
    (town, route) under source_condition, recording:

        geometry/   calibration, labels, disparity/flow/semantic/lidar/radar,
                    ego pose/state, actors.json + world_state/ (replay source)
        conditions/<source_condition>/   RGB from this same run
    """

    geometry_root = geometry_dir(route_path)
    source_dir = condition_dir(route_path, source_condition)

    os.makedirs(
        geometry_root,
        exist_ok=True,
    )

    os.makedirs(
        source_dir,
        exist_ok=True,
    )

    ego = None
    rig = None

    collector = None
    metadata = None
    world_state_recorder = None

    traffic_actors = {}
    walkers = []
    walker_controllers = []

    spawn_manager = None

    # Town13 center-median props (None for every other town).
    median_streamer = None
    median_town = median_enabled(cfg, town)

    frame_object_csv_file = None
    frame_object_csv_writer = None

    saved_frames = 0
    truncated = False

    sequence_start = time.time()

    try:

        print()
        print(
            "========================================"
        )
        print(
            "Stage 1   : canonical geometry"
        )
        print(
            f"Town      : {town}"
        )
        print(
            f"Route     : {route_id}"
        )
        print(
            f"Condition : {source_condition}"
        )
        print(
            f"Output    : {route_path}"
        )
        print(
            "========================================"
        )

        # ====================================================
        # Weather
        # ====================================================

        weather = apply_weather(
            world,
            source_condition,
        )

        # ====================================================
        # Ego
        # ====================================================

        # DEBUG-ONLY mid-route start: route arc length of the start index,
        # used to place initial traffic relative to the ego. Production:
        # index 0 / offset 0.0 (the unchanged route-start behaviour).
        debug_route_s_offset = 0.0

        if debug_start_route_index is None:

            ego = spawn_ego_at_route_start(
                world,
                dense_route,
            )

        else:

            validate_debug_start_route_index(
                debug_start_route_index,
                len(dense_route),
            )

            debug_route_s_offset = route_arc_length_at(
                dense_route,
                debug_start_route_index,
            )

            print(
                debug_start_banner(
                    debug_start_route_index,
                    len(dense_route),
                    debug_route_s_offset,
                    dense_route[debug_start_route_index][0],
                )
            )

            ego = spawn_ego_at_route_start(
                world,
                dense_route,
                start_route_index=debug_start_route_index,
            )

        # Allow spawn state to propagate.
        world.tick()

        # ====================================================
        # Controller
        # ====================================================

        route_controller = (
            RouteController(
                vehicle=ego,
                dense_route=dense_route,
                cruise_speed=(
                    CRUISE_SPEED_KMH
                ),
                min_curve_speed=(
                    MIN_CURVE_SPEED_KMH
                ),
                traffic_light_policy=(
                    TRAFFIC_LIGHT_POLICY
                ),
                start_route_index=(
                    debug_start_route_index or 0
                ),
                # Detection collection only: stuck timeout in simulated
                # seconds (wall clock ran ~10x slower than simulation, so
                # 30 s wall fired after ~3 s simulated -- before the
                # blocking-actor recovery could act). Canonical / VO
                # collection keeps the wall-clock default.
                **(
                    {
                        "stuck_clock": lambda: world.get_snapshot().timestamp.elapsed_seconds,
                        "stuck_clock_name": "simulation(snapshot.elapsed_seconds)",
                    }
                    if background_policy == "detection" or background_policy == DETECTION_FAR_POLICY
                    else {}
                ),
            )
        )

        log_traffic_light_policy(route_controller, cfg)

        # ====================================================
        # Gamma-policy initial actor spawn
        # (route-relative, initial spawn only -- see
        # src/simulation/spawn_policy.py)
        # ====================================================

        detection_mode = background_policy in DETECTION_POLICIES

        if detection_mode:
            # Object-detection mode: no Traffic Manager traffic, no walking
            # pedestrians -- DetectionSpawnManager below places static
            # objects only.
            spawn_result = {
                "traffic_actors": {}, "walkers": [], "walker_controllers": [],
                "walker_speeds": [], "requested": {}, "rng": None,
            }
        elif background_policy == "canonical":
            # CLAUDE.md task section 12: the initial scene should be
            # sized around the first frame-object Gamma segment's
            # target, not the old fixed cfg.SPAWN.N_*-sum population.
            # Composition ratio preserved; safe-route spawn + spacing
            # checks below can still legitimately place fewer.
            initial_counts = scale_initial_category_counts(
                cfg, no_traffic=no_traffic, no_pedestrians=no_pedestrians,
            )
            print(
                f"[FrameObjectGamma] initial scene target="
                f"{initial_counts['initial_frame_object_target']} -> "
                f"vehicles={initial_counts['n_vehicles']} "
                f"motorcycles={initial_counts['n_motorcycles']} "
                f"bicycles={initial_counts['n_bicycles']} "
                f"pedestrians={initial_counts['n_pedestrians']}"
            )
            spawn_result = spawn_actors_gamma_policy(
                world,
                ego,
                dense_route,
                traffic_manager,
                cfg,
                n_vehicles=initial_counts["n_vehicles"],
                n_motorcycles=initial_counts["n_motorcycles"],
                n_bicycles=initial_counts["n_bicycles"],
                n_pedestrians=initial_counts["n_pedestrians"],
                route_s_offset=debug_route_s_offset,
            )
        else:
            spawn_result = spawn_actors_gamma_policy(
                world,
                ego,
                dense_route,
                traffic_manager,
                cfg,
                n_vehicles=0 if no_traffic else None,
                n_motorcycles=0 if no_traffic else None,
                n_bicycles=0 if no_traffic else None,
                n_pedestrians=0 if no_pedestrians else None,
                route_s_offset=debug_route_s_offset,
            )

        traffic_actors = spawn_result["traffic_actors"]
        walkers = spawn_result["walkers"]
        walker_controllers = spawn_result["walker_controllers"]
        walker_speeds = spawn_result["walker_speeds"]

        # ====================================================
        # Background traffic maintenance policy
        # (continues the exact same RNG stream the initial spawn
        # used -- see src/simulation/spawn_policy.py /
        # src/simulation/canonical_traffic.py)
        # ====================================================

        category_totals = {
            "vehicle": 0 if no_traffic else cfg.SPAWN.N_VEHICLES,
            "motorcyclist": 0 if no_traffic else cfg.SPAWN.N_MOTORCYCLES,
            "cyclist": 0 if no_traffic else cfg.SPAWN.N_BICYCLES,
            "pedestrian": 0 if no_pedestrians else cfg.SPAWN.N_PEDESTRIANS,
        }

        # detection_far --detection-far-motion: moving far vehicles
        # (DetectionFarMotionManager.step_motion() runs every simulation
        # tick, right before world.tick()). False for every other policy.
        detection_far_motion = (
            background_policy == DETECTION_FAR_POLICY
            and bool(cfg.DETECTION_FAR_MOTION.ENABLED)
        )

        # --detection-far-refresh (motion variant only): the far-vehicle
        # configuration is replaced every 30-50 saved frames. False = the
        # loop below is unchanged.
        detection_far_refresh = (
            detection_far_motion
            and bool(cfg.DETECTION_FAR_REFRESH.ENABLED)
        )

        # --detection-far-simple (implies motion + refresh): the simple
        # far manager. False for every other policy / variant.
        detection_far_simple = (
            detection_far_motion
            and bool(cfg.DETECTION_FAR_SIMPLE.ENABLED)
        )

        if detection_mode:
            spawn_manager = (
                DetectionFarSimpleManager
                if detection_far_simple
                else DetectionFarMotionManager
                if detection_far_motion
                else DetectionFarSpawnManager
                if background_policy == DETECTION_FAR_POLICY
                else DetectionSpawnManager
            )(
                world,
                client,
                ego,
                dense_route,
                cfg,
                output_root=geometry_root,
                route_key=f"{town}/{route_id}",
                vehicle_hazard_checker=lambda actor: route_controller.vehicle_hazard_actor_id(
                    vehicles=[actor], strict=True,
                ) is not None,
                **(
                    {"ego_cruise_speed_kmh": CRUISE_SPEED_KMH}
                    if detection_far_motion
                    else {}
                ),
            )
            if detection_far_refresh:
                # no_candidate spawn failures attributed to a cause
                # (refresh events / settle blocks of the refresh metadata).
                spawn_manager.refresh_diagnostics = True
            spawn_manager.initial_fill(
                route_controller.route_index,
            )
        elif background_policy == "dynamic":
            spawn_manager = DynamicSpawnManager(
                world,
                ego,
                dense_route,
                traffic_manager,
                cfg,
                spawn_result["rng"],
                category_totals=category_totals,
            )
        else:
            spawn_manager = CanonicalBackgroundTraffic(
                world,
                ego,
                dense_route,
                traffic_manager,
                cfg,
                spawn_result["rng"],
                category_totals=category_totals,
            )

        if debug_start_route_index is not None:
            # DEBUG-ONLY: the managers start their ego route hint at 0 and
            # only search forward ROUTE_INDEX_SEARCH_WINDOW indices from
            # it, which cannot reach a mid-route ego. Seed the hint (also
            # copied into every initial actor's hint below) at the start
            # index so ego_s / relative_s are measured from the real ego
            # position.
            spawn_manager.ego_route_index = debug_start_route_index

        spawn_manager.register_initial_actors(spawn_result)

        if not no_pedestrians and walkers:

            # Walks initial pedestrians along their own sidewalk (not
            # start_pedestrians()'s map-wide random destination) so they
            # stay trackable in the route corridor -- see
            # DynamicSpawnManager.start_initial_pedestrians().
            spawn_manager.start_initial_pedestrians()

        # ====================================================
        # Sensor rig
        # ====================================================

        rig = SensorRig(
            world,
            ego,
            cfg,
        ).spawn(
            profile="detection" if detection_mode else "canonical"
        )

        sensor_profile = (
            DETECTION_SENSOR_PROFILE if detection_mode else CANONICAL_SENSOR_PROFILE
        )

        # Recorded in sequence.json "geometry_sensors"; lidar brings its
        # row-aligned lidar_channel modality with it.
        geometry_sensor_names = geometry_modalities_for_sensors([
            name for name in sensor_profile
            if name not in REPLAY_SENSOR_PROFILE
        ])

        print(
            f"[Sensors] "
            f"{len(rig)}"
        )

        if median_town:
            # Town13: the first RGB render tick(s) can take minutes;
            # cfg.CARLA.TIMEOUT is restored after the warmup below.
            client.set_timeout(cfg.MEDIAN.WARMUP_TIMEOUT_S)
            median_streamer = create_median_streamer(
                world, client, dense_route, cfg, town, label=" canonical",
            )
            if median_streamer is not None:
                median_streamer.update(
                    median_streamer.route_s[route_controller.route_index]
                )

        # IMPORTANT:
        # Resolve attached sensor transforms
        # before reading calibration.
        world.tick()

        # ====================================================
        # Calibration
        # ====================================================

        sensor_actors = (
            get_sensor_actors(
                rig
            )
        )

        calibration = (
            save_calibration(
                ego_vehicle=ego,
                sensor_actors=(
                    sensor_actors
                ),
                output_path=os.path.join(
                    geometry_root,
                    "calibration.json",
                ),
                # Records the "disparity" block (fx / baseline / encoding).
                cfg=cfg,
            )
        )

        disparity_info = calibration["disparity"]

        print(
            "[Calibration] "
            f"disparity fx={disparity_info['fx_px']:.4f} px "
            f"baseline={disparity_info['baseline_m']:.4f} m "
            f"fx*B={disparity_info['fx_baseline_px_m']:.4f} "
            f"min valid depth={disparity_info['min_valid_depth_m']:.4f} m "
            f"rectified={disparity_info['rectified']}"
        )

        stereo = (
            calibration
            .get(
                "stereo",
                {},
            )
        )

        print(
            "[Calibration] "
            f"baseline="
            f"{stereo.get('baseline_m', 0.0):.4f} m"
        )

        # ====================================================
        # Collector: shared geometry -> geometry/, RGB -> source
        # condition directory
        # ====================================================

        collector = Collector(
            rig=rig,
            cfg=cfg,
            geometry_root=geometry_root,
            condition_root=source_dir,
            required_sensors=(
                DETECTION_SENSOR_PROFILE if detection_mode else None
            ),
            timeout=(
                COLLECTOR_TIMEOUT
            ),
            # Raises unless the live stereo calibration is rectified.
            disparity=disparity_info,
        )

        # ====================================================
        # Metadata
        # ====================================================

        sequence_extra = {
            "town": town,
            "geometry_source_condition": source_condition,
            "geometry_replay_version": GEOMETRY_REPLAY_VERSION,
            "conditions": list(planned_conditions),
            "truncated": False,
            # Canonical GT is collected once and shared by every weather;
            # replay only re-renders the stereo RGB pair.
            "shared_geometry": True,
            "canonical_source_weather": source_condition,
            "canonical_gt_modalities": geometry_modalities_for_sensors(sensor_profile) + [
                "labels", "pose", "calibration", "world_state",
            ],
            "collection_mode": collection_mode_for(background_policy),
            "sensor_profile": "detection" if detection_mode else "canonical",
            "geometry_sensors": geometry_sensor_names,
            # 3 physical radars -> one unified radar/ + radar_sensor_id/
            # pair (src/data/radar_io.py); ids index radar_sensors.
            "radar_format": RADAR_FORMAT_UNIFIED,
            "radar_sensors": list(RADAR_SENSOR_ORDER),
            "replay_modalities": list(REPLAY_SENSOR_PROFILE),
            "wind_intensity": WEATHER_WIND_INTENSITY,
            "actors": "actors.json",
            "world_state": "world_state/",
            "canonical_spawn_summary": (
                "canonical_spawn_summary.json"
                if background_policy == "canonical" else None
            ),
        }

        if detection_mode:
            sequence_extra["detection_spawn_summary"] = "detection_spawn_summary.json"
            sequence_extra["detection_frame_stats"] = "detection_frame_stats.csv"
            sequence_extra["detection_spawn_log"] = "detection_spawn_log.jsonl"
            sequence_extra["detection_object_policy"] = (
                "per_frame" if cfg.DETECTION.get("PER_FRAME_RANDOMIZATION", False) else "persistent"
            )
            sequence_extra["generation_benchmark"] = "generation_benchmark.json"

            if cfg.DETECTION.get("PER_FRAME_RANDOMIZATION", False):
                sequence_extra["detection_per_frame_settle_ticks"] = int(
                    cfg.DETECTION.get("PER_FRAME_SETTLE_TICKS", 0)
                )

            if background_policy == DETECTION_FAR_POLICY:
                sequence_extra["detection_policy"] = DETECTION_FAR_POLICY
                sequence_extra["detection_far_band_stats"] = "detection_far_band_stats.csv"
                sequence_extra["detection_far_lane_structure"] = "detection_far_lane_structure.json"
                sequence_extra["detection_far_distance_reference"] = (
                    "ego_origin_to_bbox_center_3d (== labels distance_m)"
                )
                sequence_extra["detection_far_bands"] = [
                    list(band) for band in cfg.DETECTION_FAR.DISTANCE_BANDS
                ]

                if detection_far_motion:
                    sequence_extra[DETECTION_FAR_MOTION_KEY] = {
                        "variant": DETECTION_FAR_MOTION_VARIANT,
                        "object_motion": "kinematic_lane_following",
                        "motion_stats": DETECTION_FAR_MOTION_STATS_FILENAME,
                        "ego_cruise_speed_kmh": CRUISE_SPEED_KMH,
                        "maintain_range_m": [
                            cfg.DETECTION_FAR_MOTION.MAINTAIN_MIN_M,
                            cfg.DETECTION_FAR_MOTION.MAINTAIN_MAX_M,
                        ],
                    }

                if detection_far_simple:
                    # The simple manager runs on its own cfg copy: record
                    # its operating range, not the global band targets.
                    sequence_extra["detection_far_bands"] = [
                        list(band) for band in spawn_manager.far.DISTANCE_BANDS
                    ]
                    sequence_extra[DETECTION_FAR_MOTION_KEY]["maintain_range_m"] = [
                        spawn_manager.motion.MAINTAIN_MIN_M,
                        spawn_manager.motion.MAINTAIN_MAX_M,
                    ]
                    sequence_extra[DETECTION_FAR_SIMPLE_KEY] = spawn_manager.simple_metadata()

        if debug_start_route_index is not None:
            sequence_extra["debug_mid_route_start"] = {
                "not_for_production": True,
                "route_index": debug_start_route_index,
                "route_s_m": debug_route_s_offset,
            }

        metadata = MetadataWriter(
            sequence_root=geometry_root,
            map_name=(
                world.get_map().name
            ),
            sequence_id=(
                f"{town}_"
                f"route_{route_id}"
            ),
            cfg=cfg,
            route_id=route_id,
            sequence_extra=sequence_extra,
            spawn_info={
                "background_policy": background_policy,
                "initial_frame_object_target": (
                    initial_counts["initial_frame_object_target"]
                    if background_policy == "canonical" else None
                ),
                "initial_spawn_requested": dict(spawn_result["requested"]),
                "initial_spawn_actual": {
                    **{
                        category: len(actors)
                        for category, actors in traffic_actors.items()
                    },
                    "pedestrian": len(walkers),
                },
                # Dynamic population is not a single count; per-run
                # spawn/despawn statistics live in this sibling file.
                "dynamic_population_summary": (
                    "canonical_spawn_summary.json"
                    if background_policy == "canonical" else None
                ),
            },
        )

        # ====================================================
        # World-state recording (the replay source of truth) +
        # annotation (labels reference the persistent logical ids)
        # ====================================================

        world_state_recorder = WorldStateRecorder(
            geometry_root,
            traffic_light_recorder=TrafficLightRecorder(
                world
            ),
        )

        annotation_writer = (
            AnnotationWriter(
                geometry_root,
                cfg,
                ego=ego,
                left_camera_actor=rig.get_sensor("rgb_left"),
                logical_id_resolver=(
                    world_state_recorder.logical_id_for
                ),
            )
        )

        if detection_mode:
            # Despawn visibility uses the same left-RGB projection as the
            # annotation; spawn-log entries get their world_state logical id.
            spawn_manager.set_camera_projector(annotation_writer.projector)
            spawn_manager.set_logical_id_resolver(
                world_state_recorder.logical_id_for
            )

        if detection_far_motion:
            # Physics-OFF moving vehicles: labels use the commanded
            # kinematic velocity (CARLA reports zero for them).
            annotation_writer.velocity_override = spawn_manager.kinematic_velocity_of

        # ====================================================
        # Frame-Level Gamma Object Count Policy: per-frame
        # target/actual log (canonical policy only -- see
        # src/simulation/canonical_traffic.py FrameObjectGammaSchedule)
        # ====================================================

        if background_policy == "canonical":
            frame_object_csv_file = open(
                os.path.join(geometry_root, "frame_object_counts.csv"),
                "w",
                newline="",
                encoding="utf-8",
            )
            frame_object_csv_writer = csv.writer(frame_object_csv_file)
            frame_object_csv_writer.writerow([
                "frame_id", "target_object_count", "actual_object_count",
                "managed_population", "visible_population", "buffer_population",
                "spawned_this_frame", "pruned_this_frame", "naturally_despawned_this_frame",
                "cumulative_spawned", "cumulative_pruned", "cumulative_natural_despawn",
            ])

        # ====================================================
        # Warmup
        # ====================================================
        # cfg.SPAWN.PRE_RECORD_WARMUP_TICKS (production, tunable
        # independent of replay's own WARMUP_FRAMES below): lets
        # just-spawned background traffic leave its at-rest state before
        # frame_id=0 is recorded. Ego is not driven here (no
        # route_controller.run_step()/apply_control() call), so it stays
        # at its spawn transform. No collector/metadata/world_state/
        # annotation call happens in this loop, so no warm-up frame is
        # ever written to disk; rig.clear_queues() below flushes any
        # sensor data these ticks produced.

        for _ in range(
            cfg.SPAWN.PRE_RECORD_WARMUP_TICKS
        ):
            world.tick()

        if median_town:
            client.set_timeout(cfg.CARLA.TIMEOUT)

        if hasattr(
            rig,
            "clear_queues",
        ):
            rig.clear_queues()

        log_world_sensors(world, f"canonical:{source_condition}")
        log_runtime_weather(world, f"canonical:{source_condition}")

        # ====================================================
        # Main loop
        # ====================================================

        # visible_population/buffer_population only change at
        # spawn_manager.update()'s own cadence (recomputing them every
        # frame would mean re-running route projection for every managed
        # actor every frame) -- these hold their last-known value between
        # updates, same convention as the target/actual columns already
        # did before this task.
        last_visible_population = 0
        last_buffer_population = 0

        # 20 Hz simulation / 10 Hz recording (CLAUDE.md): every world tick
        # below still runs control + Traffic Manager + Gamma maintenance;
        # dataset writes (collector/metadata/world_state/annotation) only
        # happen on every record_stride-th tick. simulation_tick_idx is the
        # 20 Hz tick counter (0-indexed from this loop's first tick, NOT
        # the CARLA server frame and NOT the dataset frame_id);
        # record_frame_id is the contiguous 10 Hz dataset sample id
        # (== saved_frames at the moment it is assigned). --max-frames now
        # bounds saved dataset SAMPLES, not simulation ticks.

        record_stride = record_stride_ticks(cfg)

        assert cfg.SPAWN.UPDATE_INTERVAL_FRAMES % record_stride == 0, (
            "cfg.SPAWN.UPDATE_INTERVAL_FRAMES must stay a multiple of the "
            "record stride: background-traffic maintenance runs on the "
            "20 Hz simulation clock (never slowed down by recording), and "
            "this invariant is what guarantees a fresh camera-valid "
            "annotation count is always available on the ticks it fires."
        )

        # Same invariant for the detection manager's own cadence.
        if detection_mode:
            assert cfg.DETECTION.UPDATE_INTERVAL_TICKS % record_stride == 0, (
                "cfg.DETECTION.UPDATE_INTERVAL_TICKS must stay a multiple "
                "of the record stride."
            )

            # Per-frame randomization re-places every object once per
            # recorded frame: a longer interval would hold a configuration
            # across frames.
            if cfg.DETECTION.get("PER_FRAME_RANDOMIZATION", False):
                assert cfg.DETECTION.UPDATE_INTERVAL_TICKS == record_stride, (
                    "cfg.DETECTION.PER_FRAME_RANDOMIZATION requires "
                    "UPDATE_INTERVAL_TICKS == the record stride."
                )

        max_simulation_ticks = max_frames * record_stride

        # --skip-initial-frames: the first skip_simulation_ticks ticks run
        # the full loop body (control, TM, background policy, annotation
        # compute) but save nothing. A multiple of record_stride, so the
        # record-tick phase and every policy cadence (all keyed on
        # simulation_tick_idx) are unchanged; saved frame 0 is the first
        # record tick after the skip. 0 = previous behavior exactly.
        skip_initial_frames = int(skip_initial_frames or 0)
        if skip_initial_frames < 0:
            raise ValueError("--skip-initial-frames must be >= 0.")
        skip_simulation_ticks = skip_initial_frames * record_stride
        skip_samples_done = 0

        if skip_simulation_ticks > 0:
            pre_skip_tf = ego.get_transform()
            sequence_extra["initial_skip"] = {
                "skip_initial_frames": skip_initial_frames,
                "skip_simulation_ticks": skip_simulation_ticks,
                "record_stride_ticks": int(record_stride),
                "pre_skip_ego": {
                    "x": float(pre_skip_tf.location.x),
                    "y": float(pre_skip_tf.location.y),
                    "z": float(pre_skip_tf.location.z),
                    "yaw": float(pre_skip_tf.rotation.yaw),
                },
                "collection_start": None,
            }
            print(
                f"[Skip] driving {skip_initial_frames} samples "
                f"({skip_simulation_ticks} ticks) without saving; "
                f"ego=({pre_skip_tf.location.x:.2f}, "
                f"{pre_skip_tf.location.y:.2f})"
            )

        # Loop budget = skip ticks + saved-sample ticks (--max-frames
        # still counts saved samples only).
        max_simulation_ticks += skip_simulation_ticks

        # --detection-far-refresh: segment lengths are drawn now (seeded,
        # keyed on SAVED frames -> the skip never consumes a period); every
        # planned refresh adds its hidden settle ticks to the loop budget,
        # so the saved-frame count is still exactly max_frames.
        refresh_schedule = None

        if detection_far_refresh:
            refresh_schedule = DetectionFarRefreshSchedule(
                cfg.DETECTION_FAR_REFRESH,
                max_frames=max_frames,
                record_stride=record_stride,
                seed=cfg.SPAWN.SEED,
                route_key=f"{town}/{route_id}",
            )
            max_simulation_ticks += refresh_schedule.extra_simulation_ticks
            sequence_extra[DETECTION_FAR_REFRESH_KEY] = refresh_schedule.metadata()
            print(
                f"[DetectionFarRefresh] planned segments="
                f"{refresh_schedule.planned_lengths} "
                f"({refresh_schedule.planned_refresh_count} refreshes, "
                f"settle {refresh_schedule.settle_ticks} ticks each)"
            )

        # DEBUG-ONLY read-only stall / stuck diagnostics (simulation clock).
        stall_diag_enabled = (
            debug_stall_diagnostics
            or debug_start_route_index is not None
        )

        if stall_diag_enabled:
            stall_monitor = StallMonitor()
            stuck_logger = StuckStateLogger()
            diag_map = world.get_map()
            diag_arc_length = build_route_arc_length_table(dense_route)

        # Route-level no-progress watchdog (production safety guard,
        # independent of the controller's stuck detector). ego_s is the
        # controller's dense-route index mapped to arc length; the clock
        # is the CARLA snapshot simulation time. Anchored on the first
        # tick below, i.e. after the (possibly debug mid-route) spawn.
        route_watchdog = None

        if cfg.ROUTE_WATCHDOG.ENABLED:
            route_watchdog = RouteProgressWatchdog(
                timeout_s=cfg.ROUTE_WATCHDOG.NO_PROGRESS_TIMEOUT_S,
                min_progress_m=cfg.ROUTE_WATCHDOG.MIN_PROGRESS_M,
            )
            watchdog_arc_length = build_route_arc_length_table(dense_route)

        # Hidden render-settle ticks after each per-frame reconfigure
        # (src/simulation/detection_settle.py). Their simulated seconds are
        # subtracted from every recorded timestamp so the logical 10 Hz
        # sample clock is unchanged; 0 = previous behavior.
        detection_settle_ticks = (
            validate_settle_ticks(cfg.DETECTION.get("PER_FRAME_SETTLE_TICKS", 0), record_stride)
            if detection_mode and cfg.DETECTION.get("PER_FRAME_RANDOMIZATION", False)
            else 0
        )
        settle_time_offset_s = 0.0
        settle_tick_total = 0

        bench = GenerationBenchmark()
        bench.start_loop()

        for simulation_tick_idx in range(
            max_simulation_ticks
        ):

            in_skip = simulation_tick_idx < skip_simulation_ticks

            # --detection-far-refresh hidden settle tick (driven like a skip
            # tick, nothing saved). Always False without the flag.
            in_settle = (
                refresh_schedule is not None
                and refresh_schedule.in_settle(simulation_tick_idx)
            )

            bench_t = time.perf_counter()

            # ------------------------------------------------
            # Vehicle control (every simulation tick -- 20 Hz, never
            # gated on recording)
            # ------------------------------------------------

            control = (
                route_controller
                .run_step()
            )

            ego.apply_control(
                control
            )

            bench_now = time.perf_counter()
            bench.add("control", bench_now - bench_t)
            bench_t = bench_now

            # detection_far --detection-far-motion: far vehicles advance
            # one tick along their lane (one batched ApplyTransform that
            # lands with the world.tick() below, so this tick's sensors,
            # world_state and labels all see the same poses). Every
            # simulation tick, skip ticks included.
            if detection_far_motion:
                spawn_manager.step_motion(
                    simulation_tick_idx,
                    route_controller.route_index,
                )
                bench_now = time.perf_counter()
                bench.add("object_motion", bench_now - bench_t)
                bench_t = bench_now

            # ------------------------------------------------
            # Simulation
            # ------------------------------------------------

            carla_frame = (
                world.tick()
            )

            bench.add("world_tick", time.perf_counter() - bench_t)

            snapshot = (
                world.get_snapshot()
            )

            if (
                snapshot.frame
                != carla_frame
            ):
                raise RuntimeError(
                    "Snapshot mismatch: "
                    f"tick={carla_frame}, "
                    f"snapshot="
                    f"{snapshot.frame}"
                )

            timestamp = (
                snapshot
                .timestamp
                .elapsed_seconds
            ) - settle_time_offset_s

            # Town13 median props: keep only the window around ego_s.
            if median_streamer is not None:
                median_streamer.maybe_update(
                    simulation_tick_idx + 1,
                    median_streamer.route_s[route_controller.route_index],
                )

            # ------------------------------------------------
            # Controller / route status (every simulation tick: ego can
            # complete or get stuck between two recorded samples)
            # ------------------------------------------------

            route_status = (
                route_controller
                .get_status()
            )

            record_tick = is_record_tick(
                simulation_tick_idx, record_stride,
            )

            # --skip-initial-frames: a sensor-sample tick inside the skip
            # is driven like any other but is not a record tick, so every
            # `if record_tick:` dataset write below stays off.
            sample_tick = record_tick
            record_tick = record_tick and not in_skip and not in_settle

            # Pedestrian spawn-settling guard: walkers spawned by the last
            # spawn_manager.update() (which runs right after a record tick)
            # get one non-capturing tick to prove they are grounded; one
            # still falling is destroyed here before any sensor sees it.
            if background_policy == "canonical" and spawn_manager is not None:
                spawn_manager.check_new_pedestrians_settled(
                    can_discard=not record_tick,
                )

            if stall_diag_enabled:
                log_stall_and_stuck_diagnostics(
                    world=world,
                    diag_map=diag_map,
                    ego=ego,
                    control=control,
                    route_controller=route_controller,
                    route_status=route_status,
                    stall_monitor=stall_monitor,
                    stuck_logger=stuck_logger,
                    timestamp=timestamp,
                    simulation_tick_idx=simulation_tick_idx,
                    carla_frame=carla_frame,
                    saved_frames=saved_frames,
                    arc_length_table=diag_arc_length,
                    spawn_manager=spawn_manager,
                    world_state_recorder=world_state_recorder,
                )

            record_frame_id = None
            annotation_counts = None

            if sample_tick and in_skip:

                annotation_counts = drive_skip_sample(
                    collector, annotation_writer, world, ego,
                    carla_frame, skip_samples_done,
                )
                skip_samples_done += 1

            if in_settle:
                # Refresh settle: same as a skip sample -- the sensor packet
                # of this CARLA frame is consumed (queues never carry a
                # pre-boundary frame into the next segment) and the
                # annotation feeds the policy update, nothing is written.
                if sample_tick:
                    annotation_counts = drive_skip_sample(
                        collector, annotation_writer, world, ego,
                        carla_frame, saved_frames,
                    )
                    refresh_schedule.note_hidden_sample(
                        simulation_tick_idx, carla_frame,
                    )
                refresh_schedule.note_hidden_tick(simulation_tick_idx)

            if record_tick:

                record_frame_id = saved_frames

                if record_frame_id == 0 and skip_simulation_ticks > 0:
                    start_tf = ego.get_transform()
                    pre = sequence_extra["initial_skip"]["pre_skip_ego"]
                    sequence_extra["initial_skip"]["collection_start"] = {
                        "simulation_tick_idx": int(simulation_tick_idx),
                        "carla_frame": int(carla_frame),
                        "timestamp": float(timestamp),
                        "route_index": int(route_status.get("route_index", 0)),
                        "progress": float(route_status.get("progress", 0.0)),
                        "ego": {
                            "x": float(start_tf.location.x),
                            "y": float(start_tf.location.y),
                            "z": float(start_tf.location.z),
                            "yaw": float(start_tf.rotation.yaw),
                        },
                        "displacement_from_pre_skip_m": float(math.hypot(
                            start_tf.location.x - pre["x"],
                            start_tf.location.y - pre["y"],
                        )),
                        "skip_samples_driven": int(skip_samples_done),
                    }
                    print(
                        f"[Skip] done: {skip_samples_done} samples skipped; "
                        f"frame 000000 = CARLA {carla_frame}, "
                        f"route_index={route_status.get('route_index')}, "
                        f"ego=({start_tf.location.x:.2f}, "
                        f"{start_tf.location.y:.2f}), moved "
                        f"{sequence_extra['initial_skip']['collection_start']['displacement_from_pre_skip_m']:.2f} m"
                    )

                if refresh_schedule is not None:
                    # Segment bookkeeping + boundary check: the first frame
                    # after a refresh must be exactly refresh CARLA frame +
                    # stride + settle ticks (raises otherwise).
                    refresh_schedule.on_record(
                        record_frame_id,
                        simulation_tick_idx,
                        carla_frame,
                        timestamp,
                        ego.get_transform(),
                        managed_positions={
                            int(m["actor_id"]): (
                                float(m["transform"].location.x),
                                float(m["transform"].location.y),
                            )
                            for m in spawn_manager.managed_actors
                        },
                    )

                bench_t = time.perf_counter()

                # --------------------------------------------
                # Sensor packet (only the sensors that actually emit on
                # this tick -- cfg.RECORDING.SAMPLE_INTERVAL_SECONDS
                # sensor_tick, see src/sensors/*)
                # --------------------------------------------

                packet = (
                    collector.collect_frame(
                        carla_frame
                    )
                )

                collector.save_frame(
                    record_frame_id,
                    packet,
                )

                bench_now = time.perf_counter()
                bench.add("sensor_capture", bench_now - bench_t)
                bench_t = bench_now

                # --------------------------------------------
                # Metadata
                # --------------------------------------------

                metadata.write_frame(
                    frame_id=(
                        record_frame_id
                    ),
                    carla_frame=(
                        carla_frame
                    ),
                    timestamp=(
                        timestamp
                    ),
                    ego=ego,
                    route_status=(
                        route_status
                    ),
                )

                # --------------------------------------------
                # World state (exact scene of THIS recorded sample,
                # recorded before the spawn manager below mutates the
                # actor set and before annotation so labels can
                # reference logical ids)
                # --------------------------------------------

                world_state_recorder.record_frame(
                    record_frame_id,
                    carla_frame,
                    timestamp,
                    snapshot,
                    ego,
                    spawn_manager.managed_actors,
                )

                bench_now = time.perf_counter()
                bench.add("metadata_world_state", bench_now - bench_t)
                bench_t = bench_now

                # --------------------------------------------
                # Annotation
                # --------------------------------------------

                annotation_counts = (
                    annotation_writer
                    .write_frame(
                        record_frame_id,
                        world,
                        ego,
                        depth_raw=packet["depth"],
                    )
                )

                bench.add("annotation", time.perf_counter() - bench_t)

                if refresh_schedule is not None:
                    # Per-segment camera-valid counts (empty-segment check)
                    # and the first frame after each refresh.
                    refresh_schedule.note_saved_frame_objects(
                        record_frame_id,
                        count_refresh_camera_valid(
                            annotation_writer.last_frame_objects,
                        ),
                    )

                if detection_far_simple:
                    # Per saved frame: camera-valid / stat-band / unique
                    # object counts and vehicle lifetimes (read-only).
                    spawn_manager.note_saved_frame(
                        record_frame_id,
                        annotation_writer.last_frame_objects,
                    )

                saved_frames += 1

                # --------------------------------------------
                # Diagnostic only (CLAUDE.md PART F): initial stationary
                # traffic ratio at a few early recorded samples.
                # Read-only, never spawns/despawns/destroys anything.
                # --------------------------------------------

                log_stationary_vehicle_diagnostic(
                    record_frame_id, spawn_manager.managed_actors,
                )

            # ------------------------------------------------
            # Phase 2: dynamic density maintenance
            #
            # Runs on simulation_tick_idx's own 20 Hz cadence
            # (cfg.SPAWN.UPDATE_INTERVAL_FRAMES simulation ticks) --
            # NEVER slowed down by the recording stride (CLAUDE.md
            # section 12). The assert above guarantees every tick this
            # fires on is also a record tick, so a fresh camera-valid
            # annotation count is always available here.
            #
            # Runs after this tick's sensors/annotation are already
            # captured and saved (when it is a record tick), so any actor
            # spawned/despawned here only takes effect starting from the
            # *next* world.tick() -- it never disturbs the sample just
            # collected.
            # ------------------------------------------------

            spawned_this_frame = 0
            pruned_this_frame = 0
            naturally_despawned_this_frame = 0

            if (
                spawn_manager is not None
                and (
                    simulation_tick_idx % cfg.DETECTION.UPDATE_INTERVAL_TICKS == 0
                    if detection_mode
                    else simulation_tick_idx % cfg.SPAWN.UPDATE_INTERVAL_FRAMES == 0
                )
            ):
                current_object_count = (
                    get_annotation_candidate_count(annotation_counts)
                    if annotation_counts is not None
                    else None
                )

                bench_t = time.perf_counter()

                if detection_mode:
                    # Safety net: a detection-managed static vehicle that
                    # has held the ego without route progress for
                    # cfg.DETECTION.BLOCKING_ACTOR_RECOVERY_NO_PROGRESS_S
                    # simulated seconds is removed (the frame just recorded
                    # still contains it; it is gone from the next tick on).
                    if spawn_manager.blocking_recovery_due(
                        route_status.get("route_index", 0), timestamp,
                    ):
                        spawn_manager.recover_blocking_actor(
                            simulation_tick_idx,
                            route_status.get("route_index", 0),
                            timestamp,
                            hazard_actor_id=route_controller.vehicle_hazard_actor_id(),
                        )

                    frame_stats = annotation_writer.last_frame_stats or {}
                    detection_snapshot = spawn_manager.update(
                        simulation_tick_idx,
                        route_status.get("route_index", 0),
                        visible_valid_count=current_object_count or 0,
                        rejected_annotation_count=frame_stats.get("rejected", 0),
                        next_frame_index=saved_frames,
                        **(
                            {"frame_annotations": annotation_writer.last_frame_objects}
                            if background_policy == DETECTION_FAR_POLICY
                            else {}
                        ),
                    )
                    spawned_this_frame = detection_snapshot["spawned"]
                    bench.add("object_update", time.perf_counter() - bench_t)

                    if refresh_schedule is not None:
                        refresh_schedule.note_policy_update(
                            simulation_tick_idx, detection_snapshot,
                        )

                    if detection_settle_ticks > 0:
                        settle = run_settle_ticks(
                            world, ego, detection_settle_ticks,
                            cfg.SIMULATION.FIXED_DELTA_SECONDS,
                        )
                        settle_time_offset_s += settle["sim_seconds"]
                        settle_tick_total += settle["ticks"]
                        annotation_writer.timestamp_offset_s = settle_time_offset_s
                        bench.add("settle_ticks", settle["wall_seconds"])

                    if record_tick:
                        spawn_manager.write_frame_stats(
                            record_frame_id, carla_frame, detection_snapshot,
                        )
                elif background_policy == "canonical":
                    update_snapshot = spawn_manager.update(
                        simulation_tick_idx,
                        current_object_count=current_object_count,
                    )
                    spawned_this_frame = update_snapshot["spawned"]
                    pruned_this_frame = update_snapshot.get("pruned_this_update", 0)
                    naturally_despawned_this_frame = update_snapshot["despawned"]
                    last_visible_population = update_snapshot["visible_population"]
                    last_buffer_population = update_snapshot["buffer_population"]
                else:
                    spawn_manager.update(
                        simulation_tick_idx
                    )

            # ------------------------------------------------
            # --detection-far-refresh: this saved frame closed a segment
            # (not the last one) -> replace the far-vehicle configuration
            # now, after this sample's capture / world_state / labels /
            # policy update, and hide the next settle ticks. The rig is not
            # touched (no sensor respawn).
            # ------------------------------------------------

            if (
                refresh_schedule is not None
                and record_tick
                and refresh_schedule.refresh_due(record_frame_id)
                and not route_status.get("completed", False)
            ):
                # Transactional: the previous vehicles are only destroyed
                # once a validated new configuration is committed
                # (refresh_status success / partial; skipped / failed keep
                # the previous configuration untouched).
                refresh_result = spawn_manager.refresh_configuration(
                    simulation_tick_idx,
                    route_status.get("route_index", 0),
                    blueprint_redraws=cfg.DETECTION_FAR_REFRESH.BLUEPRINT_REDRAWS,
                    position_avoid_m=cfg.DETECTION_FAR_REFRESH.POSITION_AVOID_M,
                    frame_annotations=annotation_writer.last_frame_objects,
                    min_camera_valid=cfg.DETECTION_FAR_REFRESH.MIN_CAMERA_VALID,
                    preserve_count=cfg.DETECTION_FAR_REFRESH.PRESERVE_COUNT,
                    min_keep_ratio=cfg.DETECTION_FAR_REFRESH.MIN_KEEP_RATIO,
                    relax_avoidance=cfg.DETECTION_FAR_REFRESH.RELAX_AVOIDANCE,
                )
                refresh_schedule.begin(
                    record_frame_id,
                    simulation_tick_idx,
                    carla_frame,
                    timestamp,
                    ego.get_transform(),
                    refresh_result,
                )

            # ------------------------------------------------
            # Frame-Level Gamma Object Count Policy: per-record-sample
            # target/actual/population/spawn-prune-despawn log. Only
            # written on record ticks (current_object_count/
            # annotation_counts are only fresh then); this diagnostic
            # file is not a dataset modality, so sampling it at 10 Hz
            # instead of 20 Hz changes nothing CLAUDE.md tracks.
            # ------------------------------------------------

            if record_tick and frame_object_csv_writer is not None:
                frame_object_csv_writer.writerow([
                    record_frame_id,
                    spawn_manager.frame_object_schedule.target_for_frame(simulation_tick_idx),
                    get_annotation_candidate_count(annotation_counts),
                    len(spawn_manager.managed_actors),
                    last_visible_population,
                    last_buffer_population,
                    spawned_this_frame,
                    pruned_this_frame,
                    naturally_despawned_this_frame,
                    spawn_manager.total_spawned,
                    spawn_manager.total_density_pruned,
                    spawn_manager.total_despawned,
                ])

            # ------------------------------------------------
            # Periodic flush
            # ------------------------------------------------

            if (
                record_tick
                and saved_frames
                % FLUSH_INTERVAL
                == 0
            ):
                collector.flush()
                metadata.flush()
                world_state_recorder.flush()

                if frame_object_csv_file is not None:
                    frame_object_csv_file.flush()

                if detection_mode:
                    spawn_manager.flush()

            # ------------------------------------------------
            # Status
            # ------------------------------------------------

            if record_tick and (
                record_frame_id == 0
                or saved_frames % 100 == 0
            ):

                print(
                    f"[{saved_frames:06d}] "
                    f"CARLA={carla_frame} "
                    f"route="
                    f"{route_status.get('route_index')}"
                    f"/"
                    f"{route_status.get('route_length', 1)-1} "
                    f"progress="
                    f"{route_status.get('progress', 0.0):.1f}% "
                    f"speed="
                    f"{route_status.get('speed_kmh', 0.0):.1f} "
                    f"target="
                    f"{route_status.get('target_speed_kmh', 0.0):.1f} "
                    f"curve="
                    f"{route_status.get('curve_angle_deg', 0.0):.1f} "
                    f"red="
                    f"{route_status.get('waiting_red_light', False)} "
                    f"V="
                    f"{annotation_counts.get('vehicle', 0)} "
                    f"P="
                    f"{annotation_counts.get('pedestrian', 0)}"
                )

            # ------------------------------------------------
            # Completed
            # ------------------------------------------------

            if route_status.get(
                "completed",
                False,
            ):

                if in_skip:
                    raise RuntimeError(
                        f"Route {route_id} completed during "
                        f"--skip-initial-frames {skip_initial_frames} "
                        f"(after {skip_samples_done} skipped samples); "
                        "nothing would be saved."
                    )

                print(
                    f"[Complete] "
                    f"Route {route_id} "
                    f"at frame "
                    f"{saved_frames}"
                )

                break

            # ------------------------------------------------
            # Stuck
            # ------------------------------------------------

            if route_status.get(
                "stuck",
                False,
            ):

                raise RuntimeError(
                    "Vehicle stuck: "
                    f"route={route_id}, "
                    f"condition={source_condition}, "
                    f"progress="
                    f"{route_status.get('progress', 0.0):.2f}%, "
                    f"index="
                    f"{route_status.get('route_index')}"
                )

            # ------------------------------------------------
            # Route no-progress watchdog
            # ------------------------------------------------

            if route_watchdog is not None:

                watchdog_route_index = route_status.get("route_index", 0)
                watchdog_ego_s = watchdog_arc_length[watchdog_route_index]

                if route_watchdog.update(watchdog_ego_s, timestamp):

                    log_route_watchdog_failure(
                        town=town,
                        route_id=route_id,
                        route_watchdog=route_watchdog,
                        ego=ego,
                        ego_s=watchdog_ego_s,
                        timestamp=timestamp,
                        simulation_tick_idx=simulation_tick_idx,
                        saved_frames=saved_frames,
                        route_status=route_status,
                    )

                    raise RouteNoProgressError(
                        "Route no-progress watchdog: "
                        f"route={route_id}, "
                        f"condition={source_condition}, "
                        f"no progress >= "
                        f"{route_watchdog.min_progress_m:g} m for "
                        f"{route_watchdog.no_progress_duration(timestamp):.1f} "
                        f"simulation sec, "
                        f"ego_s={watchdog_ego_s:.1f}m, "
                        f"index={watchdog_route_index}"
                    )

        else:

            if not truncate_ok:
                raise RuntimeError(
                    f"Maximum sample count "
                    f"{max_frames} reached "
                    "before route completion."
                )

            truncated = True
            sequence_extra["truncated"] = True

            print(
                f"[Truncated] --truncate-ok: stopping at "
                f"{saved_frames} frames (route not completed)."
            )

        bench.stop_loop()

        # ====================================================
        # Finalize
        # ====================================================

        collector.flush()

        world_state_recorder.finalize()

        if refresh_schedule is not None:
            sequence_extra[DETECTION_FAR_REFRESH_KEY] = refresh_schedule.metadata()
            refresh_schedule.write_events(geometry_root)

        metadata.finalize()
        metadata = None

        collector.close()
        collector = None

        # ====================================================
        # Validation
        # ====================================================

        errors = validate_geometry(
            geometry_root,
            source_dir,
            saved_frames,
            geometry_sensor_names=geometry_sensor_names,
            lidar_channels=cfg.SENSOR.LIDAR.CHANNELS,
        )

        elapsed = (
            time.time()
            - sequence_start
        )

        if errors:

            print(
                "[Validation] FAIL"
            )

            for error in errors:
                print(
                    f"    {error}"
                )

            raise RuntimeError(
                "Canonical geometry validation failed."
            )

        print(
            "[Validation] PASS"
        )

        print(
            f"[Geometry] "
            f"{saved_frames} frames, "
            f"{elapsed:.1f} sec"
        )

        if detection_mode:
            bench_report = bench.report(
                saved_frames,
                total_elapsed_s=elapsed,
                extra={
                    "object_policy": sequence_extra["detection_object_policy"],
                    "per_frame_settle_ticks": detection_settle_ticks,
                    "settle_tick_total": settle_tick_total,
                    "settle_sim_seconds_total": settle_time_offset_s,
                    "detection_manager_timing_s": {
                        key: float(value) for key, value in spawn_manager.timing.items()
                    },
                },
            )
            print(format_report(bench_report, label=sequence_extra["detection_object_policy"]))

            with open(
                os.path.join(geometry_root, "generation_benchmark.json"),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(bench_report, f, indent=2)

        # The source condition's RGB came from this very run, so its
        # frames correspond to geometry by construction.
        write_condition_json(
            source_dir,
            source_condition,
            source_condition,
            weather,
            saved_frames,
            rendered_from="canonical_run",
        )

        complete_info = {"num_frames": saved_frames, "truncated": truncated}

        if debug_start_route_index is not None:
            complete_info["debug_mid_route_start"] = True
            complete_info["not_for_production"] = True

            with open(
                os.path.join(route_path, "DEBUG_NOT_FOR_PRODUCTION.txt"),
                "w",
                encoding="utf-8",
            ) as f:
                f.write(
                    "DEBUG MID-ROUTE START -- NOT FOR PRODUCTION DATA\n"
                    f"route_index={debug_start_route_index}\n"
                    f"route_s={debug_route_s_offset:.1f}\n"
                )

        mark_complete(
            geometry_root,
            complete_info,
        )

        mark_complete(
            source_dir,
            {"num_frames": saved_frames, "rendered_from": "canonical_run"},
        )

        return {
            "status": "completed",
            "frames": saved_frames,
            "elapsed": elapsed,
            "root": route_path,
        }

    # ========================================================
    # Cleanup
    # ========================================================

    finally:

        if metadata is not None:

            try:
                metadata.close()
            except Exception as exc:
                print(
                    "[Cleanup] "
                    f"metadata: {exc}"
                )

        if world_state_recorder is not None:

            try:
                world_state_recorder.finalize()
            except Exception as exc:
                print(
                    "[Cleanup] "
                    f"world_state: {exc}"
                )

        if collector is not None:

            try:
                collector.close()
            except Exception as exc:
                print(
                    "[Cleanup] "
                    f"collector: {exc}"
                )

        if rig is not None:

            try:
                rig.destroy()
            except Exception as exc:
                print(
                    "[Cleanup] "
                    f"rig: {exc}"
                )

        if frame_object_csv_file is not None:

            try:
                frame_object_csv_file.close()
            except Exception as exc:
                print(
                    "[Cleanup] "
                    f"frame_object_csv: {exc}"
                )

        # Frame-Level Gamma Object Count Policy: spawn/despawn summary
        # (CLAUDE.md task section 18) -- written here (not the
        # try-block's normal "Finalize" section) because a capped
        # validation run can legitimately raise "Maximum frame count
        # reached before route completion" without ever reaching that
        # section; finally always runs regardless.
        if spawn_manager is not None and hasattr(spawn_manager, "frame_object_schedule"):

            try:
                summary = {
                    "total_spawned": spawn_manager.total_spawned,
                    "total_despawned": spawn_manager.total_despawned,
                    "total_despawned_behind": spawn_manager.total_despawned_behind,
                    "total_despawned_forward_cleanup": spawn_manager.total_despawned_forward_cleanup,
                    "total_projection_failure_despawns": spawn_manager.total_projection_failure_despawns,
                    "total_same_lane_spawn_rejections": spawn_manager.total_same_lane_spawn_rejections,
                    "total_stop_control_spawn_rejections": spawn_manager.total_stop_control_spawn_rejections,
                    "spawned_inside_visible_roi": spawn_manager.total_spawned_inside_visible_roi,
                    "spawned_inside_buffer": spawn_manager.total_spawned_inside_buffer,
                    "unsettled_pedestrian_discards": spawn_manager.total_unsettled_pedestrian_discards,
                    "unsettled_pedestrians_recorded": spawn_manager.total_unsettled_pedestrians_recorded,
                    "max_new_actors_in_single_update": max(
                        (h["spawned"] for h in spawn_manager.history), default=0,
                    ),
                    "frame_object_max_new_per_update_cfg": cfg.SPAWN.FRAME_OBJECT_MAX_NEW_PER_UPDATE,
                    # Controller-fix task: symmetric downward-control stats.
                    "total_density_pruned": spawn_manager.total_density_pruned,
                    "pruned_inside_visible_roi": spawn_manager.total_pruned_inside_visible_roi,
                    "max_pruned_in_single_update": max(
                        (h.get("pruned_this_update", 0) for h in spawn_manager.history), default=0,
                    ),
                    "frame_object_max_prune_per_update_cfg": cfg.SPAWN.FRAME_OBJECT_MAX_PRUNE_PER_UPDATE,
                    "frame_object_target_interval_min_cfg": cfg.SPAWN.FRAME_OBJECT_TARGET_INTERVAL_MIN,
                    "frame_object_target_interval_max_cfg": cfg.SPAWN.FRAME_OBJECT_TARGET_INTERVAL_MAX,
                    "final_managed_population": len(spawn_manager.managed_actors),
                    "updates": spawn_manager.update_index,
                }

                write_json(
                    os.path.join(geometry_root, "canonical_spawn_summary.json"),
                    summary,
                )
            except Exception as exc:
                print(
                    "[Cleanup] "
                    f"canonical_spawn_summary: {exc}"
                )

        # Detection mode: spawn log flush + detection_spawn_summary.json
        # (finally, so a truncated / failed run still leaves its stats).
        if spawn_manager is not None and hasattr(spawn_manager, "close_outputs"):

            try:
                spawn_manager.close_outputs()
            except Exception as exc:
                print(
                    "[Cleanup] "
                    f"detection_spawn_summary: {exc}"
                )

        # spawn_manager.managed_actors is the authoritative superset of
        # every actor still alive at this point -- the initial Gamma
        # spawn plus everything Phase 2 replenishment added since (some
        # of the original walkers/traffic_actors may already be gone,
        # despawned by spawn_manager.update() during the run). Destroy
        # through it instead of the original lists to avoid stale
        # references and redundant destroy calls.
        if spawn_manager is not None:

            try:
                spawn_manager.destroy_all()
            except Exception as exc:
                print(
                    "[Cleanup] "
                    f"spawn_manager: {exc}"
                )

        else:

            try:
                destroy_pedestrians(
                    walkers,
                    walker_controllers,
                )
            except Exception as exc:
                print(
                    "[Cleanup] "
                    f"pedestrians: {exc}"
                )

            try:
                destroy_traffic_vehicles(
                    traffic_actors
                )
            except Exception as exc:
                print(
                    "[Cleanup] "
                    f"traffic: {exc}"
                )

        if ego is not None:

            try:
                destroy_vehicle(
                    ego
                )
            except Exception as exc:
                print(
                    "[Cleanup] "
                    f"ego: {exc}"
                )

        if median_town:
            cleanup_median_streamer(median_streamer, label=" canonical")
            try:
                client.set_timeout(cfg.CARLA.TIMEOUT)
            except Exception:
                pass

        # Important:
        # process destroy requests before starting
        # the next sequence.
        try:
            world.tick()
        except RuntimeError:
            pass


# ============================================================
# Stage 2: deterministic weather replay
# ============================================================

def replay_condition(
    world,
    client,
    reader,
    canonical_calibration,
    condition,
    source_condition,
    route_path,
    position_tolerance_m=DEFAULT_POSITION_TOLERANCE_M,
    rotation_tolerance_deg=DEFAULT_ROTATION_TOLERANCE_DEG,
    town=None,
    dense_route=None,
    street_light_policy=STREET_LIGHT_POLICY_EXPLICIT,
    debug_replay_frames=False,
):
    """
    Render one weather condition's stereo RGB by replaying the recorded
    canonical world state. No driving/traffic simulation runs here: every
    frame the ego and every actor are placed at their recorded transforms
    (apply_batch_sync, physics off), then only rgb_left / rgb_right are
    captured and saved.

    Nothing else is replayed or written: depth / semantic / optical flow /
    LiDAR / radar / labels / pose / calibration are canonical-only GT and are
    not spawned, captured or saved here. Replay validation is limited to
    geometry/transform correspondence, RGB presence and calibration
    reference equality.
    """

    if condition == source_condition:
        raise ValueError(
            f"'{condition}' is the canonical source condition; its RGB comes "
            f"from the canonical run and must not be replayed."
        )

    cond_dir = condition_dir(route_path, condition)

    num_frames = len(reader)

    # Before the rmtree: a damaged geometry must not cost an existing render.
    validate_replay_source(reader.geometry_root, num_frames)

    if os.path.exists(cond_dir):
        shutil.rmtree(cond_dir)

    os.makedirs(cond_dir, exist_ok=True)

    frame_tracker = ReplayFrameTracker(condition, num_frames, len(reader))

    replayer = None
    rig = None
    collector = None
    street_lights = None

    # Town13 center-median props (None for every other town / no route).
    median_streamer = None
    median_town = dense_route is not None and median_enabled(cfg, town)

    start_time = time.time()

    try:

        print()
        print(
            "========================================"
        )
        print(
            "Stage 2   : weather replay"
        )
        print(
            f"Route     : {route_path}"
        )
        print(
            f"Condition : {condition}  ({num_frames} frames)"
        )
        print(
            "========================================"
        )

        weather = apply_weather(
            world,
            condition,
        )

        first_frame = reader.load_frame(0)

        detection_mode = recorded_collection_mode(reader.geometry_root) in DETECTION_POLICIES

        replayer = WorldStateReplayer(
            world,
            client,
            reader,
            EGO_BLUEPRINT,
            position_tolerance_m=position_tolerance_m,
            rotation_tolerance_deg=rotation_tolerance_deg,
            # Detection mode only: a pedestrian mismatch outside both RGB
            # views and labelled outside_fov is tallied apart, not fatal.
            non_visible_pedestrian_filter=(
                NonVisiblePedestrianFilter(reader.geometry_root)
                if detection_mode
                else None
            ),
            # night_*: headlamps on the ego and moving traffic (RGB only);
            # detection mode also lights its static vehicles.
            night_vehicle_lights=is_night_condition(condition),
            detection_mode=detection_mode,
        )

        replayer.start(first_frame)

        # RGB-only rig: no depth / semantic / flow / lidar / radar sensor
        # exists during replay (no callbacks, no GPU load, nothing to save).
        sensor_names = REPLAY_SENSOR_PROFILE

        rig = SensorRig(
            world,
            replayer.ego,
            cfg,
        ).spawn(
            profile="replay"
        )

        if median_town:
            # Town13: slow first RGB render; restored after the warmup below.
            client.set_timeout(cfg.MEDIAN.WARMUP_TIMEOUT_S)
            median_streamer = create_median_streamer(
                world, client, dense_route, cfg, town, label=f" replay:{condition}",
            )
            if median_streamer is not None:
                ego_tf = first_frame["ego"]["transform"]
                median_streamer.update(
                    median_streamer.route_s_of_location(
                        dense_route, ego_tf["x"], ego_tf["y"],
                    )
                )

        # After the rig spawn on purpose: every sensor spawn re-runs the
        # weather blueprint (AWeather::NotifyWeather). Buffered changes reach
        # the server on the ticks below, all before the first capture.
        if street_light_policy == STREET_LIGHT_POLICY_EXPLICIT:
            street_lights = StreetLightController(
                world, is_night_condition(condition), carla.LightGroup.Street,
            )
            street_lights.activate()

        # Resolve attached sensor transforms before reading calibration.
        replayer.apply_frame(first_frame)
        world.tick()

        log_world_sensors(world, f"replay:{condition}")

        calibration_check = compare_calibration(
            canonical_calibration,
            build_calibration(
                ego_vehicle=replayer.ego,
                sensor_actors=get_sensor_actors(
                    rig
                ),
            ),
            tolerance=calibration_tolerance(
                max(
                    abs(first_frame["ego"]["transform"][axis])
                    for axis in ("x", "y", "z")
                )
            ),
        )

        print(
            "[Calibration] "
            f"max diff vs geometry = {calibration_check['max_abs_difference']:.3e} "
            f"({'equal' if calibration_check['equal'] else 'DIFFERENT'})"
        )

        collector = Collector(
            rig=rig,
            cfg=cfg,
            condition_root=cond_dir,
            required_sensors=sensor_names,
            timeout=COLLECTOR_TIMEOUT,
        )

        # Same warmup as the canonical run (rendering / exposure settle),
        # holding the frame-0 scene.
        for _ in range(
            WARMUP_FRAMES
        ):
            replayer.apply_frame(first_frame)
            world.tick()

        if median_town:
            client.set_timeout(cfg.CARLA.TIMEOUT)

        rig.clear_queues()

        log_runtime_weather(world, f"replay:{condition}")

        if street_lights is not None:
            street_lights.note_after_warmup()

        rgb_dimensions = {}

        saved_frames = 0

        # Canonical world_state samples are already 10 Hz (one per
        # cfg.RECORDING.SAMPLE_INTERVAL_SECONDS); this world still ticks at
        # 20 Hz (fixed_delta_seconds unchanged, CLAUDE.md section 13), and
        # the replay RGB sensors emit at the same 10 Hz cadence (sensor_tick
        # = cfg.RECORDING.SAMPLE_INTERVAL_SECONDS, see src/sensors/camera.py)
        # -- so each replay sample needs record_stride world ticks before
        # the sensors actually produce a new callback.
        record_stride = record_stride_ticks(cfg)

        # --detection-far-refresh geometry only ({} for every other
        # dataset -> loop unchanged): the first frame of each later segment
        # is held for the canonical settle tick count before its capture,
        # so TAA / exposure history is rebuilt on the new scene (a
        # multiple of the stride: the 10 Hz capture phase is kept).
        refresh_holds = load_refresh_replay_holds(reader.geometry_root, record_stride)
        refresh_hold_frames = []

        for frame_id in range(
            num_frames
        ):

            frame_tracker.begin_frame(frame_id)

            frame_state = (
                first_frame
                if frame_id == 0
                else reader.load_frame(frame_id)
            )

            check_world_state_frame(frame_state, frame_id)

            replayer.apply_frame(
                frame_state
            )

            if street_lights is not None:
                street_lights.maintain(frame_id)

            # Town13 median props: same window as the canonical run, on the
            # same simulation-tick cadence (record_stride ticks per sample).
            if median_streamer is not None and frame_id > 0 and (
                frame_id * record_stride // median_streamer.interval
                != (frame_id - 1) * record_stride // median_streamer.interval
            ):
                ego_tf = frame_state["ego"]["transform"]
                median_streamer.update(
                    median_streamer.route_s_of_location(
                        dense_route, ego_tf["x"], ego_tf["y"],
                    )
                )

            # frame_id == 0's pose has already been held since before the
            # warmup loop above (same first_frame transform reapplied every
            # warmup tick), so the immediate next tick is already a capture
            # tick for the 10 Hz RGB sensors -- identical warmup-tick-count
            # parity to the canonical run's own frame 0 (both are "1 resolve
            # tick + WARMUP ticks" before their main loop, see
            # generate_canonical_geometry()). Every later frame's transform
            # changes right here, so it needs the full record_stride ticks
            # (one settling tick + one capturing tick, at stride 2) before
            # the RGB sensors emit under the new pose. The settling tick(s)
            # send no new transform (physics stays off, so the actor does
            # not move) and nothing is captured/saved for them (CLAUDE.md
            # section 13) -- only the LAST tick's carla_frame is collected.
            ticks_this_frame = 1 if frame_id == 0 else record_stride

            # Refresh boundary: hidden hold ticks on this frame's recorded
            # state (applied above; physics off, so nothing moves). Their
            # sensor data is never saved -- collect_frame() below discards
            # every frame older than the capture tick.
            for _ in range(refresh_holds.get(frame_id, 0)):
                world.tick()

            if frame_id in refresh_holds:
                refresh_hold_frames.append(frame_id)

            carla_frame = None

            frame_tracker.stage = "tick"

            for _ in range(ticks_this_frame):
                carla_frame = world.tick()

            frame_tracker.stage = "capture"

            packet = (
                collector.collect_frame(
                    carla_frame
                )
            )

            frame_tracker.note_captured(carla_frame)
            frame_tracker.stage = "save"

            collector.save_frame(
                frame_id,
                packet,
            )

            frame_tracker.note_saved(frame_id)
            frame_tracker.stage = "verify"

            for name in sensor_names:
                rgb_dimensions.setdefault(name, set()).add(
                    (int(packet[name].width), int(packet[name].height))
                )

            replayer.verify_frame(
                frame_state
            )

            saved_frames += 1

            if (
                frame_id == 0
                or saved_frames % 100 == 0
            ):
                print(
                    f"[{condition} {saved_frames:06d}/{num_frames:06d}] "
                    f"ego_pos_err_max="
                    f"{replayer.ego_errors.position_max:.4f} m "
                    f"actors={len(replayer.actors)}"
                )

        frame_tracker.stage = "validate"

        replay_validation = replayer.summary()

        if street_lights is not None:
            replay_validation["street_lights"] = street_lights.summary()

        if refresh_holds:
            replay_validation["detection_far_refresh_hold"] = {
                "hold_ticks": sorted(set(refresh_holds.values())),
                "frames": refresh_hold_frames,
            }

        replay_validation["rgb_frames_saved"] = min(
            count_files(os.path.join(cond_dir, "rgb_left"), ".png"),
            count_files(os.path.join(cond_dir, "rgb_right"), ".png"),
        )

        replay_validation["rgb_dimensions"] = {
            name: sorted(dimensions)
            for name, dimensions in rgb_dimensions.items()
        }

        # By frame id, not by count: every id 000000..num_frames-1 on disk.
        rgb_frame_check = check_condition_frames(cond_dir, num_frames)
        replay_validation["rgb_frame_check"] = rgb_frame_check

        if (
            replay_validation["rgb_frames_saved"] != num_frames
            or not rgb_frame_check["ok"]
            or any(len(dimensions) != 1 for dimensions in rgb_dimensions.values())
        ):
            replay_validation["passed"] = False

        write_condition_json(
            cond_dir,
            condition,
            source_condition,
            weather,
            saved_frames,
            rendered_from="replay",
            replay_validation=replay_validation,
            calibration_check=calibration_check,
        )

        elapsed = (
            time.time()
            - start_time
        )

        if not replay_validation["passed"] or not calibration_check["equal"]:

            print(
                "[Replay validation] FAIL"
            )
            print(
                json.dumps(
                    replay_validation,
                    indent=2,
                )
            )

            raise RuntimeError(
                f"Replay validation failed for {condition}."
            )

        print(
            "[Replay validation] PASS "
            f"ego_max={replay_validation['ego']['position_max_m']:.4f} m "
            f"vehicles_max={replay_validation['vehicle_like_actors']['position_max_m']:.4f} m "
            f"pedestrians_max={replay_validation['pedestrians']['position_max_m']:.4f} m "
            f"ignored_non_visible_pedestrian_samples="
            f"{replay_validation['ignored_non_visible_pedestrian_mismatches']['samples']}"
        )

        print(
            f"[Replay] {condition}: "
            f"{saved_frames} frames, "
            f"{elapsed:.1f} sec"
        )

        mark_complete(
            cond_dir,
            {"num_frames": saved_frames, "rendered_from": "replay"},
        )

        return {
            "status": "completed",
            "frames": saved_frames,
            "elapsed": elapsed,
        }

    except Exception as exc:

        frame_tracker.note_failure(exc)
        print(frame_tracker.failure_line())

        raise

    finally:

        if debug_replay_frames:
            try:
                frame_report = frame_tracker.summary(
                    cond_dir,
                    collector.sync_stats if collector is not None else None,
                )
                print(f"[Replay frames] {json.dumps(frame_report)}")
                diagnostics_dir = os.path.join(route_path, "replay_diagnostics")
                os.makedirs(diagnostics_dir, exist_ok=True)
                write_json(os.path.join(diagnostics_dir, f"{condition}.json"), frame_report)
            except Exception as exc:
                print(f"[Cleanup] replay frame report: {exc}")

        if collector is not None:

            try:
                collector.close()
            except Exception as exc:
                print(
                    "[Cleanup] "
                    f"collector: {exc}"
                )

        if rig is not None:

            try:
                rig.destroy()
            except Exception as exc:
                print(
                    "[Cleanup] "
                    f"rig: {exc}"
                )

        if replayer is not None:

            try:
                replayer.destroy_all()
            except Exception as exc:
                print(
                    "[Cleanup] "
                    f"replayer: {exc}"
                )

        if median_town:
            cleanup_median_streamer(median_streamer, label=f" replay:{condition}")
            try:
                client.set_timeout(cfg.CARLA.TIMEOUT)
            except Exception:
                pass

        # Before the final tick, which sends the buffered light changes.
        if street_lights is not None:
            street_lights.restore()

        try:
            world.tick()
        except RuntimeError:
            pass


# ============================================================
# One route: canonical geometry + all weather renderings
# ============================================================

def order_conditions(requested, source_condition):
    """Source condition first (it is rendered by the canonical run)."""

    ordered = [source_condition]

    for condition in requested:
        if condition not in ordered:
            ordered.append(condition)

    return ordered


def process_route(
    world,
    client,
    traffic_manager,
    town,
    route_id,
    dense_route,
    conditions,
    source_condition,
    output_root,
    args,
):
    """
    Canonical geometry (+ the source condition's RGB) once, then RGB-only
    replay of the remaining weathers. What runs is decided by
    src/data/resume_plan.py plan_route_work():

      * geometry COMPLETE (canonical GT + day_clear RGB) -> never re-collected
      * COMPLETE weather conditions are skipped
      * only missing weathers (or --rerender-conditions) are replayed
      * the source condition (day_clear) is never replayed
      * --overwrite (or an incomplete geometry) regenerates the whole route
    """

    route_path = route_root(
        output_root,
        town,
        route_id,
    )

    geometry_root = geometry_dir(route_path)

    counts = {
        "geometry_completed": 0,
        "conditions_completed": 0,
        "skipped": 0,
        "failed": 0,
    }

    if getattr(args, "background_policy", "canonical") == DETECTION_FAR_POLICY:
        check_detection_far_motion_compat(
            route_path, getattr(args, "detection_far_motion", False),
        )
        check_detection_far_refresh_compat(
            route_path, getattr(args, "detection_far_refresh", False),
        )
        check_detection_far_simple_compat(
            route_path, getattr(args, "detection_far_simple", False),
        )

    plan = plan_route_work(
        route_path,
        conditions,
        source_condition,
        rerender_conditions=args.rerender_conditions,
        overwrite=args.overwrite,
        expected_recording_hz=cfg.RECORDING.FPS,
        expected_collection_mode=collection_mode_for(
            getattr(args, "background_policy", "canonical")
        ),
        require_current_geometry_format=True,
        verify_condition_frames=True,
    )

    for condition, frame_report in plan["invalid_complete"]:

        counts["failed"] += 1

        print(
            f"[Invalid COMPLETE] {condition_dir(route_path, condition)}: frame ids do "
            f"not match geometry ({json.dumps(frame_report['cameras'])}). Left "
            f"untouched; use --rerender-conditions {condition} to replace it."
        )

    # --------------------------------------------------------
    # Stage 1: canonical geometry + source-condition RGB
    # --------------------------------------------------------

    if plan["run_canonical"]:

        # A partial / stale / overwritten geometry invalidates every
        # condition that was rendered from it.
        if plan["delete_route"]:
            shutil.rmtree(route_path)

        try:

            generate_canonical_geometry(
                world=world,
                client=client,
                traffic_manager=traffic_manager,
                town=town,
                route_id=route_id,
                dense_route=dense_route,
                source_condition=source_condition,
                planned_conditions=conditions,
                route_path=route_path,
                max_frames=args.max_frames,
                truncate_ok=args.truncate_ok,
                skip_initial_frames=getattr(args, "skip_initial_frames", 0),
                no_traffic=args.no_traffic,
                no_pedestrians=args.no_pedestrians,
                background_policy=args.background_policy,
                debug_start_route_index=getattr(
                    args, "debug_start_route_index", None,
                ),
                debug_stall_diagnostics=getattr(
                    args, "debug_stall_diagnostics", False,
                ),
            )

            counts["geometry_completed"] += 1
            counts["conditions_completed"] += 1

        except Exception as exc:

            counts["failed"] += 1

            print()
            print(
                "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            )
            print(
                "[CANONICAL GEOMETRY FAILED]"
            )
            print(
                f"Town      : {town}"
            )
            print(
                f"Route     : {route_id}"
            )
            print(
                f"Reason    : {exc}"
            )
            traceback.print_exc()
            print(
                "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            )

            # No canonical geometry -> nothing to replay for this route.
            return counts

    else:

        print(
            f"[Skip] Geometry + {source_condition} RGB complete: {geometry_root}"
        )

    # --------------------------------------------------------
    # Stage 2: RGB-only replay of the missing / re-requested weathers
    # --------------------------------------------------------

    for condition in plan["skip"]:

        counts["skipped"] += 1

        print(
            f"[Skip] Condition complete: {condition_dir(route_path, condition)}"
        )

    reader = None
    canonical_calibration = None

    for condition in plan["replay"]:

        cond_dir = condition_dir(
            route_path,
            condition,
        )

        try:

            if reader is None:

                reader = WorldStateReader(
                    geometry_root
                )

                with open(
                    os.path.join(geometry_root, "calibration.json"),
                    "r",
                    encoding="utf-8",
                ) as file:
                    canonical_calibration = json.load(file)

            replay_condition(
                world=world,
                client=client,
                reader=reader,
                canonical_calibration=canonical_calibration,
                condition=condition,
                source_condition=source_condition,
                route_path=route_path,
                position_tolerance_m=args.replay_position_tolerance,
                rotation_tolerance_deg=args.replay_rotation_tolerance,
                town=town,
                dense_route=dense_route,
                street_light_policy=getattr(
                    args, "street_light_policy", STREET_LIGHT_POLICY_EXPLICIT,
                ),
                debug_replay_frames=getattr(args, "debug_replay_frames", False),
            )

            counts["conditions_completed"] += 1

        except Exception as exc:

            counts["failed"] += 1

            print()
            print(
                "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            )
            print(
                "[REPLAY FAILED]"
            )
            print(
                f"Town      : {town}"
            )
            print(
                f"Route     : {route_id}"
            )
            print(
                f"Condition : {condition}"
            )
            print(
                f"Reason    : {exc}"
            )
            traceback.print_exc()
            print(
                "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            )

            clear_complete(
                cond_dir
            )

            continue

    # --------------------------------------------------------
    # Cross-condition validation over everything now complete
    # --------------------------------------------------------

    complete_conditions = [
        condition
        for condition in conditions
        if is_complete(condition_dir(route_path, condition))
    ]

    update_sequence_conditions(
        geometry_root,
        complete_conditions,
    )

    report = validate_route(
        route_path,
        complete_conditions,
        source_condition=source_condition,
    )

    write_json(
        os.path.join(route_path, "paired_validation.json"),
        report,
    )

    print(
        f"[Paired validation] {'PASS' if report['passed'] else 'FAIL'} "
        f"({len(complete_conditions)}/{len(conditions)} conditions, "
        f"{report.get('num_frames')} frames)"
    )

    for error in report["errors"]:
        print(
            f"    {error}"
        )

    if not report["passed"]:
        counts["failed"] += 1

    return counts


# ============================================================
# Main
# ============================================================

def main():

    args = parse_args()

    if args.seed is not None:
        apply_seed_override(args.seed)
        print(f"[Seed] --seed {args.seed}: random/traffic/pedestrian/spawn seeds overridden")

    if args.detection_object_policy is not None:
        cfg.DETECTION.PER_FRAME_RANDOMIZATION = args.detection_object_policy == "per_frame"
        print(f"[Detection] --detection-object-policy {args.detection_object_policy}")

    if args.detection_settle_ticks is not None:
        cfg.DETECTION.PER_FRAME_SETTLE_TICKS = validate_settle_ticks(
            args.detection_settle_ticks, cfg.RECORDING.STRIDE_TICKS,
        )
        print(f"[Detection] --detection-settle-ticks {args.detection_settle_ticks}")

    if getattr(args, "detection_far_simple", False):
        # --detection-far-simple = motion + refresh machinery with the
        # simple manager (its own cfg copy, cfg.DETECTION_FAR_SIMPLE).
        if args.background_policy != DETECTION_FAR_POLICY:
            raise SystemExit(
                "--detection-far-simple requires --background-policy detection_far."
            )
        args.detection_far_motion = True
        args.detection_far_refresh = True
        cfg.DETECTION_FAR_SIMPLE.ENABLED = True
        print(
            "[DetectionFar] --detection-far-simple: detection-grid far "
            "vehicles 40-90 m, moving, refreshed (cfg.DETECTION_FAR_SIMPLE)"
        )

    if args.background_policy == DETECTION_FAR_POLICY:
        # Persistent policy only: per-frame respawn / settle flags conflict.
        if args.detection_object_policy == "per_frame" or args.detection_settle_ticks:
            raise SystemExit(
                "--background-policy detection_far is persistent-only: drop "
                "--detection-object-policy per_frame / --detection-settle-ticks."
            )

        applied = apply_detection_far_overrides(cfg)
        print(f"[DetectionFar] cfg.DETECTION overrides: {applied}")

        if args.detection_far_motion:
            cfg.DETECTION_FAR_MOTION.ENABLED = True
            print(
                "[DetectionFar] --detection-far-motion: vehicles move along "
                "their lanes (cfg.DETECTION_FAR_MOTION)"
            )

    elif args.detection_far_motion:
        raise SystemExit(
            "--detection-far-motion requires --background-policy detection_far."
        )

    configure_detection_far_refresh(args)

    output_root = os.path.abspath(
        args.output_root
    )

    if args.debug_start_route_index is not None:
        check_debug_start_args(args, output_root)

    os.makedirs(
        output_root,
        exist_ok=True,
    )

    towns = (
        args.towns
        if args.towns is not None
        else [cfg.MAP.NAME]
    )

    requested_conditions = (
        args.conditions
        if args.conditions is not None
        else list(
            cfg.WEATHER.CONDITIONS
        )
    )

    source_condition = cfg.WEATHER.DEFAULT

    conditions = order_conditions(
        requested_conditions,
        source_condition,
    )

    if args.rerender_conditions:

        # Fail fast, before any CARLA work: unknown conditions, or the
        # canonical source condition (its RGB is not produced by replay).
        plan_route_work(
            "<validate-only>",
            conditions,
            source_condition,
            rerender_conditions=args.rerender_conditions,
            expected_recording_hz=cfg.RECORDING.FPS,
        )

    # --------------------------------------------------------
    # CARLA client
    # --------------------------------------------------------

    client = carla.Client(
        args.host,
        args.port,
    )

    client.set_timeout(
        cfg.CARLA.TIMEOUT
    )

    world = None
    original_settings = None
    traffic_manager = None

    totals = {
        "geometry_completed": 0,
        "conditions_completed": 0,
        "skipped": 0,
        "failed": 0,
    }

    try:

        for town in towns:

            print()
            print(
                "########################################"
            )
            print(
                f"# TOWN: {town}"
            )
            print(
                "########################################"
            )

            # =================================================
            # Load town
            # =================================================

            xml_path = (
                route_xml_path(
                    town
                )
            )

            if not os.path.isfile(
                xml_path
            ):
                raise FileNotFoundError(
                    f"Route XML not found: "
                    f"{xml_path}"
                )

            carla_map_name = (
                resolve_carla_map_name(
                    xml_path
                )
            )

            if median_enabled(cfg, town):
                # Town13 (Large Map) load takes minutes.
                client.set_timeout(cfg.MEDIAN.LOAD_WORLD_TIMEOUT_S)

            world = client.load_world(
                carla_map_name
            )

            if median_enabled(cfg, town):
                client.set_timeout(cfg.CARLA.TIMEOUT)

            original_settings = (
                world.get_settings()
            )

            settings = (
                world.get_settings()
            )

            settings.synchronous_mode = (
                True
            )

            settings.fixed_delta_seconds = (
                cfg.SIMULATION
                .FIXED_DELTA_SECONDS
            )

            world.apply_settings(
                settings
            )

            # =================================================
            # Static environment cleanup
            # =================================================
            # Town13: leftover hero / RGB camera / flexpost actors of a
            # killed run slow every tick -- async best-effort destroy, once,
            # before this run spawns anything.
            if median_enabled(cfg, town) and cfg.MEDIAN.CLEANUP_STALE:
                cleanup_stale_actors(
                    client, world, cfg, cfg.MEDIAN.WARMUP_TIMEOUT_S,
                )

            # Map-embedded static vehicles/pedestrians must be disabled
            # before any ego/NPC/sensor is spawned.

            static_removed = (
                disable_static_traffic_objects(
                    world
                )
            )

            print(
                f"[Environment] {town} "
                f"static vehicles disabled: "
                f"{static_removed['vehicles']}"
            )

            print(
                f"[Environment] {town} "
                f"static pedestrians disabled: "
                f"{static_removed['pedestrians']}"
            )

            # =================================================
            # Traffic light cycle (applied once per town load; state
            # duration only -- see configure_traffic_lights())
            # =================================================

            configure_traffic_lights(world, cfg)

            # =================================================
            # Traffic manager (canonical geometry generation only)
            # =================================================

            traffic_manager = (
                configure_traffic_manager(
                    client,
                    cfg,
                    tm_port=args.tm_port,
                )
            )

            # =================================================
            # Route IDs
            # =================================================
            # xml_path was already resolved above (needed before
            # client.load_world()).

            if args.routes is None:

                route_ids = (
                    list_route_ids(
                        xml_path
                    )
                )

            else:

                route_ids = (
                    args.routes
                )

            print(
                f"[Town] Routes: "
                f"{route_ids}"
            )

            # =================================================
            # Routes
            # =================================================

            for route_id in route_ids:

                (
                    route_town,
                    control_points,
                    dense_route,
                ) = prepare_route(
                    world,
                    xml_path,
                    route_id,
                )

                print()
                print(
                    f"[Route {route_id}] "
                    f"control="
                    f"{len(control_points)}, "
                    f"dense="
                    f"{len(dense_route)}"
                )

                route_counts = process_route(
                    world=world,
                    client=client,
                    traffic_manager=traffic_manager,
                    town=town,
                    route_id=route_id,
                    dense_route=dense_route,
                    conditions=conditions,
                    source_condition=source_condition,
                    output_root=output_root,
                    args=args,
                )

                for key, value in route_counts.items():
                    totals[key] += value

            # =================================================
            # Restore town before next map
            # =================================================

            if (
                traffic_manager
                is not None
            ):
                try:
                    traffic_manager.set_synchronous_mode(
                        False
                    )
                except RuntimeError:
                    pass

            if (
                original_settings
                is not None
            ):
                world.apply_settings(
                    original_settings
                )

            world = None
            original_settings = None
            traffic_manager = None

    # ========================================================
    # Global cleanup
    # ========================================================

    finally:

        if (
            traffic_manager
            is not None
        ):

            try:
                traffic_manager.set_synchronous_mode(
                    False
                )
            except RuntimeError:
                pass

        if (
            world is not None
            and original_settings
            is not None
        ):

            try:
                world.apply_settings(
                    original_settings
                )
            except Exception:
                pass

    # ========================================================
    # Summary
    # ========================================================

    print()
    print(
        "========================================"
    )
    print(
        " DATASET COLLECTION SUMMARY"
    )
    print(
        "========================================"
    )

    print(
        f"Geometry sequences generated : {totals['geometry_completed']}"
    )

    print(
        f"Conditions rendered          : {totals['conditions_completed']}"
    )

    print(
        f"Conditions skipped           : {totals['skipped']}"
    )

    print(
        f"Failed                       : {totals['failed']}"
    )

    print(
        f"Root                         : {output_root}"
    )

    print(
        "========================================"
    )


# ============================================================
# Entry
# ============================================================

if __name__ == "__main__":
    main()
