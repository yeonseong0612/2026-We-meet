"""
scripts/tests/visualize_town12_fog.py

Remote-server CARLA 0.9.15 visual experiment: render ONE saved frame of an
existing Town12 route_5 dataset under six fog parameter sets (A..F) and compare
them on a 2x3 contact sheet. Only the weather differs between the images.

What is restored from the dataset (read-only):
  * ego / vehicles / walkers / traffic lights: geometry/world_state/NNNNNN.json
    and geometry/actors.json through the production WorldStateReplayer
    (physics off, batched transforms, post-tick pose verification);
  * camera: production left RGB (src.sensors.camera), checked against
    geometry/calibration.json (K and T_camera_from_ego).

Controls against order / history effects:
  * every case gets a NEW RGB camera actor, spawned after its weather is set.
    TAA and eye-adaptation history belong to the capture component, so a new
    actor starts from none;
  * every case runs the same number of ticks from camera spawn to capture and
    only accepts an image whose sensor frame equals the tick's world frame;
  * --exposure locked (default) pins histogram auto-exposure with
    exposure_min_bright == exposure_max_bright, so no case adapts;
  * a separate anchor camera stays alive at the same pose for the whole run so
    Large Map tile / mesh / texture streaming does not depend on the case;
  * the first case is rendered again after the last one and the two images
    are compared (order_control): a real measurement of leftover history.

Verification (written to weather_parameters.json):
  * world.get_weather() read back per case against the requested values;
  * camera / ego / vehicle pose, blueprint and color identical across cases
    and equal to the recorded world state;
  * a live semantic frame against geometry/semantic/NNNNNN.npy (pixel-level
    proof that the replayed geometry matches the recorded one);
  * dataset fingerprint before / after (hashes of the files used + per-tree
    file count, size and newest mtime);
  * RGB contrast of 40-90 m vehicles (labels + semantic + disparity masks).

Safety: nothing under --route-root is written. Before load_world() the script
refuses to run when a dataset collection targets this RPC port, when any other
collection is active (override: --allow-other-port-collection), or when the
target server already hosts actors or is being ticked by another client.

Experiments (--experiment): fog_af (default) is the A..F sheet described above.
white_fog renders four bright-fog cases (E_reference, G, H, I) on a 2x2 sheet
with the same controls and verification, under file names that never collide
with A..F, and adds a report separating the cloudiness and sun altitude effects.

Usage (remote server, dedicated CARLA on GPU 6 / RPC 7000):

    python scripts/tests/visualize_town12_fog.py --inspect-only
    python scripts/tests/visualize_town12_fog.py --port 7000 --frame 120 \\
        --output-dir visualizations/fog_town12_route5
    python scripts/tests/visualize_town12_fog.py --experiment white_fog --port 7000 --frame 120 \\
        --output-dir visualizations/fog_town12_route5_white

Not named test_*.py on purpose: it needs a live server and must not be picked
up by `python -m unittest discover`. Offline checks live in
scripts/tests/test_visualize_town12_fog_offline.py.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import queue
import sys
import time
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from CFG.config import cfg  # noqa: E402
from src.data.layout import resolve_geometry_root  # noqa: E402
from src.data.world_state import (  # noqa: E402
    REPLAY_ATTRIBUTES,
    WorldStateReader,
    frame_name,
    pose_error,
    transform_to_dict,
)

TOOL = "scripts/tests/visualize_town12_fog.py"
DEFAULT_ROUTE_ROOT = "/home/gpuadmin/Dataset/carla/Town12/Town12/route_5"
DEFAULT_OUTPUT_DIR = "visualizations/fog_town12_route5"
DEFAULT_PORT = 7000
DEFAULT_GPU = 6
DEFAULT_TOWN = "Town12"
EXPECTED_ROUTE_DIR = "route_5"
EXPECTED_CARLA_VERSION = "0.9.15"
# scripts/collect_dataset.py EGO_BLUEPRINT (not imported: that module pulls in
# the whole collection pipeline).
EGO_BLUEPRINT = "vehicle.tesla.model3"
REQUIRED_CAMERA = {"width": 1024, "height": 768, "fov_deg": 60.0}

COMMON_WEATHER = {
    "sun_altitude_angle": 45.0,
    "sun_azimuth_angle": 0.0,
    "fog_falloff": 0.1,
    "rayleigh_scattering_scale": 0.0331,
    "precipitation": 0.0,
    "precipitation_deposits": 0.0,
    "wetness": 0.0,
    "wind_intensity": 0.0,
}

CASES = (
    {"id": "A", "slug": "A_baseline", "cloudiness": 80.0, "fog_density": 25.0, "fog_distance": 10.0,
     "scattering_intensity": 0.0, "mie_scattering_scale": 0.0},
    {"id": "B", "slug": "B_scattering", "cloudiness": 80.0, "fog_density": 25.0, "fog_distance": 10.0,
     "scattering_intensity": 1.0, "mie_scattering_scale": 0.03},
    {"id": "C", "slug": "C_cloudiness", "cloudiness": 40.0, "fog_density": 25.0, "fog_distance": 10.0,
     "scattering_intensity": 1.0, "mie_scattering_scale": 0.03},
    {"id": "D", "slug": "D_density40", "cloudiness": 40.0, "fog_density": 40.0, "fog_distance": 10.0,
     "scattering_intensity": 1.0, "mie_scattering_scale": 0.03},
    {"id": "E", "slug": "E_distance5", "cloudiness": 40.0, "fog_density": 40.0, "fog_distance": 5.0,
     "scattering_intensity": 1.0, "mie_scattering_scale": 0.03},
    {"id": "F", "slug": "F_density60", "cloudiness": 40.0, "fog_density": 60.0, "fog_distance": 5.0,
     "scattering_intensity": 1.0, "mie_scattering_scale": 0.03},
)
VARIED_FIELDS = ("cloudiness", "fog_density", "fog_distance", "scattering_intensity", "mie_scattering_scale")
FIELD_SHORT = {"cloudiness": "cloud", "fog_density": "density", "fog_distance": "dist",
               "scattering_intensity": "scatter", "mie_scattering_scale": "mie", "sun_altitude_angle": "sun"}
WEATHER_FIELDS = tuple(sorted(COMMON_WEATHER)) + VARIED_FIELDS
WEATHER_TOLERANCE = 1e-3

GRID_NAME = "comparison_grid.png"
JSON_NAME = "weather_parameters.json"
OUTPUT_FILES = tuple(c["slug"] + ".png" for c in CASES) + (GRID_NAME, JSON_NAME)
GRID_ROWS, GRID_COLS = 2, 3

# Bright white fog: each case changes exactly one field from the previous one,
# so consecutive differences isolate cloudiness, sun altitude and density.
WHITE_FOG_COMMON_WEATHER = {
    "sun_azimuth_angle": 0.0,
    "fog_falloff": 0.1,
    "scattering_intensity": 1.0,
    "mie_scattering_scale": 0.03,
    "rayleigh_scattering_scale": 0.0331,
    "precipitation": 0.0,
    "precipitation_deposits": 0.0,
    "wetness": 0.0,
    "wind_intensity": 0.0,
}
WHITE_FOG_CASES = (
    {"id": "E_reference", "slug": "E_reference", "cloudiness": 40.0, "sun_altitude_angle": 45.0,
     "fog_density": 40.0, "fog_distance": 5.0},
    {"id": "G_less_cloud", "slug": "G_less_cloud", "cloudiness": 20.0, "sun_altitude_angle": 45.0,
     "fog_density": 40.0, "fog_distance": 5.0},
    {"id": "H_high_sun", "slug": "H_high_sun", "cloudiness": 20.0, "sun_altitude_angle": 60.0,
     "fog_density": 40.0, "fog_distance": 5.0},
    {"id": "I_dense_white_fog", "slug": "I_dense_white_fog", "cloudiness": 20.0, "sun_altitude_angle": 60.0,
     "fog_density": 55.0, "fog_distance": 5.0},
)
WHITE_FOG_VARIED_FIELDS = ("cloudiness", "sun_altitude_angle", "fog_density", "fog_distance")
WHITE_FOG_GRID_NAME = "white_fog_comparison_grid.png"
WHITE_FOG_JSON_NAME = "white_fog_weather_parameters.json"
WHITE_FOG_REPORT_NAME = "white_fog_analysis.md"
WHITE_FOG_OUTPUT_DIR = "visualizations/fog_town12_route5_white"

DEFAULT_EXPERIMENT = "fog_af"
EXPERIMENTS = {
    "fog_af": {"cases": CASES, "common": COMMON_WEATHER, "varied": VARIED_FIELDS, "rows": GRID_ROWS, "cols": GRID_COLS,
               "grid_name": GRID_NAME, "json_name": JSON_NAME, "report_name": None,
               "output_dir": DEFAULT_OUTPUT_DIR, "output_files": OUTPUT_FILES},
    "white_fog": {"cases": WHITE_FOG_CASES, "common": WHITE_FOG_COMMON_WEATHER, "varied": WHITE_FOG_VARIED_FIELDS,
                  "rows": 2, "cols": 2, "grid_name": WHITE_FOG_GRID_NAME, "json_name": WHITE_FOG_JSON_NAME,
                  "report_name": WHITE_FOG_REPORT_NAME, "output_dir": WHITE_FOG_OUTPUT_DIR,
                  "output_files": tuple(c["slug"] + ".png" for c in WHITE_FOG_CASES)
                  + (WHITE_FOG_GRID_NAME, WHITE_FOG_JSON_NAME, WHITE_FOG_REPORT_NAME)},
}
DEFAULT_SPEC = EXPERIMENTS[DEFAULT_EXPERIMENT]

COLLECTION_SCRIPTS = ("collect_dataset.py", "run_doptimal_dataset.py")
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")

# CARLA semantic tags of vehicle bodies (src/data/annotation.py).
VEHICLE_SEMANTIC_TAGS = (14, 15, 16)
SEMANTIC_MIN_AGREEMENT = 0.90
SEMANTIC_MIN_VEHICLE_IOU = 0.90
SKY_SEMANTIC_TAG = 11  # CARLA 0.9.14+ CityObjectLabel.Sky
MIN_SKY_PIXELS = 100

# Replay tolerances (src/simulation/replay.py) against the recorded state.
RECORD_POS_TOL_M, RECORD_ROT_TOL_DEG = 0.05, 0.5
# Between cases the pose must not move; float32 spacing at Town12 coordinates
# is about 5e-4 m.
CROSS_POS_TOL_M, CROSS_ROT_TOL_DEG = 2e-3, 1e-2

SATURATION_WARN_FRACTION = 0.25
SETTLE_STABLE_LUMA_RANGE = 1.0
SETTLE_WINDOW_RENDERS = 5

EXIT_OK, EXIT_ERROR, EXIT_SETUP, EXIT_VERIFY = 0, 1, 2, 3


class Refused(Exception):
    """A precondition failed; nothing was changed on the server."""


def log(message):
    print(f"[fog] {message}", flush=True)


# ============================================================
# CLI
# ============================================================

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Town12 route_5 day_fog parameter contact sheet (CARLA 0.9.15).")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help="CARLA RPC port")
    p.add_argument("--gpu", type=int, default=DEFAULT_GPU, help="GPU the CARLA server must be running on")
    p.add_argument("--town", default=DEFAULT_TOWN)
    p.add_argument("--route-root", default=DEFAULT_ROUTE_ROOT, help="existing dataset route directory (read-only)")
    p.add_argument("--frame", type=int, default=None,
                   help="saved frame number (default: frame with the most camera-valid vehicles in range)")
    p.add_argument("--experiment", choices=sorted(EXPERIMENTS), default=DEFAULT_EXPERIMENT,
                   help="fog_af: A..F 2x3 sheet; white_fog: E_reference/G/H/I 2x2 sheet with an effect report")
    p.add_argument("--output-dir", default=None,
                   help=f"default: {DEFAULT_OUTPUT_DIR} (fog_af), {WHITE_FOG_OUTPUT_DIR} (white_fog)")
    p.add_argument("--overwrite", action="store_true", help="replace this script's own files in --output-dir")
    p.add_argument("--inspect-only", action="store_true",
                   help="report whether --route-root is usable and the best frames; no CARLA, writes nothing")
    # --- rendering ---
    p.add_argument("--settle-ticks", type=int, default=120,
                   help="world ticks from camera spawn to capture window, identical for every case")
    p.add_argument("--weather-pre-ticks", type=int, default=4,
                   help="world ticks between set_weather and spawning the case camera")
    p.add_argument("--map-load-ticks", type=int, default=100,
                   help="ticks with only the ego placed, before the recorded actors are spawned")
    p.add_argument("--streaming-warmup-ticks", type=int, default=400,
                   help="ticks with the anchor camera before the first case (Large Map streaming)")
    p.add_argument("--exposure", choices=["locked", "production", "manual"], default="locked",
                   help="locked: histogram with min=max brightness (no adaptation); "
                        "production: dataset auto-exposure; manual: physical camera exposure")
    p.add_argument("--exposure-ev", type=float, default=11.0,
                   help="locked mode brightness; CARLA's auto-exposure range defaults to 10..12")
    p.add_argument("--grid-scale", type=float, default=1.0, help="tile scale in comparison_grid.png, in (0, 1]")
    p.add_argument("--skip-order-control", action="store_true",
                   help="do not render the first case again after the last one")
    p.add_argument("--order-control-tolerance", type=float, default=1.0,
                   help="max mean abs RGB difference (0-255) between the first case and its repeat")
    # --- contrast ---
    p.add_argument("--near-m", type=float, default=40.0)
    p.add_argument("--far-m", type=float, default=90.0)
    p.add_argument("--min-roi-pixels", type=int, default=20)
    # --- guards / timeouts ---
    p.add_argument("--allow-production-port", action="store_true",
                   help="allow --port == cfg.CARLA.PORT (default port of dataset collection)")
    p.add_argument("--allow-other-port-collection", action="store_true",
                   help="continue when a collection is running against a DIFFERENT port")
    p.add_argument("--reuse-world", action="store_true", help="do not reload when --town is already loaded")
    p.add_argument("--load-timeout", type=float, default=600.0)
    p.add_argument("--tick-timeout", type=float, default=300.0)
    p.add_argument("--image-timeout", type=float, default=30.0)
    args = p.parse_args(argv)

    if args.frame is not None and args.frame < 0:
        p.error("--frame must be >= 0")
    if args.settle_ticks < 2 * int(cfg.RECORDING.STRIDE_TICKS):
        p.error(f"--settle-ticks must be >= {2 * int(cfg.RECORDING.STRIDE_TICKS)}")
    if min(args.weather_pre_ticks, args.map_load_ticks, args.streaming_warmup_ticks) < 0:
        p.error("tick counts must be >= 0")
    if not 0.0 < args.grid_scale <= 1.0:
        p.error("--grid-scale must be in (0, 1]")
    if not 0.0 <= args.near_m < args.far_m:
        p.error("--near-m must be >= 0 and below --far-m")
    if args.min_roi_pixels < 1:
        p.error("--min-roi-pixels must be >= 1")
    if args.order_control_tolerance < 0:
        p.error("--order-control-tolerance must be >= 0")

    if args.output_dir is None:
        args.output_dir = EXPERIMENTS[args.experiment]["output_dir"]

    return args


# ============================================================
# Weather (pure)
# ============================================================

def case_weather(case, spec=DEFAULT_SPEC):
    params = dict(spec["common"])
    params.update({name: float(case[name]) for name in spec["varied"]})

    return params


def build_weather(carla_mod, case, spec=DEFAULT_SPEC):
    weather = carla_mod.WeatherParameters()

    for name, value in case_weather(case, spec).items():
        if not hasattr(weather, name):
            raise Refused(f"carla.WeatherParameters has no '{name}' on this client")
        setattr(weather, name, float(value))

    return weather


def weather_to_dict(weather):
    return {name: float(getattr(weather, name)) for name in WEATHER_FIELDS if hasattr(weather, name)}


def weather_mismatches(requested, read_back, tolerance=WEATHER_TOLERANCE):
    out = {}

    for name, value in requested.items():
        got = read_back.get(name)
        if got is None or abs(got - value) > tolerance:
            out[name] = {"requested": value, "read_back": got}

    return out


def _num(value):
    return f"{float(value):g}"


def changed_fields(case, previous, spec=DEFAULT_SPEC):
    if previous is None:
        return []

    return [name for name in spec["varied"] if case[name] != previous[name]]


def case_label_lines(case, previous, spec=DEFAULT_SPEC):
    title = case["id"] if case["id"] == case["slug"] else f"{case['id']}  {case['slug'].split('_', 1)[1]}"
    params = " ".join(f"{FIELD_SHORT[name]}={_num(case[name])}" for name in spec["varied"])
    changes = changed_fields(case, previous, spec)

    if previous is None:
        delta = "reference"
    else:
        delta = "vs " + previous["id"] + ": " + ", ".join(
            f"{FIELD_SHORT[n]} {_num(previous[n])}->{_num(case[n])}" for n in changes)

    return [title, params, delta]


# ============================================================
# Dataset inspection (read-only, no CARLA)
# ============================================================

def _load_json(path):
    with open(str(path), "r", encoding="utf-8") as f:
        return json.load(f)


def _count_files(path, suffix):
    if not os.path.isdir(str(path)):
        return 0

    return sum(1 for name in os.listdir(str(path)) if name.endswith(suffix))


def label_path(geometry_root, frame_id):
    return Path(geometry_root) / "labels" / "object_3d" / f"{frame_name(frame_id)}.json"


def far_vehicles_in_labels(labels, near_m, far_m):
    """Camera-valid vehicle annotations with distance in [near_m, far_m]."""
    out = []

    for obj in labels.get("objects", []):
        projection = obj.get("camera_projection") or {}
        distance = obj.get("distance_m")

        if (obj.get("category") == "vehicle" and projection.get("camera_valid") is True
                and projection.get("bbox_2d_xyxy") is not None
                and distance is not None and near_m <= float(distance) <= far_m):
            out.append(obj)

    return out


def rank_frames(geometry_root, num_frames, near_m, far_m):
    """Frames sorted best-first by (vehicle count, visible area); ties go to the earliest."""
    ranked = []

    for frame_id in range(num_frames):
        path = label_path(geometry_root, frame_id)

        if not path.is_file():
            continue

        vehicles = far_vehicles_in_labels(_load_json(path), near_m, far_m)

        if vehicles:
            area = sum(int((v["camera_projection"].get("visible_area_px") or 0)) for v in vehicles)
            ranked.append({"frame": frame_id, "vehicles": len(vehicles), "visible_area_px": area,
                           "distances_m": sorted(round(float(v["distance_m"]), 1) for v in vehicles)})

    ranked.sort(key=lambda r: (-r["vehicles"], -r["visible_area_px"], r["frame"]))

    return ranked


def inspect_dataset(route_root, town, near_m, far_m):
    """Everything a run needs to know about route_root; `problems` empty means usable."""
    root = Path(route_root)
    info = {"route_root": str(root), "exists": root.is_dir(), "problems": [], "warnings": []}

    if not info["exists"]:
        info["problems"].append(f"route directory does not exist: {root}")
        return info

    geometry = Path(resolve_geometry_root(str(root)))
    info["geometry_root"] = str(geometry)
    info["geometry_complete"] = (geometry / "COMPLETE").is_file()

    if not info["geometry_complete"]:
        info["warnings"].append("geometry/COMPLETE marker is missing (run may be partial or still being written)")

    if root.name != EXPECTED_ROUTE_DIR:
        info["warnings"].append(f"route directory is '{root.name}', expected '{EXPECTED_ROUTE_DIR}'")

    for name in ("actors.json", "calibration.json"):
        if not (geometry / name).is_file():
            info["problems"].append(f"missing {geometry / name}")

    try:
        reader = WorldStateReader(str(geometry))
        info["world_state_frames"] = len(reader)
        info["logical_actors"] = len(reader.actors)
    except (OSError, ValueError, RuntimeError) as exc:
        info["world_state_frames"] = 0
        info["problems"].append(f"world_state unusable: {exc}")

    sequence_path = geometry / "sequence.json"
    if sequence_path.is_file():
        sequence = _load_json(sequence_path)
        info["sequence"] = {k: sequence.get(k) for k in ("town", "collection_mode", "conditions", "geometry_sensors",
                                                         "geometry_source_condition", "geometry_replay_version")}
        if sequence.get("town") not in (None, town):
            info["problems"].append(f"sequence.json town is {sequence.get('town')}, expected {town}")
    else:
        info["warnings"].append("geometry/sequence.json is missing")

    if (geometry / "calibration.json").is_file():
        calibration = _load_json(geometry / "calibration.json")
        camera = (calibration.get("cameras") or {}).get("rgb_left")
        if camera is None:
            info["problems"].append("calibration.json has no cameras.rgb_left")
        else:
            info["rgb_left"] = {k: camera.get(k) for k in REQUIRED_CAMERA}
            for key, expected in REQUIRED_CAMERA.items():
                if camera.get(key) is None or abs(float(camera[key]) - expected) > 1e-3:
                    info["problems"].append(f"calibration rgb_left {key}={camera.get(key)}, expected {expected}")

    info["modalities"] = {
        "labels": _count_files(geometry / "labels" / "object_3d", ".json"),
        "semantic": _count_files(geometry / "semantic", ".npy"),
        "disparity": _count_files(geometry / "disparity", ".png"),
    }

    if not info["modalities"]["labels"]:
        info["warnings"].append("no labels/object_3d: --frame is required and vehicle contrast is unavailable")
    if not info["modalities"]["semantic"]:
        info["warnings"].append("no semantic frames: pixel-level geometry check is unavailable")

    conditions = {}
    conditions_root = root / "conditions"
    if conditions_root.is_dir():
        for entry in sorted(conditions_root.iterdir()):
            if entry.is_dir():
                conditions[entry.name] = {"rgb_left_frames": _count_files(entry / "rgb_left", ".png"),
                                          "complete": (entry / "COMPLETE").is_file()}
                if (entry / "condition.json").is_file():
                    conditions[entry.name]["weather"] = _load_json(entry / "condition.json").get("weather")
    info["conditions"] = conditions

    if info["world_state_frames"] and info["modalities"]["labels"]:
        ranked = rank_frames(geometry, info["world_state_frames"], near_m, far_m)
        info["frames_with_far_vehicles"] = len(ranked)
        info["best_frames"] = ranked[:10]
        if not ranked:
            info["warnings"].append(f"no frame has a camera-valid vehicle in {near_m:g}-{far_m:g} m")

    return info


def choose_frame(info, requested):
    total = info.get("world_state_frames", 0)

    if requested is not None:
        if not 0 <= requested < total:
            raise Refused(f"--frame {requested} is out of range [0, {total})")
        return requested, "cli"

    best = info.get("best_frames") or []

    if not best:
        raise Refused("no frame could be selected automatically; pass --frame")

    return best[0]["frame"], "auto_max_far_vehicles"


def _sha256(path):
    digest = hashlib.sha256()

    with open(str(path), "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)

    return digest.hexdigest()


def dataset_fingerprint(route_root, geometry_root, frame_id):
    """Hashes of the files this run reads plus count / bytes / newest mtime of the whole route tree."""
    geometry = Path(geometry_root)
    stem = frame_name(frame_id)
    used = ["actors.json", "calibration.json", "sequence.json", f"world_state/{stem}.json",
            f"labels/object_3d/{stem}.json", f"semantic/{stem}.npy", f"disparity/{stem}.png"]
    files = {name: _sha256(geometry / name) for name in used if (geometry / name).is_file()}
    count = size = newest = 0

    for directory, _dirs, names in os.walk(str(route_root)):
        for name in names:
            stat = os.stat(os.path.join(directory, name))
            count += 1
            size += stat.st_size
            newest = max(newest, stat.st_mtime_ns)

    return {"files": files, "tree": {"file_count": count, "total_bytes": size, "newest_mtime_ns": newest}}


# ============================================================
# Guards
# ============================================================

def _read_proc_argv(entry):
    try:
        raw = (entry / "cmdline").read_bytes()
    except OSError:
        return None

    return [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]


def _arg_value(argv, name):
    for i, token in enumerate(argv):
        if token == name and i + 1 < len(argv):
            return argv[i + 1]
        if token.startswith(name + "="):
            return token.split("=", 1)[1]

    return None


def scan_collection_processes(proc_root="/proc", own_pid=None):
    """Running dataset collections, or None when /proc is not available."""
    root = Path(proc_root)

    if not root.is_dir():
        return None

    own_pid = os.getpid() if own_pid is None else own_pid
    found = []

    for entry in root.iterdir():
        if not entry.name.isdigit() or int(entry.name) == own_pid:
            continue

        argv = _read_proc_argv(entry)

        if not argv or "python" not in Path(argv[0]).name:
            continue

        script = next((a for a in argv[1:] if Path(a).name in COLLECTION_SCRIPTS), None)

        if script is None:
            continue

        port = _arg_value(argv, "--port")
        found.append({"pid": int(entry.name), "script": Path(script).name,
                      "port": int(port) if port and port.isdigit() else int(cfg.CARLA.PORT),
                      "cmdline": " ".join(argv)})

    return sorted(found, key=lambda p: p["pid"])


def collection_guard(processes, port, allow_other_port):
    """(refusal message or None, warnings)."""
    if processes is None:
        return None, ["/proc unavailable: running dataset collections could not be checked"]

    if not processes:
        return None, []

    lines = [f"pid {p['pid']} {p['script']} port {p['port']}" for p in processes]
    same_port = [p for p in processes if p["port"] == port]

    if same_port:
        return (f"dataset collection is running on RPC port {port}; changing weather or reloading the map "
                f"would corrupt it. Not running. {'; '.join(lines)}"), []

    if not allow_other_port:
        return (f"dataset collection is running on another port ({'; '.join(lines)}). It is not on port {port}, "
                f"but wait for it to finish, or pass --allow-other-port-collection if it uses a different "
                f"CARLA server and GPU."), []

    return None, [f"continuing alongside dataset collection on another port: {'; '.join(lines)}"]


def find_server_process(port, proc_root="/proc"):
    """{pid, argv, cuda_visible_devices} of the local CARLA server on `port`; None when not identifiable."""
    root = Path(proc_root)

    if not root.is_dir():
        return None

    matches = []

    for entry in root.iterdir():
        if not entry.name.isdigit():
            continue

        argv = _read_proc_argv(entry)

        if not argv or "CarlaUE4-" not in Path(argv[0]).name:
            continue

        if any(a in (f"-carla-rpc-port={port}", f"-carla-port={port}", f"-carla-world-port={port}") for a in argv):
            matches.append((entry, argv))

    if len(matches) != 1:
        return None

    entry, argv = matches[0]
    cuda = None

    try:
        for item in (entry / "environ").read_bytes().split(b"\0"):
            if item.startswith(b"CUDA_VISIBLE_DEVICES="):
                cuda = item.split(b"=", 1)[1].decode("utf-8", "replace")
    except OSError:
        pass

    return {"pid": int(entry.name), "argv": argv, "cuda_visible_devices": cuda}


def gpu_guard(server, gpu):
    """(refusal message or None, warnings). -graphicsadapter is what selects the GPU under Vulkan."""
    if server is None:
        return None, [f"CARLA process for this port not identified: GPU {gpu} could not be confirmed"]

    adapter = next((a.split("=", 1)[1] for a in server["argv"] if a.startswith("-graphicsadapter=")), None)

    if adapter is None:
        return None, [f"server command line has no -graphicsadapter: GPU {gpu} could not be confirmed"]

    if adapter != str(gpu):
        return f"CARLA server pid {server['pid']} runs with -graphicsadapter={adapter}, expected {gpu}", []

    return None, []


def world_busy_reasons(world, wait_s=1.5, sleep=time.sleep):
    """Why the connected server must not be touched (read-only checks, run before load_world)."""
    reasons = []
    foreign = [a.type_id for a in world.get_actors() if a.type_id.startswith(("vehicle.", "walker.", "sensor."))]

    if foreign:
        reasons.append(f"{len(foreign)} vehicles/walkers/sensors already exist (e.g. {sorted(set(foreign))[:4]})")

    if world.get_settings().synchronous_mode:
        before = world.get_snapshot().frame
        sleep(wait_s)
        if world.get_snapshot().frame != before:
            reasons.append("the server is in synchronous mode and another client is ticking it")

    return reasons


def _is_within(path, parent):
    path, parent = Path(path).resolve(), Path(parent).resolve()

    return path == parent or parent in path.parents


def prepare_output_dir(path, route_root, overwrite, output_files=OUTPUT_FILES):
    """Creates the directory; with --overwrite removes only this script's own output names."""
    out = Path(path)

    if _is_within(out, route_root):
        raise Refused(f"--output-dir {out} is inside the dataset {route_root}")

    resolved = out.resolve()
    for parent in [resolved] + list(resolved.parents)[:4]:
        if (parent / "geometry").is_dir() or (parent / "conditions").is_dir():
            raise Refused(f"--output-dir {out} is inside a dataset directory ({parent})")

    if out.exists() and any(out.iterdir()) and not overwrite:
        raise Refused(f"{out} is not empty; pass --overwrite (only this script's files are replaced)")

    out.mkdir(parents=True, exist_ok=True)

    for name in output_files:
        if (out / name).is_file():
            (out / name).unlink()

    return out


# ============================================================
# Sensor stream (exact frame matching)
# ============================================================

class FrameMatchedStream:
    """
    Pairs world ticks with sensor images. poll(frame) returns the image only
    if its sensor frame equals `frame`. The production sensor_tick renders on
    every `stride`-th tick, so ticks outside that phase return at once.
    """

    def __init__(self, stride, image_timeout, first_wait=5.0, measure=None):
        self.stride = int(stride)
        self.image_timeout = float(image_timeout)
        self.first_wait = min(float(first_wait), self.image_timeout)
        self.measure = measure
        self.queue = queue.Queue()
        self.next_expected = None
        self.render_count = 0
        self.values = []  # measure(image) per render; images themselves are not retained

    def attach(self, sensor):
        sensor.listen(self.queue.put)

        return self

    def poll(self, frame):
        if self.next_expected is None:
            wait = self.first_wait
        elif frame >= self.next_expected:
            wait = self.image_timeout
        else:
            wait = 0.0

        deadline = time.monotonic() + wait

        while True:
            try:
                data = self.queue.get(timeout=max(0.0, deadline - time.monotonic())) if wait else self.queue.get_nowait()
            except queue.Empty:
                self.next_expected = None if wait else self.next_expected
                return None

            self.render_count += 1
            if self.measure is not None:
                self.values.append(self.measure(data))
            self.next_expected = int(data.frame) + self.stride

            if int(data.frame) == int(frame):
                return data

            if self.next_expected > int(frame):  # late image; this tick is off the render phase
                return None


def image_bgr(image):
    return np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)[..., :3].copy()


def image_semantic(image):
    return np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)[..., 2].copy()


# ============================================================
# Image metrics (pure)
# ============================================================

def luma(bgr):
    b = np.asarray(bgr, dtype=np.float64)

    return b[..., 2] * 0.299 + b[..., 1] * 0.587 + b[..., 0] * 0.114


def mean_luma(bgr):
    return float(luma(bgr[::4, ::4]).mean())


def saturation_fractions(bgr):
    gray = luma(bgr)

    return {"white_ge_250": float((gray >= 250).mean()), "black_le_5": float((gray <= 5).mean())}


def settle_summary(lumas):
    window = lumas[-SETTLE_WINDOW_RENDERS:]
    span = float(max(window) - min(window)) if len(window) >= 2 else None

    return {"renders": len(lumas), "last_window_luma_range": span,
            "stable": span is not None and span <= SETTLE_STABLE_LUMA_RANGE}


def build_vehicle_rois(labels, shape, near_m, far_m, semantic=None, depth=None, min_pixels=20,
                       depth_margin_m=10.0):
    """
    Pixel regions of each in-range vehicle. Object = label bbox intersected
    with vehicle semantic pixels and, with depth, pixels near the vehicle's
    range (drops a nearer vehicle overlapping the box). Background = padded
    window outside the bbox with no vehicle pixels.
    """
    height, width = shape
    vehicle_px = None

    if semantic is not None and semantic.shape == (height, width):
        vehicle_px = np.isin(semantic, VEHICLE_SEMANTIC_TAGS)

    usable_depth = depth is not None and depth.shape == (height, width) and vehicle_px is not None
    rois, skipped = [], {}

    for obj in far_vehicles_in_labels(labels, near_m, far_m):
        u0, v0, u1, v1 = obj["camera_projection"]["bbox_2d_xyxy"]
        x0, y0 = max(0, int(math.floor(u0))), max(0, int(math.floor(v0)))
        x1, y1 = min(width, int(math.ceil(u1))), min(height, int(math.ceil(v1)))

        if x1 - x0 < 2 or y1 - y0 < 2:
            skipped["bbox_too_small"] = skipped.get("bbox_too_small", 0) + 1
            continue

        pad = max(4, int(0.5 * max(x1 - x0, y1 - y0)))
        X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(width, x1 + pad), min(height, y1 + pad)
        in_box = np.zeros((Y1 - Y0, X1 - X0), dtype=bool)
        in_box[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = True
        distance = float(obj["distance_m"])

        if vehicle_px is None:
            object_mask, background_mask, kind = in_box, ~in_box, "bbox"
        else:
            window_vehicle = vehicle_px[Y0:Y1, X0:X1]
            object_mask = in_box & window_vehicle
            background_mask = ~in_box & ~window_vehicle
            kind = "semantic"
            if usable_depth:
                object_mask = object_mask & (np.abs(depth[Y0:Y1, X0:X1] - distance) <= depth_margin_m)
                kind = "semantic_depth"

        if object_mask.sum() < min_pixels or background_mask.sum() < min_pixels:
            skipped["too_few_pixels"] = skipped.get("too_few_pixels", 0) + 1
            continue

        rois.append({"logical_id": obj.get("logical_id"), "distance_m": distance, "kind": kind,
                     "bbox_xyxy": [x0, y0, x1, y1], "window": (X0, Y0, X1, Y1),
                     "object_mask": object_mask, "background_mask": background_mask})

    return rois, skipped


def roi_contrast(gray, roi):
    X0, Y0, X1, Y1 = roi["window"]
    patch = gray[Y0:Y1, X0:X1]
    obj, bg = patch[roi["object_mask"]], patch[roi["background_mask"]]
    obj_mean, bg_mean = float(obj.mean()), float(bg.mean())

    return {"logical_id": roi["logical_id"], "distance_m": round(roi["distance_m"], 2), "roi_kind": roi["kind"],
            "bbox_xyxy": roi["bbox_xyxy"], "object_pixels": int(obj.size), "background_pixels": int(bg.size),
            "object_luma": round(obj_mean, 3), "background_luma": round(bg_mean, 3),
            "object_luma_std": round(float(obj.std()), 3),
            "weber_contrast": round((obj_mean - bg_mean) / max(bg_mean, 1.0), 5),
            "michelson_contrast": round(abs(obj_mean - bg_mean) / max(obj_mean + bg_mean, 1.0), 5)}


def distance_bins(near_m, far_m):
    edges = sorted({near_m, far_m} | {e for e in (60.0, 75.0) if near_m < e < far_m})

    return list(zip(edges[:-1], edges[1:]))


def summarize_contrast(objects, near_m, far_m):
    def stats(rows):
        if not rows:
            return {"objects": 0, "mean_abs_weber": None, "mean_michelson": None}

        return {"objects": len(rows),
                "mean_abs_weber": round(float(np.mean([abs(r["weber_contrast"]) for r in rows])), 5),
                "mean_michelson": round(float(np.mean([r["michelson_contrast"] for r in rows])), 5)}

    summary = {"all": stats(objects)}
    bins = distance_bins(near_m, far_m)

    for index, (lo, hi) in enumerate(bins):
        last = index == len(bins) - 1
        rows = [o for o in objects if lo <= o["distance_m"] and (o["distance_m"] <= hi if last else o["distance_m"] < hi)]
        summary[f"{lo:g}-{hi:g}m"] = stats(rows)

    return summary


def region_stats(bgr, mask=None):
    """Display-referred brightness and color of a region; None when it has no pixels."""
    pixels = bgr.reshape(-1, 3) if mask is None else bgr[mask]

    if pixels.shape[0] == 0:
        return None

    values = pixels.astype(np.float64)
    gray = luma(values)

    return {"pixels": int(values.shape[0]), "mean_luma": round(float(gray.mean()), 3),
            "mean_rgb": [round(float(values[:, channel].mean()), 3) for channel in (2, 1, 0)],
            "mean_chroma": round(float((values.max(axis=1) - values.min(axis=1)).mean()), 3),
            "white_ge_250": round(float((gray >= 250).mean()), 5), "black_le_5": round(float((gray <= 5).mean()), 5)}


def image_regions(bgr, semantic):
    """Whole image plus sky / non-sky split by the recorded semantic frame."""
    regions = {"full": region_stats(bgr), "sky": None, "non_sky": None}

    if semantic is not None and semantic.shape == bgr.shape[:2]:
        sky = semantic == SKY_SEMANTIC_TAG

        if int(sky.sum()) >= MIN_SKY_PIXELS:
            regions["sky"], regions["non_sky"] = region_stats(bgr, sky), region_stats(bgr, ~sky)

    return regions


def semantic_agreement(recorded, live):
    if recorded.shape != live.shape:
        return {"status": "shape_mismatch", "passed": False,
                "recorded_shape": list(recorded.shape), "live_shape": list(live.shape)}

    rec_v, live_v = np.isin(recorded, VEHICLE_SEMANTIC_TAGS), np.isin(live, VEHICLE_SEMANTIC_TAGS)
    union = int((rec_v | live_v).sum())
    iou = float((rec_v & live_v).sum()) / union if union else None
    agreement = float((recorded == live).mean())

    return {"status": "checked", "pixel_agreement": round(agreement, 6),
            "vehicle_iou": None if iou is None else round(iou, 6),
            "recorded_vehicle_pixels": int(rec_v.sum()), "live_vehicle_pixels": int(live_v.sum()),
            "passed": agreement >= SEMANTIC_MIN_AGREEMENT and (iou is None or iou >= SEMANTIC_MIN_VEHICLE_IOU)}


# ============================================================
# Scene checks (pure)
# ============================================================

def scene_vs_record_problems(scene, frame_state, actors_info):
    """Live scene against the recorded frame: identity, blueprint, attributes, pose."""
    problems = []
    recorded = frame_state["actors"]
    live_ids, record_ids = set(scene["actors"]), set(recorded)

    if live_ids != record_ids:
        problems.append(f"actor set differs: missing {sorted(record_ids - live_ids)}, extra {sorted(live_ids - record_ids)}")

    position, rotation = pose_error(frame_state["ego"]["transform"], scene["ego"])
    if position > RECORD_POS_TOL_M or rotation > RECORD_ROT_TOL_DEG:
        problems.append(f"ego off its recorded pose by {position:.4f} m / {rotation:.3f} deg")

    for key in sorted(live_ids & record_ids):
        live, info = scene["actors"][key], actors_info[int(key)]

        if live["type_id"] != info["blueprint_id"]:
            problems.append(f"actor {key} is {live['type_id']}, recorded {info['blueprint_id']}")

        recorded_attributes = info.get("attributes") or {}

        for name in REPLAY_ATTRIBUTES:
            if name in recorded_attributes and live["attributes"].get(name) != recorded_attributes[name]:
                problems.append(f"actor {key} {name}={live['attributes'].get(name)}, "
                                f"recorded {recorded_attributes[name]}")

        position, rotation = pose_error(recorded[key]["transform"], live["transform"])
        if position > RECORD_POS_TOL_M or rotation > RECORD_ROT_TOL_DEG:
            problems.append(f"actor {key} off its recorded pose by {position:.4f} m / {rotation:.3f} deg")

    return problems


def scene_cross_problems(reference, scene):
    """Same scene between two cases: pose within float noise and the same live actors."""
    problems = []

    def compare(label, a, b):
        position, rotation = pose_error(a, b)
        if position > CROSS_POS_TOL_M or rotation > CROSS_ROT_TOL_DEG:
            problems.append(f"{label} moved by {position:.5f} m / {rotation:.4f} deg")

    compare("camera", reference["camera"], scene["camera"])
    compare("ego", reference["ego"], scene["ego"])

    if set(reference["actors"]) != set(scene["actors"]):
        problems.append("actor set changed between cases")
        return problems

    for key, ref in reference["actors"].items():
        live = scene["actors"][key]
        compare(f"actor {key}", ref["transform"], live["transform"])

        for field in ("actor_id", "type_id", "attributes"):
            if ref[field] != live[field]:
                problems.append(f"actor {key} {field} changed between cases")

    return problems


def freeze_walker_motion(frame_state):
    """Copy with walker velocities zeroed: walking animation would otherwise advance between cases."""
    state = copy.deepcopy(frame_state)

    for record in state["actors"].values():
        if "velocity" in record:
            record["velocity"] = {"x": 0.0, "y": 0.0, "z": 0.0}

    return state


def calibration_difference(recorded_camera, K, T_camera_from_ego):
    return max(
        float(np.max(np.abs(np.asarray(recorded_camera["K"], dtype=np.float64) - K))),
        float(np.max(np.abs(np.asarray(recorded_camera["T_camera_from_ego"], dtype=np.float64) - T_camera_from_ego))),
    )


def apply_exposure(blueprint, mode, ev):
    """Sets the exposure attributes of an RGB blueprint; returns what was set."""
    if mode == "production":
        return {}

    if mode == "manual":
        overrides = {"exposure_mode": "manual"}
    else:
        overrides = {"exposure_mode": "histogram", "exposure_min_bright": str(ev), "exposure_max_bright": str(ev)}

    for name, value in overrides.items():
        if not blueprint.has_attribute(name):
            raise Refused(f"camera blueprint has no attribute '{name}'")
        blueprint.set_attribute(name, value)

    return overrides


# ============================================================
# Contact sheet (cv2)
# ============================================================

def _fit_font(text, width, start, thickness):
    import cv2

    scale = start

    while scale > 0.2 and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] > width:
        scale -= 0.02

    return scale


def compose_grid(images, label_lines, scale=1.0, rows=GRID_ROWS, cols=GRID_COLS):
    """rows x cols sheet; each cell is a text header above the untouched image."""
    import cv2

    if len(images) != rows * cols:
        raise ValueError(f"expected {rows * cols} images, got {len(images)}")

    height, width = images[0].shape[:2]
    tile_w, tile_h = int(round(width * scale)), int(round(height * scale))
    unit = tile_w / 1024.0
    header = int(round(112 * unit))
    gap = max(2, int(round(6 * unit)))
    sheet = np.full((rows * (tile_h + header) + (rows + 1) * gap,
                     cols * tile_w + (cols + 1) * gap, 3), 24, dtype=np.uint8)
    styles = ((1.1 * unit, 2, (255, 255, 255), 36), (0.72 * unit, 1, (225, 225, 225), 70), (0.66 * unit, 1, (120, 210, 255), 101))

    for index, (image, lines) in enumerate(zip(images, label_lines)):
        row, col = divmod(index, cols)
        x = gap + col * (tile_w + gap)
        y = gap + row * (tile_h + header + gap)
        tile = image if scale == 1.0 else cv2.resize(image, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        sheet[y + header:y + header + tile_h, x:x + tile_w] = tile

        for text, (font, thickness, color, baseline) in zip(lines, styles):
            fitted = _fit_font(text, tile_w - int(24 * unit), font, thickness)
            cv2.putText(sheet, text, (x + int(12 * unit), y + int(baseline * unit)), cv2.FONT_HERSHEY_SIMPLEX,
                        fitted, color, thickness, cv2.LINE_AA)

    return sheet


# ============================================================
# White fog effect analysis (pure)
# ============================================================

METRIC_LABELS = (
    ("full_luma", "전체 휘도"),
    ("sky_luma", "하늘 휘도"),
    ("non_sky_luma", "비하늘 휘도"),
    ("sky_minus_non_sky_luma", "하늘-비하늘"),
    ("sky_chroma", "하늘 색차"),
    ("vehicle_michelson", "차량 Michelson"),
    ("vehicle_abs_weber", "차량 Weber 절댓값"),
)
FACTOR_LABELS = {"cloudiness": "Cloudiness", "sun_altitude_angle": "Sun Altitude", "fog_density": "Fog Density",
                 "fog_distance": "Fog Distance"}


def case_metrics(record):
    regions = record["regions"]
    contrast = (record.get("vehicle_contrast") or {}).get("summary", {}).get("all", {})

    def region(name, key):
        return None if regions.get(name) is None else regions[name][key]

    sky, non_sky = region("sky", "mean_luma"), region("non_sky", "mean_luma")

    return {"full_luma": region("full", "mean_luma"), "sky_luma": sky, "non_sky_luma": non_sky,
            "sky_minus_non_sky_luma": None if sky is None else round(sky - non_sky, 3),
            "sky_chroma": region("sky", "mean_chroma"),
            "vehicle_michelson": contrast.get("mean_michelson"), "vehicle_abs_weber": contrast.get("mean_abs_weber")}


def _difference(before, after):
    return None if before is None or after is None else round(after - before, 5)


def analyze_effects(records, control_record, spec):
    """
    Consecutive-case differences. Each step changes one field, so its delta is
    that field's effect at the other fields' values in that step. `noise` is the
    first case against its repeat; a delta at or below it is not distinguishable.
    """
    metrics = {r["id"]: case_metrics(r) for r in records}
    first = metrics[records[0]["id"]]
    noise = None

    if control_record is not None:
        repeat = case_metrics(control_record)
        noise = {name: None if _difference(first[name], repeat[name]) is None else abs(_difference(first[name], repeat[name]))
                 for name in first}

    steps = []

    for index in range(1, len(records)):
        previous_case, case = spec["cases"][index - 1], spec["cases"][index]
        changed = changed_fields(case, previous_case, spec)

        if len(changed) != 1:
            raise ValueError(f"{case['id']} must change exactly one field, changed {changed}")

        field = changed[0]
        before, after = metrics[previous_case["id"]], metrics[case["id"]]
        span = abs(case[field] - previous_case[field])
        deltas = {name: _difference(before[name], after[name]) for name in before}
        steps.append({
            "from": previous_case["id"], "to": case["id"], "field": field,
            "from_value": previous_case[field], "to_value": case[field], "deltas": deltas,
            "per_unit": {name: None if value is None else round(value / span, 6) for name, value in deltas.items()},
            "within_noise": {name: None if value is None or noise is None or noise[name] is None
                             else abs(value) <= noise[name] for name, value in deltas.items()},
        })

    return {"metrics": metrics, "order_control_noise": noise, "steps": steps,
            "cloud_vs_sun": cloud_vs_sun(steps)}


def cloud_vs_sun(steps):
    """Share of the combined absolute change per metric; None when neither moved or data is missing."""
    by_field = {step["field"]: step for step in steps}
    cloud, sun = by_field.get("cloudiness"), by_field.get("sun_altitude_angle")

    if cloud is None or sun is None:
        return {}

    out = {}

    for name, _label in METRIC_LABELS:
        c, s = cloud["deltas"][name], sun["deltas"][name]
        total = None if c is None or s is None else abs(c) + abs(s)
        out[name] = {"cloudiness_delta": c, "sun_altitude_delta": s,
                     "cloudiness_per_unit": cloud["per_unit"][name], "sun_altitude_per_unit": sun["per_unit"][name],
                     "cloudiness_share": round(abs(c) / total, 4) if total else None,
                     "sun_altitude_share": round(abs(s) / total, 4) if total else None,
                     "cloudiness_within_noise": cloud["within_noise"][name],
                     "sun_altitude_within_noise": sun["within_noise"][name]}

    return out


def _cell(value, digits=3, signed=False):
    if value is None:
        return "N/A"

    return f"{float(value):{'+' if signed else ''}.{digits}f}"


def _noise_cell(flag):
    return {None: "미측정", True: "노이즈 이내", False: "노이즈 초과"}[flag]


def _digits(metric):
    return 5 if metric.startswith("vehicle_") else 3


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)

    return lines


def sky_conclusion(comparison):
    """One sentence on the measured sky effect; never picks a factor the data cannot support."""
    row = comparison.get("sky_luma")

    if row is None or row["cloudiness_delta"] is None or row["sun_altitude_delta"] is None:
        return "하늘 픽셀 또는 비교 단계가 없어 Cloudiness와 Sun Altitude의 하늘 영향을 판정할 수 없다."

    if row["cloudiness_within_noise"] and row["sun_altitude_within_noise"]:
        return "두 변경 모두 하늘 휘도 변화가 순서 통제 노이즈 이내여서 어느 쪽도 영향이 있다고 볼 수 없다."

    if row["cloudiness_share"] is None:
        return "두 변경 모두 하늘 휘도를 바꾸지 않았다."

    bigger = "Cloudiness" if row["cloudiness_share"] >= row["sun_altitude_share"] else "Sun Altitude"

    return (f"하늘 휘도 변화는 Cloudiness 40→20에서 {row['cloudiness_delta']:+.3f}, "
            f"Sun Altitude 45→60에서 {row['sun_altitude_delta']:+.3f}이며, 이 측정 구간에서는 {bigger}의 변화가 더 크다"
            f" (Cloudiness {row['cloudiness_share']:.0%}, Sun Altitude {row['sun_altitude_share']:.0%}).")


def order_control_text(control):
    if control.get("status") != "checked":
        return "생략"

    return (f"{'통과' if control['passed'] else '실패'}, 평균 RGB 차이 {control['mean_abs_rgb_difference']} "
            f"(허용치 {control['tolerance']})")


def render_effect_report(meta, records, analysis, spec):
    """Korean markdown report written next to the images."""
    verification = meta["verification"]
    experiment = meta["experiment"]
    lines = ["# Town12 route_5 밝은 흰색 안개 비교", "",
             f"- 판정: {'통과' if verification['passed'] else '실패 ' + str(verification['failed_checks'])}",
             f"- 프레임: {meta['frame']['id']} ({meta['frame']['source']})",
             f"- Exposure: {experiment['exposure']} {experiment['exposure_overrides'] or ''}",
             f"- Settling Tick: {meta['args']['settle_ticks']}",
             f"- 순서 통제: {order_control_text(verification['order_control'])}", ""]

    if meta["warnings"]:
        lines += ["경고:", ""] + [f"- {w}" for w in meta["warnings"]] + [""]

    lines += ["## 조건별 측정값", ""]
    rows = []

    for record in records:
        m = analysis["metrics"][record["id"]]
        sky = record["regions"]["sky"]
        rows.append([record["id"], _cell(m["full_luma"]), _cell(m["sky_luma"]), _cell(m["non_sky_luma"]),
                     _cell(m["sky_minus_non_sky_luma"], signed=True),
                     "N/A" if sky is None else "/".join(f"{v:.1f}" for v in sky["mean_rgb"]),
                     _cell(m["sky_chroma"]), "N/A" if sky is None else f"{sky['white_ge_250']:.1%}",
                     _cell(m["vehicle_michelson"], 5), _cell(m["vehicle_abs_weber"], 5)])
    lines += _table(["ID", "전체 휘도", "하늘 휘도", "비하늘 휘도", "하늘-비하늘", "하늘 RGB", "하늘 색차", "하늘 포화",
                     "차량 Michelson", "차량 Weber 절댓값"], rows) + [""]

    contrast_bins = [key for key in ((records[0].get("vehicle_contrast") or {}).get("summary") or {}) if key != "all"]
    if contrast_bins:
        lines += ["## 40~90 m 차량 대비 (거리 구간별 Michelson, 괄호는 차량 수)", ""]
        rows = []
        for record in records:
            summary = record["vehicle_contrast"]["summary"]
            rows.append([record["id"]] + [f"{_cell(summary[k]['mean_michelson'], 5)} ({summary[k]['objects']})"
                                          for k in contrast_bins])
        lines += _table(["ID"] + contrast_bins, rows) + [""]

    lines += ["## 단계별 변화 (한 번에 한 파라미터)", ""]
    rows = []
    for step in analysis["steps"]:
        rows.append([f"{step['from']} → {step['to']}",
                     f"{FACTOR_LABELS[step['field']]} {_num(step['from_value'])}→{_num(step['to_value'])}"]
                    + [f"{_cell(step['deltas'][name], _digits(name), True)} ({_noise_cell(step['within_noise'][name])})"
                       for name, _label in METRIC_LABELS])
    lines += _table(["단계", "변경"] + [label for _name, label in METRIC_LABELS], rows) + [""]

    lines += ["## Cloudiness와 Sun Altitude의 영향", "", sky_conclusion(analysis["cloud_vs_sun"]), ""]
    rows = []
    for name, label in METRIC_LABELS:
        row = analysis["cloud_vs_sun"].get(name)
        if row is None:
            continue
        digits = _digits(name)
        share = ("N/A" if row["cloudiness_share"] is None
                 else f"{row['cloudiness_share']:.0%} / {row['sun_altitude_share']:.0%}")
        rows.append([label, _cell(row["cloudiness_delta"], digits, True), _cell(row["cloudiness_per_unit"], digits + 1, True),
                     _cell(row["sun_altitude_delta"], digits, True), _cell(row["sun_altitude_per_unit"], digits + 1, True),
                     share])
    lines += _table(["지표", "Cloud 40→20 변화", "Cloud 1단위당", "Sun 45→60 변화", "Sun 1도당", "비중 Cloud / Sun"], rows)
    lines += ["",
              "해석 시 주의:", "",
              "- Cloud 1단위당 값은 Cloudiness를 1 **낮출** 때의 변화, Sun 1도당 값은 고도를 1도 **높일** 때의 변화다.",
              "- Cloudiness 효과는 Sun 45에서, Sun Altitude 효과는 Cloudiness 20에서 측정했다. "
              "(Cloudiness 40, Sun 60) 조건이 없어 두 요인의 상호작용은 분리할 수 없다.",
              "- 비중은 이번 변경 폭(Cloudiness -20, Sun +15)에서의 값이다.",
              "- 휘도는 톤매핑 후 8-bit 값이라 물리적 복사량에 비례하지 않는다. 하늘 포화가 높으면 변화가 작게 측정된다.",
              "- `locked` 노출에서는 고정 EV 자체가 하늘을 어둡게 만들 수 있으므로, 데이터셋 밝기는 `--exposure production` 결과로 확인한다.",
              "- 태양 방위각에 대한 카메라 방향이 이 프레임 하나로 고정되어 있어 다른 진행 방향으로 일반화할 수 없다.",
              "", "## 실제 world.get_weather() 값", ""]

    fields = sorted({name for record in records for name in record["weather_read_back"]})
    rows = [[name] + [_num(record["weather_read_back"][name]) if name in record["weather_read_back"] else "N/A"
                      for record in records] for name in fields]
    lines += _table(["파라미터"] + [record["id"] for record in records], rows)
    lines += ["", "요청값과 불일치: " + (", ".join(r["id"] for r in records if r["weather_mismatch"]) or "없음"), ""]

    return "\n".join(lines)


def write_json(path, payload):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(str(tmp), str(path))


# ============================================================
# Live run
# ============================================================

class Experiment:
    """Holds the replayed scene and renders cases against it."""

    def __init__(self, args, world, replayer, frame_state, tick_timeout, stride):
        self.args, self.world, self.replayer = args, world, replayer
        self.frame_state, self.tick_timeout, self.stride = frame_state, tick_timeout, stride
        self.sensors = []

    def tick(self):
        self.replayer.apply_frame(self.frame_state)

        return self.world.tick(self.tick_timeout)

    def spawn(self, blueprint, transform):
        from src.sensors.utils import spawn_sensor

        sensor = spawn_sensor(self.world, self.replayer.ego, blueprint, transform)
        self.sensors.append(sensor)

        return sensor

    def destroy(self, sensor):
        from src.sensors.utils import destroy_sensor

        if sensor in self.sensors:
            self.sensors.remove(sensor)
        destroy_sensor(sensor)

    def destroy_all_sensors(self):
        for sensor in list(self.sensors):
            try:
                self.destroy(sensor)
            except Exception:
                traceback.print_exc()

    def capture(self, stream):
        """Tick until a render whose sensor frame is this tick's frame arrives."""
        for offset in range(1, 8 * self.stride + 1):
            frame = self.tick()
            image = stream.poll(frame)

            if image is not None:
                if int(image.frame) != int(frame):
                    raise RuntimeError(f"sensor frame {image.frame} != world frame {frame}")
                return frame, image, offset

        raise RuntimeError(f"no frame-matched image within {8 * self.stride} ticks")

    def scene(self, camera):
        snapshot = self.world.get_snapshot()
        ego = snapshot.find(self.replayer.ego.id)
        actors = {}

        for logical_id, actor in self.replayer.actors.items():
            found = snapshot.find(actor.id)
            attributes = dict(actor.attributes)
            actors[str(logical_id)] = {
                "actor_id": int(actor.id), "type_id": actor.type_id,
                "attributes": {k: attributes[k] for k in REPLAY_ATTRIBUTES if k in attributes},
                "transform": transform_to_dict((found or actor).get_transform()),
            }

        return {"snapshot_frame": int(snapshot.frame), "ego": transform_to_dict(ego.get_transform()),
                "camera": transform_to_dict(camera.get_transform()), "actors": actors}


def capture_case(exp, carla_mod, case, rgb_blueprint, camera_transform, spec=DEFAULT_SPEC):
    """One independent render: weather -> new camera -> fixed settle -> frame-matched capture."""
    requested = case_weather(case, spec)
    exp.world.set_weather(build_weather(carla_mod, case, spec))

    for _ in range(exp.args.weather_pre_ticks):
        exp.tick()

    camera = exp.spawn(rgb_blueprint, camera_transform)
    stream = FrameMatchedStream(exp.stride, exp.args.image_timeout,
                                measure=lambda img: round(mean_luma(image_bgr(img)), 3)).attach(camera)

    try:
        for _ in range(exp.args.settle_ticks):
            stream.poll(exp.tick())

        renders_before = stream.render_count
        settle_lumas = list(stream.values)
        frame, image, offset = exp.capture(stream)
        exp.replayer.verify_frame(exp.frame_state)
        scene = exp.scene(camera)
        read_back = weather_to_dict(exp.world.get_weather())
        bgr = image_bgr(image)

        from src.data.projection import CameraProjector

        projector = CameraProjector.from_live_actors(exp.replayer.ego, camera)
        attributes = dict(camera.attributes)
    finally:
        exp.destroy(camera)

    for _ in range(exp.stride):
        exp.tick()

    return {
        "id": case["id"], "requested_weather": requested, "weather_read_back": read_back,
        "weather_mismatch": weather_mismatches(requested, read_back) or None,
        "world_frame": int(frame), "sensor_frame": int(image.frame),
        "frame_matched": int(frame) == int(image.frame),
        "image_size": [int(image.width), int(image.height)],
        "settle_ticks": exp.args.settle_ticks, "capture_tick_offset": offset,
        "total_ticks_from_camera_spawn": exp.args.settle_ticks + offset,
        "renders_before_capture": renders_before,
        "settle": settle_summary(settle_lumas), "settle_luma": settle_lumas,
        "capture_mean_luma": round(mean_luma(bgr), 3), "saturation": saturation_fractions(bgr),
        "camera_attributes": attributes, "scene": scene,
        "live_K": projector.K, "live_T_camera_from_ego": projector.T_camera_from_ego,
    }, bgr


def semantic_check(exp, geometry, frame_id, camera_transform):
    from src.sensors.camera import create_semantic_blueprint

    path = Path(geometry) / "semantic" / f"{frame_name(frame_id)}.npy"

    if not path.is_file():
        return {"status": "unavailable", "passed": None, "reason": f"{path} not found"}

    sensor = exp.spawn(create_semantic_blueprint(exp.world, cfg), camera_transform)
    stream = FrameMatchedStream(exp.stride, exp.args.image_timeout).attach(sensor)

    try:
        for _ in range(4 * exp.stride):
            stream.poll(exp.tick())
        _frame, image, _offset = exp.capture(stream)
        live = image_semantic(image)
    finally:
        exp.destroy(sensor)

    return semantic_agreement(np.load(str(path), allow_pickle=False), live)


def load_contrast_inputs(geometry, frame_id, calibration):
    """(labels, semantic, depth); each None when the dataset does not have it."""
    geometry = Path(geometry)
    labels = _load_json(label_path(geometry, frame_id)) if label_path(geometry, frame_id).is_file() else None
    semantic_path = geometry / "semantic" / f"{frame_name(frame_id)}.npy"
    semantic = np.load(str(semantic_path), allow_pickle=False) if semantic_path.is_file() else None
    depth = None
    disparity_file = geometry / "disparity" / f"{frame_name(frame_id)}.png"

    if disparity_file.is_file():
        from src.data.disparity_io import disparity_to_depth, load_disparity_png

        baseline = (calibration.get("stereo") or {}).get("baseline_m", cfg.SENSOR.STEREO.BASELINE)
        fx = calibration["cameras"]["rgb_left"]["K"][0][0]
        depth = disparity_to_depth(load_disparity_png(str(disparity_file)), fx, baseline)

    return labels, semantic, depth


def attach_contrast(cases, images, labels, semantic, depth, args):
    if labels is None:
        return {"status": "unavailable", "reason": "labels/object_3d frame not found"}

    rois, skipped = build_vehicle_rois(labels, images[0].shape[:2], args.near_m, args.far_m, semantic, depth,
                                       args.min_roi_pixels)
    baseline = None

    for case, bgr in zip(cases, images):
        gray = luma(bgr)
        objects = [roi_contrast(gray, roi) for roi in rois]
        summary = summarize_contrast(objects, args.near_m, args.far_m)
        case["vehicle_contrast"] = {"objects": objects, "summary": summary}
        current = summary["all"]["mean_michelson"]

        if baseline is None:
            baseline = current

        case["vehicle_contrast"]["michelson_ratio_vs_first"] = (
            round(current / baseline, 4) if current is not None and baseline else None)

    return {"status": "computed" if rois else "no_vehicle_roi", "range_m": [args.near_m, args.far_m],
            "objects": len(rois), "skipped": skipped, "roi_kinds": sorted({r["kind"] for r in rois}),
            "luma": "Rec.601 on the 8-bit output image (display-referred, not scene radiance)"}


def build_verification(cases, control, calibration_tolerance_value, recorded_camera, frame_state, actors_info,
                       replay_summary, semantic, dataset_unchanged):
    reference = cases[0]["scene"]
    every = cases + ([control["case"]] if control and control.get("case") else [])
    cross = {c["id"]: scene_cross_problems(reference, c["scene"]) for c in every[1:]}
    record = {c["id"]: scene_vs_record_problems(c["scene"], frame_state, actors_info) for c in every}
    diffs = [calibration_difference(recorded_camera, c.pop("live_K"), c.pop("live_T_camera_from_ego")) for c in every]
    attributes = [c["camera_attributes"] for c in every]
    timing = {(c["settle_ticks"], c["capture_tick_offset"], c["renders_before_capture"]) for c in every}
    size = (int(recorded_camera["width"]), int(recorded_camera["height"]))

    result = {
        "weather_read_back_ok": all(c["weather_mismatch"] is None for c in every),
        "sensor_frames_matched": all(c["frame_matched"] for c in every),
        "image_size_ok": all(tuple(c["image_size"]) == size for c in every),
        "camera_and_scene_identical_across_cases": not any(cross.values()),
        "scene_matches_world_state": not any(record.values()),
        "world_state_replay_passed": bool(replay_summary.get("passed")),
        "camera_calibration_max_difference": max(diffs),
        "camera_calibration_tolerance": calibration_tolerance_value,
        "camera_calibration_ok": max(diffs) <= calibration_tolerance_value,
        "camera_attributes_identical": all(a == attributes[0] for a in attributes),
        "identical_settle_timing": len(timing) == 1,
        "settle_stable_all_cases": all(c["settle"]["stable"] for c in every),
        "semantic_geometry": semantic,
        "dataset_unchanged": dataset_unchanged,
        "order_control": {k: v for k, v in (control or {"status": "skipped"}).items() if k != "case"},
        "problems": {"across_cases": {k: v for k, v in cross.items() if v},
                     "vs_world_state": {k: v for k, v in record.items() if v}},
    }
    gating = ("weather_read_back_ok", "sensor_frames_matched", "image_size_ok",
              "camera_and_scene_identical_across_cases", "scene_matches_world_state", "world_state_replay_passed",
              "camera_calibration_ok", "camera_attributes_identical", "identical_settle_timing", "dataset_unchanged")
    result["passed"] = (all(result[k] for k in gating) and semantic.get("passed") is not False
                        and (control is None or control.get("passed") is not False))
    result["failed_checks"] = [k for k in gating if not result[k]]

    if semantic.get("passed") is False:
        result["failed_checks"].append("semantic_geometry")
    if control is not None and control.get("passed") is False:
        result["failed_checks"].append("order_control")

    return result


def run_guards(args, warnings):
    """Process-level refusal checks; run before touching the server."""
    if args.port == int(cfg.CARLA.PORT) and not args.allow_production_port:
        raise Refused(f"--port {args.port} is the default collection port; use a dedicated server "
                      f"or pass --allow-production-port")

    refusal, notes = collection_guard(scan_collection_processes(), args.port, args.allow_other_port_collection)
    warnings.extend(notes)

    if refusal:
        raise Refused(refusal)

    if args.host in LOCAL_HOSTS:
        refusal, notes = gpu_guard(find_server_process(args.port), args.gpu)
        warnings.extend(notes)
        if refusal:
            raise Refused(refusal)
    else:
        warnings.append(f"--host {args.host} is remote: GPU {args.gpu} and its processes could not be checked")


def run(args):
    spec = EXPERIMENTS[args.experiment]
    warnings = []
    info = inspect_dataset(args.route_root, args.town, args.near_m, args.far_m)
    warnings.extend(info["warnings"])

    if args.inspect_only:
        processes = scan_collection_processes()
        info["active_collections"] = processes
        print(json.dumps(info, indent=2, default=str))
        if processes:
            log("WARNING: dataset collection is running; do not start the render until it finishes")
        return EXIT_SETUP if info["problems"] else EXIT_OK

    try:
        if info["problems"]:
            raise Refused("dataset is not usable: " + "; ".join(info["problems"]))
        frame_id, frame_source = choose_frame(info, args.frame)
        run_guards(args, warnings)
        out = prepare_output_dir(args.output_dir, args.route_root, args.overwrite, spec["output_files"])
    except Refused as exc:
        log(f"REFUSED: {exc}")
        return EXIT_SETUP

    for note in warnings:
        log(f"WARNING: {note}")

    meta = {
        "script": TOOL, "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "running",
        "args": vars(args), "dataset": info, "frame": {"id": frame_id, "source": frame_source},
        "warnings": warnings,
    }
    log(f"frame {frame_id} ({frame_source}); output {out}")

    try:
        return _run_live(args, info, frame_id, out, meta)
    except Refused as exc:
        # Nothing was rendered; no JSON, so a retry does not need --overwrite.
        log(f"REFUSED: {exc}")
        meta["status"] = "refused"
        return EXIT_SETUP
    except Exception:
        traceback.print_exc()
        meta["status"], meta["error"] = "error", traceback.format_exc()
        return EXIT_ERROR
    finally:
        if meta["status"] != "refused":
            meta["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            write_json(out / spec["json_name"], meta)
            log(f"metadata -> {out / spec['json_name']}")


def _connect(carla_mod, args):
    client = carla_mod.Client(args.host, args.port)
    client.set_timeout(float(cfg.CARLA.TIMEOUT))

    try:
        server_version = client.get_server_version()
    except RuntimeError as exc:
        raise Refused(f"cannot reach CARLA at {args.host}:{args.port}: {exc}")

    client_version = client.get_client_version()

    if not (str(server_version).startswith(EXPECTED_CARLA_VERSION)
            and str(client_version).startswith(EXPECTED_CARLA_VERSION)):
        raise Refused(f"expected CARLA {EXPECTED_CARLA_VERSION}, client {client_version} / server {server_version}")

    return client, {"server": server_version, "client": client_version}


def _run_live(args, info, frame_id, out, meta):
    import carla
    import cv2
    from src.data.paired_validation import calibration_tolerance
    from src.sensors.camera import create_left_camera_transform, create_rgb_blueprint
    from src.simulation.environment import (
        STATIC_PEDESTRIAN_LABELS,
        STATIC_VEHICLE_LABELS,
        disable_static_traffic_objects,
        get_static_object_ids,
    )
    from src.simulation.replay import WorldStateReplayer

    spec = EXPERIMENTS[args.experiment]
    case_table = spec["cases"]
    geometry = info["geometry_root"]
    camera_cfg = cfg.SENSOR.CAMERA
    if (int(camera_cfg.WIDTH), int(camera_cfg.HEIGHT), float(camera_cfg.FOV)) != (1024, 768, 60.0):
        raise Refused(f"cfg.SENSOR.CAMERA is {camera_cfg.WIDTH}x{camera_cfg.HEIGHT} FOV {camera_cfg.FOV}")

    client, versions = _connect(carla, args)
    meta["carla"] = versions
    world = client.get_world()
    busy = world_busy_reasons(world)

    if busy:
        raise Refused("target server is in use: " + "; ".join(busy))

    available = sorted({Path(m).name for m in client.get_available_maps()})
    if args.town not in available:
        raise Refused(f"map {args.town} is not on the server: {available}")

    reloaded = not (args.reuse_world and Path(world.get_map().name).name == args.town)
    if reloaded:
        client.set_timeout(args.load_timeout)
        log(f"loading {args.town} ...")
        world = client.load_world(args.town)
    client.set_timeout(max(float(cfg.CARLA.TIMEOUT), args.tick_timeout))

    fingerprint_before = dataset_fingerprint(args.route_root, geometry, frame_id)
    reader = WorldStateReader(geometry)
    recorded_state = reader.load_frame(frame_id)
    frame_state = freeze_walker_motion(recorded_state)
    calibration = _load_json(Path(geometry) / "calibration.json")
    recorded_camera = calibration["cameras"]["rgb_left"]
    stride = int(cfg.RECORDING.STRIDE_TICKS)
    original_settings, original_weather = world.get_settings(), world.get_weather()
    disabled_ids, replayer, exp = [], None, None
    meta["frame"].update({"carla_frame": recorded_state.get("carla_frame"), "timestamp": recorded_state.get("timestamp"),
                          "actors": len(recorded_state["actors"]), "ego_transform": recorded_state["ego"]["transform"]})

    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = cfg.SIMULATION.FIXED_DELTA_SECONDS
        settings.no_rendering_mode = False
        world.apply_settings(settings)

        # Same order as production: map-embedded parked cars off before any spawn.
        disabled_ids = get_static_object_ids(world, STATIC_VEHICLE_LABELS + STATIC_PEDESTRIAN_LABELS)
        disable_static_traffic_objects(world)
        world.set_weather(build_weather(carla, case_table[0], spec))

        replayer = WorldStateReplayer(world, client, reader, EGO_BLUEPRINT,
                                      position_tolerance_m=RECORD_POS_TOL_M, rotation_tolerance_deg=RECORD_ROT_TOL_DEG)
        replayer.start(frame_state)

        for _ in range(args.map_load_ticks):
            world.tick(args.tick_timeout)

        exp = Experiment(args, world, replayer, frame_state, args.tick_timeout, stride)
        exp.tick()  # spawns the recorded actors
        camera_transform = create_left_camera_transform(cfg)

        # The anchor keeps a view at this pose so streaming does not depend on the case.
        anchor = exp.spawn(create_rgb_blueprint(world, cfg), camera_transform)
        anchor.listen(lambda _image: None)
        log(f"streaming warmup: {args.streaming_warmup_ticks} ticks")
        for _ in range(args.streaming_warmup_ticks):
            exp.tick()

        semantic = semantic_check(exp, geometry, frame_id, camera_transform)
        log(f"semantic geometry check: {semantic}")

        rgb_blueprint = create_rgb_blueprint(world, cfg)
        overrides = apply_exposure(rgb_blueprint, args.exposure, args.exposure_ev)
        cases, images = [], []

        for index, case in enumerate(case_table):
            record, bgr = capture_case(exp, carla, case, rgb_blueprint, camera_transform, spec)
            record["image"] = case["slug"] + ".png"
            if not cv2.imwrite(str(out / record["image"]), bgr):
                raise RuntimeError(f"cv2.imwrite failed: {record['image']}")
            cases.append(record)
            images.append(bgr)
            log(f"{case['slug']}: sensor frame {record['sensor_frame']}, luma {record['capture_mean_luma']}, "
                f"settle {record['settle']}")
            if record["saturation"]["white_ge_250"] > SATURATION_WARN_FRACTION:
                meta["warnings"].append(f"{case['id']}: {record['saturation']['white_ge_250']:.0%} of pixels near white")

        control, repeat_bgr = None, None
        if not args.skip_order_control:
            repeat, repeat_bgr = capture_case(exp, carla, case_table[0], rgb_blueprint, camera_transform, spec)
            repeat["id"] = case_table[0]["id"] + "_repeat"
            diff = np.abs(images[0].astype(np.int16) - repeat_bgr.astype(np.int16))
            control = {"status": "checked", "case": repeat, "mean_abs_rgb_difference": round(float(diff.mean()), 4),
                       "max_abs_rgb_difference": int(diff.max()), "tolerance": args.order_control_tolerance,
                       "passed": float(diff.mean()) <= args.order_control_tolerance}
            log(f"order control: mean abs diff {control['mean_abs_rgb_difference']} (<= {args.order_control_tolerance})")

        labels, semantic_map, depth = load_contrast_inputs(geometry, frame_id, calibration)
        contrast = attach_contrast(cases, images, labels, semantic_map, depth, args)
        analysis = None
        if spec["report_name"]:
            for record, bgr in zip(cases, images):
                record["regions"] = image_regions(bgr, semantic_map)
            if control:
                control["case"]["regions"] = image_regions(repeat_bgr, semantic_map)
                attach_contrast([control["case"]], [repeat_bgr], labels, semantic_map, depth, args)
            analysis = analyze_effects(cases, control["case"] if control else None, spec)
            if cases[0]["regions"]["sky"] is None:
                meta["warnings"].append(f"fewer than {MIN_SKY_PIXELS} sky pixels (semantic tag {SKY_SEMANTIC_TAG}) "
                                        "in this frame; sky analysis is unavailable")
        labels_text = [case_label_lines(case, case_table[i - 1] if i else None, spec) for i, case in enumerate(case_table)]
        if not cv2.imwrite(str(out / spec["grid_name"]),
                           compose_grid(images, labels_text, args.grid_scale, spec["rows"], spec["cols"])):
            raise RuntimeError(f"cv2.imwrite failed: {spec['grid_name']}")

        fingerprint_after = dataset_fingerprint(args.route_root, geometry, frame_id)
        unchanged = fingerprint_before == fingerprint_after
        tolerance = calibration_tolerance(max(abs(recorded_state["ego"]["transform"][a]) for a in ("x", "y", "z")))
        verification = build_verification(cases, control, tolerance, recorded_camera, frame_state, reader.actors,
                                          replayer.summary(), semantic, unchanged)
        if not verification["settle_stable_all_cases"]:
            meta["warnings"].append("mean luma was still changing at the end of settling in at least one case; "
                                    "see settle_luma, consider a larger --settle-ticks")
        meta.update({
            "experiment": {"name": args.experiment, "world_reloaded": reloaded, "common_weather": spec["common"],
                           "fixed_delta_seconds": cfg.SIMULATION.FIXED_DELTA_SECONDS, "record_stride_ticks": stride,
                           "sensor_tick": cfg.RECORDING.SAMPLE_INTERVAL_SECONDS, "exposure": args.exposure,
                           "exposure_overrides": overrides or None, "camera_isolation": "new RGB actor per case",
                           "walker_motion": "velocities zeroed so walking animation does not advance"},
            "cases": cases, "order_control_case": control.get("case") if control else None,
            "vehicle_contrast": contrast, "replay_summary": replayer.summary(), "verification": verification,
            "dataset_fingerprint": {"before": fingerprint_before, "after": fingerprint_after},
            "status": "ok" if verification["passed"] else "verification_failed",
        })
        if analysis is not None:
            meta["analysis"] = analysis
            (out / spec["report_name"]).write_text(render_effect_report(meta, cases, analysis, spec), encoding="utf-8")
            log(sky_conclusion(analysis["cloud_vs_sun"]))
            log(f"report -> {out / spec['report_name']}")
        if verification["passed"]:
            log("verification passed")
            return EXIT_OK

        log(f"VERIFICATION FAILED: {verification['failed_checks']}")
        return EXIT_VERIFY
    finally:
        if exp is not None:
            exp.destroy_all_sensors()
        if replayer is not None:
            replayer.destroy_all()
        for step in (lambda: world.tick(args.tick_timeout),
                     lambda: world.enable_environment_objects(disabled_ids, True) if disabled_ids else None,
                     lambda: world.set_weather(original_weather),
                     lambda: world.apply_settings(original_settings)):
            try:
                step()
            except Exception:
                traceback.print_exc()
        log("actors and sensors destroyed; weather and settings restored")


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
