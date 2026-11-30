"""
scripts/tests/diag_render_quality.py

Remote-server CARLA 0.9.15 diagnostic: which rendering stage (Mesh LOD,
Texture Streaming, TAA/AA, Motion Blur, Post-processing) degrades the RGB
image quality of vehicles / pedestrians, especially far ones?

Follow-up of scripts/tests/diag_spawn_blur_ab.py (Spawn/Destroy A/B gave a
vehicle sharpness ratio ~1.0, so Spawn/Destroy is ruled out). Here objects
are spawned ONCE and held; each mode changes exactly one rendering factor.

Isolated from the production pipeline: scripts/collect_dataset.py, src/ and
CFG/ are only imported (read-only), never modified.

Modes and how each factor is changed (see MODES below; `--list-modes`):

  [python_api]  -- applied through the sensor.camera.rgb blueprint and
                   verified by reading the attribute back from the spawned
                   sensor actor:
    baseline          production camera (src.sensors.camera.create_rgb_blueprint)
    baseline_repeat   identical to baseline; second run = render noise floor
    motion_blur_off   motion_blur_intensity=0, motion_blur_max_distortion=0
    postprocess_off   enable_postprocess_effects=false (CARLA bundles AA/TAA,
                      tonemapper, eye adaptation, bloom, DOF, motion blur, ...
                      into this one switch -> NOT a single-factor change)

  [server_launch] -- Unreal CVars / engine switches. The CARLA 0.9.15 Python
                   API has no console-command / CVar interface, so these need
                   a server restart with extra launch arguments
                   (`--print-server-command MODE`). The client cannot read
                   CVars back, so the script only verifies that the launch
                   arguments are present (Linux /proc/<pid>/cmdline when the
                   server runs on this machine, else `--server-launch-confirmed`)
                   and the compare step checks whether the images actually
                   changed vs baseline:
    lod               -ExecCmds="r.SkeletalMeshLODBias -10,r.ForceLOD 0"
    texture           -NoTextureStreaming
    aa_off            -ExecCmds="r.DefaultFeature.AntiAliasing 0,r.PostProcessAAQuality 0"

A mode that cannot be applied is refused with the reason; it never falls back
to baseline silently.

Usage (remote Ubuntu server, CARLA 0.9.15):

    python scripts/tests/diag_render_quality.py --list-modes
    python scripts/tests/diag_render_quality.py --print-server-command texture
    python scripts/tests/diag_render_quality.py --mode baseline
    python scripts/tests/diag_render_quality.py --mode compare     # offline

Outputs (<output-root>/<mode>/):
    rgb/000000.png ...   lossless RGB (carla.Image.save_to_disk, as production)
    frames.csv           per-frame sensor/sim frame, timing, image metrics
    run.json             camera attributes (requested + read back), server
                         args, world settings, layout, ROIs, applicability
    run.log              console log of the run
<output-root>/compare.csv, compare_summary.json, compare_rois/*.png (compare)

Not named test_*.py on purpose: it needs a live server and must not be
picked up by `python -m unittest discover`.
"""

import argparse
import csv
import json
import math
import os
import queue
import shutil
import sys
import time
import traceback
from collections import namedtuple
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
# Same as scripts/collect_dataset.py: src.simulation.spawn_policy imports
# src.navigation.route, which needs <CARLA_ROOT>/PythonAPI/carla (agents.*).
sys.path.insert(0, str(Path(os.environ.get("CARLA_ROOT", r"C:\CARLA")) / "PythonAPI" / "carla"))

from CFG.config import cfg  # noqa: E402
from scripts.tests import diag_spawn_blur_ab as ab  # noqa: E402  (reused, unchanged)

MAX_FRAMES = 50
DEFAULT_OUTPUT_ROOT = "outputs/diag_render_quality"
DEFAULT_TOWN = "Town01"
DEFAULT_WEATHER = "day_clear"
CANNY_LOW, CANNY_HIGH = 50, 150
HF_CUTOFF = 0.25  # cycles/pixel (= half Nyquist)

# Server command used for every mode; server_launch modes append their args.
SERVER_BASE_ARGS = ["/Game/Carla/Maps/Town01", "-RenderOffScreen", "-quality-level=Epic"]

MODES = {
    "baseline": {
        "kind": "python_api", "camera_overrides": {},
        "description": "production RGB camera, CARLA default post-processing",
    },
    "baseline_repeat": {
        "kind": "python_api", "camera_overrides": {},
        "description": "identical to baseline; measures run-to-run render noise floor",
    },
    "motion_blur_off": {
        "kind": "python_api",
        "camera_overrides": {"motion_blur_intensity": "0.0", "motion_blur_max_distortion": "0.0"},
        "description": "only motion blur disabled (camera blueprint attributes)",
    },
    "postprocess_off": {
        "kind": "python_api",
        "camera_overrides": {"enable_postprocess_effects": "false"},
        "description": "CARLA post-process switch off (bundle: AA/TAA, tonemapper, exposure, bloom, "
                       "DOF, motion blur, ...; not single-factor)",
    },
    "lod": {
        "kind": "server_launch", "camera_overrides": {},
        "server_args": ['-ExecCmds="r.SkeletalMeshLODBias -10,r.ForceLOD 0"'],
        "required_tokens": ["r.SkeletalMeshLODBias -10", "r.ForceLOD 0"],
        "description": "force highest mesh LOD (vehicles/walkers are skeletal meshes)",
    },
    "texture": {
        "kind": "server_launch", "camera_overrides": {},
        "server_args": ["-NoTextureStreaming"],
        "required_tokens": ["-NoTextureStreaming"],
        "description": "texture streaming disabled (all mips resident)",
    },
    "aa_off": {
        "kind": "server_launch", "camera_overrides": {},
        "server_args": ['-ExecCmds="r.DefaultFeature.AntiAliasing 0,r.PostProcessAAQuality 0"'],
        "required_tokens": ["r.DefaultFeature.AntiAliasing 0", "r.PostProcessAAQuality 0"],
        "description": "TAA/AA disabled via renderer CVars",
    },
}
MODE_ORDER = list(MODES)
# Any of these on the server command line contaminates a python_api mode.
DIAG_SERVER_TOKENS = sorted({t for m in MODES.values() for t in m.get("required_tokens", [])})

# Fixed layout relative to the ego lane waypoint (same in every mode). lane:
#   "ego"      -> ego lane center
#   "adjacent" -> neighbouring driving lane, same direction preferred, else
#                 the opposite-direction lane (Town01 roads: 1 lane each way)
#   "curb"     -> right edge of the right-most driving lane + lateral_m
# Near objects are placed so they do not occlude the far ones.
DEFAULT_OBJECTS = (
    {"name": "veh_near", "blueprint": "vehicle.tesla.model3", "distance_m": 12.0, "lane": "adjacent", "lateral_m": 0.0},
    {"name": "veh_far", "blueprint": "vehicle.lincoln.mkz_2020", "distance_m": 40.0, "lane": "ego", "lateral_m": 0.0},
    {"name": "ped_near", "blueprint": "walker.pedestrian.0001", "distance_m": 9.0, "lane": "curb", "lateral_m": 1.5},
    {"name": "ped_far", "blueprint": "walker.pedestrian.0001", "distance_m": 25.0, "lane": "curb", "lateral_m": 1.5},
)

FRAME_FIELDS = [
    "frame_index", "mode", "tick_frames", "capture_world_frame", "sensor_frame", "frame_match",
    "sensor_timestamp_s", "tick_return_wall_s", "receive_wall_s", "receive_latency_s",
    "ticks_since_spawn", "objects_alive", "max_pose_error_m", "png",
    "lapvar_full", "lapvar_norm_full", "edge_density_full", "hf_ratio_full", "mean_gray_full",
    "roi_metrics",
]

Received = namedtuple("Received", "frame image wall")


class ModeNotApplicable(Exception):
    """The requested mode cannot be applied as specified; nothing was run."""


# ============================================================
# CLI
# ============================================================

def frames_arg(value):
    n = int(value)

    if not 1 <= n <= MAX_FRAMES:
        raise argparse.ArgumentTypeError(f"--frames must be in [1, {MAX_FRAMES}], got {n}")

    return n


def warmup_arg(value):
    n = int(value)

    if not 2 <= n <= 2000:
        raise argparse.ArgumentTypeError(f"--warmup-ticks must be in [2, 2000], got {n}")

    return n


def distance_arg(value):
    d = float(value)

    if not 1.0 <= d <= 150.0:
        raise argparse.ArgumentTypeError(f"distance must be in [1, 150] m, got {d}")

    return d


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="RGB render-quality diagnostic: LOD / texture streaming / TAA / post-processing (CARLA 0.9.15).")
    parser.add_argument("--mode", choices=MODE_ORDER + ["compare"],
                        help="capture mode, or compare = offline report from saved runs")
    parser.add_argument("--list-modes", action="store_true", help="print modes, how they are applied, and exit")
    parser.add_argument("--print-server-command", metavar="MODE", choices=MODE_ORDER,
                        help="print the exact CARLA server launch command for MODE and exit")
    parser.add_argument("--carla-sh", default="./CarlaUE4.sh", help="server launcher shown by --print-server-command")
    parser.add_argument("--frames", type=frames_arg, default=MAX_FRAMES, help=f"captured frames (1..{MAX_FRAMES})")
    parser.add_argument("--warmup-ticks", type=warmup_arg, default=40,
                        help="world ticks after object spawn before frame 0 (same for every mode)")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--host", default=cfg.CARLA.HOST)
    parser.add_argument("--port", type=int, default=cfg.CARLA.PORT)
    parser.add_argument("--town", default=DEFAULT_TOWN)
    parser.add_argument("--weather", default=DEFAULT_WEATHER)
    parser.add_argument("--ego-spawn-index", type=int, default=0)
    parser.add_argument("--far-vehicle-distance", type=distance_arg, default=40.0)
    parser.add_argument("--far-pedestrian-distance", type=distance_arg, default=25.0)
    parser.add_argument("--reload-world", choices=["if-different", "always"], default="if-different",
                        help="if-different: load_world only when the current map is not --town "
                             "(keep the same policy for every mode)")
    parser.add_argument("--server-launch-confirmed", action="store_true",
                        help="server_launch modes: confirm the server was restarted with "
                             "--print-server-command MODE (needed when /proc cannot be inspected)")
    parser.add_argument("--server-args", default=None,
                        help="optional: the server launch arguments as used, recorded in run.json and "
                             "checked for the mode's required tokens")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing mode directory / compare output")

    args = parser.parse_args(argv)

    if not (args.mode or args.list_modes or args.print_server_command):
        parser.error("one of --mode, --list-modes, --print-server-command is required")

    if args.far_vehicle_distance <= DEFAULT_OBJECTS[0]["distance_m"]:
        parser.error("--far-vehicle-distance must exceed the near vehicle distance (12 m)")

    if args.far_pedestrian_distance <= DEFAULT_OBJECTS[2]["distance_m"]:
        parser.error("--far-pedestrian-distance must exceed the near pedestrian distance (9 m)")

    return args


def object_specs(args):
    far = {"veh_far": args.far_vehicle_distance, "ped_far": args.far_pedestrian_distance}

    return [dict(spec, distance_m=far.get(spec["name"], spec["distance_m"])) for spec in DEFAULT_OBJECTS]


def server_command(mode, port, carla_sh="./CarlaUE4.sh"):
    args = SERVER_BASE_ARGS + [f"-carla-rpc-port={port}"] + MODES[mode].get("server_args", [])

    return " ".join([carla_sh] + args)


def list_modes_text(port):
    lines = []

    for name in MODE_ORDER:
        m = MODES[name]
        how = (", ".join(f"{k}={v}" for k, v in m["camera_overrides"].items()) or "production camera") \
            if m["kind"] == "python_api" else " ".join(m["server_args"])
        lines.append(f"{name:16s} [{m['kind']}] {m['description']}\n{'':16s}  apply: {how}")

    lines.append(f"\nserver command (python_api modes): {server_command('baseline', port)}")

    return "\n".join(lines)


# ============================================================
# Applicability (no CARLA needed)
# ============================================================

def _norm_attr(value):
    s = str(value).strip().lower()

    try:
        return repr(float(s))
    except ValueError:
        return s


def detect_server_cmdline(port, proc_root="/proc"):
    """
    Best effort: argv of the local CarlaUE4 process serving `port` from
    /proc/<pid>/cmdline. None when not inspectable (Windows, remote host,
    container, ambiguous). Only valid when --host is this machine.
    """
    root = Path(proc_root)

    if not root.is_dir():
        return None

    candidates = []

    for entry in root.iterdir():
        if not entry.name.isdigit():
            continue

        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue

        argv = [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]

        if not argv or "CarlaUE4-" not in Path(argv[0]).name:
            continue

        ports = [a.split("=", 1)[1] for a in argv
                 if a.startswith(("-carla-rpc-port=", "-carla-port=", "-carla-world-port="))]
        candidates.append((argv, ports))

    explicit = [argv for argv, ports in candidates if str(port) in ports]

    if len(explicit) == 1:
        return explicit[0]

    implicit = [argv for argv, ports in candidates if not ports]

    if not explicit and port == 2000 and len(implicit) == 1:
        return implicit[0]

    return None


def check_server_args(mode, cmdline_text):
    """Problems with the server command line for `mode` (empty list = ok)."""
    spec = MODES[mode]

    if spec["kind"] == "server_launch":
        return [f"server command line lacks '{t}'" for t in spec["required_tokens"] if t not in cmdline_text]

    return [f"server command line contains diagnostic setting '{t}' (restart with the baseline command)"
            for t in DIAG_SERVER_TOKENS if t in cmdline_text]


def check_mode_applicable(mode, camera_bp, detected_argv, declared_args, launch_confirmed):
    """
    Raise ModeNotApplicable if `mode` cannot be applied exactly as specified.
    Returns a dict describing how each requirement was established.
    """
    spec = MODES[mode]
    problems = []
    status = {"kind": spec["kind"], "camera_overrides": {}, "server_args": {}}

    for attr, value in spec["camera_overrides"].items():
        if not camera_bp.has_attribute(attr):
            problems.append(f"camera blueprint {camera_bp.id} has no attribute '{attr}' on this server")
        else:
            status["camera_overrides"][attr] = {"requested": value, "verification": "pending_actor_readback"}

    sources = []

    if detected_argv is not None:
        sources.append(("proc_cmdline", " ".join(detected_argv)))

    if declared_args:
        sources.append(("declared --server-args", declared_args))

    for source, text in sources:
        problems += [f"{p} [{source}]" for p in check_server_args(mode, text)]

    if spec["kind"] == "server_launch":
        if detected_argv is not None:
            verification = "launch_args_verified_in_proc_cmdline"
        elif launch_confirmed:
            verification = "user_confirmed_unverified"
        else:
            verification = None
            problems.append(
                "server launch arguments cannot be inspected (/proc not available for this host) and "
                "--server-launch-confirmed was not given"
            )

        status["server_args"] = {
            "required_tokens": spec["required_tokens"], "verification": verification,
            "cvar_readback": "not possible: CARLA 0.9.15 Python API cannot read Unreal CVars; "
                             "effect is checked from images by --mode compare",
        }
    else:
        status["server_args"] = {
            "verification": "proc_cmdline_clean" if detected_argv is not None else "unverified",
        }

    if problems:
        hint = ""

        if spec["kind"] == "server_launch" or any("diagnostic setting" in p for p in problems):
            hint = f"\n  restart the server with:\n    {server_command(mode, '<port>')}"

        raise ModeNotApplicable(f"mode '{mode}' refused:\n  - " + "\n  - ".join(problems) + hint)

    return status


def verify_actor_attributes(requested, actor_attributes):
    """Compare requested camera overrides with the spawned sensor's attributes."""
    result, failures = {}, []

    for attr, value in requested.items():
        actual = actor_attributes.get(attr)
        ok = actual is not None and _norm_attr(actual) == _norm_attr(value)
        result[attr] = {"requested": value, "actor_value": actual,
                        "verification": "actor_readback_ok" if ok else "actor_readback_mismatch"}

        if not ok:
            failures.append(f"{attr}: requested {value}, sensor reports {actual}")

    return result, failures


# ============================================================
# Image metrics (no CARLA needed)
# ============================================================

def gray_u8(gray):
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def edge_map(gray):
    import cv2

    return cv2.Canny(gray_u8(gray), CANNY_LOW, CANNY_HIGH) > 0


def high_freq_ratio(gray, cutoff=HF_CUTOFF):
    """Share of (Hann-windowed) spectral power above `cutoff` cycles/pixel."""
    g = np.asarray(gray, dtype=np.float64)
    h, w = g.shape

    if h < 8 or w < 8:
        return None

    spec = np.abs(np.fft.fft2((g - g.mean()) * np.outer(np.hanning(h), np.hanning(w)))) ** 2
    r = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :])
    total = spec[r > 0].sum()

    return round(float(spec[r >= cutoff].sum() / total), 5) if total > 0 else None


def region_metrics(gray, edges, box):
    if box is None:
        return None

    x0, y0, x1, y1 = box
    g = gray[y0:y1, x0:x1]
    lapvar = ab.laplacian_variance(g)
    var = float(g.var())

    return {
        "bbox": list(box), "area_px": int((x1 - x0) * (y1 - y0)),
        "lapvar": round(lapvar, 3),
        "lapvar_norm": round(lapvar / var, 5) if var > 1e-6 and not math.isnan(lapvar) else None,
        "edge_density": round(float(edges[y0:y1, x0:x1].mean()), 5),
        "hf_ratio": high_freq_ratio(g),
        "mean_gray": round(float(g.mean()), 3),
    }


def image_metrics(rgb, rois):
    """{"full": {...}, <roi name>: {...} or None}"""
    gray = ab.to_gray(rgb)
    edges = edge_map(gray)
    out = {"full": region_metrics(gray, edges, [0, 0, gray.shape[1], gray.shape[0]])}

    for name, box in rois.items():
        out[name] = region_metrics(gray, edges, box)

    return out


# ============================================================
# CARLA run
# ============================================================

class Tee:
    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, data):
        self.stream.write(data)
        self.file.write(data)

    def flush(self):
        self.stream.flush()
        self.file.flush()


def _adjacent_driving(wp):
    same, other = [], []

    for side in (wp.get_left_lane(), wp.get_right_lane()):
        if ab._driving(side):
            (same if ab._same_direction(side, wp) else other).append(side)

    return (same or other or [None])[0]


def build_layout(world, ego_wp, specs):
    """Deterministic object poses from map waypoints (identical in every mode)."""
    import carla
    from src.simulation.detection_spawn import VEHICLE_GROUND_LABELS
    from src.simulation.spawn_policy import (
        WALKER_GROUND_LABELS,
        WALKER_GROUND_PROBE_HEIGHT_M,
        WALKER_GROUND_SEARCH_DISTANCE_M,
    )

    layout = []

    for spec in specs:
        ahead = ego_wp.next(spec["distance_m"])

        if not ahead:
            raise RuntimeError(f"no waypoint {spec['distance_m']} m ahead of ego for {spec['name']}")

        wp = ahead[0]
        lane = spec["lane"]

        if lane == "adjacent":
            adj = _adjacent_driving(wp)

            if adj is None:
                raise RuntimeError(f"{spec['name']}: no adjacent driving lane; try another --ego-spawn-index")

            wp = adj
        elif lane == "curb":
            wp = ab._rightmost_driving(wp)

        tf = wp.transform
        right = tf.get_right_vector()
        lateral = spec["lateral_m"] + (wp.lane_width * 0.5 if lane == "curb" else 0.0)
        x = tf.location.x + right.x * lateral
        y = tf.location.y + right.y * lateral
        z = tf.location.z
        labels = WALKER_GROUND_LABELS if spec["blueprint"].startswith("walker.") else VEHICLE_GROUND_LABELS
        hit = world.ground_projection(
            carla.Location(x=x, y=y, z=z + WALKER_GROUND_PROBE_HEIGHT_M), WALKER_GROUND_SEARCH_DISTANCE_M,
        )

        layout.append({
            **spec, "x": x, "y": y, "yaw": tf.rotation.yaw,
            "ground_z": hit.location.z if hit is not None else z,
            "ground_label": str(hit.label) if hit is not None else None,
            "ground_label_ok": bool(hit is not None and hit.label in labels),
            "lane_id": wp.lane_id, "road_id": wp.road_id,
        })

    return layout


def prepare_mode_dir(output_root, mode, overwrite):
    mode_dir = Path(output_root) / mode
    # A previously refused run left only its log/reason: safe to replace.
    refused_only = (mode_dir / "REFUSED.txt").exists() and not (mode_dir / "frames.csv").exists() \
        and not any((mode_dir / "rgb").glob("*.png"))

    if mode_dir.exists() and any(mode_dir.iterdir()):
        if not (overwrite or refused_only):
            raise SystemExit(f"{mode_dir} is not empty; pass --overwrite to replace it")

        shutil.rmtree(mode_dir)

    (mode_dir / "rgb").mkdir(parents=True, exist_ok=True)

    return mode_dir


def _settings_dict(s):
    return {k: getattr(s, k) for k in (
        "synchronous_mode", "fixed_delta_seconds", "no_rendering_mode", "substepping",
        "max_substep_delta_time", "max_substeps", "deterministic_ragdolls",
    ) if hasattr(s, k)}


def _weather_dict(w):
    return {k: getattr(w, k) for k in dir(w) if not k.startswith("_") and isinstance(getattr(w, k), (int, float))}


def run_capture(args):
    mode_dir = prepare_mode_dir(args.output_root, args.mode, args.overwrite)
    log_file = open(mode_dir / "run.log", "w", encoding="utf-8")
    stdout, stderr = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = Tee(stdout, log_file), Tee(stderr, log_file)

    try:
        print(f"[diag] {time.strftime('%Y-%m-%d %H:%M:%S')} argv: {' '.join(sys.argv)}")
        return _run_capture(args, mode_dir)
    finally:
        sys.stdout, sys.stderr = stdout, stderr
        log_file.close()


def _run_capture(args, mode_dir):
    import carla
    from src.data.projection import CameraProjector
    from src.sensors.camera import create_left_camera_transform, create_rgb_blueprint
    from src.sensors.utils import destroy_sensor, spawn_sensor
    from src.simulation.vehicle import destroy_vehicle, spawn_ego
    from src.simulation.weather import apply_weather

    spec = MODES[args.mode]
    stride = int(cfg.RECORDING.STRIDE_TICKS)
    width, height = int(cfg.SENSOR.CAMERA.WIDTH), int(cfg.SENSOR.CAMERA.HEIGHT)

    client = carla.Client(args.host, args.port)
    client.set_timeout(cfg.CARLA.TIMEOUT)
    server_version = client.get_server_version()
    print(f"[diag] mode={args.mode} client {client.get_client_version()} / server {server_version}")

    # --- applicability: decided before the world is touched ---
    world = client.get_world()
    detected_argv = detect_server_cmdline(args.port) if args.host in ("localhost", "127.0.0.1") else None
    camera_bp = create_rgb_blueprint(world, cfg)

    try:
        applicability = check_mode_applicable(
            args.mode, camera_bp, detected_argv, args.server_args, args.server_launch_confirmed)
    except ModeNotApplicable as exc:
        print(f"[diag] {exc}".replace("<port>", str(args.port)))
        (mode_dir / "REFUSED.txt").write_text(str(exc).replace("<port>", str(args.port)) + "\n", encoding="utf-8")
        return 2

    if detected_argv is None:
        print("[diag] WARNING: server launch arguments not inspectable from this client; "
              "recorded as unverified")
    elif not any(a.startswith("-quality-level=Epic") for a in detected_argv):
        print("[diag] WARNING: server not started with -quality-level=Epic")

    for attr, value in spec["camera_overrides"].items():
        camera_bp.set_attribute(attr, value)

    # --- world ---
    reloaded = False

    if args.reload_world == "always" or Path(world.get_map().name).name != args.town:
        world = client.load_world(args.town)
        reloaded = True

    foreign = [a.type_id for a in world.get_actors() if a.type_id.startswith(("vehicle.", "walker.", "sensor."))]

    if foreign:
        msg = (f"refused: {len(foreign)} pre-existing vehicles/walkers/sensors in the world "
               f"({sorted(set(foreign))[:5]}); use --reload-world always or restart the server")
        print(f"[diag] {msg}")
        (mode_dir / "REFUSED.txt").write_text(msg + "\n", encoding="utf-8")
        return 2

    original_settings = world.get_settings()
    original_weather = world.get_weather()
    frames_file = open(mode_dir / "frames.csv", "w", newline="", encoding="utf-8")
    frames_writer = csv.DictWriter(frames_file, fieldnames=FRAME_FIELDS)
    frames_writer.writeheader()

    ego = camera = None
    objects = []
    exit_code = 1

    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = cfg.SIMULATION.FIXED_DELTA_SECONDS
        settings.no_rendering_mode = False
        world.apply_settings(settings)
        weather = apply_weather(world, args.weather)

        world_map = world.get_map()
        ego_tf = world_map.get_spawn_points()[args.ego_spawn_index]
        ego = spawn_ego(world, ego_tf)
        ego.set_simulate_physics(False)  # parked: camera pose identical every frame

        camera_rel_tf = create_left_camera_transform(cfg)
        camera = spawn_sensor(world, ego, camera_bp, camera_rel_tf)
        image_queue = queue.Queue()
        camera.listen(lambda img: image_queue.put(Received(img.frame, img, time.time())))

        readback, failures = verify_actor_attributes(spec["camera_overrides"], camera.attributes)
        applicability["camera_overrides"] = readback

        if failures:
            raise ModeNotApplicable(f"mode '{args.mode}' refused: sensor did not accept overrides: {failures}")

        specs = object_specs(args)
        names = [s["name"] for s in specs]
        layout = build_layout(world, world_map.get_waypoint(ego_tf.location), specs)
        library = world.get_blueprint_library()
        blueprints = {obj["name"]: ab.prepare_object_blueprint(library, obj["blueprint"]) for obj in layout}
        objects = ab.spawn_layout(world, client, blueprints, layout)  # once, held for the whole run
        spawn_frame = world.get_snapshot().frame

        last_sensor_frame = None

        for _ in range(args.warmup_ticks):
            got, _ticks = ab.tick_until_image(world, image_queue, None, 1, 0.0, 0.5)

            if got is not None:
                last_sensor_frame = got.frame

        projector = CameraProjector.from_live_actors(ego, camera)
        rois = ab.object_rois(projector, ego, objects, names, width, height)

        for name, box in rois.items():
            if box is None:
                print(f"[diag] WARNING: {name} not fully inside the image; try another --ego-spawn-index "
                      "or distance")

        run_info = {
            "mode": args.mode, "mode_description": spec["description"], "frames": args.frames,
            "town": args.town, "map": world_map.name, "world_reloaded": reloaded,
            "weather_condition": args.weather, "weather": _weather_dict(weather),
            "client_version": client.get_client_version(), "server_version": server_version,
            "server": {
                "host": args.host, "port": args.port,
                "proc_cmdline": detected_argv, "declared_args": args.server_args,
                "launch_confirmed_flag": args.server_launch_confirmed,
                "expected_command": server_command(args.mode, args.port),
            },
            "applicability": applicability,
            "fixed_delta_seconds": cfg.SIMULATION.FIXED_DELTA_SECONDS, "record_stride_ticks": stride,
            "warmup_ticks": args.warmup_ticks, "spawn_world_frame": spawn_frame,
            "ego_spawn_index": args.ego_spawn_index, "ego_transform": ab.transform_dict(ego_tf),
            "camera": {
                "blueprint": camera_bp.id, "relative_transform": ab.transform_dict(camera_rel_tf),
                "world_transform": ab.transform_dict(camera.get_transform()),
                "blueprint_attributes": {a.id: str(a) for a in camera_bp},
                "actor_attributes": dict(camera.attributes),
                "overrides": spec["camera_overrides"],
                "K": projector.K.tolist(),
            },
            "layout": layout, "rois_frame0": rois,
            "applied_settings": _settings_dict(world.get_settings()),
            "original_settings": _settings_dict(original_settings),
            "original_weather": _weather_dict(original_weather),
            "start_wall_time": time.time(),
        }
        run_json = mode_dir / "run.json"
        run_json.write_text(json.dumps(run_info, indent=2, default=str), encoding="utf-8")
        expected_frame = None if last_sensor_frame is None else last_sensor_frame + stride
        mismatches = 0

        for frame_index in range(args.frames):
            got, tick_frames = ab.tick_until_image(world, image_queue, expected_frame, 3 * stride, 10.0, 0.5)
            tick_wall = time.time()

            if got is None:
                raise RuntimeError(f"no RGB image within {3 * stride} ticks for frame {frame_index}")

            image = got.image
            expected_frame = image.frame + stride
            png = mode_dir / "rgb" / f"{frame_index:06d}.png"
            image.save_to_disk(str(png))
            metrics = image_metrics(ab.image_to_rgb(image), rois)
            full = metrics.pop("full")
            match = image.frame == tick_frames[-1]
            mismatches += 0 if match else 1

            frames_writer.writerow({
                "frame_index": frame_index, "mode": args.mode,
                "tick_frames": " ".join(map(str, tick_frames)),
                "capture_world_frame": tick_frames[-1], "sensor_frame": image.frame, "frame_match": match,
                "sensor_timestamp_s": f"{image.timestamp:.6f}",
                "tick_return_wall_s": f"{tick_wall:.6f}", "receive_wall_s": f"{got.wall:.6f}",
                "receive_latency_s": f"{got.wall - tick_wall:.6f}",
                "ticks_since_spawn": image.frame - spawn_frame,
                "objects_alive": sum(1 for a in objects if a.is_alive),
                "max_pose_error_m": ab.max_pose_error(objects, layout),
                "png": f"rgb/{png.name}",
                "lapvar_full": full["lapvar"], "lapvar_norm_full": full["lapvar_norm"],
                "edge_density_full": full["edge_density"], "hf_ratio_full": full["hf_ratio"],
                "mean_gray_full": full["mean_gray"],
                "roi_metrics": json.dumps(metrics, sort_keys=True),
            })
            frames_file.flush()
            print(f"[diag] {args.mode} frame {frame_index:02d} sensor_frame={image.frame} match={match} "
                  f"lapvar_full={full['lapvar']}")

        run_info.update(end_wall_time=time.time(), frame_mismatches=mismatches)
        run_json.write_text(json.dumps(run_info, indent=2, default=str), encoding="utf-8")
        print(f"[diag] done: {args.frames} frames -> {mode_dir} (frame mismatches: {mismatches})")
        exit_code = 0
    except ModeNotApplicable as exc:
        print(f"[diag] {exc}")
        (mode_dir / "REFUSED.txt").write_text(str(exc) + "\n", encoding="utf-8")
        exit_code = 2
    except Exception:
        traceback.print_exc()
    finally:
        try:
            if camera is not None:
                destroy_sensor(camera)

            ab.destroy_actors(client, [a for a in objects if a.is_alive])

            if ego is not None:
                destroy_vehicle(ego)

            world.tick()
        except Exception:
            traceback.print_exc()
        finally:
            world.apply_settings(original_settings)
            world.set_weather(original_weather)
            frames_file.close()
            print("[diag] actors/sensor destroyed, world settings and weather restored")

    return exit_code


# ============================================================
# Offline compare
# ============================================================

CONSISTENCY_KEYS = ("map", "weather_condition", "ego_transform", "fixed_delta_seconds", "record_stride_ticks",
                    "warmup_ticks", "frames", "server_version", "rois_frame0")
METRIC_KEYS = ("lapvar", "lapvar_norm", "edge_density", "hf_ratio", "mean_gray")


def _layout_key(layout):
    return [(o["name"], o["blueprint"], round(o["x"], 3), round(o["y"], 3), round(o.get("final_z", 0.0), 3))
            for o in layout or []]


def setup_consistency(run, base, mode):
    out = {k: run.get(k) == base.get(k) for k in CONSISTENCY_KEYS}
    out["layout"] = _layout_key(run.get("layout")) == _layout_key(base.get("layout"))
    cam, bcam = run.get("camera", {}), base.get("camera", {})
    out["camera_transform"] = cam.get("relative_transform") == bcam.get("relative_transform")
    intended = set(MODES[mode]["camera_overrides"])
    a, b = cam.get("actor_attributes", {}), bcam.get("actor_attributes", {})
    diff = sorted(k for k in set(a) | set(b) if k not in intended and k != "role_name" and a.get(k) != b.get(k))
    out["camera_attributes_except_intended"] = not diff

    if diff:
        out["camera_attribute_differences"] = diff

    out["all_frames_match"] = run.get("frame_mismatches") == 0
    out["all_ok"] = all(v for k, v in out.items() if isinstance(v, bool))

    return out


def _median(values):
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]

    return round(float(np.median(vals)), 5) if vals else None


def _ratio(a, b):
    return round(a / b, 4) if a is not None and b else None


def load_runs(root):
    runs = {}

    for mode in MODE_ORDER:
        d = root / mode

        if (d / "run.json").exists() and (d / "frames.csv").exists():
            with open(d / "frames.csv", newline="", encoding="utf-8") as f:
                rows = {int(r["frame_index"]): r for r in csv.DictReader(f)}

            runs[mode] = {"dir": d, "run": json.loads((d / "run.json").read_text(encoding="utf-8")), "rows": rows}

    return runs


def _mode_frames(runs, mode, rois, base_imgs):
    """Per-frame metrics with baseline ROIs plus abs diff vs baseline."""
    per_region = {name: {k: [] for k in METRIC_KEYS + ("mad",)} for name in ["full"] + list(rois)}
    imgs = {}

    for idx, row in sorted(runs[mode]["rows"].items()):
        img = ab.load_png_rgb(runs[mode]["dir"] / row["png"]).astype(np.int16)
        imgs[idx] = img
        metrics = image_metrics(img, rois)
        base = base_imgs.get(idx)
        diff = np.abs(img - base) if base is not None else None

        for name, m in metrics.items():
            if m is None:
                continue

            for k in METRIC_KEYS:
                per_region[name][k].append(m[k])

            x0, y0, x1, y1 = m["bbox"]
            per_region[name]["mad"].append(float(diff[y0:y1, x0:x1].mean()) if diff is not None else None)

    return per_region, imgs


def write_roi_montage(out_dir, rois, mode_imgs):
    import cv2

    out_dir.mkdir(exist_ok=True)

    for name, box in rois.items():
        if box is None:
            continue

        x0, y0, x1, y1 = box
        scale = max(1, int(round(192 / max(1, y1 - y0))))
        tiles = []

        for mode, img in mode_imgs.items():
            crop = np.ascontiguousarray(img[y0:y1, x0:x1, ::-1].astype(np.uint8))
            crop = cv2.resize(crop, ((x1 - x0) * scale, (y1 - y0) * scale), interpolation=cv2.INTER_NEAREST)
            label = np.zeros((22, crop.shape[1], 3), np.uint8)
            cv2.putText(label, mode, (2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            tiles.append(np.vstack([label, crop]))
            tiles.append(np.full((tiles[-1].shape[0], 4, 3), 128, np.uint8))

        cv2.imwrite(str(out_dir / f"{name}.png"), np.hstack(tiles[:-1]))


def interpretation_notes(mode, regions, effect):
    notes = []
    full = regions.get("full", {})

    if MODES[mode]["kind"] == "server_launch" and effect is False:
        notes.append("no image change vs baseline beyond the noise floor: the server setting was most likely "
                     "NOT in effect (Shipping build ignored it or CARLA's quality-level overrode it), "
                     "or the factor has no influence here; do not draw conclusions from this mode")

    if mode in ("aa_off", "postprocess_off"):
        if any((r.get("lapvar_ratio_vs_baseline") or 0) > 1.1 for r in regions.values()):
            notes.append("higher Laplacian variance with AA disabled is expected and partly aliasing "
                         "(stair-stepping/sparkle), not more detail; inspect compare_rois/*.png")

    if mode == "postprocess_off" and full.get("mean_gray_delta_vs_baseline") is not None \
            and abs(full["mean_gray_delta_vs_baseline"]) > 2.0:
        notes.append("brightness/tone changed (tonemapper/exposure off): raw lapvar and fixed-threshold edge "
                     "density are contrast dependent; prefer lapvar_norm and hf_ratio")

    if mode == "postprocess_off":
        notes.append("bundle switch: a change here does not identify which post-process stage is responsible")

    for name, r in regions.items():
        trend = r.get("lapvar_trend_last_over_first")

        if name != "full" and trend is not None and abs(trend - 1.0) > 0.1:
            notes.append(f"{name}: sharpness changed {trend:.2f}x from first to last frames within the run "
                         "(temporal convergence: texture streaming or TAA history)")

    return notes


def run_compare(args):
    root = Path(args.output_root)
    out_csv, out_json = root / "compare.csv", root / "compare_summary.json"

    if (out_csv.exists() or out_json.exists()) and not args.overwrite:
        raise SystemExit(f"{out_csv} / {out_json} exist; pass --overwrite to replace them")

    runs = load_runs(root)

    if "baseline" not in runs:
        raise SystemExit(f"missing {root / 'baseline'} (run.json + frames.csv); run --mode baseline first")

    base_run = runs["baseline"]["run"]
    rois = {k: v for k, v in (base_run.get("rois_frame0") or {}).items()}
    _, base_imgs = _mode_frames(runs, "baseline", {}, {})
    stats = {mode: _mode_frames(runs, mode, rois, base_imgs) for mode in runs}

    noise = {}

    if "baseline_repeat" in stats:
        for name, vals in stats["baseline_repeat"][0].items():
            noise[name] = _median(vals["mad"])

    rows, summary_modes = [], {}

    for mode in runs:
        per_region, _ = stats[mode]
        base_region = stats["baseline"][0]
        regions = {}
        effect_any = False

        for name, vals in per_region.items():
            if not vals["lapvar"]:
                continue

            med = {k: _median(vals[k]) for k in METRIC_KEYS}
            bmed = {k: _median(base_region[name][k]) for k in METRIC_KEYS}
            lap = vals["lapvar"]
            k = max(1, min(10, len(lap) // 3))
            floor = noise.get(name)
            threshold = max(0.05 if name == "full" else 0.5, 3.0 * floor if floor is not None else 0.0)
            mad = _median(vals["mad"])
            effect = None if mode == "baseline" else bool(mad is not None and mad > threshold)
            effect_any = effect_any or bool(effect)
            box = rois.get(name) if name != "full" else None
            region = {
                "area_px": (box[2] - box[0]) * (box[3] - box[1]) if box else None,
                **{f"{key}_median": med[key] for key in METRIC_KEYS},
                "lapvar_ratio_vs_baseline": _ratio(med["lapvar"], bmed["lapvar"]),
                "lapvar_norm_ratio_vs_baseline": _ratio(med["lapvar_norm"], bmed["lapvar_norm"]),
                "edge_density_delta_vs_baseline": round(med["edge_density"] - bmed["edge_density"], 5)
                if med["edge_density"] is not None and bmed["edge_density"] is not None else None,
                "hf_ratio_delta_vs_baseline": round(med["hf_ratio"] - bmed["hf_ratio"], 5)
                if med["hf_ratio"] is not None and bmed["hf_ratio"] is not None else None,
                "mean_gray_delta_vs_baseline": round(med["mean_gray"] - bmed["mean_gray"], 3),
                "mean_abs_diff_vs_baseline": mad, "noise_floor_mad": floor,
                "effect_threshold_mad": round(threshold, 4), "effect_detected": effect,
                "lapvar_trend_last_over_first": _ratio(float(np.mean(lap[-k:])), float(np.mean(lap[:k])))
                if len(lap) >= 2 else None,
            }
            regions[name] = region
            rows.append({"mode": mode, "region": name, "frames": len(lap), **region})

        run = runs[mode]["run"]
        summary_modes[mode] = {
            "kind": MODES[mode]["kind"], "description": MODES[mode]["description"],
            "applicability": run.get("applicability"),
            "setup_consistency_vs_baseline": setup_consistency(run, base_run, mode),
            "effect_detected_vs_baseline": None if mode == "baseline" else effect_any,
            "regions": regions,
            "notes": interpretation_notes(mode, regions, None if mode == "baseline" else effect_any),
        }

    if not rows:
        raise SystemExit("no frames to compare")

    root.mkdir(parents=True, exist_ok=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    last = {mode: stats[mode][1][max(stats[mode][1])] for mode in runs if stats[mode][1]}
    write_roi_montage(root / "compare_rois", rois, last)

    summary = {
        "modes_found": list(runs), "modes_missing": [m for m in MODE_ORDER if m not in runs],
        "rois_from": "baseline/run.json rois_frame0 (projected 3D bbox, same ROI for every mode)",
        "noise_floor_source": "baseline_repeat" if noise else "none (run --mode baseline_repeat for a "
                                                              "measured floor; fixed thresholds used)",
        "metric_notes": {
            "lapvar": "variance of 4-neighbour Laplacian (contrast dependent)",
            "lapvar_norm": "lapvar / intensity variance (less sensitive to tone/exposure changes)",
            "edge_density": f"share of Canny({CANNY_LOW},{CANNY_HIGH}) edge pixels in the region",
            "hf_ratio": f"share of spectral power above {HF_CUTOFF} cycles/px (detail OR aliasing)",
        },
        "modes": summary_modes,
    }
    out_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps({m: {"effect": s["effect_detected_vs_baseline"],
                          "setup_ok": s["setup_consistency_vs_baseline"]["all_ok"],
                          "lapvar_ratio": {r: v["lapvar_ratio_vs_baseline"] for r, v in s["regions"].items()}}
                      for m, s in summary_modes.items()}, indent=2))
    print(f"[diag] {out_csv}, {out_json}, {root / 'compare_rois'}")

    return 0


def main(argv=None):
    args = parse_args(argv)

    if args.list_modes:
        print(list_modes_text(args.port))
        return 0

    if args.print_server_command:
        print(server_command(args.print_server_command, args.port, args.carla_sh))
        return 0

    if args.mode == "compare":
        return run_compare(args)

    return run_capture(args)


if __name__ == "__main__":
    sys.exit(main())
