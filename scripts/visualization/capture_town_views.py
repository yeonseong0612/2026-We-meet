"""
capture_town_views.py

Paper figure tool (Figure 1): one oblique bird's-eye perspective RGB view per
CARLA town used for dataset generation.

This is a standalone visualization tool. It is NOT part of the dataset
pipeline (scripts/collect_dataset.py) and never imports or modifies it. It
only reuses:

    routes/<town>.xml                 town key -> CARLA map name
                                      (e.g. Town10 -> Town10HD), the same
                                      lookup collect_dataset.py's
                                      resolve_carla_map_name() does
    src/simulation/weather.py         make_weather("day_clear") =
                                      ClearNoon with wind_intensity 0
                                      (static vegetation), the production
                                      canonical weather

Modes
-----
interactive : load a town, set Clear Noon, the user flies the CARLA
              spectator (server window) to the desired view, presses Enter
              in this terminal; an RGB camera is spawned at the exact
              spectator transform and a stabilized high-resolution frame is
              saved together with the pose.
pose        : re-capture from a saved camera_poses.json (headless OK, e.g.
              CarlaUE4 -RenderOffScreen). Reproduces the saved composition.

Rendering stabilization (Large Maps, Town12 in particular)
---------------------------------------------------------
* The spectator is moved to the capture transform before the camera is
  spawned: Large Map tile streaming follows the hero vehicle, or the
  spectator when no hero exists.
* Warm-up: --warmup-ticks server frames AND --settle-seconds wall time
  (texture/LOD streaming is time-driven) before any frame is used.
* The first --discard-frames sensor frames are always discarded.
* Optional convergence check (--stability-check, default ON for Large
  Maps): consecutive frames are compared until the mean absolute
  difference stays below --stability-threshold (LOD / texture pop-in has
  finished), bounded by --stability-max-samples.
* Every frame wait has a timeout (--frame-timeout); the client RPC timeout
  is raised to --render-timeout around the capture (the first 4K render on a
  Large Map can take minutes).
* no_rendering_mode is detected (error, or --disable-no-rendering).
* The world is never put into / taken out of synchronous mode behind
  another client's back: if the world is already synchronous on entry the
  script stops (another client probably owns world.tick()), unless
  --force-async is given.
* Sensors are always destroyed; changed world settings and weather are
  restored on exit (also on Ctrl+C / errors).

The rendering quality itself (Epic vs Low, LOD bias, foliage culling) is a
SERVER launch setting (CarlaUE4 -quality-level=Epic); the Python API cannot
change or query it. Launch the server with -quality-level=Epic for figures.

Examples
--------
    python scripts/visualization/capture_town_views.py --mode interactive \
        --towns Town01 Town02 Town03 Town05 Town07 Town10 Town12

    python scripts/visualization/capture_town_views.py --mode pose \
        --pose-file outputs/paper_figures/town_views/camera_poses.json
"""

from __future__ import print_function

import argparse
import datetime
import json
import math
import os
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

import carla  # noqa: E402

from src.simulation.weather import make_weather  # noqa: E402


# ============================================================
# Defaults
# ============================================================

DEFAULT_TOWNS = ["Town01", "Town02", "Town03", "Town05", "Town07", "Town10", "Town12"]

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "paper_figures" / "town_views"
DEFAULT_ROUTES_DIR = PROJECT_ROOT / "routes"
POSE_FILE_NAME = "camera_poses.json"
POSE_SCHEMA_VERSION = 1

DEFAULT_WIDTH = 3840
DEFAULT_HEIGHT = 2160
DEFAULT_FOV = 80.0
DEFAULT_WEATHER = "day_clear"   # src/simulation/weather.py: ClearNoon, wind 0
DEFAULT_WARMUP_TICKS = 100
DEFAULT_LARGE_MAP_WARMUP_TICKS = 300
DEFAULT_SETTLE_SECONDS = 3.0
DEFAULT_LARGE_MAP_SETTLE_SECONDS = 15.0
DEFAULT_DISCARD_FRAMES = 5
DEFAULT_INIT_HEIGHT = 60.0
DEFAULT_INIT_PITCH = -40.0
DEFAULT_INIT_YAW = 0.0
DEFAULT_SYNC_DELTA_SECONDS = 0.05   # cfg.SIMULATION.FIXED_DELTA_SECONDS

# CARLA Large Maps (tile streaming). Override with --large-map / --no-large-map.
LARGE_MAPS = {"Town11", "Town12", "Town13"}

# Same field list as src/simulation/replay.py weather_to_dict() (not
# imported: replay.py pulls in the whole data/projection stack).
WEATHER_FIELDS = (
    "cloudiness", "precipitation", "precipitation_deposits",
    "wind_intensity", "sun_azimuth_angle", "sun_altitude_angle",
    "fog_density", "fog_distance", "fog_falloff", "wetness",
    "scattering_intensity", "mie_scattering_scale",
    "rayleigh_scattering_scale", "dust_storm",
)


# ============================================================
# CLI
# ============================================================

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Capture oblique bird's-eye RGB views of CARLA towns for paper figures.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--timeout", type=float, default=60.0, help="Normal client RPC timeout (s).")
    p.add_argument("--load-timeout", type=float, default=600.0,
                   help="Client timeout while client.load_world() runs (Large Maps take minutes).")
    p.add_argument("--render-timeout", type=float, default=300.0,
                   help="Client timeout around sensor capture (first 4K render on a Large Map is slow).")

    p.add_argument("--mode", choices=["interactive", "pose"], default="interactive")
    p.add_argument("--towns", nargs="+", default=None,
                   help="Town keys (routes/<key>.xml). Interactive default: %s. "
                        "Pose mode default: every town in --pose-file." % " ".join(DEFAULT_TOWNS))
    p.add_argument("--pose-file", default=None,
                   help="Pose mode: camera_poses.json to reproduce. Interactive mode: optional file "
                        "whose saved poses are used as starting spectator poses "
                        "(default: <output-dir>/camera_poses.json if it exists).")
    p.add_argument("--output-dir", default=None,
                   help="Image/JSON output dir. Default: %s (pose mode: the pose file's dir)."
                        % DEFAULT_OUTPUT_DIR)

    p.add_argument("--routes-dir", default=str(DEFAULT_ROUTES_DIR),
                   help="Route XML dir used for the town key -> CARLA map name lookup.")
    p.add_argument("--map", dest="map_overrides", action="append", default=[], metavar="KEY=MAP",
                   help="Explicit town key -> CARLA map name, e.g. Town10=Town10HD_Opt (repeatable).")
    p.add_argument("--reload-map", action="store_true",
                   help="Always client.load_world(), even if the map is already loaded.")

    # Image. None = 'not given' so pose mode can keep the saved value.
    p.add_argument("--width", type=int, default=None, help="Default %d." % DEFAULT_WIDTH)
    p.add_argument("--height", type=int, default=None, help="Default %d." % DEFAULT_HEIGHT)
    p.add_argument("--fov", type=float, default=None, help="Default %.0f deg." % DEFAULT_FOV)
    p.add_argument("--camera-attr", action="append", default=[], metavar="KEY=VALUE",
                   help="Extra sensor.camera.rgb blueprint attribute, e.g. motion_blur_intensity=0 (repeatable).")

    p.add_argument("--weather", default=None,
                   help="Condition name understood by src/simulation/weather.py make_weather() "
                        "(day_clear = ClearNoon, wind 0). Default %s." % DEFAULT_WEATHER)
    p.add_argument("--weather-param", action="append", default=[], metavar="FIELD=VALUE",
                   help="Override one carla.WeatherParameters field after --weather, "
                        "e.g. sun_azimuth_angle=135 (repeatable).")

    # Stabilization.
    p.add_argument("--warmup-ticks", type=int, default=None,
                   help="Server frames to wait before capturing. Default %d (Large Maps: at least %d)."
                        % (DEFAULT_WARMUP_TICKS, DEFAULT_LARGE_MAP_WARMUP_TICKS))
    p.add_argument("--settle-seconds", type=float, default=None,
                   help="Minimum wall time after the camera is placed before capturing. "
                        "Default %.0f (Large Maps: at least %.0f)."
                        % (DEFAULT_SETTLE_SECONDS, DEFAULT_LARGE_MAP_SETTLE_SECONDS))
    p.add_argument("--discard-frames", type=int, default=DEFAULT_DISCARD_FRAMES,
                   help="Sensor frames always discarded after spawning the camera.")
    p.add_argument("--frame-timeout", type=float, default=120.0,
                   help="Max seconds to wait for any single sensor frame / server tick.")
    p.add_argument("--stability-check", dest="stability_check", action="store_true", default=None,
                   help="Wait until consecutive frames stop changing (default: on for Large Maps).")
    p.add_argument("--no-stability-check", dest="stability_check", action="store_false")
    p.add_argument("--stability-threshold", type=float, default=0.002,
                   help="Mean |frame_k - frame_k-1| / 255 on a downsampled gray image.")
    p.add_argument("--stability-consecutive", type=int, default=3)
    p.add_argument("--stability-interval-ticks", type=int, default=10)
    p.add_argument("--stability-max-samples", type=int, default=60)
    p.add_argument("--large-map", dest="large_map", action="store_true", default=None,
                   help="Force Large Map stabilization defaults (auto: %s)." % ", ".join(sorted(LARGE_MAPS)))
    p.add_argument("--no-large-map", dest="large_map", action="store_false")
    p.add_argument("--tile-stream-distance", type=float, default=None,
                   help="Large Maps: temporarily set world settings tile_stream_distance (m); "
                        "restored on exit. Default: leave unchanged.")

    # World ownership.
    p.add_argument("--tick-mode", choices=["async", "sync"], default="async",
                   help="async: never tick, wait for server frames (required for interactive). "
                        "sync (pose mode only): temporarily enable synchronous mode and tick "
                        "ourselves; restored on exit.")
    p.add_argument("--force-async", action="store_true",
                   help="If the world is already in synchronous mode (another client may own "
                        "ticks), switch it to async anyway. Original settings restored on exit.")
    p.add_argument("--disable-no-rendering", action="store_true",
                   help="If no_rendering_mode is on, turn it off temporarily (restored on exit).")
    p.add_argument("--keep-weather", action="store_true",
                   help="Do not restore the pre-run weather on exit.")

    # Initial interactive pose.
    p.add_argument("--init-height", type=float, default=DEFAULT_INIT_HEIGHT,
                   help="Initial spectator height above the map centre (interactive start only).")
    p.add_argument("--init-pitch", type=float, default=DEFAULT_INIT_PITCH)
    p.add_argument("--init-yaw", type=float, default=DEFAULT_INIT_YAW)

    args = p.parse_args(argv)

    if args.mode == "pose" and not args.pose_file:
        p.error("--mode pose requires --pose-file")

    if args.mode == "interactive" and args.tick_mode == "sync":
        p.error("--tick-mode sync is not supported in interactive mode (the spectator can only "
                "be flown while the server runs freely).")

    return args


# ============================================================
# Small helpers
# ============================================================

def log(msg):
    print("[capture] %s" % msg, flush=True)


def warn(msg):
    print("[capture][WARN] %s" % msg, flush=True)


def parse_key_value_list(items, what):
    out = {}

    for item in items:
        if "=" not in item:
            raise SystemExit("Invalid %s %r (expected KEY=VALUE)" % (what, item))
        key, value = item.split("=", 1)
        out[key.strip()] = value.strip()

    return out


def short_map_name(name):
    """'Carla/Maps/Town10HD' / '/Game/Carla/Maps/Town10HD' -> 'Town10HD'."""
    return str(name).replace("\\", "/").rstrip("/").split("/")[-1]


def now_iso():
    return datetime.datetime.now().replace(microsecond=0).isoformat()


def transform_to_dict(tf):
    return {
        "location": {"x": float(tf.location.x), "y": float(tf.location.y), "z": float(tf.location.z)},
        "rotation": {"pitch": float(tf.rotation.pitch), "yaw": float(tf.rotation.yaw),
                     "roll": float(tf.rotation.roll)},
    }


def dict_to_transform(d):
    loc = d["location"]
    rot = d["rotation"]
    return carla.Transform(
        carla.Location(x=float(loc["x"]), y=float(loc["y"]), z=float(loc["z"])),
        carla.Rotation(pitch=float(rot["pitch"]), yaw=float(rot["yaw"]), roll=float(rot.get("roll", 0.0))),
    )


def format_transform(tf):
    return ("x=%.2f y=%.2f z=%.2f | pitch=%.2f yaw=%.2f roll=%.2f"
            % (tf.location.x, tf.location.y, tf.location.z,
               tf.rotation.pitch, tf.rotation.yaw, tf.rotation.roll))


def weather_to_dict(weather):
    return {name: float(getattr(weather, name)) for name in WEATHER_FIELDS if hasattr(weather, name)}


def weather_from_dict(params):
    weather = carla.WeatherParameters()
    for name, value in params.items():
        if hasattr(weather, name):
            setattr(weather, name, float(value))
        else:
            warn("weather field %r is not supported by this CARLA client; ignored" % name)
    return weather


def build_weather(condition, param_overrides):
    weather = make_weather(condition)

    for name, value in param_overrides.items():
        if not hasattr(weather, name):
            raise SystemExit("Unknown carla.WeatherParameters field: %r" % name)
        setattr(weather, name, float(value))

    return weather


def look_at_pose(center, height, pitch_deg, yaw_deg):
    """
    Camera pose `height` m above `center` whose optical axis hits `center`
    (pitch < 0 looks down). Used only for the initial interactive spectator.
    """
    pitch = max(-89.0, min(-5.0, float(pitch_deg)))
    horizontal = height / math.tan(math.radians(-pitch))
    yaw = math.radians(yaw_deg)

    return carla.Transform(
        carla.Location(
            x=center.x - horizontal * math.cos(yaw),
            y=center.y - horizontal * math.sin(yaw),
            z=center.z + height,
        ),
        carla.Rotation(pitch=pitch, yaw=float(yaw_deg), roll=0.0),
    )


# ============================================================
# Pose file
# ============================================================

def load_pose_file(path):
    path = Path(path)

    if not path.is_file():
        return {"schema_version": POSE_SCHEMA_VERSION, "towns": {}}

    with open(str(path), "r", encoding="utf-8") as f:
        data = json.load(f)

    if "towns" not in data or not isinstance(data["towns"], dict):
        raise SystemExit("%s: missing 'towns' object -- not a camera_poses.json" % path)

    return data


def write_pose_file(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")

    with open(str(tmp), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")

    os.replace(str(tmp), str(path))


def relpath_posix(target, start):
    try:
        return Path(os.path.relpath(str(target), str(start))).as_posix()
    except ValueError:  # different drive on Windows
        return Path(target).as_posix()


# ============================================================
# Town key -> CARLA map
# ============================================================

def resolve_map_name(town_key, routes_dir, overrides):
    """
    Same rule as scripts/collect_dataset.py resolve_carla_map_name(): the
    map is the single `town` attribute declared in routes/<key>.xml.
    """
    if town_key in overrides:
        return overrides[town_key]

    xml_path = Path(routes_dir) / ("%s.xml" % town_key)

    if not xml_path.is_file():
        return None

    towns = {r.attrib.get("town") for r in ET.parse(str(xml_path)).getroot().findall("route")}
    towns.discard(None)

    if len(towns) != 1:
        raise SystemExit("%s declares %d different town values: %s" % (xml_path, len(towns), sorted(towns)))

    return next(iter(towns))


# ============================================================
# Sensor frame holder (keeps ONLY the newest frame: a 4K BGRA frame is
# ~33 MB, a queue would accumulate gigabytes during warm-up)
# ============================================================

class LatestFrame(object):

    def __init__(self):
        self._cond = threading.Condition()
        self._image = None
        self.count = 0

    def __call__(self, image):
        with self._cond:
            self._image = image
            self.count += 1
            self._cond.notify_all()

    def wait_for(self, min_frame=None, min_count=None, timeout=10.0):
        deadline = time.time() + timeout

        with self._cond:
            while True:
                ok = self._image is not None
                if ok and min_frame is not None:
                    ok = self._image.frame >= min_frame
                if ok and min_count is not None:
                    ok = self.count >= min_count
                if ok:
                    return self._image

                remaining = deadline - time.time()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)


def image_to_gray_small(image, stride=8):
    arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
    small = arr[::stride, ::stride, :3].astype(np.float32)
    return small.mean(axis=2)


def mean_abs_diff(a, b):
    return float(np.mean(np.abs(a - b)) / 255.0)


# ============================================================
# World session: owns every change made to the server, restores it
# ============================================================

class WorldSession(object):

    def __init__(self, client, args):
        self.client = client
        self.args = args
        self.world = client.get_world()
        self._original_settings = None
        self._original_weather = None
        self._settings_world_id = None
        self._sync_active = False   # True only while WE put the world in sync mode

    # ---------------- map ----------------

    def current_map_name(self):
        return short_map_name(self.world.get_map().name)

    def check_not_owned_by_other_client(self):
        settings = self.world.get_settings()

        if not settings.synchronous_mode:
            return

        if not self.args.force_async:
            raise SystemExit(
                "The CARLA world is in SYNCHRONOUS mode: another client (e.g. a running "
                "collect_dataset.py) probably controls world.tick(). Stop it first. If no other "
                "client is running (a crashed client left sync mode on), re-run with --force-async.")

        warn("world is synchronous on entry; --force-async: switching to async (restored on exit)")
        self._remember_settings()
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        self.world.apply_settings(settings)

    def ensure_map(self, map_name):
        if not self.args.reload_map and self.current_map_name() == map_name:
            log("map %s already loaded" % map_name)
            return self.world

        available = [short_map_name(m) for m in self.client.get_available_maps()]

        if map_name not in available:
            raise SystemExit("Map %r is not available on this server. Available: %s"
                             % (map_name, ", ".join(sorted(available))))

        self.check_not_owned_by_other_client()
        # load_world() replaces the episode and resets its settings to the
        # server defaults (reset_settings=True), so nothing of the old world
        # is restored here -- re-applying e.g. synchronous_mode right before
        # a map load would only risk blocking the server.
        self._original_settings = None
        self._original_weather = None
        self._sync_active = False

        log("loading %s (timeout %.0f s) ..." % (map_name, self.args.load_timeout))
        t0 = time.time()
        self.client.set_timeout(self.args.load_timeout)
        try:
            self.world = self.client.load_world(map_name)
        finally:
            self.client.set_timeout(self.args.timeout)
        log("loaded %s in %.1f s" % (map_name, time.time() - t0))

        self.wait_ticks(10)

        return self.world

    # ---------------- settings ----------------

    def _remember_settings(self):
        if self._original_settings is None:
            self._original_settings = self.world.get_settings()
            self._settings_world_id = self.world.id

    def prepare_rendering(self, large_map):
        settings = self.world.get_settings()
        changed = False

        if settings.no_rendering_mode:
            if not self.args.disable_no_rendering:
                raise SystemExit(
                    "no_rendering_mode is ON: the RGB camera would not render the scene. "
                    "Re-run with --disable-no-rendering (restored on exit) or disable it on the "
                    "server (e.g. PythonAPI/util/config.py --rendering).")
            warn("no_rendering_mode was ON -> temporarily OFF")
            settings.no_rendering_mode = False
            changed = True

        enable_sync = self.args.tick_mode == "sync" and not settings.synchronous_mode
        if enable_sync:
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = DEFAULT_SYNC_DELTA_SECONDS
            changed = True

        if self.args.tile_stream_distance is not None:
            if large_map:
                settings.tile_stream_distance = float(self.args.tile_stream_distance)
                changed = True
            else:
                log("--tile-stream-distance ignored (not a Large Map)")

        if changed:
            self._remember_settings()
            self.world.apply_settings(settings)
            if enable_sync:
                self._sync_active = True

        s = self.world.get_settings()
        log("settings: synchronous=%s no_rendering=%s tile_stream_distance=%s actor_active_distance=%s"
            % (s.synchronous_mode, s.no_rendering_mode,
               getattr(s, "tile_stream_distance", "n/a"), getattr(s, "actor_active_distance", "n/a")))

    def set_weather(self, weather):
        if self._original_weather is None:
            self._original_weather = self.world.get_weather()
        self.world.set_weather(weather)

    def restore(self):
        world = self.world

        if self._original_settings is not None and self._settings_world_id == world.id:
            try:
                world.apply_settings(self._original_settings)
                log("world settings restored")
            except Exception as exc:  # noqa: BLE001
                warn("could not restore world settings: %s" % exc)
        self._original_settings = None
        self._sync_active = False

        if self._original_weather is not None and not self.args.keep_weather:
            try:
                world.set_weather(self._original_weather)
                log("weather restored")
            except Exception as exc:  # noqa: BLE001
                warn("could not restore weather: %s" % exc)
        self._original_weather = None

    # ---------------- ticking ----------------

    def tick(self):
        """
        One server frame; returns its frame id. world.tick() is called only
        while this script itself enabled synchronous mode; otherwise it just
        waits for the next frame the server produces on its own.
        """
        if self._sync_active:
            return self.world.tick(self.args.frame_timeout)
        snapshot = self.world.wait_for_tick(self.args.frame_timeout)
        return snapshot.frame

    def wait_ticks(self, n):
        frame = None
        for _ in range(max(0, int(n))):
            frame = self.tick()
        return frame


# ============================================================
# Capture
# ============================================================

def warn_about_hero_vehicles(world):
    heroes = [a for a in world.get_actors().filter("vehicle.*") if a.attributes.get("role_name") == "hero"]
    if heroes:
        warn("%d actor(s) with role_name=hero exist (ids %s). Large Map tiles stream around the hero, "
             "NOT around the spectator/camera -- the view may show unloaded/low-LOD tiles. Remove "
             "stale hero vehicles first." % (len(heroes), [a.id for a in heroes]))


def capture(session, transform, out_path, cam_cfg, stab_cfg):
    """
    Spawns a free RGB camera at `transform`, stabilizes, saves one PNG.
    Returns a dict of capture diagnostics.
    """
    world = session.world
    args = session.args

    bp = world.get_blueprint_library().find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(cam_cfg["width"]))
    bp.set_attribute("image_size_y", str(cam_cfg["height"]))
    bp.set_attribute("fov", str(cam_cfg["fov"]))
    bp.set_attribute("sensor_tick", "0.0")

    for key, value in cam_cfg["attributes"].items():
        if not bp.has_attribute(key):
            raise SystemExit("sensor.camera.rgb has no attribute %r" % key)
        bp.set_attribute(key, str(value))

    # Streaming / LOD follow the spectator when no hero exists.
    world.get_spectator().set_transform(transform)

    holder = LatestFrame()
    camera = None
    t_start = time.time()
    diag = {}

    session.client.set_timeout(max(args.timeout, args.render_timeout))

    try:
        camera = world.spawn_actor(bp, transform)
        camera.listen(holder)
        session.tick()
        log("camera %d spawned (%dx%d, fov %.1f); warming up: >= %d ticks and >= %.1f s"
            % (camera.id, cam_cfg["width"], cam_cfg["height"], cam_cfg["fov"],
               stab_cfg["warmup_ticks"], stab_cfg["settle_seconds"]))

        # ---- warm-up: tick count AND wall time ----
        ticks = 0
        last_report = time.time()
        while ticks < stab_cfg["warmup_ticks"] or (time.time() - t_start) < stab_cfg["settle_seconds"]:
            session.tick()
            ticks += 1
            if time.time() - last_report > 10.0:
                log("  warm-up: %d ticks, %.0f s, %d frames received" % (ticks, time.time() - t_start, holder.count))
                last_report = time.time()

        # ---- discard the first sensor frames unconditionally ----
        deadline = time.time() + args.frame_timeout
        while holder.count <= args.discard_frames:
            if time.time() > deadline:
                raise RuntimeError("camera delivered only %d frames after %d ticks -- is the server rendering?"
                                   % (holder.count, ticks))
            session.tick()
            ticks += 1

        diag["warmup_ticks_done"] = ticks
        diag["frames_received_during_warmup"] = holder.count

        # ---- optional convergence check ----
        diag["stability"] = None
        if stab_cfg["enabled"]:
            diag["stability"] = wait_until_stable(session, holder, stab_cfg)

        # ---- final, guaranteed-fresh frame ----
        target_frame = session.tick()
        image = holder.wait_for(min_frame=target_frame, timeout=args.frame_timeout)

        if image is None:
            raise RuntimeError("no camera frame >= %d within %.0f s" % (target_frame, args.frame_timeout))

        if image.width != cam_cfg["width"] or image.height != cam_cfg["height"]:
            raise RuntimeError("camera returned %dx%d, requested %dx%d"
                               % (image.width, image.height, cam_cfg["width"], cam_cfg["height"]))

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        image.save_to_disk(str(out_path))

        diag.update({
            "frame": int(image.frame),
            "sim_timestamp": float(image.timestamp),
            "frames_received_total": holder.count,
            "capture_wall_seconds": round(time.time() - t_start, 2),
        })
        log("saved %s (frame %d, %.1f s)" % (out_path, image.frame, diag["capture_wall_seconds"]))
        return diag

    finally:
        session.client.set_timeout(args.timeout)
        if camera is not None:
            try:
                camera.stop()
            except Exception:  # noqa: BLE001
                pass
            try:
                camera.destroy()
            except Exception as exc:  # noqa: BLE001
                warn("camera destroy failed: %s" % exc)
            if session._sync_active:
                try:
                    session.tick()
                except Exception:  # noqa: BLE001
                    pass


def wait_until_stable(session, holder, stab_cfg):
    timeout = session.args.frame_timeout
    previous = None
    previous_frame = -1
    streak = 0
    diffs = []

    for sample in range(stab_cfg["max_samples"]):
        frame_id = session.wait_ticks(stab_cfg["interval_ticks"])
        image = holder.wait_for(min_frame=max(previous_frame + 1, frame_id or 0), timeout=timeout)

        if image is None:
            raise RuntimeError("stability check: no new frame within %.0f s" % timeout)

        gray = image_to_gray_small(image)
        previous_frame = image.frame

        if previous is not None:
            d = mean_abs_diff(gray, previous)
            diffs.append(round(d, 6))
            streak = streak + 1 if d < stab_cfg["threshold"] else 0
            if streak >= stab_cfg["consecutive"]:
                log("  stable after %d samples (last diff %.5f)" % (sample + 1, d))
                return {"stable": True, "samples": sample + 1, "diffs": diffs}

        previous = gray

    warn("image did not converge within %d samples (diffs tail: %s). Moving actors from other clients, "
         "or ongoing streaming? Capturing anyway; inspect the image."
         % (stab_cfg["max_samples"], diffs[-5:]))
    return {"stable": False, "samples": stab_cfg["max_samples"], "diffs": diffs}


# ============================================================
# Per-town configuration
# ============================================================

def is_large_map(map_name, args):
    if args.large_map is not None:
        return bool(args.large_map)
    return map_name in LARGE_MAPS


def stabilization_config(map_name, args, saved=None):
    saved = saved or {}
    large = is_large_map(map_name, args)

    warmup = args.warmup_ticks
    if warmup is None:
        warmup = saved.get("warmup_ticks")
    if warmup is None:
        warmup = DEFAULT_LARGE_MAP_WARMUP_TICKS if large else DEFAULT_WARMUP_TICKS

    settle = args.settle_seconds
    if settle is None:
        settle = saved.get("settle_seconds")
    if settle is None:
        settle = DEFAULT_LARGE_MAP_SETTLE_SECONDS if large else DEFAULT_SETTLE_SECONDS

    enabled = args.stability_check if args.stability_check is not None else large

    return {
        "large_map": large,
        "warmup_ticks": int(warmup),
        "settle_seconds": float(settle),
        "enabled": bool(enabled),
        "threshold": float(args.stability_threshold),
        "consecutive": int(args.stability_consecutive),
        "interval_ticks": int(args.stability_interval_ticks),
        "max_samples": int(args.stability_max_samples),
    }


def camera_config(args, saved=None):
    saved = saved or {}
    image = saved.get("image", {})

    attrs = dict(saved.get("camera_attributes", {}))
    attrs.update(parse_key_value_list(args.camera_attr, "--camera-attr"))

    return {
        "width": int(args.width if args.width is not None else image.get("width", DEFAULT_WIDTH)),
        "height": int(args.height if args.height is not None else image.get("height", DEFAULT_HEIGHT)),
        "fov": float(args.fov if args.fov is not None else image.get("fov", DEFAULT_FOV)),
        "attributes": attrs,
    }


def weather_config(args, saved=None):
    """Returns (condition_label, carla.WeatherParameters)."""
    overrides = parse_key_value_list(args.weather_param, "--weather-param")
    saved_weather = (saved or {}).get("weather")

    if args.weather is None and saved_weather and saved_weather.get("parameters"):
        weather = weather_from_dict(saved_weather["parameters"])
        for name, value in overrides.items():
            setattr(weather, name, float(value))
        return saved_weather.get("condition", "saved"), weather

    condition = args.weather or DEFAULT_WEATHER
    return condition, build_weather(condition, overrides)


def initial_spectator_pose(world, args, saved=None):
    if saved and "location" in saved and "rotation" in saved:
        return dict_to_transform(saved), "saved pose"

    spawn_points = world.get_map().get_spawn_points()

    if spawn_points:
        xs = [sp.location.x for sp in spawn_points]
        ys = [sp.location.y for sp in spawn_points]
        zs = [sp.location.z for sp in spawn_points]
        center = carla.Location(x=float(np.median(xs)), y=float(np.median(ys)), z=float(np.median(zs)))
    else:
        center = carla.Location(0.0, 0.0, 0.0)

    return look_at_pose(center, args.init_height, args.init_pitch, args.init_yaw), \
        "map centre (median spawn point), height %.0f m, pitch %.0f" % (args.init_height, args.init_pitch)


def build_pose_entry(town_key, map_name, world, transform, cam_cfg, condition, weather, stab_cfg,
                     discard_frames, image_path, json_dir, diag, client, mode):
    entry = {"town": town_key, "map_name": map_name, "carla_map": world.get_map().name}
    entry.update(transform_to_dict(transform))
    entry.update({
        "image": {"width": cam_cfg["width"], "height": cam_cfg["height"], "fov": cam_cfg["fov"],
                  "format": "png"},
        "camera_attributes": cam_cfg["attributes"],
        "weather": {"condition": condition, "parameters": weather_to_dict(weather)},
        "warmup_ticks": stab_cfg["warmup_ticks"],
        "settle_seconds": stab_cfg["settle_seconds"],
        "discard_frames": int(discard_frames),
        "stability_check": stab_cfg["enabled"],
        "large_map": stab_cfg["large_map"],
        "output_image": relpath_posix(image_path, json_dir),
        "output_image_abs": str(Path(image_path).resolve()),
        "capture": diag,
        "capture_mode": mode,
        "captured_at": now_iso(),
        "carla_client_version": client.get_client_version(),
        "carla_server_version": client.get_server_version(),
    })
    return entry


# ============================================================
# Modes
# ============================================================

def prepare_town(session, town_key, map_name, weather):
    session.ensure_map(map_name)
    large = is_large_map(map_name, session.args)
    session.prepare_rendering(large)
    session.set_weather(weather)
    if large:
        warn_about_hero_vehicles(session.world)
    session.wait_ticks(5)


INTERACTIVE_HELP = """
  In the CARLA server window, fly the spectator to the desired view
  (hold the right mouse button + WASD to move, Q/E down/up, mouse to look).
  Then, in THIS terminal:
     <Enter>               capture at the current spectator pose
     p                     print the current spectator pose
     r                     reset the spectator to the start pose
     g x y z pitch yaw [roll]   move the spectator to an explicit pose
     s                     skip this town
     q                     quit
  Do not move the spectator while a capture is running."""


def run_interactive(client, args):
    output_dir = Path(args.output_dir) if args.output_dir else DEFAULT_OUTPUT_DIR
    pose_path = output_dir / POSE_FILE_NAME
    start_poses = load_pose_file(args.pose_file if args.pose_file else pose_path)["towns"]
    poses = load_pose_file(pose_path)
    overrides = parse_key_value_list(args.map_overrides, "--map")
    towns = args.towns or list(DEFAULT_TOWNS)

    session = WorldSession(client, args)
    session.check_not_owned_by_other_client()

    try:
        for town_key in towns:
            map_name = resolve_map_name(town_key, args.routes_dir, overrides) or town_key
            log("=" * 60)
            log("TOWN %s -> map %s" % (town_key, map_name))

            condition, weather = weather_config(args)
            prepare_town(session, town_key, map_name, weather)
            world = session.world
            spectator = world.get_spectator()

            start_tf, start_src = initial_spectator_pose(world, args, start_poses.get(town_key))
            spectator.set_transform(start_tf)
            log("spectator start (%s): %s" % (start_src, format_transform(start_tf)))
            print(INTERACTIVE_HELP)

            while True:
                try:
                    cmd = input("[%s] command> " % town_key).strip()
                except EOFError:
                    cmd = "q"

                if cmd == "q":
                    log("quit requested")
                    return
                if cmd == "s":
                    log("skipping %s" % town_key)
                    break
                if cmd == "p":
                    log("spectator: %s" % format_transform(spectator.get_transform()))
                    continue
                if cmd == "r":
                    spectator.set_transform(start_tf)
                    continue
                if cmd.startswith("g "):
                    try:
                        vals = [float(v) for v in cmd.split()[1:]]
                        roll = vals[5] if len(vals) > 5 else 0.0
                        spectator.set_transform(carla.Transform(
                            carla.Location(vals[0], vals[1], vals[2]),
                            carla.Rotation(pitch=vals[3], yaw=vals[4], roll=roll)))
                    except (ValueError, IndexError):
                        warn("usage: g x y z pitch yaw [roll]")
                    continue
                if cmd != "":
                    warn("unknown command %r" % cmd)
                    continue

                # ---- capture at the spectator's actual transform ----
                transform = spectator.get_transform()
                log("capturing at %s" % format_transform(transform))
                cam_cfg = camera_config(args)
                stab_cfg = stabilization_config(map_name, args)
                image_path = output_dir / ("%s.png" % town_key)

                diag = capture(session, transform, image_path, cam_cfg, stab_cfg)

                poses["schema_version"] = POSE_SCHEMA_VERSION
                poses["generator"] = "scripts/visualization/capture_town_views.py"
                poses["towns"][town_key] = build_pose_entry(
                    town_key, map_name, world, transform, cam_cfg, condition, weather, stab_cfg,
                    args.discard_frames, image_path, pose_path.parent, diag, client, "interactive")
                write_pose_file(pose_path, poses)
                log("pose saved to %s" % pose_path)

                answer = input("[%s] <Enter>=accept & next town, r=retake: " % town_key).strip().lower()
                if answer == "r":
                    continue
                break
    finally:
        session.restore()


def run_pose(client, args):
    pose_file = Path(args.pose_file)
    if not pose_file.is_file():
        raise SystemExit("pose file not found: %s" % pose_file)

    source = load_pose_file(pose_file)
    output_dir = Path(args.output_dir) if args.output_dir else pose_file.parent
    out_pose_path = output_dir / POSE_FILE_NAME
    results = source if out_pose_path.resolve() == pose_file.resolve() else load_pose_file(out_pose_path)
    results.setdefault("towns", {})
    overrides = parse_key_value_list(args.map_overrides, "--map")

    towns = args.towns or list(source["towns"].keys())
    missing = [t for t in towns if t not in source["towns"]]
    if missing:
        raise SystemExit("towns not in %s: %s" % (pose_file, missing))

    session = WorldSession(client, args)
    session.check_not_owned_by_other_client()
    failures = []

    try:
        for town_key in towns:
            saved = source["towns"][town_key]
            map_name = overrides.get(town_key) or saved.get("map_name") or \
                resolve_map_name(town_key, args.routes_dir, overrides) or town_key
            transform = dict_to_transform(saved)

            log("=" * 60)
            log("TOWN %s -> map %s | %s" % (town_key, map_name, format_transform(transform)))

            condition, weather = weather_config(args, saved)
            cam_cfg = camera_config(args, saved)
            stab_cfg = stabilization_config(map_name, args, saved)
            image_path = output_dir / ("%s.png" % town_key)

            try:
                prepare_town(session, town_key, map_name, weather)
                diag = capture(session, transform, image_path, cam_cfg, stab_cfg)
            except RuntimeError as exc:  # includes CARLA RPC time-outs
                warn("%s failed: %s" % (town_key, exc))
                failures.append(town_key)
                continue

            entry = build_pose_entry(town_key, map_name, session.world, transform, cam_cfg, condition,
                                     weather, stab_cfg, args.discard_frames, image_path,
                                     out_pose_path.parent, diag, client, "pose")
            entry["source_pose_file"] = str(pose_file.resolve())
            results["schema_version"] = POSE_SCHEMA_VERSION
            results["generator"] = "scripts/visualization/capture_town_views.py"
            results["towns"][town_key] = entry
            write_pose_file(out_pose_path, results)
    finally:
        session.restore()

    if failures:
        raise SystemExit("capture failed for: %s" % failures)


# ============================================================
# Entry
# ============================================================

def main(argv=None):
    args = parse_args(argv)

    client = carla.Client(args.host, args.port)
    client.set_timeout(args.timeout)

    try:
        server_version = client.get_server_version()
    except RuntimeError as exc:
        raise SystemExit("Cannot reach CARLA at %s:%d (%s)" % (args.host, args.port, exc))

    client_version = client.get_client_version()
    log("CARLA server %s, client %s" % (server_version, client_version))
    if server_version.split("-")[0] != client_version.split("-")[0]:
        warn("client/server version mismatch")

    try:
        if args.mode == "interactive":
            run_interactive(client, args)
        else:
            run_pose(client, args)
    except KeyboardInterrupt:
        warn("interrupted -- sensors destroyed and settings restored by cleanup handlers")
        sys.exit(130)


if __name__ == "__main__":
    main()
