"""
scripts/tests/diag_spawn_blur_ab.py

Remote-server CARLA 0.9.15 diagnostic: does per-frame Spawn/Destroy by
itself degrade the RGB image quality of the spawned objects?

Minimal A/B experiment, isolated from the production pipeline
(scripts/collect_dataset.py is NOT imported or modified; Detection policy,
texture streaming, TAA, motion blur and LOD settings are left untouched):

    A (per_frame): before every captured frame, destroy the objects of the
                   previous frame (one DestroyActor batch, as
                   DetectionSpawnManager.reconfigure()) and spawn the same
                   blueprints at the same poses again.
    B (hold):      spawn the same objects once before frame 0 and keep them
                   alive for every frame.

Everything else is identical between A and B: town, ego/camera pose (ego is
parked with physics off so the camera does not move), object blueprints and
fixed attributes, object poses, weather, resolution, fixed_delta_seconds,
recording stride, warmup. Frame 0 is "just spawned" in BOTH modes, so A and B
should already match at frame 0; any divergence from frame 1 on is the effect
of re-spawning.

Reused production code (same behavior as the dataset run):
  - src.sensors.camera.create_rgb_blueprint / create_left_camera_transform
    (resolution, FOV, sensor_tick = RECORDING.SAMPLE_INTERVAL_SECONDS)
  - src.sensors.utils.spawn_sensor / destroy_sensor
  - src.simulation.vehicle.spawn_ego
  - src.simulation.weather.apply_weather
  - the DetectionSpawnManager.spawn_object() sequence: try_spawn_actor at a
    lifted pose, then one apply_batch_sync of SetSimulatePhysics(False) +
    ApplyTransform(ground-aligned root pose), before the next tick
  - per_frame_settle_ticks = 0: objects are re-spawned right after a capture
    and the next capture is RECORDING.STRIDE_TICKS world ticks later
  - carla.Image.save_to_disk(".png") as in src.data.collector (lossless)
  - src.data.projection.CameraProjector for per-object image ROIs

Usage (remote server, CARLA 0.9.15 already running):

    python scripts/tests/diag_spawn_blur_ab.py --mode A --frames 50 \
        --output-root outputs/diag_spawn_blur_ab --port 2000
    python scripts/tests/diag_spawn_blur_ab.py --mode B --frames 50 \
        --output-root outputs/diag_spawn_blur_ab --port 2000
    # offline (no CARLA needed): per-frame A vs B image / ROI-sharpness diff
    python scripts/tests/diag_spawn_blur_ab.py --mode compare \
        --output-root outputs/diag_spawn_blur_ab

Outputs (<output-root>/mode_A or mode_B):
    rgb/000000.png ...   lossless RGB of each captured frame
    frames.csv           per-frame spawn time / tick / sensor frame / metrics
    events.csv           every spawn / destroy / tick / capture event
    run.json             run configuration, layout, camera, settings
<output-root>/compare.csv, compare_summary.json (--mode compare)

Not named test_*.py on purpose: it needs a live server and must not be
picked up by `python -m unittest discover`.
"""

import argparse
import csv
import json
import math
import queue
import shutil
import sys
import time
import traceback
from pathlib import Path

import os

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
# Same as scripts/collect_dataset.py: src.simulation.spawn_policy imports
# src.navigation.route, which needs <CARLA_ROOT>/PythonAPI/carla (agents.*).
sys.path.insert(0, str(Path(os.environ.get("CARLA_ROOT", r"C:\CARLA")) / "PythonAPI" / "carla"))

from CFG.config import cfg  # noqa: E402

MAX_FRAMES = 50
DEFAULT_OUTPUT_ROOT = "outputs/diag_spawn_blur_ab"
DEFAULT_TOWN = "Town01"
DEFAULT_WEATHER = "day_clear"
MODE_NAMES = {"A": "per_frame_destroy_spawn", "B": "hold_spawn_once"}

# Fixed object layout, relative to the ego's lane waypoint. lane:
#   "ego"      -> ego lane center
#   "neighbor" -> adjacent same-direction driving lane (else ego lane)
#   "curb"     -> right edge of the right-most driving lane + lateral_m
# Fixed attributes (color = first recommended value) so both modes render
# the same blueprint variant.
DEFAULT_OBJECTS = (
    {"name": "veh_near", "blueprint": "vehicle.tesla.model3", "distance_m": 12.0, "lane": "ego", "lateral_m": 0.0},
    {"name": "veh_far", "blueprint": "vehicle.lincoln.mkz_2020", "distance_m": 22.0, "lane": "neighbor", "lateral_m": 0.0},
    {"name": "ped", "blueprint": "walker.pedestrian.0001", "distance_m": 9.0, "lane": "curb", "lateral_m": 1.5},
)

FRAME_FIELDS = [
    "frame_index", "mode", "action", "spawn_generation", "actor_ids",
    "spawn_wall_time_s", "spawn_after_world_frame", "spawn_after_sim_time_s",
    "destroy_rpc_s", "spawn_rpc_s",
    "tick_frames", "capture_world_frame", "sensor_frame", "sensor_timestamp_s",
    "frame_match", "ticks_since_spawn", "objects_alive", "max_pose_error_m",
    "png", "lapvar_full", "lapvar_rois",
]
EVENT_FIELDS = ["wall_time_s", "event", "frame_index", "world_frame", "detail"]


def frames_arg(value):
    n = int(value)

    if not 1 <= n <= MAX_FRAMES:
        raise argparse.ArgumentTypeError(f"--frames must be in [1, {MAX_FRAMES}], got {n}")

    return n


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Per-frame Spawn/Destroy RGB blur A/B diagnostic (CARLA 0.9.15).")
    parser.add_argument("--mode", required=True, choices=["A", "B", "compare"],
                        help="A = destroy/spawn every frame, B = spawn once and hold, "
                             "compare = offline A vs B report from saved PNGs.")
    parser.add_argument("--frames", type=frames_arg, default=MAX_FRAMES, help=f"captured frames (1..{MAX_FRAMES})")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--port", type=int, default=cfg.CARLA.PORT)
    parser.add_argument("--host", default=cfg.CARLA.HOST)
    parser.add_argument("--town", default=DEFAULT_TOWN)
    parser.add_argument("--weather", default=DEFAULT_WEATHER)
    parser.add_argument("--ego-spawn-index", type=int, default=0,
                        help="map spawn point used for the parked ego/camera (same for A and B)")
    parser.add_argument("--warmup-ticks", type=int, default=20,
                        help="ticks with no objects before frame 0 (same for A and B)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing mode_<X> directory")

    return parser.parse_args(argv)


# ============================================================
# Image metrics (no CARLA needed)
# ============================================================

def laplacian_variance(gray):
    """Variance of the 4-neighbour Laplacian: drops when an image region blurs."""
    g = np.asarray(gray, dtype=np.float64)

    if g.shape[0] < 3 or g.shape[1] < 3:
        return float("nan")

    lap = (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1])

    return float(lap.var())


def to_gray(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)

    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def roi_metrics(rgb, rois):
    gray = to_gray(rgb)
    out = {}

    for name, box in rois.items():
        if box is None:
            out[name] = None
            continue

        x0, y0, x1, y1 = box
        out[name] = round(laplacian_variance(gray[y0:y1, x0:x1]), 3)

    return out


def load_png_rgb(path):
    import cv2

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if bgr is None:
        raise RuntimeError(f"cannot read {path}")

    return bgr[..., ::-1]


# ============================================================
# CARLA run (A / B)
# ============================================================

class EventLog:
    def __init__(self, path):
        self.file = open(path, "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=EVENT_FIELDS)
        self.writer.writeheader()

    def __call__(self, event, frame_index=None, world_frame=None, **detail):
        self.writer.writerow({
            "wall_time_s": f"{time.time():.6f}", "event": event,
            "frame_index": "" if frame_index is None else frame_index,
            "world_frame": "" if world_frame is None else world_frame,
            "detail": json.dumps(detail, sort_keys=True) if detail else "",
        })
        self.file.flush()

    def close(self):
        self.file.close()


def transform_dict(tf):
    return {
        "x": tf.location.x, "y": tf.location.y, "z": tf.location.z,
        "roll": tf.rotation.roll, "pitch": tf.rotation.pitch, "yaw": tf.rotation.yaw,
    }


def _same_direction(a, b):
    return a is not None and (a.lane_id > 0) == (b.lane_id > 0)


def _driving(wp):
    import carla

    return wp is not None and wp.lane_type == carla.LaneType.Driving


def _rightmost_driving(wp):
    while True:
        right = wp.get_right_lane()

        if not (_driving(right) and _same_direction(right, wp)):
            return wp

        wp = right


def _neighbor_driving(wp):
    for side in (wp.get_left_lane(), wp.get_right_lane()):
        if _driving(side) and _same_direction(side, wp):
            return side

    return wp


def build_layout(world, ego_wp, specs):
    """Deterministic object poses from map waypoints (identical for A and B)."""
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

        if spec["lane"] == "neighbor":
            wp = _neighbor_driving(wp)
        elif spec["lane"] == "curb":
            wp = _rightmost_driving(wp)

        tf = wp.transform
        right = tf.get_right_vector()
        lateral = spec["lateral_m"] + (wp.lane_width * 0.5 if spec["lane"] == "curb" else 0.0)
        x = tf.location.x + right.x * lateral
        y = tf.location.y + right.y * lateral
        z = tf.location.z

        is_walker = spec["blueprint"].startswith("walker.")
        labels = WALKER_GROUND_LABELS if is_walker else VEHICLE_GROUND_LABELS
        hit = world.ground_projection(
            carla.Location(x=x, y=y, z=z + WALKER_GROUND_PROBE_HEIGHT_M), WALKER_GROUND_SEARCH_DISTANCE_M,
        )
        ground_z = hit.location.z if hit is not None else z

        layout.append({
            **spec, "x": x, "y": y, "yaw": tf.rotation.yaw, "ground_z": ground_z,
            "ground_label": str(hit.label) if hit is not None else None,
            "ground_label_ok": bool(hit is not None and hit.label in labels),
            "lane_id": wp.lane_id, "road_id": wp.road_id,
        })

    return layout


def prepare_object_blueprint(library, blueprint_id):
    """Fixed attributes (no RNG): first recommended color/driver, as production sets them via prepare_blueprint()."""
    blueprint = library.find(blueprint_id)

    if blueprint is None:
        raise RuntimeError(f"blueprint {blueprint_id} not found")

    for attr in ("color", "driver_id"):
        if blueprint.has_attribute(attr):
            values = blueprint.get_attribute(attr).recommended_values

            if values:
                blueprint.set_attribute(attr, values[0])

    if blueprint.has_attribute("is_invincible"):
        blueprint.set_attribute("is_invincible", "false")

    if blueprint.has_attribute("role_name"):
        blueprint.set_attribute("role_name", "diag_object")

    return blueprint


def spawn_layout(world, client, blueprints, layout):
    """Same sequence as DetectionSpawnManager.spawn_object(): lifted spawn,
    then physics off + ground-aligned root pose in one batch (no tick)."""
    import carla
    from src.simulation.spawn_policy import SPAWN_HEIGHT_OFFSET_M

    actors = []

    try:
        for obj in layout:
            lift = SPAWN_HEIGHT_OFFSET_M + (1.0 if obj["blueprint"].startswith("walker.") else 0.0)
            spawn_tf = carla.Transform(
                carla.Location(x=obj["x"], y=obj["y"], z=obj["ground_z"] + lift),
                carla.Rotation(yaw=obj["yaw"]),
            )
            actor = world.try_spawn_actor(blueprints[obj["name"]], spawn_tf)

            if actor is None:
                raise RuntimeError(
                    f"try_spawn_actor failed for {obj['name']} ({obj['blueprint']}); "
                    "try another --ego-spawn-index"
                )

            actors.append(actor)
            bbox = actor.bounding_box
            final_tf = carla.Transform(
                carla.Location(x=obj["x"], y=obj["y"], z=obj["ground_z"] + bbox.extent.z - bbox.location.z),
                carla.Rotation(yaw=obj["yaw"]),
            )
            responses = client.apply_batch_sync([
                carla.command.SetSimulatePhysics(actor.id, False),
                carla.command.ApplyTransform(actor.id, final_tf),
            ], False)

            errors = [r.error for r in responses if r.error]

            if errors:
                raise RuntimeError(f"physics-off/transform batch failed for {obj['name']}: {errors}")

            obj["final_z"] = final_tf.location.z
    except Exception:
        destroy_actors(client, actors)
        raise

    return actors


def destroy_actors(client, actors):
    import carla

    ids = [a.id for a in actors]

    if ids:
        client.apply_batch_sync([carla.command.DestroyActor(i) for i in ids], False)

    return ids


def tick_until_image(world, image_queue, expected_frame, max_ticks, timeout_s, poll_s):
    """
    Tick until the RGB sensor delivers the frame just ticked. The camera
    keeps the production sensor_tick (fires every RECORDING.STRIDE_TICKS
    ticks), so on ticks other than expected_frame only a short poll is
    spent. Returns (image or None, [tick frames]).
    """
    tick_frames = []

    for _ in range(max_ticks):
        frame = world.tick()
        tick_frames.append(frame)
        if expected_frame is None:
            wait = poll_s
        else:
            wait = timeout_s if frame >= expected_frame else 0.0

        deadline = time.monotonic() + wait

        while True:
            try:
                data = image_queue.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                break

            if data.frame == frame:
                return data, tick_frames

            if data.frame > frame:
                raise RuntimeError(f"sensor frame {data.frame} ahead of world frame {frame}")

    return None, tick_frames


def object_rois(projector, ego, actors, names, width, height):
    """Clipped 2D boxes of each object's 3D bbox (CameraProjector, ego frame)."""
    T_ego_from_world = np.array(ego.get_transform().get_inverse_matrix(), dtype=np.float64)
    rois = {}

    for name, actor in zip(names, actors):
        verts = np.array(
            [[v.x, v.y, v.z, 1.0] for v in actor.bounding_box.get_world_vertices(actor.get_transform())],
        )
        uv, valid = projector.project(projector.ego_to_cv((T_ego_from_world @ verts.T).T[:, :3]))

        if not valid.all():
            rois[name] = None
            continue

        x0 = int(np.clip(math.floor(uv[:, 0].min()), 0, width))
        x1 = int(np.clip(math.ceil(uv[:, 0].max()), 0, width))
        y0 = int(np.clip(math.floor(uv[:, 1].min()), 0, height))
        y1 = int(np.clip(math.ceil(uv[:, 1].max()), 0, height))
        rois[name] = [x0, y0, x1, y1] if (x1 - x0) >= 3 and (y1 - y0) >= 3 else None

    return rois


def image_to_rgb(image):
    bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)

    return bgra[..., 2::-1]


def max_pose_error(actors, layout):
    err = 0.0

    for actor, obj in zip(actors, layout):
        loc = actor.get_transform().location
        err = max(err, math.sqrt(
            (loc.x - obj["x"]) ** 2 + (loc.y - obj["y"]) ** 2 + (loc.z - obj["final_z"]) ** 2
        ))

    return round(err, 4)


def prepare_mode_dir(output_root, mode, overwrite):
    mode_dir = Path(output_root) / f"mode_{mode}"

    if mode_dir.exists() and any(mode_dir.iterdir()):
        if not overwrite:
            raise SystemExit(f"{mode_dir} is not empty; pass --overwrite to replace it")

        shutil.rmtree(mode_dir)

    (mode_dir / "rgb").mkdir(parents=True, exist_ok=True)

    return mode_dir


def run_capture(args):
    import carla
    from src.data.projection import CameraProjector
    from src.sensors.camera import create_left_camera_transform, create_rgb_blueprint
    from src.sensors.utils import destroy_sensor, spawn_sensor
    from src.simulation.vehicle import destroy_vehicle, spawn_ego
    from src.simulation.weather import apply_weather

    mode_dir = prepare_mode_dir(args.output_root, args.mode, args.overwrite)
    stride = int(cfg.RECORDING.STRIDE_TICKS)
    width, height = int(cfg.SENSOR.CAMERA.WIDTH), int(cfg.SENSOR.CAMERA.HEIGHT)

    client = carla.Client(args.host, args.port)
    client.set_timeout(cfg.CARLA.TIMEOUT)
    print(f"[diag] client {client.get_client_version()} / server {client.get_server_version()}")

    world = client.load_world(args.town)
    original_settings = world.get_settings()
    events = EventLog(mode_dir / "events.csv")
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
        world.apply_settings(settings)
        weather = apply_weather(world, args.weather)

        world_map = world.get_map()
        spawn_points = world_map.get_spawn_points()
        ego_tf = spawn_points[args.ego_spawn_index]
        ego = spawn_ego(world, ego_tf)
        ego.set_simulate_physics(False)  # parked: camera pose identical every frame

        camera_bp = create_rgb_blueprint(world, cfg)
        camera_rel_tf = create_left_camera_transform(cfg)
        camera = spawn_sensor(world, ego, camera_bp, camera_rel_tf)
        image_queue = queue.Queue()
        camera.listen(image_queue.put)

        names = [spec["name"] for spec in DEFAULT_OBJECTS]
        layout = build_layout(world, world_map.get_waypoint(ego_tf.location), DEFAULT_OBJECTS)
        library = world.get_blueprint_library()
        blueprints = {obj["name"]: prepare_object_blueprint(library, obj["blueprint"]) for obj in layout}

        # Warmup with no objects (same for A and B); also learns the sensor phase.
        last_sensor_frame = None

        for _ in range(args.warmup_ticks):
            image, ticks = tick_until_image(world, image_queue, None, 1, 0.0, 0.5)
            events("warmup_tick", world_frame=ticks[-1], image=image is not None)

            if image is not None:
                last_sensor_frame = image.frame

        projector = CameraProjector.from_live_actors(ego, camera)
        camera_world_tf = camera.get_transform()

        run_info = {
            "mode": args.mode, "mode_name": MODE_NAMES[args.mode], "frames": args.frames,
            "town": args.town, "map": world_map.name, "weather_condition": args.weather,
            "weather": {k: getattr(weather, k) for k in dir(weather)
                        if not k.startswith("_") and isinstance(getattr(weather, k), (int, float))},
            "client_version": client.get_client_version(), "server_version": client.get_server_version(),
            "fixed_delta_seconds": cfg.SIMULATION.FIXED_DELTA_SECONDS, "record_stride_ticks": stride,
            "per_frame_settle_ticks": 0, "warmup_ticks": args.warmup_ticks,
            "ego_spawn_index": args.ego_spawn_index, "ego_transform": transform_dict(ego_tf),
            "camera": {
                "blueprint": camera_bp.id, "relative_transform": transform_dict(camera_rel_tf),
                "world_transform": transform_dict(camera_world_tf),
                # Recorded read-only for reference; nothing here is changed.
                "attributes": {a.id: str(a) for a in camera_bp},
                "K": projector.K.tolist(),
            },
            "layout": layout,
            "original_settings": {
                "synchronous_mode": original_settings.synchronous_mode,
                "fixed_delta_seconds": original_settings.fixed_delta_seconds,
                "no_rendering_mode": original_settings.no_rendering_mode,
            },
        }

        run_json = mode_dir / "run.json"
        run_json.write_text(json.dumps(run_info, indent=2, default=str), encoding="utf-8")
        generation = 0
        spawn_info = None
        expected_frame = None if last_sensor_frame is None else last_sensor_frame + stride

        for frame_index in range(args.frames):
            destroy_s = 0.0

            if frame_index == 0 or args.mode == "A":
                action = "spawn" if frame_index == 0 else "destroy_spawn"
                snap = world.get_snapshot()

                if objects:
                    t0 = time.perf_counter()
                    destroyed = destroy_actors(client, objects)
                    destroy_s = time.perf_counter() - t0
                    objects = []
                    events("destroy", frame_index, snap.frame, actor_ids=destroyed)

                spawn_wall = time.time()
                t0 = time.perf_counter()
                objects = spawn_layout(world, client, blueprints, layout)
                spawn_s = time.perf_counter() - t0
                generation += 1
                spawn_info = {
                    "wall": spawn_wall, "frame": snap.frame, "sim": snap.timestamp.elapsed_seconds,
                    "spawn_s": spawn_s, "ids": [a.id for a in objects],
                }
                events("spawn", frame_index, snap.frame, generation=generation, actor_ids=spawn_info["ids"])
            else:
                action = "hold"

            image, tick_frames = tick_until_image(world, image_queue, expected_frame, 3 * stride, 10.0, 0.5)

            for f in tick_frames:
                events("tick", frame_index, f)

            if image is None:
                raise RuntimeError(f"no RGB image within {3 * stride} ticks for frame {frame_index}")

            expected_frame = image.frame + stride
            png = mode_dir / "rgb" / f"{frame_index:06d}.png"
            image.save_to_disk(str(png))
            rois = object_rois(projector, ego, objects, names, width, height)
            rgb = image_to_rgb(image)
            run_info.setdefault("rois_frame0", rois)
            events("capture", frame_index, tick_frames[-1], sensor_frame=image.frame, png=png.name)

            frames_writer.writerow({
                "frame_index": frame_index, "mode": args.mode, "action": action,
                "spawn_generation": generation, "actor_ids": " ".join(map(str, [a.id for a in objects])),
                "spawn_wall_time_s": f"{spawn_info['wall']:.6f}",
                "spawn_after_world_frame": spawn_info["frame"],
                "spawn_after_sim_time_s": f"{spawn_info['sim']:.6f}",
                "destroy_rpc_s": f"{destroy_s:.6f}",
                "spawn_rpc_s": f"{spawn_info['spawn_s']:.6f}" if action != "hold" else "0",
                "tick_frames": " ".join(map(str, tick_frames)),
                "capture_world_frame": tick_frames[-1], "sensor_frame": image.frame,
                "sensor_timestamp_s": f"{image.timestamp:.6f}",
                "frame_match": image.frame == tick_frames[-1],
                "ticks_since_spawn": image.frame - spawn_info["frame"],
                "objects_alive": sum(1 for a in objects if a.is_alive),
                "max_pose_error_m": max_pose_error(objects, layout),
                "png": f"rgb/{png.name}",
                "lapvar_full": round(laplacian_variance(to_gray(rgb)), 3),
                "lapvar_rois": json.dumps(roi_metrics(rgb, rois), sort_keys=True),
            })
            frames_file.flush()
            print(f"[diag] {args.mode} frame {frame_index:02d} {action:13s} "
                  f"sensor_frame={image.frame} ticks_since_spawn={image.frame - spawn_info['frame']}")

        run_json.write_text(json.dumps(run_info, indent=2, default=str), encoding="utf-8")
        print(f"[diag] done: {args.frames} frames -> {mode_dir}")
        exit_code = 0
    except Exception:
        traceback.print_exc()
    finally:
        try:
            if camera is not None:
                destroy_sensor(camera)

            destroy_actors(client, [a for a in objects if a.is_alive])

            if ego is not None:
                destroy_vehicle(ego)

            world.tick()
        except Exception:
            traceback.print_exc()
        finally:
            world.apply_settings(original_settings)
            events("cleanup", detail_restored_sync=original_settings.synchronous_mode)
            events.close()
            frames_file.close()
            print("[diag] actors/sensor destroyed, world settings restored")

    return exit_code


# ============================================================
# Offline compare
# ============================================================

def read_frames_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {int(row["frame_index"]): row for row in csv.DictReader(f)}


def run_compare(args):
    root = Path(args.output_root)
    dirs = {m: root / f"mode_{m}" for m in ("A", "B")}

    for m, d in dirs.items():
        if not (d / "frames.csv").exists():
            raise SystemExit(f"missing {d / 'frames.csv'}; run --mode {m} first")

    runs = {m: json.loads((d / "run.json").read_text(encoding="utf-8")) for m, d in dirs.items()
            if (d / "run.json").exists()}
    consistency = {}

    if len(runs) == 2:
        for key in ("map", "weather_condition", "ego_transform", "camera", "layout", "fixed_delta_seconds"):
            consistency[key] = runs["A"].get(key) == runs["B"].get(key)

    rows_a, rows_b = read_frames_csv(dirs["A"] / "frames.csv"), read_frames_csv(dirs["B"] / "frames.csv")
    rois = (runs.get("B") or runs.get("A") or {}).get("rois_frame0", {})
    out_rows = []

    for idx in sorted(set(rows_a) & set(rows_b)):
        img_a = load_png_rgb(dirs["A"] / rows_a[idx]["png"]).astype(np.int16)
        img_b = load_png_rgb(dirs["B"] / rows_b[idx]["png"]).astype(np.int16)
        diff = np.abs(img_a - img_b)
        row = {
            "frame_index": idx, "action_A": rows_a[idx]["action"], "action_B": rows_b[idx]["action"],
            "mean_abs_diff": round(float(diff.mean()), 4), "max_abs_diff": int(diff.max()),
            "changed_px_ratio": round(float((diff.max(axis=2) > 2).mean()), 6),
            "lapvar_full_A": round(laplacian_variance(to_gray(img_a)), 3),
            "lapvar_full_B": round(laplacian_variance(to_gray(img_b)), 3),
        }

        for name, box in rois.items():
            ma, mb = roi_metrics(img_a, {name: box})[name], roi_metrics(img_b, {name: box})[name]
            row[f"roi_{name}_lapvar_A"] = ma
            row[f"roi_{name}_lapvar_B"] = mb
            row[f"roi_{name}_ratio_A_over_B"] = round(ma / mb, 4) if ma is not None and mb else None
            row[f"roi_{name}_mean_abs_diff"] = (
                round(float(diff[box[1]:box[3], box[0]:box[2]].mean()), 4) if box else None
            )

        out_rows.append(row)

    if not out_rows:
        raise SystemExit("no common frames between mode_A and mode_B")

    with open(root / "compare.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)

    later = [r for r in out_rows if r["frame_index"] >= 1]
    summary = {
        "frames_compared": len(out_rows), "setup_consistency": consistency,
        "frame0_mean_abs_diff": out_rows[0]["mean_abs_diff"],
        "frames1plus_mean_abs_diff": round(float(np.mean([r["mean_abs_diff"] for r in later])), 4) if later else None,
        "roi_median_ratio_A_over_B_frames1plus": {},
    }

    for name in rois:
        ratios = [r[f"roi_{name}_ratio_A_over_B"] for r in later if r.get(f"roi_{name}_ratio_A_over_B") is not None]
        summary["roi_median_ratio_A_over_B_frames1plus"][name] = round(float(np.median(ratios)), 4) if ratios else None

    (root / "compare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"[diag] per-frame table -> {root / 'compare.csv'}")

    return 0


def main(argv=None):
    args = parse_args(argv)

    if args.mode == "compare":
        return run_compare(args)

    return run_capture(args)


if __name__ == "__main__":
    sys.exit(main())
