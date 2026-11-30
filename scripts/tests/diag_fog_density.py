"""
scripts/tests/diag_fog_density.py

Remote-server CARLA 0.9.15 diagnostic: how does `fog_density` change the
visibility of far vehicles (40 / 60 / 75 / 90 m) under the production
`day_fog` weather (src/simulation/weather.py)?

ONLY fog_density changes between cases. Everything else is held fixed:
  * every other day_fog weather parameter (fog_distance stays 10 m, sun
    position, cloudiness, fog_falloff, wind 0, ...), read back per case;
  * ego / camera / object transforms (all physics OFF, verified per case);
  * object blueprint + attributes (same actors kept alive, never respawned);
  * camera = production left RGB (src.sensors.camera.create_rgb_blueprint /
    create_left_camera_transform): 1024x768, FOV 60, production sensor_tick
    and CARLA-default exposure / post-processing (unless --exposure manual);
  * traffic lights frozen, map-embedded static vehicles/pedestrians disabled
    (as production does), no other actors.

Object placement (vehicles only): candidate poses are the driving lanes
(both directions) at the station whose camera distance is ~D, plus
in-lane lateral offsets. Candidates are ranked by horizontal camera-azimuth
overlap with the already placed NEARER objects (greedy, nearest first), so
far objects are not hidden behind near ones; a distance with no candidate
satisfying --max-overlap is NOT forced -- it is reported with the reasons.
Placed poses go through the production spawn sequence (detection_spawn
spawn_object(): ground projection label check, 2D OBB overlap, lifted
try_spawn_actor, then physics OFF + ground-aligned pose in one batch).

Per case: set weather -> --settle-ticks world ticks (TAA / eye-adaptation
settle, every render's mean luminance logged) -> capture the next render.

Isolated from the production pipeline: src/, CFG/ and the other diag
scripts are only imported, never modified.

Usage (remote Ubuntu 18.04 server, CARLA 0.9.15 running):

    export CARLA_ROOT=/home/gpuadmin/CARLA_0.9.15
    python scripts/tests/diag_fog_density.py --host 127.0.0.1 --port 2000 \
        --town Town03 --fog-densities 0 5 10 15 20 25 30 40 50 \
        --settle-ticks 20 --output-dir outputs/fog_density_test

Outputs (<output-dir>/):
    fog_XX.png               raw RGB (carla.Image.save_to_disk, untouched)
    comparison_3x3.png       grid of the raw images + fog_density label
    comparison_3x3_bbox.png  same grid with projected object boxes
    crops_objects.png        per-object zoomed crops (rows = cases)
    bbox/fog_XX_bbox.png     per-case image with projected object boxes
    metadata.json            setup, transforms, spawn results, per-case data

Not named test_*.py on purpose: it needs a live server and must not be
picked up by `python -m unittest discover`.
"""

import argparse
import json
import math
import os
import queue
import random
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
# Same as scripts/collect_dataset.py: src.simulation.spawn_policy imports
# src.navigation.route, which needs <CARLA_ROOT>/PythonAPI/carla (agents.*).
sys.path.insert(0, str(Path(os.environ.get("CARLA_ROOT", r"C:\CARLA")) / "PythonAPI" / "carla"))

from CFG.config import cfg  # noqa: E402
from scripts.tests import diag_spawn_blur_ab as ab  # noqa: E402  (reused, unchanged)

DEFAULT_FOG_DENSITIES = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0]
DEFAULT_DISTANCES = [40.0, 60.0, 75.0, 90.0]
DEFAULT_OUTPUT_DIR = "outputs/fog_density_test"
DEFAULT_OBJECT_BLUEPRINT = "vehicle.lincoln.mkz_2020"
BASE_CONDITION = "day_fog"
EXPECTED_FOG_DISTANCE_M = 10.0
LARGE_MAPS = ("Town12", "Town13")
REQUIRED_CAMERA = {"WIDTH": 1024, "HEIGHT": 768, "FOV": 60.0}
IMAGE_EDGE_MARGIN_PX = 4
POSE_TOL_M = 0.02

EXIT_OK, EXIT_ERROR, EXIT_SETUP, EXIT_NO_OBJECT = 0, 1, 2, 3


# ============================================================
# CLI
# ============================================================

def fog_value(text):
    v = float(text)

    if not 0.0 <= v <= 100.0:
        raise argparse.ArgumentTypeError(f"fog_density must be in [0, 100], got {v}")

    return v


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="day_fog fog_density visibility sweep (CARLA 0.9.15).")
    p.add_argument("--host", default=cfg.CARLA.HOST)
    p.add_argument("--port", type=int, default=cfg.CARLA.PORT)
    p.add_argument("--town", default="Town03", help="CARLA map name as in client.get_available_maps()")
    p.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--fog-densities", type=fog_value, nargs="+", default=DEFAULT_FOG_DENSITIES)
    p.add_argument("--settle-ticks", type=int, default=20,
                   help="world ticks after each weather change before the capture render")
    p.add_argument("--seed", type=int, default=cfg.RANDOM.SEED,
                   help="order in which map spawn points are tried as the ego pose")
    # --- placement ---
    p.add_argument("--distances", type=float, nargs="+", default=DEFAULT_DISTANCES,
                   help="target camera-to-object-center distances (m)")
    p.add_argument("--distance-tolerance", type=float, default=2.0)
    p.add_argument("--object-blueprint", default=DEFAULT_OBJECT_BLUEPRINT,
                   help="one fixed vehicle blueprint for every object")
    p.add_argument("--object-color", default=None,
                   help="'R,G,B' fixed color (default: blueprint's first recommended color)")
    p.add_argument("--max-overlap", type=float, default=0.0,
                   help="max fraction of an object's azimuth span hidden behind nearer objects")
    p.add_argument("--azimuth-margin-deg", type=float, default=0.3)
    p.add_argument("--ego-spawn-index", type=int, default=None,
                   help="force this map spawn point as ego pose (default: search)")
    p.add_argument("--max-ego-candidates", type=int, default=300)
    p.add_argument("--max-candidates-per-distance", type=int, default=30)
    # --- rendering / timing ---
    p.add_argument("--exposure", choices=["production", "manual"], default="production",
                   help="production = dataset camera (CARLA default histogram auto-exposure); "
                        "manual = exposure_mode=manual (NOT the dataset rendering)")
    p.add_argument("--warmup-ticks", type=int, default=60,
                   help="ticks with objects + first weather before case 1")
    p.add_argument("--map-load-ticks", type=int, default=20,
                   help="ticks after ego spawn before ground projection (large-map tile streaming)")
    p.add_argument("--no-depth-check", action="store_true",
                   help="skip the depth camera / production camera-valid check of each object")
    p.add_argument("--load-timeout", type=float, default=None,
                   help="client timeout for load_world (default 600 s for Town12/13, else cfg)")
    p.add_argument("--tick-timeout", type=float, default=None,
                   help="world.tick() timeout (default 300 s for Town12/13, else 30 s)")
    p.add_argument("--reuse-world", action="store_true",
                   help="do not reload when --town is already loaded (refused if foreign actors exist)")
    p.add_argument("--grid-scale", type=float, default=1.0)
    p.add_argument("--overwrite", action="store_true",
                   help="allow a non-empty --output-dir (only this script's file names are replaced)")
    args = p.parse_args(argv)

    if args.settle_ticks < 0 or args.warmup_ticks < 0 or args.map_load_ticks < 0:
        p.error("tick counts must be >= 0")
    if len(set(args.fog_densities)) != len(args.fog_densities):
        p.error("--fog-densities contains duplicates")
    if not 0.0 <= args.max_overlap < 1.0:
        p.error("--max-overlap must be in [0, 1)")
    if any(d <= 5.0 for d in args.distances):
        p.error("--distances must be > 5 m")

    return args


def fog_tag(value):
    v = float(value)

    return f"{int(v):02d}" if v.is_integer() else f"{v:g}".replace(".", "p")


# ============================================================
# Pure geometry (camera frame: CARLA sensor axes x fwd, y right, z up)
# ============================================================

def to_camera(T_cam_from_world, points_world):
    pts = np.asarray(points_world, dtype=np.float64)
    homo = np.hstack([pts, np.ones((len(pts), 1))])

    return (np.asarray(T_cam_from_world) @ homo.T).T[:, :3]


def box_corners(cx, cy, z_bottom, yaw_deg, hx, hy, hz):
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    out = []

    for sx in (-1, 1):
        for sy in (-1, 1):
            for z in (z_bottom, z_bottom + 2.0 * hz):
                out.append([cx + c * sx * hx - s * sy * hy, cy + s * sx * hx + c * sy * hy, z])

    return np.array(out)


def azimuth_interval(points_cam):
    if np.any(points_cam[:, 0] <= 0.5):
        return None

    az = np.degrees(np.arctan2(points_cam[:, 1], points_cam[:, 0]))

    return float(az.min()), float(az.max())


def project_box(points_cam, width, height, fov_deg):
    f = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    x = points_cam[:, 0]

    if np.any(x <= 0.5):
        return None

    u = width / 2.0 + f * points_cam[:, 1] / x
    v = height / 2.0 - f * points_cam[:, 2] / x

    return [float(u.min()), float(v.min()), float(u.max()), float(v.max())]


def box_inside_image(box, width, height, margin=IMAGE_EDGE_MARGIN_PX):
    return box is not None and box[0] >= margin and box[1] >= margin \
        and box[2] <= width - margin and box[3] <= height - margin


def _merge(intervals):
    merged = []

    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])

    return merged


def interval_overlap_fraction(iv, others, margin_deg):
    """Fraction of iv covered by the union of `others` (each widened by margin)."""
    span = iv[1] - iv[0]

    if span <= 0 or not others:
        return 0.0

    covered = 0.0

    for lo, hi in _merge([(o[0] - margin_deg, o[1] + margin_deg) for o in others]):
        covered += max(0.0, min(iv[1], hi) - max(iv[0], lo))

    return min(1.0, covered / span)


def interval_clearance(iv, others):
    if not others:
        return float("inf")

    return min(max(o[0] - iv[1], iv[0] - o[1]) for o in others)


def evaluate_candidate(cand, T_cam_from_world, extents, target, placed_intervals, args, width, height, fov):
    """Adds camera metrics to cand; returns the rejection reason or None."""
    hx, hy, hz = extents
    corners = box_corners(cand["x"], cand["y"], cand["z"], cand["yaw"], hx, hy, hz)
    pc = to_camera(T_cam_from_world, corners)
    center_cam = pc.mean(axis=0)
    cand["camera_distance_m"] = float(np.linalg.norm(center_cam))
    cand["distance_error_m"] = cand["camera_distance_m"] - target
    cand["azimuth_deg"] = azimuth_interval(pc)
    cand["image_box_px"] = project_box(pc, width, height, fov)

    if abs(cand["distance_error_m"]) > args.distance_tolerance:
        return "distance_mismatch"
    if cand["azimuth_deg"] is None or not box_inside_image(cand["image_box_px"], width, height):
        return "outside_image"

    cand["overlap_fraction"] = interval_overlap_fraction(cand["azimuth_deg"], placed_intervals, args.azimuth_margin_deg)
    cand["clearance_deg"] = interval_clearance(cand["azimuth_deg"], placed_intervals)

    if cand["overlap_fraction"] > args.max_overlap:
        return "occlusion_overlap"

    return None


def rank_key(c):
    return (
        round(c["overlap_fraction"], 3), not c["same_direction"], c["is_junction"],
        -min(c["clearance_deg"], 1.0), abs(c["lateral_offset_m"]), abs(c["distance_error_m"]),
    )


# ============================================================
# Map queries (CARLA)
# ============================================================

def _wp_xyz(wp):
    loc = wp.transform.location

    return np.array([loc.x, loc.y, loc.z])


def driving_lanes_at(wp):
    """All Driving lanes of the road cross-section at wp (both directions)."""
    import carla

    key = lambda w: (w.road_id, w.section_id, w.lane_id)  # noqa: E731
    lanes, seen = [wp], {key(wp)}
    sign = 1 if wp.lane_id > 0 else -1

    for first in ("get_left_lane", "get_right_lane"):
        cur = wp
        getter = first

        for _ in range(10):
            nxt = getattr(cur, getter)()

            if nxt is None or key(nxt) in seen:
                break

            seen.add(key(nxt))

            # Crossing the center line flips lane direction: "outward" for
            # an opposite lane is its own right side.
            if (1 if nxt.lane_id > 0 else -1) != sign and getter == "get_left_lane":
                getter = "get_right_lane"

            if nxt.lane_type == carla.LaneType.Driving:
                lanes.append(nxt)

            cur = nxt

    return lanes


def refine_to_camera_distance(wp, cam_xyz, target, iters=8, tol=0.3):
    for _ in range(iters):
        err = target - float(np.linalg.norm(_wp_xyz(wp) - cam_xyz))

        if abs(err) < tol:
            break

        options = list(wp.next(abs(err)) or []) + list(wp.previous(abs(err)) or [])

        if not options:
            break

        best = min(options, key=lambda w: abs(target - float(np.linalg.norm(_wp_xyz(w) - cam_xyz))))

        if abs(target - float(np.linalg.norm(_wp_xyz(best) - cam_xyz))) >= abs(err):
            break

        wp = best

    return wp


def generate_candidates(ego_wp, cam_xyz, cam_yaw, target, half_width):
    """Lane-centered and in-lane-offset vehicle poses ~target m from the camera."""
    ahead = ego_wp.next(max(target - 2.0, 1.0)) or []
    out, seen = [], set()

    for base in ahead:
        base = refine_to_camera_distance(base, cam_xyz, target)

        for lane in driving_lanes_at(base):
            lane = refine_to_camera_distance(lane, cam_xyz, target)
            tf = lane.transform
            right = tf.get_right_vector()
            q = max(0.0, 0.5 * lane.lane_width - half_width - 0.3)

            for off in (0.0, -q, q) if q > 0.05 else (0.0,):
                x = tf.location.x + right.x * off
                y = tf.location.y + right.y * off
                k = (round(x * 2), round(y * 2))

                if k in seen:
                    continue

                seen.add(k)
                out.append({
                    "x": x, "y": y, "z": tf.location.z, "yaw": tf.rotation.yaw,
                    "road_id": lane.road_id, "section_id": lane.section_id, "lane_id": lane.lane_id,
                    "lane_width_m": lane.lane_width, "lateral_offset_m": off,
                    "is_junction": bool(lane.is_junction),
                    "same_direction": math.cos(math.radians(tf.rotation.yaw - cam_yaw)) > 0.0,
                })

    return out


def camera_world_pose(ego_tf):
    """Planned camera world transform for an ego at ego_tf (production left camera offset)."""
    import carla

    cam = cfg.SENSOR.CAMERA
    loc = ego_tf.transform(carla.Location(x=cam.X, y=cfg.SENSOR.STEREO.LEFT_Y, z=cam.Z))
    rot = carla.Rotation(pitch=ego_tf.rotation.pitch + cam.PITCH, yaw=ego_tf.rotation.yaw + cam.YAW,
                         roll=ego_tf.rotation.roll + cam.ROLL)

    return carla.Transform(loc, rot)


def plan_layout(world_map, ego_tf, ego_wp, extents, args, width, height, fov):
    cam_tf = camera_world_pose(ego_tf)
    T = np.array(cam_tf.get_inverse_matrix())
    cam_xyz = np.array([cam_tf.location.x, cam_tf.location.y, cam_tf.location.z])
    placed, plan = [], []

    for target in sorted(args.distances):
        cands = generate_candidates(ego_wp, cam_xyz, cam_tf.rotation.yaw, target, extents[1])
        ok, reasons = [], {}

        for c in cands:
            r = evaluate_candidate(c, T, extents, target, placed, args, width, height, fov)
            if r is None:
                ok.append(c)
            else:
                reasons[r] = reasons.get(r, 0) + 1

        ok.sort(key=rank_key)
        plan.append({"target": target, "chosen": ok[0] if ok else None,
                     "n_candidates": len(cands), "rejections": reasons if cands else {"no_waypoint_ahead": 1}})

        if ok:
            placed.append(ok[0]["azimuth_deg"])

    chosen = [p["chosen"] for p in plan if p["chosen"]]
    score = (len(chosen), -sum(not c["same_direction"] for c in chosen),
             -sum(c["is_junction"] for c in chosen), -sum(abs(c["distance_error_m"]) for c in chosen))

    return plan, score


def search_ego_pose(world_map, args, extents, width, height, fov):
    import carla

    points = world_map.get_spawn_points()

    if not points:
        raise RuntimeError("map has no spawn points")

    if args.ego_spawn_index is not None:
        if not 0 <= args.ego_spawn_index < len(points):
            raise RuntimeError(f"--ego-spawn-index {args.ego_spawn_index} out of range [0, {len(points)})")
        order = [args.ego_spawn_index]
    else:
        order = list(range(len(points)))
        random.Random(args.seed).shuffle(order)
        order = order[:args.max_ego_candidates]

    best = None
    perfect = (len(args.distances), 0, 0)

    for idx in order:
        sp = points[idx]
        ego_wp = world_map.get_waypoint(sp.location, project_to_road=True, lane_type=carla.LaneType.Driving)

        if ego_wp is None or (ego_wp.is_junction and args.ego_spawn_index is None):
            continue

        ego_tf = carla.Transform(
            carla.Location(x=sp.location.x, y=sp.location.y, z=ego_wp.transform.location.z),
            carla.Rotation(yaw=sp.rotation.yaw),
        )
        plan, score = plan_layout(world_map, ego_tf, ego_wp, extents, args, width, height, fov)

        if best is None or score > best["score"]:
            best = {"index": idx, "spawn_point": sp, "ego_wp": ego_wp, "plan": plan, "score": score}

        if score[:3] == perfect:
            break

    if best is None:
        raise RuntimeError("no usable ego spawn point (all in junctions / off-road)")

    return best, len(order)


# ============================================================
# CARLA runtime helpers
# ============================================================

def weather_dict(w):
    return {k: float(getattr(w, k)) for k in dir(w)
            if not k.startswith("_") and isinstance(getattr(w, k), (int, float))}


def ground_z(world, x, y, z, labels):
    import carla
    from src.simulation.spawn_policy import WALKER_GROUND_PROBE_HEIGHT_M, WALKER_GROUND_SEARCH_DISTANCE_M

    hit = world.ground_projection(carla.Location(x=x, y=y, z=z + WALKER_GROUND_PROBE_HEIGHT_M),
                                  WALKER_GROUND_SEARCH_DISTANCE_M)

    if hit is None:
        return None, None

    return (float(hit.location.z) if hit.label in labels else None), str(hit.label)


class Capture:
    """Sync-mode ticking + frame-matched sensor reads (production sensor_tick kept)."""

    def __init__(self, world, queues, stride, tick_timeout, image_timeout):
        self.world, self.queues, self.stride = world, queues, stride
        self.tick_timeout, self.image_timeout = tick_timeout, image_timeout
        self.next_expected = None
        self.ticks = 0

    def _get(self, q, frame, timeout):
        deadline = time.monotonic() + timeout

        while True:
            try:
                data = q.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                return None

            if data.frame == frame:
                return data
            if data.frame > frame:
                q.put(data)
                return None

    def tick(self):
        frame = self.world.tick(self.tick_timeout)
        self.ticks += 1
        wait = 1.0 if self.next_expected is None else (
            self.image_timeout if frame >= self.next_expected else 0.0)
        rgb = self._get(self.queues["rgb"], frame, wait)

        if rgb is None:
            return frame, None

        self.next_expected = frame + self.stride
        out = {"rgb": rgb}

        for name, q in self.queues.items():
            if name != "rgb":
                out[name] = self._get(q, frame, self.image_timeout)

        return frame, out

    def run(self, n):
        renders = []

        for _ in range(n):
            frame, out = self.tick()
            if out is not None:
                renders.append((frame, out))

        return renders

    def capture(self, max_ticks):
        for _ in range(max_ticks):
            frame, out = self.tick()
            if out is not None:
                return frame, out

        raise RuntimeError(f"no RGB image within {max_ticks} ticks")


def image_bgr(image):
    return np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)[..., :3].copy()


def mean_luma(bgr):
    s = bgr[::4, ::4].astype(np.float64)

    return float((s[..., 2] * 0.299 + s[..., 1] * 0.587 + s[..., 0] * 0.114).mean())


def object_box_px(projector, ego_tf, actor_tf, bbox):
    T = np.array(ego_tf.get_inverse_matrix(), dtype=np.float64)
    verts = np.array([[v.x, v.y, v.z, 1.0] for v in bbox.get_world_vertices(actor_tf)])
    v_ego = (T @ verts.T).T[:, :3]
    uv, valid = projector.project(projector.ego_to_cv(v_ego))

    if not valid.all():
        return None, v_ego

    return [float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())], v_ego


def roi_stats(bgr, box):
    """Visibility proxies: object-vs-surround luminance contrast, ROI std, Laplacian variance."""
    if box is None:
        return None

    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)

    if x1 - x0 < 2 or y1 - y0 < 2:
        return None

    gray = ab.to_gray(bgr[..., ::-1])
    pad = max(4, int(0.5 * max(x1 - x0, y1 - y0)))
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    roi = gray[y0:y1, x0:x1]
    outer = gray[Y0:Y1, X0:X1]
    ring_sum = outer.sum() - roi.sum()
    ring_n = outer.size - roi.size
    ring_mean = float(ring_sum / ring_n) if ring_n > 0 else float("nan")
    roi_mean = float(roi.mean())

    return {
        "roi_mean_luma": round(roi_mean, 3), "ring_mean_luma": round(ring_mean, 3),
        "contrast_vs_surround": round(abs(roi_mean - ring_mean) / max(ring_mean, 1.0), 4),
        "roi_std_luma": round(float(roi.std()), 3),
        "roi_lapvar": round(ab.laplacian_variance(roi), 3),
    }


# ============================================================
# Image composition (cv2)
# ============================================================

def put_label(img, text, org=(10, 10), scale=0.9):
    import cv2

    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = org
    cv2.rectangle(img, (x, y), (x + tw + 12, y + th + base + 10), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 6, y + th + 5), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def draw_boxes(bgr, objects):
    import cv2

    out = bgr.copy()

    for o in objects:
        if o.get("box") is None:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in o["box"]]
        cv2.rectangle(out, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (0, 255, 255), 1)
        cv2.putText(out, f"{o['camera_distance_m']:.0f}m", (x0, max(12, y0 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

    return out


def compose_grid(images, labels, scale=1.0):
    import cv2

    n = len(images)
    cols = int(math.ceil(math.sqrt(n)))
    rows = int(math.ceil(n / cols))
    h, w = images[0].shape[:2]
    h2, w2 = int(round(h * scale)), int(round(w * scale))
    grid = np.zeros((rows * h2, cols * w2, 3), dtype=np.uint8)

    for i, (img, label) in enumerate(zip(images, labels)):
        tile = img if scale == 1.0 else cv2.resize(img, (w2, h2), interpolation=cv2.INTER_AREA)
        tile = tile.copy()
        put_label(tile, label)
        r, c = divmod(i, cols)
        grid[r * h2:(r + 1) * h2, c * w2:(c + 1) * w2] = tile

    return grid, rows, cols


def compose_crops(images, labels, objects, cell=(240, 160)):
    import cv2

    cw, ch = cell
    boxes = [o for o in objects if o.get("box") is not None]

    if not boxes:
        return None

    panel = np.zeros((len(images) * ch, len(boxes) * cw, 3), dtype=np.uint8)
    H, W = images[0].shape[:2]

    for r, (img, label) in enumerate(zip(images, labels)):
        for c, o in enumerate(boxes):
            x0, y0, x1, y1 = o["box"]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            half_w = max(24.0, 1.5 * (x1 - x0))
            half_h = half_w * ch / cw
            X0, X1 = int(max(0, cx - half_w)), int(min(W, cx + half_w))
            Y0, Y1 = int(max(0, cy - half_h)), int(min(H, cy + half_h))
            tile = cv2.resize(img[Y0:Y1, X0:X1], (cw, ch), interpolation=cv2.INTER_NEAREST)
            text = f"{o['camera_distance_m']:.0f}m" + (f" | {label}" if c == 0 else "")
            put_label(tile, text, org=(2, 2), scale=0.45)
            panel[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = tile

    return panel


# ============================================================
# Main run
# ============================================================

OUTPUT_FILES_FIXED = ("comparison_3x3.png", "comparison_3x3_bbox.png", "crops_objects.png", "metadata.json")


def prepare_output_dir(path, overwrite):
    out = Path(path)

    if out.exists() and any(out.iterdir()) and not overwrite:
        raise SystemExit(f"[fog] {out} is not empty; pass --overwrite (only this script's files are replaced)")

    (out / "bbox").mkdir(parents=True, exist_ok=True)

    return out


def run(args):
    import carla
    import cv2
    from src.data.projection import CameraProjector
    from src.sensors.camera import create_depth_blueprint, create_left_camera_transform, create_rgb_blueprint
    from src.sensors.utils import destroy_sensor, spawn_sensor
    from src.simulation.detection_spawn import DEFAULT_HALF_EXTENTS, VEHICLE_GROUND_LABELS, obb_overlap_2d
    from src.simulation.environment import STATIC_PEDESTRIAN_LABELS, STATIC_VEHICLE_LABELS, get_static_object_ids
    from src.simulation.spawn_policy import SPAWN_HEIGHT_OFFSET_M
    from src.simulation.vehicle import destroy_vehicle, spawn_ego
    from src.simulation.weather import make_weather

    cam = cfg.SENSOR.CAMERA
    for key, val in REQUIRED_CAMERA.items():
        if float(cam[key]) != float(val):
            raise SystemExit(f"[fog] cfg.SENSOR.CAMERA.{key}={cam[key]} != required {val}; refusing")
    width, height, fov = int(cam.WIDTH), int(cam.HEIGHT), float(cam.FOV)
    stride = int(cfg.RECORDING.STRIDE_TICKS)
    large = args.town in LARGE_MAPS
    tick_timeout = args.tick_timeout or (300.0 if large else 30.0)

    out = prepare_output_dir(args.output_dir, args.overwrite)

    # --- connect ---
    client = carla.Client(args.host, args.port)
    client.set_timeout(cfg.CARLA.TIMEOUT)
    try:
        server_version = client.get_server_version()
    except RuntimeError as exc:
        print(f"[fog] ERROR: cannot reach CARLA server at {args.host}:{args.port}: {exc}")
        return EXIT_SETUP
    client_version = client.get_client_version()
    print(f"[fog] client {client_version} / server {server_version}")

    available = sorted({Path(m).name for m in client.get_available_maps()})
    if args.town not in available:
        print(f"[fog] ERROR: town '{args.town}' not on server. available: {available}")
        return EXIT_SETUP

    world = client.get_world()
    reloaded = False
    if not (args.reuse_world and Path(world.get_map().name).name == args.town):
        client.set_timeout(args.load_timeout or (600.0 if large else max(cfg.CARLA.TIMEOUT, 120.0)))
        print(f"[fog] loading {args.town} ...")
        world = client.load_world(args.town)
        reloaded = True
    client.set_timeout(max(cfg.CARLA.TIMEOUT, tick_timeout))

    foreign = [a.type_id for a in world.get_actors() if a.type_id.startswith(("vehicle.", "walker.", "sensor."))]
    if foreign:
        print(f"[fog] ERROR: {len(foreign)} pre-existing vehicles/walkers/sensors "
              f"({sorted(set(foreign))[:5]}); drop --reuse-world or restart the server")
        return EXIT_SETUP

    original_settings = world.get_settings()
    original_weather = world.get_weather()
    world_map = world.get_map()

    ego = rgb_cam = depth_cam = None
    objects = []
    disabled_env_ids = []
    lights_frozen = False
    exit_code = EXIT_ERROR
    meta = {
        "script": "scripts/tests/diag_fog_density.py", "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "town": args.town, "map": world_map.name, "world_reloaded": reloaded,
        "carla": {"server_version": server_version, "client_version": client_version},
        "args": vars(args),
    }

    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = cfg.SIMULATION.FIXED_DELTA_SECONDS
        settings.no_rendering_mode = False
        world.apply_settings(settings)

        # Production parity: map-embedded parked vehicles / pedestrians off.
        disabled_env_ids = get_static_object_ids(world, STATIC_VEHICLE_LABELS + STATIC_PEDESTRIAN_LABELS)
        if disabled_env_ids:
            world.enable_environment_objects(disabled_env_ids, False)
        world.freeze_all_traffic_lights(True)
        lights_frozen = True

        base_weather = make_weather(BASE_CONDITION)
        base = weather_dict(base_weather)
        if abs(base["fog_distance"] - EXPECTED_FOG_DISTANCE_M) > 1e-6:
            print(f"[fog] WARNING: {BASE_CONDITION} fog_distance={base['fog_distance']} (expected 10 m); kept as-is")
        fixed_weather = {k: v for k, v in base.items() if k != "fog_density"}

        def weather_for(density):
            w = make_weather(BASE_CONDITION)
            w.fog_density = float(density)
            return w

        world.set_weather(weather_for(args.fog_densities[0]))

        # --- ego pose + layout plan (map only) ---
        object_bp = ab.prepare_object_blueprint(world.get_blueprint_library(), args.object_blueprint)
        if not args.object_blueprint.startswith("vehicle."):
            raise SystemExit("[fog] --object-blueprint must be a vehicle.* blueprint")
        if args.object_color is not None and object_bp.has_attribute("color"):
            object_bp.set_attribute("color", args.object_color)
        extents = tuple(DEFAULT_HALF_EXTENTS["vehicle"])
        best, n_tried = search_ego_pose(world_map, args, extents, width, height, fov)
        print(f"[fog] ego spawn point #{best['index']} (tried {n_tried}); "
              f"planned {best['score'][0]}/{len(args.distances)} objects")

        # --- ego (parked, physics off, ground-aligned) ---
        sp = best["spawn_point"]
        ego = spawn_ego(world, carla.Transform(
            carla.Location(x=sp.location.x, y=sp.location.y, z=sp.location.z + SPAWN_HEIGHT_OFFSET_M),
            sp.rotation))
        ego.set_simulate_physics(False)
        for _ in range(max(1, args.map_load_ticks)):
            world.tick(tick_timeout)
        gz, glabel = ground_z(world, sp.location.x, sp.location.y, sp.location.z, VEHICLE_GROUND_LABELS)
        if gz is None:
            gz = best["ego_wp"].transform.location.z
            print(f"[fog] WARNING: ego ground projection failed (label={glabel}); using waypoint z")
        eb = ego.bounding_box
        ego_tf = carla.Transform(carla.Location(x=sp.location.x, y=sp.location.y,
                                                z=gz + eb.extent.z - eb.location.z),
                                 carla.Rotation(yaw=sp.rotation.yaw))
        client.apply_batch_sync([carla.command.ApplyTransform(ego.id, ego_tf)], False)

        # --- sensors (production RGB; optional depth for camera-valid check) ---
        rgb_bp = create_rgb_blueprint(world, cfg)
        rendering_changes = []
        if args.exposure == "manual":
            rgb_bp.set_attribute("exposure_mode", "manual")
            rendering_changes.append("exposure_mode=manual (dataset uses CARLA default histogram)")
        cam_rel = create_left_camera_transform(cfg)
        rgb_cam = spawn_sensor(world, ego, rgb_bp, cam_rel)
        queues = {"rgb": queue.Queue()}
        rgb_cam.listen(queues["rgb"].put)
        if not args.no_depth_check:
            depth_cam = spawn_sensor(world, ego, create_depth_blueprint(world, cfg), cam_rel)
            queues["depth"] = queue.Queue()
            depth_cam.listen(queues["depth"].put)
        capture = Capture(world, queues, stride, tick_timeout, image_timeout=max(10.0, tick_timeout))
        capture.run(2 * stride)  # sensor phase + real ego/camera pose

        cam_tf = rgb_cam.get_transform()
        T_cam = np.array(cam_tf.get_inverse_matrix())
        cam_xyz = np.array([cam_tf.location.x, cam_tf.location.y, cam_tf.location.z])

        # --- spawn objects (nearest first, real camera pose, production spawn sequence) ---
        placed_intervals, placed_obbs, spawn_results = [], [], []
        for plan_entry in best["plan"]:
            target = plan_entry["target"]
            cands = generate_candidates(best["ego_wp"], cam_xyz, cam_tf.rotation.yaw, target, extents[1])
            ranked, reasons = [], dict()
            for c in cands:
                r = evaluate_candidate(c, T_cam, extents, target, placed_intervals, args, width, height, fov)
                if r is None:
                    ranked.append(c)
                else:
                    reasons[r] = reasons.get(r, 0) + 1
            ranked.sort(key=rank_key)
            if not cands:
                reasons["no_waypoint_ahead"] = 1

            result = {"target_distance_m": target, "status": "failed", "n_candidates": len(cands),
                      "attempts": [], "rejections_before_spawn": reasons}
            for c in ranked[:args.max_candidates_per_distance]:
                attempt = {k: c[k] for k in ("x", "y", "road_id", "lane_id", "lateral_offset_m", "same_direction",
                                             "is_junction", "camera_distance_m")}
                cz, clabel = ground_z(world, c["x"], c["y"], c["z"], VEHICLE_GROUND_LABELS)
                if cz is None:
                    attempt["reason"] = f"no_ground(label={clabel})"
                    result["attempts"].append(attempt)
                    continue
                obb = (c["x"], c["y"], c["yaw"], extents[0], extents[1])
                if any(obb_overlap_2d(obb, o, float(cfg.DETECTION.OBB_OVERLAP_MARGIN)) for o in placed_obbs):
                    attempt["reason"] = "obb_overlap"
                    result["attempts"].append(attempt)
                    continue
                actor = world.try_spawn_actor(object_bp, carla.Transform(
                    carla.Location(x=c["x"], y=c["y"], z=cz + SPAWN_HEIGHT_OFFSET_M), carla.Rotation(yaw=c["yaw"])))
                if actor is None:
                    attempt["reason"] = "spawn_rpc(try_spawn_actor returned None)"
                    result["attempts"].append(attempt)
                    continue
                bbox = actor.bounding_box
                final_tf = carla.Transform(carla.Location(x=c["x"], y=c["y"], z=cz + bbox.extent.z - bbox.location.z),
                                           carla.Rotation(yaw=c["yaw"]))
                responses = client.apply_batch_sync([
                    carla.command.SetSimulatePhysics(actor.id, False),
                    carla.command.ApplyTransform(actor.id, final_tf)], False)
                errors = [r.error for r in responses if r.error]
                real = dict(c, z=cz)
                rr = evaluate_candidate(real, T_cam, (bbox.extent.x, bbox.extent.y, bbox.extent.z), target,
                                        placed_intervals, args, width, height, fov) if not errors else "physics_batch"
                if rr is not None:
                    actor.destroy()
                    attempt["reason"] = f"real_bbox_{rr}" if not errors else f"physics_batch: {errors}"
                    result["attempts"].append(attempt)
                    continue
                extents = (bbox.extent.x, bbox.extent.y, bbox.extent.z)
                placed_intervals.append(real["azimuth_deg"])
                placed_obbs.append((c["x"], c["y"], c["yaw"], bbox.extent.x, bbox.extent.y))
                attempt["reason"] = "spawned"
                result["attempts"].append(attempt)
                obj = {"actor": actor, "final_tf": final_tf, "target": target, "info": real}
                objects.append(obj)
                result.update({
                    "status": "spawned", "actor_id": actor.id, "blueprint": object_bp.id,
                    "color": actor.attributes.get("color"),
                    "transform": ab.transform_dict(final_tf),
                    "bbox_extent": [bbox.extent.x, bbox.extent.y, bbox.extent.z],
                    "camera_distance_m": real["camera_distance_m"],
                    "distance_error_m": real["distance_error_m"],
                    "azimuth_deg": real["azimuth_deg"], "overlap_fraction_vs_nearer": real["overlap_fraction"],
                    "lane": {"road_id": c["road_id"], "lane_id": c["lane_id"], "same_direction": c["same_direction"],
                             "lateral_offset_m": c["lateral_offset_m"], "is_junction": c["is_junction"]},
                })
                break
            spawn_results.append(result)
            if result["status"] == "spawned":
                print(f"[fog] {target:.0f} m: spawned at {result['camera_distance_m']:.1f} m "
                      f"(lane {result['lane']['lane_id']}, overlap {result['overlap_fraction_vs_nearer']:.2f})")
            else:
                print(f"[fog] {target:.0f} m: FAILED -- pre-spawn rejections {reasons}, "
                      f"attempts {[a['reason'] for a in result['attempts']]}")

        meta["spawn"] = spawn_results
        if not objects:
            print("[fog] ERROR: no object could be placed; nothing to compare (see metadata.json)")
            exit_code = EXIT_NO_OBJECT
            return exit_code

        # --- warmup with objects + first weather ---
        capture.run(args.warmup_ticks)
        projector = CameraProjector.from_live_actors(ego, rgb_cam)
        ego_ref = ab.transform_dict(ego.get_transform())
        cam_ref = ab.transform_dict(rgb_cam.get_transform())

        meta.update({
            "ego": {"blueprint": ego.type_id, "spawn_point_index": best["index"],
                    "spawn_points_tried": n_tried, "transform": ego_ref},
            "camera": {
                "blueprint": rgb_bp.id, "relative_transform": ab.transform_dict(cam_rel),
                "world_transform": cam_ref, "attributes_read_back": dict(rgb_cam.attributes),
                "K": projector.K.tolist(), "width": width, "height": height, "fov_deg": fov,
                "exposure": args.exposure, "rendering_changes_vs_dataset": rendering_changes or None,
                "depth_check": not args.no_depth_check,
            },
            "weather": {"base_condition": BASE_CONDITION, "fixed_parameters": fixed_weather,
                        "varied_parameter": "fog_density"},
            "timing": {"fixed_delta_seconds": cfg.SIMULATION.FIXED_DELTA_SECONDS, "record_stride_ticks": stride,
                       "sensor_tick": cfg.RECORDING.SAMPLE_INTERVAL_SECONDS, "settle_ticks": args.settle_ticks,
                       "warmup_ticks": args.warmup_ticks, "map_load_ticks": args.map_load_ticks},
            "scene_control": {"traffic_lights_frozen": True, "static_env_objects_disabled": len(disabled_env_ids),
                              "ego_physics": False, "object_physics": False},
        })

        # --- cases ---
        cases, raw_images, depth_frame = [], [], None
        for density in args.fog_densities:
            world.set_weather(weather_for(density))
            settle = capture.run(args.settle_ticks)
            frame, data = capture.capture(4 * stride)
            img = data["rgb"]
            bgr = image_bgr(img)
            tag = fog_tag(density)
            img.save_to_disk(str(out / f"fog_{tag}.png"))
            raw_images.append(bgr)
            if depth_frame is None and data.get("depth") is not None:
                depth_frame = data["depth"]

            readback = weather_dict(world.get_weather())
            mismatch = {k: [v, readback.get(k)] for k, v in fixed_weather.items()
                        if readback.get(k) is None or abs(readback[k] - v) > 1e-3}
            pose_err = 0.0
            for o in objects:
                now, ref = o["actor"].get_transform().location, o["final_tf"].location
                pose_err = max(pose_err, math.sqrt(
                    (now.x - ref.x) ** 2 + (now.y - ref.y) ** 2 + (now.z - ref.z) ** 2))
            ego_now, cam_now = ab.transform_dict(ego.get_transform()), ab.transform_dict(rgb_cam.get_transform())
            ego_err = max(abs(ego_now[k] - ego_ref[k]) for k in ego_now)
            cam_err = max(abs(cam_now[k] - cam_ref[k]) for k in cam_now)
            luma = [round(mean_luma(image_bgr(d["rgb"])), 3) for _f, d in settle]
            cases.append({
                "fog_density": float(density), "image": f"fog_{tag}.png", "bbox_image": f"bbox/fog_{tag}_bbox.png",
                "capture_world_frame": int(frame), "sensor_frame": int(img.frame),
                "weather_read_back": readback, "fixed_weather_mismatch": mismatch or None,
                "fog_density_read_back_ok": abs(readback.get("fog_density", -1) - float(density)) <= 1e-3,
                "max_object_pose_error_m": round(pose_err, 4), "max_ego_pose_error": round(ego_err, 4),
                "max_camera_pose_error": round(cam_err, 4),
                "pose_control_ok": pose_err <= POSE_TOL_M and ego_err <= POSE_TOL_M and cam_err <= POSE_TOL_M,
                "settle_renders_mean_luma": luma,
                "settle_last_luma_delta": round(abs(luma[-1] - luma[-2]), 3) if len(luma) >= 2 else None,
                "capture_mean_luma": round(mean_luma(bgr), 3),
            })
            print(f"[fog] fog_density={density:g} -> fog_{tag}.png (luma {cases[-1]['capture_mean_luma']:.1f}, "
                  f"settle delta {cases[-1]['settle_last_luma_delta']})")

        # --- per-object projection / production camera-valid (depth is weather-independent) ---
        ego_tf_now = ego.get_transform()
        obj_meta = []
        depth_m = None
        if depth_frame is not None:
            from src.data.annotation import AnnotationWriter
            from src.data.collector import depth_to_numpy
            depth_m = depth_to_numpy(depth_frame)
        for o in objects:
            box, v_ego = object_box_px(projector, ego_tf_now, o["final_tf"], o["actor"].bounding_box)
            entry = {"actor_id": o["actor"].id, "target_distance_m": o["target"],
                     "camera_distance_m": o["info"]["camera_distance_m"], "box": box,
                     "ego_distance_m": float(np.linalg.norm(v_ego.mean(axis=0)))}
            if depth_m is not None:
                cv = AnnotationWriter._compute_camera_validity(
                    SimpleNamespace(projector=projector, cfg=cfg), v_ego.tolist(), depth_m)
                entry["production_camera_validity"] = cv
            obj_meta.append(entry)

        for case, bgr in zip(cases, raw_images):
            case["objects"] = [dict(actor_id=e["actor_id"], target_distance_m=e["target_distance_m"],
                                    **(roi_stats(bgr, e["box"]) or {"roi": None})) for e in obj_meta]
            cv2.imwrite(str(out / case["bbox_image"]), draw_boxes(bgr, obj_meta))

        labels = [f"fog_density = {d:g}" for d in args.fog_densities]
        grid, rows, cols = compose_grid(raw_images, labels, args.grid_scale)
        grid_name = "comparison_3x3.png" if (rows, cols) == (3, 3) else f"comparison_{rows}x{cols}.png"
        cv2.imwrite(str(out / grid_name), grid)
        grid_b, _r, _c = compose_grid([draw_boxes(b, obj_meta) for b in raw_images], labels, args.grid_scale)
        cv2.imwrite(str(out / grid_name.replace(".png", "_bbox.png")), grid_b)
        crops = compose_crops(raw_images, labels, obj_meta)
        if crops is not None:
            cv2.imwrite(str(out / "crops_objects.png"), crops)

        meta["objects"] = obj_meta
        meta["cases"] = cases
        meta["outputs"] = {"grid": grid_name, "grid_bbox": grid_name.replace(".png", "_bbox.png"),
                           "crops": "crops_objects.png" if crops is not None else None}
        meta["control_summary"] = {
            "all_fixed_weather_identical": all(c["fixed_weather_mismatch"] is None for c in cases),
            "all_fog_density_applied": all(c["fog_density_read_back_ok"] for c in cases),
            "all_poses_fixed": all(c["pose_control_ok"] for c in cases),
            "objects_spawned": len(objects), "objects_requested": len(args.distances),
            "same_actors_all_cases": True,
        }
        print(f"[fog] control summary: {meta['control_summary']}")
        exit_code = EXIT_OK
        return exit_code

    except SystemExit as exc:
        print(exc)
        exit_code = EXIT_SETUP
        return exit_code
    except Exception:
        traceback.print_exc()
        meta["error"] = traceback.format_exc()
        return exit_code
    finally:
        try:
            for s in (rgb_cam, depth_cam):
                if s is not None:
                    destroy_sensor(s)
            ab.destroy_actors(client, [o["actor"] for o in objects if o["actor"].is_alive])
            if ego is not None:
                destroy_vehicle(ego)
            world.tick(tick_timeout)
        except Exception:
            traceback.print_exc()
        finally:
            for step in (
                lambda: world.freeze_all_traffic_lights(False) if lights_frozen else None,
                lambda: world.enable_environment_objects(disabled_env_ids, True) if disabled_env_ids else None,
                lambda: world.set_weather(original_weather),
                lambda: world.apply_settings(original_settings),
            ):
                try:
                    step()
                except Exception:
                    traceback.print_exc()
            meta["exit_code"] = exit_code
            meta["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
            print(f"[fog] actors/sensors destroyed, world settings/weather restored; metadata -> {out / 'metadata.json'}")


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
