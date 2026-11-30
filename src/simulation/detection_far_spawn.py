"""
detection_far_spawn.py

Far-range vehicle detection collection mode (--background-policy
detection_far, cfg.DETECTION_FAR). Target: Town12 highway (route_5),
vehicles 40-90 m ahead of the ego.

Built on DetectionSpawnManager (src/simulation/detection_spawn.py), which is
NOT modified: this subclass reuses its static-object machinery (blueprint
attribute fixing, ground alignment, physics OFF + ground pose in one batch,
OBB overlap / center spacing, ego swept-footprint collision and BasicAgent
hazard checks, camera-visibility despawn rule, blocking-actor recovery,
spawn log / frame stats / summary outputs) and replaces only:

  * candidates  -- lane centers of every Driving lane next to the route
                   (both travel directions), not the route-relative grid
  * category    -- "vehicle" only (no pedestrian / bicycle / motorcycle)
  * yaw         -- the lane waypoint yaw, no random rotation
  * distance    -- per-band camera-valid targets inside [40, 90] m, measured
                   exactly like the annotation distance_m (ego origin ->
                   bbox center, 3D Euclidean); arc length only pre-selects
  * view checks -- the candidate's projected 2D box must be inside the
                   image, large enough, and not overlap other vehicles' boxes
                   beyond MAX_SPAWN_OCCLUSION_RATIO (now and at route poses
                   ahead); same-lane gap; spread over lane slots
  * lifecycle   -- persistent (like the VO buffer policy, never the
                   per-frame full respawn): spawn in [40, 90] m, keep while
                   the ego approaches, remove only once out of camera and
                   behind / far (or ego-lane safety), refill empty bands

Weather replay never runs this module: it replays geometry/world_state like
every other mode.
"""

import json
import math
import os
from collections import Counter
from copy import deepcopy

import carla
import numpy as np

from src.data.projection import CameraProjector, Z_CV_EPS
from src.simulation.detection_spawn import (
    DEFAULT_HALF_EXTENTS,
    DETECTION_CATEGORIES,
    REJECT_REASONS,
    DetectionSpawnManager,
    dedup_candidate_indices,
    despawn_decision,
    ego_lane_early_despawn,
    within_fov_mask,
)
from src.simulation.spawn_policy import SPAWN_HEIGHT_OFFSET_M
from src.simulation.traffic import get_vehicle_category, is_bus_blueprint


DETECTION_FAR_POLICY = "detection_far"
FAR_CATEGORY = "vehicle"

# Same definition as src/data/annotation.py distance_m.
DISTANCE_REFERENCE = "ego_origin_to_bbox_center_3d"

FAR_REJECT_REASONS = REJECT_REASONS + (
    "distance_band",
    "image_fraction",
    "small_bbox",
    "occlusion",
    "same_lane_gap",
    "ego_lane_excluded",
)

# Annotation invalid_reason groups (src/data/annotation_validity.py).
ANNOTATION_OCCLUSION_REASONS = ("too_occluded",)
ANNOTATION_SMALL_REASONS = ("bbox_too_small", "bbox_truncated_small", "too_small")

NEAR_LABEL = "near"
BEYOND_LABEL = "beyond"

BAND_STATS_FILENAME = "detection_far_band_stats.csv"
LANE_STRUCTURE_FILENAME = "detection_far_lane_structure.json"

BAND_STAT_FIELDS = (
    "target",
    "spawned",
    "managed",
    "camera_valid",
    "annotation_rejected",
    "annotation_too_occluded",
    "annotation_small",
    "spawn_failure",
    "occlusion_rejection",
    "small_bbox_rejection",
    "rejected",
    "fresh_valid",
)

T_CV_FROM_CARLA = np.array(
    [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


# ============================================================
# Config
# ============================================================

def effective_detection_cfg(cfg):
    """Deep copy of cfg with cfg.DETECTION_FAR.DETECTION_OVERRIDES applied to DETECTION."""

    local = deepcopy(cfg)

    for key, value in cfg.DETECTION_FAR.DETECTION_OVERRIDES.items():
        local.DETECTION[key] = deepcopy(value)

    return local


def apply_detection_far_overrides(cfg):
    """In place (collect_dataset.py main(), detection_far runs only)."""

    applied = {}

    for key, value in cfg.DETECTION_FAR.DETECTION_OVERRIDES.items():
        cfg.DETECTION[key] = deepcopy(value)
        applied[key] = value

    return applied


def band_name(lo, hi):
    return f"{lo:g}_{hi:g}"


def parse_bands(raw_bands, spawn_min, spawn_max):
    """(min, max, target) tuples -> [{"name", "min", "max", "target"}], validated."""

    bands = []

    for entry in raw_bands:
        lo, hi, target = float(entry[0]), float(entry[1]), int(entry[2])

        if not lo < hi:
            raise ValueError(f"DISTANCE_BANDS: min {lo} must be < max {hi}")
        if target < 0:
            raise ValueError(f"DISTANCE_BANDS: negative target {target}")

        bands.append({"name": band_name(lo, hi), "min": lo, "max": hi, "target": target})

    if not bands:
        raise ValueError("DISTANCE_BANDS must not be empty")

    bands.sort(key=lambda b: b["min"])

    if bands[0]["min"] < spawn_min - 1e-9 or bands[-1]["max"] > spawn_max + 1e-9:
        raise ValueError(
            f"DISTANCE_BANDS must lie inside [{spawn_min}, {spawn_max}] m"
        )

    for a, b in zip(bands, bands[1:]):
        if b["min"] < a["max"] - 1e-9:
            raise ValueError(f"DISTANCE_BANDS overlap: {a['name']} / {b['name']}")

    return bands


def band_index(distance, bands):
    """Index of the band holding distance ([min, max), last band [min, max]); None outside."""

    for index, band in enumerate(bands):
        last = index == len(bands) - 1

        if band["min"] <= distance < band["max"] or (last and distance == band["max"]):
            return index

    return None


def distance_label(distance, bands):
    index = band_index(distance, bands)

    if index is not None:
        return bands[index]["name"]

    return NEAR_LABEL if distance < bands[0]["min"] else BEYOND_LABEL


def all_labels(bands):
    return [b["name"] for b in bands] + [NEAR_LABEL, BEYOND_LABEL]


# ============================================================
# Geometry / projection (pure numpy)
# ============================================================

def rotation_matrix(pitch_deg, yaw_deg, roll_deg):
    """CARLA (UE4) rotation matrix, same as carla.Transform.get_matrix()."""

    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))

    return np.array([
        [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
        [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
        [sp, -cp * sr, cp * cr],
    ], dtype=np.float64)


def transform_matrix(x, y, z, pitch_deg=0.0, yaw_deg=0.0, roll_deg=0.0):
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation_matrix(pitch_deg, yaw_deg, roll_deg)
    matrix[:3, 3] = (x, y, z)

    return matrix


def world_to_ego_matrix(transform):
    """Inverse pose matrix of a carla.Transform-like object."""

    loc, rot = transform.location, transform.rotation

    return np.linalg.inv(transform_matrix(loc.x, loc.y, loc.z, rot.pitch, rot.yaw, rot.roll))


def cfg_camera_projector(cfg):
    """
    Left-RGB pinhole projector from cfg alone (same K formula as
    src/data/calibration.py, same mount as src/sensors/camera.py): used
    until the live AnnotationWriter projector exists (initial fill runs
    before the sensor rig is spawned).
    """

    cam = cfg.SENSOR.CAMERA
    width, height = int(cam.WIDTH), int(cam.HEIGHT)
    fx = width / (2.0 * math.tan(math.radians(float(cam.FOV)) / 2.0))
    K = np.array([[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]])
    T_ego_from_camera = transform_matrix(
        float(cam.X), float(cfg.SENSOR.STEREO.LEFT_Y), float(cam.Z),
        float(cam.PITCH), float(cam.YAW), float(cam.ROLL),
    )

    return CameraProjector(K, np.linalg.inv(T_ego_from_camera), T_CV_FROM_CARLA, width, height)


def box_vertices_world(cx, cy, cz, yaw_deg, hx, hy, hz):
    """(8, 3) corners of a yaw-only box centered at (cx, cy, cz)."""

    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    corners = []

    for sx in (-1.0, 1.0):
        for sy_ in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                lx, ly = sx * hx, sy_ * hy
                corners.append([cx + c * lx - s * ly, cy + s * lx + c * ly, cz + sz * hz])

    return np.asarray(corners, dtype=np.float64)


def project_box_2d(projector, world_to_ego, vertices_world):
    """
    2D box of world-frame vertices in the projector's image, or None when
    any vertex is behind the camera or the box misses the image:
    {"box": clipped (u0, v0, u1, v1), "unclipped": ..., "image_fraction",
     "width", "height", "depth" (nearest vertex, m)}.
    """

    vertices_world = np.asarray(vertices_world, dtype=np.float64)
    homo = np.hstack([vertices_world, np.ones((len(vertices_world), 1))])
    vertices_ego = (np.asarray(world_to_ego) @ homo.T).T[:, :3]
    points_cv = projector.ego_to_cv(vertices_ego)

    if np.any(points_cv[:, 2] <= Z_CV_EPS):
        return None

    uv, _valid = projector.project(points_cv)
    u0, v0 = float(uv[:, 0].min()), float(uv[:, 1].min())
    u1, v1 = float(uv[:, 0].max()), float(uv[:, 1].max())

    cu0, cv0 = max(u0, 0.0), max(v0, 0.0)
    cu1, cv1 = min(u1, float(projector.width)), min(v1, float(projector.height))

    if cu1 <= cu0 or cv1 <= cv0:
        return None

    full_area = max((u1 - u0) * (v1 - v0), 1e-9)

    return {
        "box": (cu0, cv0, cu1, cv1),
        "unclipped": (u0, v0, u1, v1),
        "image_fraction": (cu1 - cu0) * (cv1 - cv0) / full_area,
        "width": cu1 - cu0,
        "height": cv1 - cv0,
        "depth": float(points_cv[:, 2].min()),
    }


def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection_area(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def occlusion_ratio(far_box, near_box):
    """Fraction of the farther box covered by the nearer box."""

    area = box_area(far_box)

    return intersection_area(far_box, near_box) / area if area > 0.0 else 0.0


def max_pairwise_occlusion(candidate, others):
    """
    Max occlusion over every pair (candidate, other): the nearer box (by
    nearest-vertex depth) covers the farther one. candidate / others are
    project_box_2d() results.
    """

    worst = 0.0

    for other in others:
        if other is None:
            continue

        if other["depth"] <= candidate["depth"]:
            ratio = occlusion_ratio(candidate["box"], other["box"])
        else:
            ratio = occlusion_ratio(other["box"], candidate["box"])

        worst = max(worst, ratio)

    return worst


def signed_route_projection(route_xy, arc_length, x, y):
    """
    (route_s, signed lateral) of world (x, y) at the nearest dense-route
    point; lateral > 0 on the route's right (CARLA y-right convention).
    """

    route_xy = np.asarray(route_xy, dtype=np.float64)
    d2 = (route_xy[:, 0] - x) ** 2 + (route_xy[:, 1] - y) ** 2
    index = int(np.argmin(d2))
    a = route_xy[max(index - 1, 0)]
    b = route_xy[min(index + 1, len(route_xy) - 1)]
    tx, ty = b[0] - a[0], b[1] - a[1]
    norm = math.hypot(tx, ty)
    distance = math.sqrt(float(d2[index]))

    if norm < 1e-9:
        return float(arc_length[index]), distance

    px, py = x - route_xy[index, 0], y - route_xy[index, 1]
    cross = tx * py - ty * px

    return float(arc_length[index]), (distance if cross >= 0.0 else -distance)


def yaw_difference_deg(a, b):
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


def lane_direction(lane_yaw, route_yaw):
    return "same" if yaw_difference_deg(lane_yaw, route_yaw) <= 90.0 else "opposite"


def lane_slot(direction, signed_lateral, slot_width):
    return (direction, int(round(float(signed_lateral) / float(slot_width))))


def same_lane_conflict(candidate, managed_list, lateral_tol, min_gap):
    """Same travel direction, within lateral_tol laterally, closer than min_gap along the route."""

    for managed in managed_list:
        if managed.get("direction") != candidate["direction"] or "signed_lateral" not in managed:
            continue

        if (
            abs(managed["signed_lateral"] - candidate["signed_lateral"]) < lateral_tol
            and abs(managed["route_s"] - candidate["route_s"]) < min_gap
        ):
            return True

    return False


def enumerate_driving_lanes(waypoint, max_walk, max_lateral, driving_type):
    """
    Lane-center waypoints of every Driving lane laterally reachable from
    `waypoint` (itself included when Driving) with get_left_lane() /
    get_right_lane(). Crossing the center line flips the lane direction,
    so the walk switches getter there to keep moving outward. Non-driving
    lanes (shoulder, median, ...) are walked through but not returned.
    """

    def key(w):
        return (int(w.road_id), int(getattr(w, "section_id", 0)), int(w.lane_id))

    base = waypoint.transform.location
    lanes = [waypoint] if waypoint.lane_type == driving_type else []
    seen = {key(waypoint)}

    for getter in ("get_left_lane", "get_right_lane"):
        current, step = waypoint, getter

        for _ in range(int(max_walk)):
            nxt = getattr(current, step)()

            if nxt is None or key(nxt) in seen:
                break

            seen.add(key(nxt))

            if int(current.lane_id) * int(nxt.lane_id) < 0:
                step = "get_right_lane" if step == "get_left_lane" else "get_left_lane"

            loc = nxt.transform.location

            if math.hypot(loc.x - base.x, loc.y - base.y) > max_lateral:
                break

            if nxt.lane_type == driving_type:
                lanes.append(nxt)

            current = nxt

    return lanes


def is_far_vehicle_blueprint(blueprint, exclude_patterns=()):
    """vehicle.* blueprint the shared traffic pool classifies as "vehicle", not bus, not excluded."""

    bp_id = str(blueprint.id).lower()

    if not bp_id.startswith("vehicle."):
        return False

    if get_vehicle_category(blueprint) != FAR_CATEGORY or is_bus_blueprint(blueprint):
        return False

    return not any(str(p).lower() in bp_id for p in exclude_patterns)


def blueprint_subtype(blueprint):
    if blueprint.has_attribute("base_type"):
        value = blueprint.get_attribute("base_type")
        value = value.as_str() if hasattr(value, "as_str") else str(value)
        return value.lower() or None

    return None


def count_annotations_by_band(objects, rejected_objects, bands):
    """
    Per distance label (bands + near / beyond): camera-valid vehicle
    count, rejected vehicle count and rejected-by-reason Counter, using
    the annotation's own distance_m.
    """

    counts = {
        label: {"camera_valid": 0, "annotation_rejected": 0, "rejected_by_reason": Counter(), "valid_actor_ids": []}
        for label in all_labels(bands)
    }

    for obj in objects or ():
        if obj.get("category") != FAR_CATEGORY:
            continue

        entry = counts[distance_label(float(obj["distance_m"]), bands)]
        entry["camera_valid"] += 1
        entry["valid_actor_ids"].append(int(obj["actor_id"]))

    for obj in rejected_objects or ():
        if obj.get("category") != FAR_CATEGORY:
            continue

        entry = counts[distance_label(float(obj["distance_m"]), bands)]
        entry["annotation_rejected"] += 1
        reason = (obj.get("camera_projection") or {}).get("invalid_reason") or "unknown"
        entry["rejected_by_reason"][reason] += 1

    return counts


def band_deficit(target, camera_valid, managed, max_managed_per_band):
    """Missing camera-valid vehicles of one band, capped by the band's managed room."""

    deficit = int(target) - int(camera_valid)

    if deficit <= 0:
        return 0

    return max(0, min(deficit, int(max_managed_per_band) - int(managed)))


def plan_spawn_requests(bands, deficits, streaks, refill_mode, entry_min, patience, initial=False):
    """
    [(band_index, lo, hi, count)] for this update.

    initial or "direct": every band in deficit over its own range.
    "entry": the farthest band over [max(min, entry_min), max]; a nearer
    band only once its deficit lasted `patience` consecutive updates.
    """

    requests = []
    last = len(bands) - 1

    for index, band in enumerate(bands):
        count = int(deficits[index])

        if count <= 0:
            continue

        if initial or refill_mode == "direct":
            requests.append((index, band["min"], band["max"], count))
        elif index == last:
            requests.append((index, max(band["min"], float(entry_min)), band["max"], count))
        elif streaks[index] >= int(patience):
            requests.append((index, band["min"], band["max"], count))

    return requests


def interleave_requests(requests, budget):
    """Round-robin over requests (farthest band first), at most budget slots."""

    queue = []
    remaining = {index: count for index, _lo, _hi, count in requests}
    ordered = sorted(requests, key=lambda r: -r[0])

    while len(queue) < budget and any(v > 0 for v in remaining.values()):
        for index, lo, hi, _count in ordered:
            if remaining[index] > 0 and len(queue) < budget:
                queue.append((index, lo, hi))
                remaining[index] -= 1

    return queue


# ============================================================
# CARLA-side manager
# ============================================================

class DetectionFarSpawnManager(DetectionSpawnManager):
    """
    Same calling surface as DetectionSpawnManager (managed_actors,
    initial_fill, update, write_frame_stats, flush, close_outputs,
    destroy_all, blocking recovery). update() additionally accepts
    frame_annotations={"objects": [...], "rejected_objects": [...]} of the
    frame just recorded (AnnotationWriter.last_frame_objects) for the
    per-band camera-valid counts.
    """

    def __init__(self, world, client, ego, dense_route, cfg, output_root=None, route_key=None, vehicle_hazard_checker=None):
        local_cfg = effective_detection_cfg(cfg)
        self._init_far_state(local_cfg)

        # Outputs are opened below, after the vehicle-only pools exist.
        super().__init__(
            world, client, ego, dense_route, local_cfg,
            output_root=None, route_key=route_key, vehicle_hazard_checker=vehicle_hazard_checker,
        )

        exclude = tuple(self.far.get("BLUEPRINT_EXCLUDE_PATTERNS", ()))
        vehicles = [bp for bp in self.blueprint_pools.get(FAR_CATEGORY, []) if is_far_vehicle_blueprint(bp, exclude)]
        self.blueprint_pools = {category: [] for category in DETECTION_CATEGORIES}
        self.blueprint_pools[FAR_CATEGORY] = vehicles

        if not vehicles:
            raise RuntimeError("detection_far: no usable vehicle.* blueprint")

        self.category_weights = {category: (1.0 if category == FAR_CATEGORY else 0.0) for category in DETECTION_CATEGORIES}
        self.blueprint_catalog = sorted((bp.id, blueprint_subtype(bp)) for bp in vehicles)

        print(
            f"[DetectionFar] vehicle blueprints={len(vehicles)} "
            f"subtypes={dict(Counter(subtype for _id, subtype in self.blueprint_catalog))} "
            f"bands={[(b['name'], b['target']) for b in self.bands]} "
            f"lane_structure={self.lane_structure.get('lanes_per_sample')}"
        )

        if output_root is not None:
            self.open_outputs(output_root)

    def _init_far_state(self, local_cfg):
        self.far = local_cfg.DETECTION_FAR
        self.spawn_min = float(self.far.SPAWN_MIN_DISTANCE_M)
        self.spawn_max = float(self.far.SPAWN_MAX_DISTANCE_M)

        if not 0.0 <= self.spawn_min < self.spawn_max:
            raise ValueError("DETECTION_FAR: need 0 <= SPAWN_MIN_DISTANCE_M < SPAWN_MAX_DISTANCE_M")
        if str(self.far.REFILL_MODE) not in ("entry", "direct"):
            raise ValueError("DETECTION_FAR.REFILL_MODE must be entry or direct")
        if str(self.far.EGO_LANE_POLICY) not in ("allow", "exclude"):
            raise ValueError("DETECTION_FAR.EGO_LANE_POLICY must be allow or exclude")

        self.bands = parse_bands(self.far.DISTANCE_BANDS, self.spawn_min, self.spawn_max)
        self.fallback_projector = cfg_camera_projector(local_cfg)
        self.lane_structure = {}
        self.blueprint_catalog = []

        self.deficit_streaks = [0] * len(self.bands)
        self.band_totals = {label: Counter() for label in all_labels(self.bands)}
        self.band_rejections = {b["name"]: Counter() for b in self.bands}
        self.spawned_by_subtype = Counter()
        self.spawned_by_direction = Counter()
        self.spawn_distances = []
        self.band_history = []
        self._last_update_bands = None
        self._band_stats_file = None

    # --------------------------------------------------------
    # Outputs
    # --------------------------------------------------------

    def open_outputs(self, output_root):
        super().open_outputs(output_root)
        self._band_stats_file = open(os.path.join(output_root, BAND_STATS_FILENAME), "w", encoding="utf-8", newline="")
        columns = ["frame_index", "carla_frame", "tick", "ego_s"] + [
            f"{label}_{field}" for label in all_labels(self.bands) for field in BAND_STAT_FIELDS
        ]
        self._band_stats_file.write(",".join(columns) + "\n")

    def write_frame_stats(self, frame_index, carla_frame, snapshot):
        super().write_frame_stats(frame_index, carla_frame, snapshot)

        if self._band_stats_file is None or "bands" not in snapshot:
            return

        row = [frame_index, carla_frame, snapshot["tick"], f"{snapshot['ego_s']:.3f}"]

        for label in all_labels(self.bands):
            stats = snapshot["bands"][label]
            row.extend(stats.get(field, 0) for field in BAND_STAT_FIELDS)

        self._band_stats_file.write(",".join(str(value) for value in row) + "\n")

    def flush(self):
        super().flush()

        if self._band_stats_file is not None:
            self._band_stats_file.flush()

    def close_outputs(self):
        if self.output_root is not None:
            with open(os.path.join(self.output_root, LANE_STRUCTURE_FILENAME), "w", encoding="utf-8") as f:
                json.dump(self.lane_structure, f, indent=2)

        if self._band_stats_file is not None:
            self._band_stats_file.close()
            self._band_stats_file = None

        super().close_outputs()

    # --------------------------------------------------------
    # Candidates: lane centers of every driving lane
    # --------------------------------------------------------

    def build_candidate_index(self):
        far = self.far
        step = float(far.LANE_SAMPLE_STEP_M)
        max_lateral = float(far.MAX_LATERAL_OFFSET_M)
        include_opposite = bool(far.INCLUDE_OPPOSITE_DIRECTION)
        include_junctions = bool(far.INCLUDE_JUNCTIONS)

        records = []
        same_hist, opposite_hist = Counter(), Counter()
        lane_widths = []
        next_s = 0.0

        for index, (waypoint, _option) in enumerate(self.dense_route):
            if self.arc_length[index] < next_s:
                continue

            next_s = float(self.arc_length[index]) + step
            route_yaw = waypoint.transform.rotation.yaw
            n_same = n_opposite = 0

            for lane_wp in enumerate_driving_lanes(waypoint, far.MAX_LANE_WALK, max_lateral, carla.LaneType.Driving):
                direction = lane_direction(lane_wp.transform.rotation.yaw, route_yaw)

                if direction == "same":
                    n_same += 1
                else:
                    n_opposite += 1

                if lane_wp.is_junction and not include_junctions:
                    continue
                if direction == "opposite" and not include_opposite:
                    continue

                loc = lane_wp.transform.location
                s, signed_lateral = signed_route_projection(self.route_xy, self.arc_length, loc.x, loc.y)

                if abs(signed_lateral) > max_lateral:
                    continue

                lane_widths.append(float(lane_wp.lane_width))
                records.append({
                    "x": float(loc.x), "y": float(loc.y), "z": float(loc.z),
                    "yaw": float(lane_wp.transform.rotation.yaw),
                    "route_s": s, "grid_s": s, "lateral": abs(signed_lateral),
                    "signed_lateral": signed_lateral, "direction": direction,
                    "road_id": int(lane_wp.road_id), "lane_id": int(lane_wp.lane_id),
                    "section_id": int(getattr(lane_wp, "section_id", 0)),
                    "lane_width": float(lane_wp.lane_width),
                    "is_junction": bool(lane_wp.is_junction), "source": "lane",
                })

            same_hist[n_same] += 1
            opposite_hist[n_opposite] += 1

        keep = dedup_candidate_indices([r["x"] for r in records], [r["y"] for r in records], float(self.det.CANDIDATE_DEDUP_GRID_M))
        records = sorted((records[i] for i in keep), key=lambda r: r["route_s"])

        self.lane_structure = {
            "route_key": self.route_key,
            "route_length_m": float(self.arc_length[-1]) if len(self.arc_length) else 0.0,
            "sample_step_m": step,
            "lanes_per_sample": {
                "same_direction": {str(k): v for k, v in sorted(same_hist.items())},
                "opposite_direction": {str(k): v for k, v in sorted(opposite_hist.items())},
            },
            "lane_width_m": {
                "mean": float(np.mean(lane_widths)) if lane_widths else None,
                "min": float(np.min(lane_widths)) if lane_widths else None,
                "max": float(np.max(lane_widths)) if lane_widths else None,
            },
            "candidates": len(records),
            "candidates_by_direction": dict(Counter(r["direction"] for r in records)),
        }

        return {
            "vehicle": self._table(records),
            "pedestrian": self._table([]),
            "source_counts": Counter({"vehicle:lane": len(records)}),
            "crosswalk_polygons": 0,
        }

    @staticmethod
    def _table(records):
        return {
            "records": records,
            "grid_s": np.array([r["route_s"] for r in records], dtype=np.float64),
            "route_s": np.array([r["route_s"] for r in records], dtype=np.float64),
            "x": np.array([r["x"] for r in records], dtype=np.float64),
            "y": np.array([r["y"] for r in records], dtype=np.float64),
            "z": np.array([r["z"] for r in records], dtype=np.float64),
        }

    # --------------------------------------------------------
    # Context / projection
    # --------------------------------------------------------

    def _projector(self):
        return self.camera_projector if self.camera_projector is not None else self.fallback_projector

    def _make_context(self, ego_route_index):
        context = super()._make_context(ego_route_index)
        loc = context["ego_tf"].location
        context["ego_xyz"] = np.array([loc.x, loc.y, loc.z], dtype=np.float64)
        context["world_to_ego"] = world_to_ego_matrix(context["ego_tf"])
        context["_future_w2e"] = {}

        return context

    def _future_world_to_ego(self, context, ahead_m):
        """World->ego of the dense-route pose ahead_m beyond ego_s (None past the route end)."""

        if ahead_m <= 0.0:
            return context["world_to_ego"]

        cache = context["_future_w2e"]

        if ahead_m not in cache:
            target = context["ego_s"] + float(ahead_m)
            index = int(np.searchsorted(self.arc_length, target, side="left"))
            cache[ahead_m] = (
                None if index >= len(self.dense_route)
                else world_to_ego_matrix(self.dense_route[index][0].transform)
            )

        return cache[ahead_m]

    def _visible_in_camera(self, managed, world_to_ego):
        """
        Same test as DetectionSpawnManager._visible_in_camera (projected 3D
        box intersects the left image), but with the cfg pinhole model while
        no live projector is set instead of "always visible".
        """

        return project_box_2d(self._projector(), world_to_ego, managed["vertices_world"]) is not None

    def object_distance(self, managed, context):
        return float(np.linalg.norm(managed["center_world"] - context["ego_xyz"]))

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    def validate_view(self, vertices_world, context, ignore_actor_id=None):
        """
        None, or "image_fraction" / "small_bbox" (current pose) /
        "occlusion" (current pose or any OCCLUSION_LOOKAHEAD_M pose).
        """

        far = self.far
        projector = self._projector()
        others = [m for m in self.managed_actors if m["actor_id"] != ignore_actor_id]

        for ahead in far.OCCLUSION_LOOKAHEAD_M:
            world_to_ego = self._future_world_to_ego(context, float(ahead))

            if world_to_ego is None:
                continue

            candidate = project_box_2d(projector, world_to_ego, vertices_world)

            if float(ahead) <= 0.0:
                if candidate is None or candidate["image_fraction"] < float(far.MIN_SPAWN_IMAGE_FRACTION):
                    return "image_fraction"
                if min(candidate["width"], candidate["height"]) < float(far.MIN_SPAWN_BBOX_DIM_PX):
                    return "small_bbox"

            if candidate is None:
                continue

            boxes = [project_box_2d(projector, world_to_ego, m["vertices_world"]) for m in others]

            if max_pairwise_occlusion(candidate, boxes) > float(far.MAX_SPAWN_OCCLUSION_RATIO):
                return "occlusion"

        return None

    def validate_far_geometry(self, candidate, obb, context):
        """Ego-lane policy, same-lane gap, then the shared detection checks (ego collision, spacing, OBB)."""

        if str(self.far.EGO_LANE_POLICY) == "exclude" and self.occupies_ego_path(obb, context["ego_route_index"]):
            return "ego_lane_excluded"

        if same_lane_conflict(
            candidate, self.managed_actors,
            float(self.far.SAME_LANE_LATERAL_TOL_M), float(self.far.MIN_SAME_LANE_GAP_M),
        ):
            return "same_lane_gap"

        return self.validate_candidate(obb, context, FAR_CATEGORY, candidate["route_s"] - context["ego_s"])

    # --------------------------------------------------------
    # Sampling
    # --------------------------------------------------------

    def far_candidates(self, context, lo, hi):
        """Candidate indices whose approximate distance (lane-center + default half height) is in [lo, hi] inside the camera cone."""

        table = self.candidate_index["vehicle"]

        if len(table["records"]) == 0:
            return []

        s_lo = context["ego_s"] + max(0.0, lo - float(self.far.MAX_LATERAL_OFFSET_M))
        s_hi = context["ego_s"] + hi + float(self.far.ROUTE_S_SEARCH_SLACK_M)
        i0 = int(np.searchsorted(table["route_s"], s_lo, side="left"))
        i1 = int(np.searchsorted(table["route_s"], s_hi, side="right"))

        if i1 <= i0:
            return []

        ego = context["ego_xyz"]
        hz = DEFAULT_HALF_EXTENTS[FAR_CATEGORY][2]
        xs, ys, zs = table["x"][i0:i1], table["y"][i0:i1], table["z"][i0:i1]
        distance = np.sqrt((xs - ego[0]) ** 2 + (ys - ego[1]) ** 2 + (zs + hz - ego[2]) ** 2)
        mask = (distance >= lo) & (distance <= hi) & within_fov_mask(
            context["camera_xy"], context["camera_yaw"], xs, ys, float(self.far.SPAWN_FOV_HALF_ANGLE_DEG),
        )

        return [i0 + int(i) for i in np.flatnonzero(mask)]

    def _slot_occupancy(self, context, index):
        occupancy = Counter()
        band = self.bands[index]

        for managed in self.managed_actors:
            if band_index(self.object_distance(managed, context), self.bands) == index and "slot" in managed:
                occupancy[managed["slot"]] += 1

        return occupancy, band

    def pick_candidate(self, candidates, occupancy):
        """Position in candidates: uniform among the least-occupied lane slots, then uniform in the slot."""

        records = self.candidate_index["vehicle"]["records"]
        width = float(self.far.LANE_SLOT_WIDTH_M)
        by_slot = {}

        for position, index in enumerate(candidates):
            record = records[index]
            by_slot.setdefault(lane_slot(record["direction"], record["signed_lateral"], width), []).append(position)

        slots = sorted(by_slot)
        least = min(occupancy.get(slot, 0) for slot in slots)
        free = [slot for slot in slots if occupancy.get(slot, 0) == least]
        rng = self.rngs["placement"]
        slot = free[int(rng.integers(len(free)))]
        members = by_slot[slot]

        return members[int(rng.integers(len(members)))]

    def choose_category(self):
        self.category_picks[FAR_CATEGORY] += 1

        return FAR_CATEGORY

    # --------------------------------------------------------
    # Spawn
    # --------------------------------------------------------

    def spawn_far_object(self, tick, context, index, lo, hi, rejected):
        """One vehicle for band `index` in [lo, hi] m: up to MAX_SPAWN_RETRIES candidates; False if none worked."""

        band = self.bands[index]
        blueprint = self.choose_blueprint(self.choose_category())
        hx, hy, hz = self._half_extents(blueprint.id, FAR_CATEGORY)
        candidates = self.far_candidates(context, lo, hi)
        occupancy, _band = self._slot_occupancy(context, index)
        records = self.candidate_index["vehicle"]["records"]
        lateral_max = float(self.far.LATERAL_OFFSET_MAX_M)
        rng = self.rngs["placement"]

        for retry in range(int(self.det.MAX_SPAWN_RETRIES)):
            if not candidates:
                rejected["no_candidate"] += 1
                break

            record = records[candidates.pop(self.pick_candidate(candidates, occupancy))]
            yaw = record["yaw"]
            x, y = record["x"], record["y"]
            offset = 0.0

            if lateral_max > 0.0:
                offset = float(rng.uniform(-lateral_max, lateral_max))
                x -= offset * math.sin(math.radians(yaw))
                y += offset * math.cos(math.radians(yaw))

            candidate = {
                "direction": record["direction"],
                "signed_lateral": record["signed_lateral"] + offset,
                "route_s": record["route_s"],
            }
            reason = self.validate_far_geometry(candidate, (x, y, yaw, hx, hy), context)

            if reason is not None:
                rejected[reason] += 1
                continue

            ground_z = self._ground_z(x, y, record["z"], FAR_CATEGORY)

            if ground_z is None:
                rejected["no_ground"] += 1
                continue

            reason = self.validate_view(box_vertices_world(x, y, ground_z + hz, yaw, hx, hy, hz), context)

            if reason is not None:
                rejected[reason] += 1
                continue

            actor = self.world.try_spawn_actor(
                blueprint,
                carla.Transform(
                    carla.Location(x=x, y=y, z=max(ground_z, record["z"]) + SPAWN_HEIGHT_OFFSET_M),
                    carla.Rotation(yaw=yaw),
                ),
            )
            self.timing["spawn_rpc_calls"] += 1

            if actor is None:
                rejected["spawn_rpc"] += 1
                continue

            bbox = actor.bounding_box
            self.bbox_extent_cache[blueprint.id] = (bbox.extent.x, bbox.extent.y, bbox.extent.z)
            hx, hy, hz = self.bbox_extent_cache[blueprint.id]
            real_obb = self._obb_from_bbox(x, y, yaw, bbox)
            reason = self.validate_far_geometry(candidate, real_obb, context)

            root_z = ground_z + bbox.extent.z - bbox.location.z
            final_tf = carla.Transform(carla.Location(x=x, y=y, z=root_z), carla.Rotation(yaw=yaw))
            vertices_world = np.array([[v.x, v.y, v.z] for v in bbox.get_world_vertices(final_tf)], dtype=np.float64)
            center_world = vertices_world.mean(axis=0)
            distance_m = float(np.linalg.norm(center_world - context["ego_xyz"]))

            if reason is None and not self.spawn_min <= distance_m <= self.spawn_max:
                reason = "distance_band"
            if reason is None:
                reason = self.validate_view(vertices_world, context)

            if reason is not None:
                actor.destroy()
                rejected[reason] += 1
                continue

            responses = self.client.apply_batch_sync([
                carla.command.SetSimulatePhysics(actor.id, False),
                carla.command.ApplyTransform(actor.id, final_tf),
            ], False)

            if any(response.error for response in responses):
                actor.destroy()
                rejected["spawn_rpc"] += 1
                continue

            try:
                hazard = self.ego_vehicle_hazard(actor, FAR_CATEGORY)
            except Exception:
                actor.destroy()
                raise

            if hazard:
                actor.destroy()
                rejected["ego_hazard"] += 1
                continue

            on_ego_path = self.occupies_ego_path(real_obb, context["ego_route_index"])
            subtype = blueprint_subtype(blueprint)
            label = distance_label(distance_m, self.bands)
            color = actor.attributes.get("color")
            slot = lane_slot(candidate["direction"], candidate["signed_lateral"], float(self.far.LANE_SLOT_WIDTH_M))

            self.managed_actors.append({
                "actor_id": actor.id, "actor": actor, "controller": None, "category": FAR_CATEGORY,
                "blueprint_id": blueprint.id, "color": color, "subtype": subtype,
                "road_id": record["road_id"], "lane_id": record["lane_id"],
                "route_s": record["route_s"], "is_junction": record["is_junction"],
                "source": record["source"], "on_ego_path": on_ego_path,
                "direction": candidate["direction"], "signed_lateral": candidate["signed_lateral"], "slot": slot,
                "transform": final_tf, "obb": real_obb, "vertices_world": vertices_world, "center_world": center_world,
                "spawn_tick": int(tick), "spawn_index": self._next_spawn_index,
                "spawn_distance_m": distance_m, "spawn_band": label,
            })

            self.total_spawned += 1
            self.spawned_by_category[FAR_CATEGORY] += 1
            self.spawned_by_source[record["source"]] += 1
            self.spawned_in_junction += int(record["is_junction"])
            self.spawned_on_ego_lane += int(on_ego_path)
            self.spawned_by_subtype[subtype or "unknown"] += 1
            self.spawned_by_direction[candidate["direction"]] += 1
            self.spawn_distances.append(distance_m)
            self.yaw_offsets.append(0.0)
            self.band_totals[label]["spawned"] += 1

            self._pending_log.append({
                "event": "spawn",
                "policy": DETECTION_FAR_POLICY,
                "spawn_index": self._next_spawn_index,
                "logical_id": None,
                "actor_id": int(actor.id),
                "category": FAR_CATEGORY,
                "subtype": subtype,
                "blueprint_id": blueprint.id,
                "color": color,
                "requested_band": band["name"],
                "requested_range_m": [lo, hi],
                "band": label,
                "distance_m": distance_m,
                "distance_reference": DISTANCE_REFERENCE,
                "route_s": record["route_s"],
                "relative_s_at_spawn": record["route_s"] - context["ego_s"],
                "signed_lateral": candidate["signed_lateral"],
                "lateral_offset": offset,
                "direction": candidate["direction"],
                "road_id": record["road_id"],
                "lane_id": record["lane_id"],
                "is_junction": record["is_junction"],
                "is_ego_lane_candidate": on_ego_path,
                "candidate_source": record["source"],
                "waypoint_yaw": record["yaw"],
                "yaw_offset": 0.0,
                "final_yaw": yaw,
                "location": [x, y, root_z],
                "bbox_extent": [bbox.extent.x, bbox.extent.y, bbox.extent.z],
                "spawn_tick": int(tick),
                "retry_count": retry,
            })

            self._next_spawn_index += 1

            return True

        self.failed_objects += 1

        return False

    def _run_requests(self, tick, context, queue):
        spawned_by_band = Counter()
        failures_by_band = Counter()
        rejected_by_band = {b["name"]: Counter() for b in self.bands}
        rejected = Counter()

        for index, lo, hi in queue:
            if len(self.managed_actors) >= int(self.det.MAX_MANAGED_OBJECTS):
                break

            name = self.bands[index]["name"]
            local = Counter()

            if self.spawn_far_object(tick, context, index, lo, hi, local):
                spawned_by_band[name] += 1
            else:
                failures_by_band[name] += 1
                self.band_totals[name]["spawn_failure"] += 1

            rejected_by_band[name].update(local)
            self.band_rejections[name].update(local)
            rejected.update(local)

        self.rejected_spawn_counts.update(rejected)

        return spawned_by_band, failures_by_band, rejected_by_band, rejected

    # --------------------------------------------------------
    # Per-band counts
    # --------------------------------------------------------

    def band_counts(self, context, frame_annotations=None):
        labels = all_labels(self.bands)
        counts = {label: {"managed": 0, "camera_valid": 0, "annotation_rejected": 0,
                          "rejected_by_reason": Counter(), "fresh_valid": 0} for label in labels}
        world_to_ego = context["world_to_ego"]

        for managed in self.managed_actors:
            label = distance_label(self.object_distance(managed, context), self.bands)
            counts[label]["managed"] += 1

            if frame_annotations is None and self._visible_in_camera(managed, world_to_ego):
                counts[label]["camera_valid"] += 1

        if frame_annotations is not None:
            spawn_tick = {int(m["actor_id"]): m["spawn_tick"] for m in self.managed_actors}
            fresh_ticks = int(self.far.FRESH_SPAWN_FRAMES) * int(self.cfg.RECORDING.STRIDE_TICKS)
            annotated = count_annotations_by_band(
                frame_annotations.get("objects"), frame_annotations.get("rejected_objects"), self.bands,
            )

            for label in labels:
                entry = annotated[label]
                counts[label]["camera_valid"] = entry["camera_valid"]
                counts[label]["annotation_rejected"] = entry["annotation_rejected"]
                counts[label]["rejected_by_reason"] = entry["rejected_by_reason"]
                counts[label]["fresh_valid"] = sum(
                    1 for actor_id in entry["valid_actor_ids"]
                    if actor_id in spawn_tick and context.get("tick", 0) - spawn_tick[actor_id] < fresh_ticks
                )

        return counts

    def _deficits(self, counts):
        cap = int(self.far.MAX_MANAGED_PER_BAND)

        return [
            band_deficit(band["target"], counts[band["name"]]["camera_valid"], counts[band["name"]]["managed"], cap)
            for band in self.bands
        ]

    def _band_snapshot(self, counts, spawned_by_band, failures_by_band, rejected_by_band):
        result = {}

        for label in all_labels(self.bands):
            entry = counts[label]
            reasons = entry["rejected_by_reason"]
            spawn_rejected = rejected_by_band.get(label, Counter())
            target = next((b["target"] for b in self.bands if b["name"] == label), 0)
            result[label] = {
                "target": target,
                "spawned": int(spawned_by_band.get(label, 0)),
                "managed": entry["managed"],
                "camera_valid": entry["camera_valid"],
                "annotation_rejected": entry["annotation_rejected"],
                "annotation_too_occluded": int(sum(reasons.get(r, 0) for r in ANNOTATION_OCCLUSION_REASONS)),
                "annotation_small": int(sum(reasons.get(r, 0) for r in ANNOTATION_SMALL_REASONS)),
                "spawn_failure": int(failures_by_band.get(label, 0)),
                "occlusion_rejection": int(spawn_rejected.get("occlusion", 0)),
                "small_bbox_rejection": int(spawn_rejected.get("small_bbox", 0)),
                "rejected": int(sum(spawn_rejected.values())),
                "fresh_valid": entry["fresh_valid"],
            }

            totals = self.band_totals[label]
            totals["managed_sum"] += entry["managed"]
            totals["camera_valid_sum"] += entry["camera_valid"]
            totals["annotation_rejected_sum"] += entry["annotation_rejected"]
            totals["annotation_too_occluded_sum"] += result[label]["annotation_too_occluded"]
            totals["annotation_small_sum"] += result[label]["annotation_small"]
            totals["fresh_valid_sum"] += entry["fresh_valid"]
            totals["samples"] += 1

        return result

    # --------------------------------------------------------
    # Lifecycle
    # --------------------------------------------------------

    def initial_fill(self, ego_route_index, tick=0):
        """Every band filled directly to its target (before frame 0; no camera yet -> all managed count as visible)."""

        context = self._make_context(ego_route_index)
        context["tick"] = int(tick)
        counts = self.band_counts(context)
        requests = plan_spawn_requests(
            self.bands, self._deficits(counts), self.deficit_streaks,
            str(self.far.REFILL_MODE), float(self.far.ENTRY_MIN_DISTANCE_M),
            int(self.far.DIRECT_FILL_PATIENCE_UPDATES), initial=True,
        )
        queue = interleave_requests(requests, int(self.det.MAX_MANAGED_OBJECTS) - len(self.managed_actors))
        spawned_by_band, failures, _rejected_by_band, rejected = self._run_requests(tick, context, queue)

        print(
            f"[DetectionFar] initial_fill spawned={dict(spawned_by_band)} "
            f"failed={dict(failures)} rejected={dict(rejected)}"
        )

        return int(sum(spawned_by_band.values()))

    def despawn_stale_objects(self, context, tick):
        """
        Shared rules (despawn_decision: out of camera AND behind / far;
        ego collision / BasicAgent hazard in collision mode) plus the
        ego-lane early removal and the optional RETAIN_MIN_DISTANCE_M.
        """

        world_to_ego = context["world_to_ego"]
        collision_mode = str(self.det.EGO_PATH_CLEARANCE).lower() == "collision"
        retain_min = float(self.far.RETAIN_MIN_DISTANCE_M)
        keep, to_destroy = [], []

        for managed in self.managed_actors:
            relative_s = managed["route_s"] - context["ego_s"]
            distance = self.object_distance(managed, context)
            visible = self._visible_in_camera(managed, world_to_ego)

            if collision_mode and self.ego_collision_risk(managed["obb"], context):
                should, reason = True, "ego_collision"
            elif collision_mode and self.ego_vehicle_hazard(managed["actor"], managed["category"]):
                should, reason = True, "ego_hazard"
            elif ego_lane_early_despawn(
                managed["category"], managed.get("on_ego_path"), relative_s,
                float(self.far.EGO_LANE_DESPAWN_DISTANCE_M),
            ):
                should, reason = True, "ego_lane_near"
            elif retain_min > 0.0 and distance < retain_min:
                should, reason = True, "retain_limit"
            else:
                should, reason = despawn_decision(
                    visible, relative_s, distance,
                    float(self.det.DESPAWN_BEHIND_DISTANCE), float(self.det.DESPAWN_FAR_DISTANCE),
                )

            if should:
                to_destroy.append((managed, reason, relative_s, distance, visible))
            else:
                keep.append(managed)

        if to_destroy:
            self.client.apply_batch_sync(
                [carla.command.DestroyActor(m["actor_id"]) for m, _r, _s, _d, _v in to_destroy], False,
            )

        for managed, reason, relative_s, distance, visible in to_destroy:
            self.total_despawned += 1
            self.despawn_reasons[reason] += 1
            self._pending_log.append({
                "event": "despawn",
                "policy": DETECTION_FAR_POLICY,
                "spawn_index": managed["spawn_index"],
                "actor_id": int(managed["actor_id"]),
                "category": managed["category"],
                "reason": reason,
                "visible_in_camera": bool(visible),
                "is_ego_lane_candidate": bool(managed.get("on_ego_path")),
                "relative_s": relative_s,
                "distance_m": distance,
                "band": distance_label(distance, self.bands),
                "despawn_tick": int(tick),
                "lifetime_ticks": int(tick) - managed["spawn_tick"],
            })

        self.managed_actors = keep

        return len(to_destroy)

    def update(self, tick, ego_route_index, visible_valid_count, rejected_annotation_count=0,
               next_frame_index=None, frame_annotations=None):
        """
        After a record tick's annotation. Order: resolve logical ids of the
        previous update's spawns -> despawn -> per-band camera-valid count
        -> refill bands in deficit (MAX_NEW_PER_UPDATE, MAX_MANAGED_OBJECTS,
        MAX_MANAGED_PER_BAND, MAX_SPAWN_RETRIES bound the work).
        """

        self._flush_pending_log()

        context = self._make_context(ego_route_index)
        context["tick"] = int(tick)
        despawned = self.despawn_stale_objects(context, tick)
        counts = self.band_counts(context, frame_annotations)
        deficits = self._deficits(counts)

        for index, deficit in enumerate(deficits):
            self.deficit_streaks[index] = self.deficit_streaks[index] + 1 if deficit > 0 else 0

        requests = plan_spawn_requests(
            self.bands, deficits, self.deficit_streaks,
            str(self.far.REFILL_MODE), float(self.far.ENTRY_MIN_DISTANCE_M),
            int(self.far.DIRECT_FILL_PATIENCE_UPDATES),
        )
        budget = max(0, min(
            int(self.det.MAX_NEW_PER_UPDATE),
            int(self.det.MAX_MANAGED_OBJECTS) - len(self.managed_actors),
        ))
        queue = interleave_requests(requests, budget)
        spawned_by_band, failures, rejected_by_band, rejected = self._run_requests(tick, context, queue)

        # Streak restarts once a direct fill was attempted for that band.
        for index, _lo, _hi in queue:
            if index != len(self.bands) - 1:
                self.deficit_streaks[index] = 0

        spawned = int(sum(spawned_by_band.values()))
        bands = self._band_snapshot(counts, spawned_by_band, failures, rejected_by_band)
        self.visible_counts.append(int(visible_valid_count))
        self.update_index += 1

        snapshot = {
            "tick": int(tick),
            "ego_s": context["ego_s"],
            "target": int(sum(b["target"] for b in self.bands)),
            "visible_valid": int(visible_valid_count),
            "rejected_annotation": int(rejected_annotation_count),
            "spawned": spawned,
            "despawned": despawned,
            "managed": len(self.managed_actors),
            "rejected": dict(rejected),
            "rejected_total": int(sum(rejected.values())),
            "deficits": {b["name"]: int(d) for b, d in zip(self.bands, deficits)},
            "bands": bands,
        }
        self.history.append({k: snapshot[k] for k in ("tick", "target", "visible_valid", "spawned", "despawned", "managed", "rejected_total")})

        return snapshot

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    def collect_statistics(self):
        stats = super().collect_statistics()
        distances = np.asarray(self.spawn_distances, dtype=np.float64)

        band_summary = {}

        for label in all_labels(self.bands):
            totals = self.band_totals[label]
            samples = max(int(totals["samples"]), 1)
            rejections = self.band_rejections.get(label, Counter())
            band_summary[label] = {
                "target": next((b["target"] for b in self.bands if b["name"] == label), None),
                "spawned": int(totals["spawned"]),
                "spawn_failure": int(totals["spawn_failure"]),
                "managed_mean": totals["managed_sum"] / samples,
                "camera_valid_mean": totals["camera_valid_sum"] / samples,
                "annotation_rejected_mean": totals["annotation_rejected_sum"] / samples,
                "annotation_too_occluded_total": int(totals["annotation_too_occluded_sum"]),
                "annotation_small_total": int(totals["annotation_small_sum"]),
                "fresh_valid_total": int(totals["fresh_valid_sum"]),
                "spawn_rejections": dict(rejections),
                "occlusion_rejection": int(rejections.get("occlusion", 0)),
                "small_bbox_rejection": int(rejections.get("small_bbox", 0)),
                "samples": int(totals["samples"]),
            }

        stats.update({
            "collection_mode": DETECTION_FAR_POLICY,
            "object_policy": "persistent",
            "background_policy": DETECTION_FAR_POLICY,
            "distance_reference": DISTANCE_REFERENCE,
            "spawn_range_m": [self.spawn_min, self.spawn_max],
            "bands": band_summary,
            "rejected_spawn_counts": {r: int(self.rejected_spawn_counts.get(r, 0)) for r in FAR_REJECT_REASONS},
            "spawned_by_subtype": dict(self.spawned_by_subtype),
            "spawned_by_direction": dict(self.spawned_by_direction),
            "spawn_distance_m": {
                "count": int(distances.size),
                "min": float(distances.min()) if distances.size else None,
                "max": float(distances.max()) if distances.size else None,
                "mean": float(distances.mean()) if distances.size else None,
                "histogram_5m": np.histogram(distances, bins=np.arange(self.spawn_min, self.spawn_max + 5.0, 5.0))[0].tolist() if distances.size else [],
            },
            "vehicle_blueprints": [{"blueprint_id": bp_id, "subtype": subtype} for bp_id, subtype in self.blueprint_catalog],
            "lane_structure": self.lane_structure,
            "far_config": {key: (list(value) if isinstance(value, tuple) else value) for key, value in self.far.items() if key != "DETECTION_OVERRIDES"},
            "detection_overrides": dict(self.far.DETECTION_OVERRIDES),
        })

        return stats
