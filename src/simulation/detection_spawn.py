"""
detection_spawn.py

Object Detection Dataset Collection Mode (--background-policy detection).

Every object is STATIC: spawned with physics OFF, no autopilot / Traffic
Manager, no walker controller, ground-aligned once and never moved. Objects
are placed route-relative ahead of the ego, at the center of a
GRID_CELL_SIZE_M x GRID_CELL_SIZE_M cell of a (route_s, lateral) grid
anchored on the dense route. Only cells on a valid surface are candidates
(driving lane incl. junction lanes + sidewalk for vehicle-like actors;
driving lane incl. junction lanes + sidewalk + crosswalk for pedestrians).
A grid row (route distance d in [5, 100] m) is drawn with weight 1, or, for
a large vehicle (blueprint ID matching LARGE_VEHICLE_BLUEPRINT_PATTERNS), the
LARGE_OBJECT_DISTANCE_WEIGHTS weight of d; then a cell of that row inside
the camera acceptance cone is chosen uniformly, with a uniformly random yaw.

The number of objects is controlled against the camera-valid annotation
count (soft target): a zero-inflated, truncated Gamma target is held for
TARGET_INTERVAL ticks; each update spawns at most MAX_NEW_PER_UPDATE objects
when the visible count is below target, and objects are only removed once
they are out of the camera AND behind the ego (or far away). Visible objects
are never removed to follow a lower target.

Ego safety: the default "collision" mode allows all categories on the ego
lane, including nearby forward candidates. Reject only footprints overlapping
or predicted to touch ego before the next policy update, using measured
velocity, angular velocity and a bounding-box safety margin. Persistent
objects are checked again each update and removed if they become a collision
risk. All detection objects, including pedestrians, are checked with the
same BasicAgent obstacle geometry, including at zero speed, before accepting a
spawn and during persistent updates. The legacy "lane" mode remains
available for reproducing old runs.
Blocking-actor recovery (BLOCKING_ACTOR_RECOVERY_*) remains a fallback for
static vehicle-like actors that stop route progress.

cfg.DETECTION.PER_FRAME_RANDOMIZATION switches to a per-frame policy: after
each record tick the whole set is destroyed and an independent configuration
is placed for the next canonical frame (reconfigure()), with per-frame seeded
RNG streams (per_frame_rng_streams()) and the same placement / safety rules.

The pure helpers at the top (Gamma target, OBB SAT, spacing, FOV, dedup,
despawn rule, RNG streams, category choice) need no CARLA server and are
unit tested in scripts/tests/test_detection_spawn_offline.py.

Kept separate from canonical_traffic.py on purpose: the canonical VO traffic
policy is not touched by anything in this module.
"""

import bisect
import json
import math
import os
import time
import zlib
from collections import Counter

import carla
import numpy as np

from src.simulation.detection_collision import swept_obb_overlap
from src.simulation.actor_lifecycle import is_stale_actor_error
from src.simulation.canonical_traffic import allocate_by_category_weight
from src.simulation.route_watchdog import RouteProgressWatchdog
from src.simulation.pedestrian import get_walker_blueprints
from src.simulation.spawn_policy import (
    SPAWN_HEIGHT_OFFSET_M,
    WALKER_GROUND_LABELS,
    WALKER_GROUND_PROBE_HEIGHT_M,
    WALKER_GROUND_SEARCH_DISTANCE_M,
    build_route_arc_length_table,
)
from src.simulation.traffic import get_traffic_blueprints, is_bus_blueprint, prepare_blueprint


DETECTION_CATEGORIES = ("vehicle", "motorcyclist", "cyclist", "pedestrian")
VEHICLE_LIKE = ("vehicle", "motorcyclist", "cyclist")

REJECT_REASONS = (
    "no_candidate",
    "ego_spacing",
    "ego_collision",
    "ego_hazard",
    "spacing",
    "obb_overlap",
    "ego_path",
    "no_ground",
    "spawn_rpc",
)

# Half extents (x, y, z) used only to pre-screen a candidate before the
# blueprint's real bounding box is known (first spawn of that blueprint);
# every spawned actor is re-validated with its real bounding box.
DEFAULT_HALF_EXTENTS = {
    "vehicle": (2.5, 1.05, 0.8),
    "motorcyclist": (1.1, 0.45, 0.8),
    "cyclist": (0.9, 0.4, 0.8),
    "pedestrian": (0.35, 0.35, 0.9),
}

# Vehicle-like actors may also rest on lane markings.
VEHICLE_GROUND_LABELS = tuple(WALKER_GROUND_LABELS) + (carla.CityObjectLabel.RoadLines,)

# Crosswalk polygons are bucketed on this world grid for the per-cell
# point-in-polygon lookup.
CROSSWALK_BUCKET_M = 10.0

# Each ego-route lane segment is lengthened by this at both ends so
# consecutive segments overlap on curves (no gap between rectangles).
EGO_PATH_SEGMENT_OVERLAP_M = 0.5

# Route segments slightly behind the ego index still count (ego body).
EGO_PATH_BEHIND_INDICES = 3

# Blocking-actor recovery contact probe: the ego footprint extended this far
# ahead of its front bumper (a managed vehicle-like footprint inside it is
# what physically stops a pushing ego -- Town15 route_1 sprinter).
BLOCKING_CONTACT_PROBE_AHEAD_M = 1.0

# Candidate source -> category pools it feeds. Sources are merged into one
# pool per key and sampled uniformly (no per-source weighting).
CANDIDATE_POOLS_BY_SOURCE = {
    "lane": ("vehicle", "pedestrian"),
    "junction": ("vehicle", "pedestrian"),
    "sidewalk": ("vehicle", "pedestrian"),
    "crosswalk": ("pedestrian",),
}

SPAWN_LOG_FILENAME = "detection_spawn_log.jsonl"
FRAME_STATS_FILENAME = "detection_frame_stats.csv"
SUMMARY_FILENAME = "detection_spawn_summary.json"

FRAME_STATS_COLUMNS = (
    "frame_index",
    "carla_frame",
    "target_object_count",
    "managed_object_count",
    "spawned_this_update",
    "despawned_this_update",
    "visible_valid_object_count",
    "rejected_annotation_count",
    "rejected_spawn_count",
) + tuple(f"rejected_{reason}" for reason in REJECT_REASONS)


# ============================================================
# Pure helpers (no CARLA server)
# ============================================================

def round_half_up(value):
    return int(math.floor(value + 0.5))


def zero_inflated_truncated_gamma(rng, shape, scale, p_empty, max_count, max_resamples=10000):
    """
    0 with probability p_empty, otherwise round(Gamma(shape, scale)),
    RESAMPLED (never clipped) while it exceeds max_count.
    """

    if rng.random() < p_empty:
        return 0

    for _ in range(max_resamples):
        value = round_half_up(float(rng.gamma(shape, scale)))

        if value <= max_count:
            return value

    raise RuntimeError(
        f"zero_inflated_truncated_gamma: no draw <= {max_count} in "
        f"{max_resamples} resamples (shape={shape}, scale={scale})."
    )


def detection_rng_streams(base_seed, seed_stream):
    """
    Independent count / placement / blueprint generators derived from
    SeedSequence([base_seed, seed_stream]): the count schedule never
    depends on how many placement retries a spawn needed.
    """

    count_seq, placement_seq, blueprint_seq = np.random.SeedSequence(
        [int(base_seed), int(seed_stream)]
    ).spawn(3)

    return {
        "count": np.random.default_rng(count_seq),
        "placement": np.random.default_rng(placement_seq),
        "blueprint": np.random.default_rng(blueprint_seq),
    }


def route_key_hash(route_key):
    """Stable (process-independent) 32-bit hash of a 'Town/route' key; 0 for None."""

    return 0 if route_key is None else zlib.crc32(str(route_key).encode("utf-8"))


def per_frame_rng_streams(base_seed, seed_stream, route_key, frame_index):
    """
    PER_FRAME_RANDOMIZATION: count / placement / blueprint / category
    generators of ONE canonical frame, derived only from (base_seed,
    seed_stream, route, frame_index) -- frame n's configuration never
    depends on how many draws frames < n consumed.
    """

    count_seq, placement_seq, blueprint_seq, category_seq = np.random.SeedSequence(
        [int(base_seed), int(seed_stream), route_key_hash(route_key), int(frame_index)]
    ).spawn(4)

    return {
        "count": np.random.default_rng(count_seq),
        "placement": np.random.default_rng(placement_seq),
        "blueprint": np.random.default_rng(blueprint_seq),
        "category": np.random.default_rng(category_seq),
    }


def sample_frame_categories(rng, weights, count, available=DETECTION_CATEGORIES):
    """
    PER_FRAME_RANDOMIZATION: `count` i.i.d. categories drawn with the
    category weights (8:4:2:8 by default) restricted to `available`, so the
    class composition varies frame to frame while the expected ratio is
    unchanged.
    """

    usable = [c for c in DETECTION_CATEGORIES if c in available and weights.get(c, 0.0) > 0]

    if count <= 0 or not usable:
        return []

    p = np.array([float(weights[c]) for c in usable], dtype=np.float64)
    p /= p.sum()

    return [usable[int(i)] for i in rng.choice(len(usable), size=int(count), p=p)]


def sample_yaw_offset(rng, range_deg=360.0):
    """Uniform in [0, range_deg)."""

    value = float(rng.uniform(0.0, range_deg))

    return value if value < range_deg else 0.0


def normalize_yaw_deg(yaw):
    """[0, 360)."""

    value = float(yaw) % 360.0

    return value if value < 360.0 else 0.0


def obb_corners_2d(obb):
    """obb = (cx, cy, yaw_deg, half_length, half_width) -> (4, 2) corners."""

    cx, cy, yaw_deg, half_length, half_width = obb
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    ax, ay = c * half_length, s * half_length
    bx, by = -s * half_width, c * half_width

    return np.array([
        [cx + ax + bx, cy + ay + by],
        [cx + ax - bx, cy + ay - by],
        [cx - ax - bx, cy - ay - by],
        [cx - ax + bx, cy - ay + by],
    ], dtype=np.float64)


def obb_overlap_2d(obb_a, obb_b, margin=0.0):
    """
    Separating-axis test for two rotated rectangles, each inflated by
    `margin` (m, per side). True when they overlap (touching counts).
    """

    a = (obb_a[0], obb_a[1], obb_a[2], obb_a[3] + margin, obb_a[4] + margin)
    b = (obb_b[0], obb_b[1], obb_b[2], obb_b[3] + margin, obb_b[4] + margin)

    # Cheap bounding-circle reject first.
    radius_a = math.hypot(a[3], a[4])
    radius_b = math.hypot(b[3], b[4])

    if math.hypot(a[0] - b[0], a[1] - b[1]) > radius_a + radius_b:
        return False

    corners_a = obb_corners_2d(a)
    corners_b = obb_corners_2d(b)

    for yaw_deg in (a[2], b[2]):
        yaw = math.radians(yaw_deg)

        for axis in ((math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw))):
            axis = np.asarray(axis)
            proj_a = corners_a @ axis
            proj_b = corners_b @ axis

            if proj_a.max() < proj_b.min() or proj_b.max() < proj_a.min():
                return False

    return True


def center_spacing_ok(xy, other_xys, min_spacing):
    for other in other_xys:
        if math.hypot(xy[0] - other[0], xy[1] - other[1]) < min_spacing:
            return False

    return True


def angle_from_forward_deg(origin_xy, forward_yaw_deg, point_xy):
    dx = point_xy[0] - origin_xy[0]
    dy = point_xy[1] - origin_xy[1]
    bearing = math.degrees(math.atan2(dy, dx))

    return abs((bearing - forward_yaw_deg + 180.0) % 360.0 - 180.0)


def within_fov(origin_xy, forward_yaw_deg, point_xy, half_angle_deg):
    """Horizontal acceptance cone around the camera forward axis."""

    return angle_from_forward_deg(origin_xy, forward_yaw_deg, point_xy) <= half_angle_deg


def within_fov_mask(origin_xy, forward_yaw_deg, xs, ys, half_angle_deg):
    bearing = np.degrees(np.arctan2(np.asarray(ys) - origin_xy[1], np.asarray(xs) - origin_xy[0]))
    diff = np.abs((bearing - forward_yaw_deg + 180.0) % 360.0 - 180.0)

    return diff <= half_angle_deg


def dedup_candidate_indices(xs, ys, grid_m):
    """Indices of the first candidate in each grid_m x grid_m cell (order kept)."""

    seen = set()
    keep = []

    for index, (x, y) in enumerate(zip(xs, ys)):
        cell = (int(math.floor(x / grid_m)), int(math.floor(y / grid_m)))

        if cell in seen:
            continue

        seen.add(cell)
        keep.append(index)

    return keep


def route_grid_cells(route_xy, arc_length, cell_size, max_lateral):
    """
    Centers of the cell_size x cell_size cells of the route-relative
    (route_s, lateral) grid anchored at route_s = 0 and the centerline:
    route_s = cell * (k + 0.5) along the dense route, lateral = cell * (j +
    0.5) along the route normal, |lateral| <= max_lateral.
    Returns (grid_s, lateral, x, y, segment_index) arrays.
    """

    route_xy = np.asarray(route_xy, dtype=np.float64)
    arc = np.asarray(arc_length, dtype=np.float64)
    empty = (np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=int))

    if len(arc) < 2 or arc[-1] <= 0.0:
        return empty

    rows = cell_size * (np.arange(int(math.floor(arc[-1] / cell_size - 0.5)) + 1) + 0.5)
    j_max = int(math.floor(max_lateral / cell_size - 0.5))
    offsets = cell_size * (np.arange(-j_max - 1, j_max + 1) + 0.5)

    segment = np.clip(np.searchsorted(arc, rows, side="right") - 1, 0, len(arc) - 2)
    delta = route_xy[segment + 1] - route_xy[segment]
    length = np.hypot(delta[:, 0], delta[:, 1])
    ok = length > 1e-9
    rows, segment, delta, length = rows[ok], segment[ok], delta[ok], length[ok]

    t = (rows - arc[segment]) / length
    base = route_xy[segment] + t[:, None] * delta
    normal = np.stack([-delta[:, 1], delta[:, 0]], axis=1) / length[:, None]

    grid_s = np.repeat(rows, len(offsets))
    lateral = np.tile(offsets, len(rows))
    xy = np.repeat(base, len(offsets), axis=0) + lateral[:, None] * np.repeat(normal, len(offsets), axis=0)

    return grid_s, lateral, xy[:, 0], xy[:, 1], np.repeat(segment, len(offsets))


def grid_row_distances(ego_s, min_distance, max_distance, cell_size):
    """route_s - ego_s of every grid row center within [min_distance, max_distance] ahead."""

    k0 = int(math.ceil((ego_s + min_distance) / cell_size - 0.5))
    k1 = int(math.floor((ego_s + max_distance) / cell_size - 0.5))

    return cell_size * (np.arange(k0, k1 + 1) + 0.5) - ego_s


def is_large_vehicle_blueprint(bp_id, patterns):
    """A "vehicle.*" blueprint ID containing any large-vehicle pattern (case-insensitive)."""

    bp_id = str(bp_id).lower()

    return bp_id.startswith("vehicle.") and any(str(p).lower() in bp_id for p in patterns)


def large_object_distance_weight(distance, distance_weights):
    """Weight of the first (upper_bound_m, weight) band with distance < upper_bound_m; 1.0 beyond."""

    for upper, weight in sorted(distance_weights):
        if distance < upper:
            return float(weight)

    return 1.0


def route_projection(route_xy, arc_length, x, y):
    """
    (route_s, lateral) of the dense-route point nearest to world (x, y).

    The single route_s definition of every candidate source (lane /
    sidewalk / junction / crosswalk): the candidate's own world position
    projected onto the dense route. Never the arc length of the route
    point whose cross-section produced the candidate -- on curves and
    merges that point can lie well ahead of the candidate (Town15 route_1:
    +16 m, so ego_lane_early never fired for a sprinter 5 m ahead).
    """

    route_xy = np.asarray(route_xy, dtype=np.float64)
    d2 = (route_xy[:, 0] - x) ** 2 + (route_xy[:, 1] - y) ** 2
    index = int(np.argmin(d2))

    return float(arc_length[index]), math.sqrt(float(d2[index]))


def ego_lane_early_despawn(category, on_ego_path, relative_s, early_distance):
    """
    Vehicle-like object occupying ego's route lane, now 0 <= route_s - ego_s
    < early_distance ahead: destroyed regardless of camera visibility so the
    static actor never stops BasicAgent.
    """

    return (
        category in VEHICLE_LIKE
        and bool(on_ego_path)
        and relative_s is not None
        and 0.0 <= relative_s < early_distance
    )


def ego_front_probe_obb(x, y, yaw_deg, half_length, half_width, ahead_m=BLOCKING_CONTACT_PROBE_AHEAD_M):
    """2D OBB (cx, cy, yaw, hx, hy) of the ego body extended ahead_m past its front."""

    yaw = math.radians(yaw_deg)
    shift = 0.5 * float(ahead_m)

    return (x + shift * math.cos(yaw), y + shift * math.sin(yaw), yaw_deg, half_length + shift, half_width)


def select_blocking_actor(managed_actors, hazard_actor_id=None, contact_actor_ids=()):
    """
    (managed entry, trigger) of the blocking-actor recovery target, or
    (None, None). Only an entry of the
    detection manager's own managed_actors with a vehicle-like category can
    be returned (map actors, the ego, pedestrians and anything not spawned
    by DetectionSpawnManager never are). BasicAgent's current vehicle
    hazard wins; otherwise the first managed vehicle-like actor touching the
    ego's front probe.
    """

    by_id = {
        int(m["actor_id"]): m for m in managed_actors
        if m.get("category") in VEHICLE_LIKE
    }

    if hazard_actor_id is not None and int(hazard_actor_id) in by_id:
        return by_id[int(hazard_actor_id)], "basic_agent_hazard"

    for actor_id in contact_actor_ids:
        if int(actor_id) in by_id:
            return by_id[int(actor_id)], "front_contact"

    return None, None


def despawn_decision(visible_in_camera, relative_s, distance_m, behind_distance, far_distance):
    """
    (should_despawn, reason). A camera-visible object is never despawned
    here (the ego-lane early despawn is a separate rule, see
    ego_lane_early_despawn()).
    'behind': out of camera AND route_s - ego_s <= -behind_distance.
    'far'   : out of camera AND straight-line distance > far_distance.
    """

    if visible_in_camera:
        return False, None

    if relative_s is not None and relative_s <= -behind_distance:
        return True, "behind"

    if distance_m > far_distance:
        return True, "far"

    return False, None


def spawn_budget(target, visible_valid_count, managed_count, max_new_per_update, max_managed):
    """
    Soft-target spawn count for one update: only the deficit against the
    camera-valid count, capped per update and by the managed population.
    A target below the visible count never removes anything (returns 0).
    """

    deficit = int(target) - int(visible_valid_count)

    if deficit <= 0:
        return 0

    return max(0, min(deficit, int(max_new_per_update), int(max_managed) - int(managed_count)))


def resolve_category_weights(cfg):
    weights = cfg.DETECTION.get("CATEGORY_WEIGHTS")

    if weights is None:
        weights = {
            "vehicle": cfg.SPAWN.N_VEHICLES,
            "motorcyclist": cfg.SPAWN.N_MOTORCYCLES,
            "cyclist": cfg.SPAWN.N_BICYCLES,
            "pedestrian": cfg.SPAWN.N_PEDESTRIANS,
        }

    return {category: float(weights.get(category, 0)) for category in DETECTION_CATEGORIES}


def choose_category_by_allocation(picks, weights, available=DETECTION_CATEGORIES):
    """
    Deterministic weighted round-robin: the category whose cumulative pick
    count lags its largest-remainder allocation (reused from the canonical
    policy) of (total picks + 1) the most. Based on picks, not successful
    spawns, so a category that keeps failing (e.g. no sidewalk nearby)
    cannot starve the others.
    """

    usable = {category: (weights[category] if category in available else 0.0) for category in DETECTION_CATEGORIES}

    if sum(usable.values()) <= 0:
        return None

    total = sum(picks.get(category, 0) for category in DETECTION_CATEGORIES) + 1
    allocation = allocate_by_category_weight(total, usable, categories=DETECTION_CATEGORIES)

    best = None
    best_deficit = None

    for category in DETECTION_CATEGORIES:
        if usable[category] <= 0:
            continue

        deficit = allocation[category] - picks.get(category, 0)

        if best is None or deficit > best_deficit:
            best, best_deficit = category, deficit

    return best


def candidate_pools_for_source(source):
    return CANDIDATE_POOLS_BY_SOURCE.get(source, ())


def point_in_polygon(x, y, polygon):
    """Ray casting; polygon = [(x, y), ...] (open or closed)."""

    inside = False
    n = len(polygon)
    j = n - 1

    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]

        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi

            if x < x_cross:
                inside = not inside

        j = i

    return inside


def split_crosswalk_polygons(locations, tolerance=1e-3):
    """carla.Map.get_crosswalks(): consecutive closed polygons (first point repeated)."""

    polygons = []
    current = []

    for location in locations:
        point = (float(location.x), float(location.y), float(location.z))
        current.append(point)

        if (
            len(current) > 2
            and abs(current[0][0] - point[0]) < tolerance
            and abs(current[0][1] - point[1]) < tolerance
        ):
            polygons.append(current[:-1])
            current = []

    return polygons


class DetectionObjectCountSchedule:
    """
    Zero-inflated truncated Gamma target held for U[min, max] simulation
    ticks, then redrawn. Uses its own RNG stream only.
    """

    def __init__(self, rng, cfg):
        self.rng = rng
        self.shape = float(cfg.DETECTION.OBJECT_COUNT_GAMMA_SHAPE)
        self.scale = float(cfg.DETECTION.OBJECT_COUNT_GAMMA_SCALE)
        self.p_empty = float(cfg.DETECTION.OBJECT_COUNT_P_EMPTY)
        self.max_count = int(cfg.DETECTION.OBJECT_COUNT_MAX)
        self.interval_min = int(cfg.DETECTION.TARGET_INTERVAL_MIN_TICKS)
        self.interval_max = int(cfg.DETECTION.TARGET_INTERVAL_MAX_TICKS)

        self.segments = []
        self.next_segment_start_tick = 0
        self.current_target = None

    def sample_target_count(self):
        return zero_inflated_truncated_gamma(self.rng, self.shape, self.scale, self.p_empty, self.max_count)

    def _draw_segment(self):
        target = self.sample_target_count()
        length = int(self.rng.integers(self.interval_min, self.interval_max + 1))
        start = self.next_segment_start_tick

        self.segments.append({"start_tick": start, "length_ticks": length, "target": target})
        self.current_target = target
        self.next_segment_start_tick = start + length

    def target_for_tick(self, tick):
        while tick >= self.next_segment_start_tick:
            self._draw_segment()

        index = bisect.bisect_right([s["start_tick"] for s in self.segments], tick) - 1

        return self.segments[max(index, 0)]["target"]


# ============================================================
# CARLA-side manager
# ============================================================

class DetectionSpawnManager:
    """
    Same calling surface generate_canonical_geometry() uses for the other
    background managers (managed_actors with "actor" / "category", update(),
    destroy_all()), plus detection-only statistics outputs.
    """

    def __init__(self, world, client, ego, dense_route, cfg, output_root=None, route_key=None, vehicle_hazard_checker=None):
        self.world = world
        self.client = client
        self.ego = ego
        self.dense_route = dense_route
        self.cfg = cfg
        self.det = cfg.DETECTION
        self.carla_map = world.get_map()

        # PER_FRAME_RANDOMIZATION: every recorded frame gets a fresh object
        # configuration (reconfigure()); False keeps the persistent policy.
        self.per_frame = bool(self.det.get("PER_FRAME_RANDOMIZATION", False))
        self.route_key = route_key
        self.vehicle_hazard_checker = vehicle_hazard_checker
        self.frame_targets = []
        self.timing = Counter()

        self.rngs = detection_rng_streams(cfg.SPAWN.SEED, self.det.SEED_STREAM)
        self.schedule = DetectionObjectCountSchedule(self.rngs["count"], cfg)
        self.category_weights = resolve_category_weights(cfg)

        pools = get_traffic_blueprints(world)
        self.blueprint_pools = {
            category: [bp for bp in pools.get(category, []) if not is_bus_blueprint(bp)]
            for category in VEHICLE_LIKE
        }
        self.blueprint_pools["pedestrian"] = get_walker_blueprints(world)

        self.arc_length = build_route_arc_length_table(dense_route)
        self.route_xy = np.array(
            [[wp.transform.location.x, wp.transform.location.y] for wp, _ in dense_route],
            dtype=np.float64,
        )

        self.managed_actors = []
        self.bbox_extent_cache = {}
        self.category_picks = Counter()
        self.camera_projector = None
        self.logical_id_resolver = None

        self.total_spawned = 0
        self.total_despawned = 0
        self.despawn_reasons = Counter()
        self.rejected_spawn_counts = Counter()
        self.spawned_by_category = Counter()
        self.spawned_by_source = Counter()
        self.spawned_in_junction = 0
        self.spawned_on_ego_lane = 0
        self.failed_objects = 0
        self.update_index = 0
        self.history = []
        self.visible_counts = []
        self.yaw_offsets = []

        self._next_spawn_index = 0
        self._pending_log = []

        self.output_root = output_root
        self._spawn_log_file = None
        self._stats_file = None

        if str(self.det.EGO_PATH_CLEARANCE).lower() not in ("collision", "lane", "off"):
            raise ValueError("EGO_PATH_CLEARANCE must be collision, lane or off")
        if (str(self.det.EGO_PATH_CLEARANCE).lower() == "lane"
                and float(self.det.EGO_LANE_SPAWN_MIN_DISTANCE) <= float(self.det.EGO_LANE_EARLY_DESPAWN_DISTANCE)):
            raise ValueError(
                "cfg.DETECTION.EGO_LANE_SPAWN_MIN_DISTANCE must be greater than "
                "EGO_LANE_EARLY_DESPAWN_DISTANCE (an ego-lane object would be "
                "destroyed right after spawning)."
            )

        # Blocking-actor recovery (cfg.DETECTION.BLOCKING_ACTOR_RECOVERY_*):
        # its own simulation-clock no-progress timer, far shorter than the
        # route watchdog's.
        self.blocking_recovery_watchdog = None

        if bool(self.det.get("BLOCKING_ACTOR_RECOVERY_ENABLED", False)):
            self.blocking_recovery_watchdog = RouteProgressWatchdog(
                timeout_s=float(self.det.BLOCKING_ACTOR_RECOVERY_NO_PROGRESS_S),
                min_progress_m=float(cfg.ROUTE_WATCHDOG.MIN_PROGRESS_M),
            )

        self._build_ego_path_segments()
        self.candidate_index = self.build_candidate_index()

        print(
            f"[Detection] candidates: vehicle-like={len(self.candidate_index['vehicle']['records'])} "
            f"pedestrian={len(self.candidate_index['pedestrian']['records'])} "
            f"(sources={dict(self.candidate_index['source_counts'])}) "
            f"crosswalk_polygons={self.candidate_index['crosswalk_polygons']}"
        )
        print(
            "[Detection] blueprint pools: "
            + " ".join(f"{c}={len(self.blueprint_pools[c])}" for c in DETECTION_CATEGORIES)
            + f" category_weights={self.category_weights}"
        )
        print(f"[Detection] large-object blueprints: {self.large_blueprint_ids()}")

        if output_root is not None:
            self.open_outputs(output_root)

    # --------------------------------------------------------
    # Outputs
    # --------------------------------------------------------

    def open_outputs(self, output_root):
        self.output_root = output_root
        self._spawn_log_file = open(os.path.join(output_root, SPAWN_LOG_FILENAME), "w", encoding="utf-8")
        self._stats_file = open(os.path.join(output_root, FRAME_STATS_FILENAME), "w", encoding="utf-8", newline="")
        self._stats_file.write(",".join(FRAME_STATS_COLUMNS) + "\n")

    def set_camera_projector(self, projector):
        """Left-RGB CameraProjector (AnnotationWriter.projector) for the despawn visibility test."""

        self.camera_projector = projector

    def set_logical_id_resolver(self, resolver):
        self.logical_id_resolver = resolver

    # --------------------------------------------------------
    # Route geometry
    # --------------------------------------------------------

    def _build_ego_path_segments(self):
        cx, cy, yaw, half_length, half_width = [], [], [], [], []

        for i in range(len(self.dense_route) - 1):
            wp_a = self.dense_route[i][0]
            wp_b = self.dense_route[i + 1][0]
            a = wp_a.transform.location
            b = wp_b.transform.location
            length = math.hypot(b.x - a.x, b.y - a.y)

            cx.append((a.x + b.x) * 0.5)
            cy.append((a.y + b.y) * 0.5)
            yaw.append(math.degrees(math.atan2(b.y - a.y, b.x - a.x)) if length > 1e-6 else wp_a.transform.rotation.yaw)
            half_length.append(length * 0.5 + EGO_PATH_SEGMENT_OVERLAP_M)
            half_width.append(max(wp_a.lane_width, wp_b.lane_width) * 0.5)

        self.ego_path = {
            "cx": np.asarray(cx), "cy": np.asarray(cy), "yaw": np.asarray(yaw),
            "half_length": np.asarray(half_length), "half_width": np.asarray(half_width),
        }
        self.ego_path["radius"] = np.hypot(self.ego_path["half_length"], self.ego_path["half_width"])

    def _route_projection(self, x, y):
        """(route_s, lateral distance) of the nearest dense-route point."""

        return route_projection(self.route_xy, self.arc_length, x, y)

    def build_candidate_index(self):
        """
        Route-relative grid candidates, built once per route (map queries
        are client-side, no RPC): the center of every GRID_CELL_SIZE_M cell
        of the (route_s, lateral) grid (route_grid_cells()) within
        MAX_LATERAL_OFFSET of the route, kept only on a valid surface:

            Driving lane (junction lanes if INCLUDE_JUNCTIONS) /
            Sidewalk lane  -> vehicle-like + pedestrian pools
            else inside a carla.Map.get_crosswalks() polygon
                           -> pedestrian pool

        All sources of a pool are merged (CANDIDATE_POOLS_BY_SOURCE).

        Each record carries its grid_s (row of the grid, sampling bin) and
        its route_s (route arc length of the nearest route point to its own
        position). Deduplicated on a CANDIDATE_DEDUP_GRID_M grid.
        """

        max_lateral = float(self.det.get("MAX_LATERAL_OFFSET", 20.0))
        include_junctions = bool(self.det.INCLUDE_JUNCTIONS)
        surface_types = carla.LaneType.Driving | carla.LaneType.Sidewalk

        pools = {"vehicle": [], "pedestrian": []}

        def add_record(record):
            for key in candidate_pools_for_source(record["source"]):
                pools[key].append(record)

        def make_record(waypoint, route_s, lateral, source, grid_s, location):
            return {
                "x": float(location.x), "y": float(location.y), "z": float(location.z),
                "yaw": float(waypoint.transform.rotation.yaw),
                "grid_s": float(grid_s), "route_s": float(route_s), "lateral": float(lateral),
                "road_id": int(waypoint.road_id), "lane_id": int(waypoint.lane_id),
                "is_junction": bool(waypoint.is_junction), "source": source,
            }

        try:
            polygons = split_crosswalk_polygons(self.carla_map.get_crosswalks())
        except Exception as exc:  # API missing / broken -> sidewalk-only policy
            print(f"[Detection] get_crosswalks() unavailable ({exc}); sidewalk-only pedestrian candidates")
            polygons = []

        polygons = [[(p[0], p[1]) for p in polygon] for polygon in polygons]
        buckets = {}

        for p_index, xy in enumerate(polygons):
            xs = [p[0] for p in xy]
            ys = [p[1] for p in xy]

            for bx in range(int(math.floor(min(xs) / CROSSWALK_BUCKET_M)), int(math.floor(max(xs) / CROSSWALK_BUCKET_M)) + 1):
                for by in range(int(math.floor(min(ys) / CROSSWALK_BUCKET_M)), int(math.floor(max(ys) / CROSSWALK_BUCKET_M)) + 1):
                    buckets.setdefault((bx, by), []).append(p_index)

        def crosswalk_at(x, y):
            bucket = (int(math.floor(x / CROSSWALK_BUCKET_M)), int(math.floor(y / CROSSWALK_BUCKET_M)))

            for p_index in buckets.get(bucket, ()):
                if point_in_polygon(x, y, polygons[p_index]):
                    return p_index

            return None

        used_polygons = set()
        grid_s, _offsets, xs, ys, segments = route_grid_cells(
            self.route_xy, self.arc_length, float(self.det.GRID_CELL_SIZE_M), max_lateral,
        )

        for gs, gx, gy, segment in zip(grid_s, xs, ys, segments):
            location = carla.Location(
                x=float(gx), y=float(gy), z=float(self.dense_route[int(segment)][0].transform.location.z),
            )
            waypoint = self.carla_map.get_waypoint(location, project_to_road=False, lane_type=surface_types)
            polygon = None

            if waypoint is not None and waypoint.lane_type == carla.LaneType.Driving:
                if waypoint.is_junction and not include_junctions:
                    continue
                source = "junction" if waypoint.is_junction else "lane"
            elif waypoint is not None and waypoint.lane_type == carla.LaneType.Sidewalk:
                source = "sidewalk"
            else:
                polygon = crosswalk_at(gx, gy)

                if polygon is None:
                    continue

                waypoint = self.carla_map.get_waypoint(location, project_to_road=True, lane_type=carla.LaneType.Any)

                if waypoint is None:
                    continue

                source = "crosswalk"

            # route_s / lateral of the cell center's own position.
            s, lateral = self._route_projection(gx, gy)

            if lateral > max_lateral:
                continue

            if polygon is not None:
                used_polygons.add(polygon)

            location.z = waypoint.transform.location.z
            add_record(make_record(waypoint, s, lateral, source, gs, location))

        grid = float(self.det.CANDIDATE_DEDUP_GRID_M)
        index = {"source_counts": Counter(), "crosswalk_polygons": len(used_polygons)}

        for key, records in pools.items():
            keep = dedup_candidate_indices([r["x"] for r in records], [r["y"] for r in records], grid)
            records = [records[i] for i in keep]
            records.sort(key=lambda r: r["grid_s"])

            for record in records:
                index["source_counts"][f"{key}:{record['source']}"] += 1

            index[key] = {
                "records": records,
                "grid_s": np.array([r["grid_s"] for r in records], dtype=np.float64),
                "route_s": np.array([r["route_s"] for r in records], dtype=np.float64),
                "x": np.array([r["x"] for r in records], dtype=np.float64),
                "y": np.array([r["y"] for r in records], dtype=np.float64),
            }

        return index

    # --------------------------------------------------------
    # Sampling
    # --------------------------------------------------------

    def sample_target_count(self):
        return self.schedule.sample_target_count()

    def is_large_vehicle_blueprint(self, bp_id):
        return is_large_vehicle_blueprint(bp_id, self.det.LARGE_VEHICLE_BLUEPRINT_PATTERNS)

    def large_blueprint_ids(self):
        return sorted(
            bp.id for pool in self.blueprint_pools.values() for bp in pool
            if self.is_large_vehicle_blueprint(bp.id)
        )

    def grid_rows(self, context, blueprint_id):
        """
        Grid rows [SPAWN_MIN_DISTANCE, SPAWN_MAX_DISTANCE] ahead of ego_s
        and their sampling weights: 1.0, or LARGE_OBJECT_DISTANCE_WEIGHTS of
        the row distance for a large object.
        """

        distance = grid_row_distances(
            context["ego_s"], float(self.det.SPAWN_MIN_DISTANCE), float(self.det.SPAWN_MAX_DISTANCE),
            float(self.det.GRID_CELL_SIZE_M),
        )
        large = self.is_large_vehicle_blueprint(blueprint_id)
        weight = np.ones(len(distance), dtype=np.float64)

        if large:
            weight = np.array(
                [large_object_distance_weight(d, self.det.LARGE_OBJECT_DISTANCE_WEIGHTS) for d in distance],
                dtype=np.float64,
            )

        return {"distance": distance, "weight": weight, "large": large}

    def sample_distance(self, rows):
        """Route distance of one grid row drawn with the row weights (None if none can be drawn)."""

        total = float(rows["weight"].sum())

        if total <= 0.0:
            return None

        index = int(self.rngs["placement"].choice(len(rows["weight"]), p=rows["weight"] / total))

        return float(rows["distance"][index])

    def sample_yaw(self, waypoint_yaw):
        offset = sample_yaw_offset(self.rngs["placement"], float(self.det.YAW_RANDOM_RANGE_DEG))

        return offset, normalize_yaw_deg(waypoint_yaw + offset)

    def choose_category(self):
        available = [c for c in DETECTION_CATEGORIES if self.blueprint_pools.get(c)]
        category = choose_category_by_allocation(self.category_picks, self.category_weights, available)

        if category is not None:
            self.category_picks[category] += 1

        return category

    def choose_blueprint(self, category):
        pool = self.blueprint_pools[category]
        rng = self.rngs["blueprint"]
        blueprint = pool[int(rng.integers(len(pool)))]

        if category == "pedestrian":
            if blueprint.has_attribute("is_invincible"):
                blueprint.set_attribute("is_invincible", "false")
        else:
            blueprint = prepare_blueprint(blueprint, rng)

        return blueprint

    def find_spawn_candidates(self, category, target_s, context):
        """Indices of candidates of the grid row at target_s (|grid_s - target_s| <= cell / 2) inside the camera cone."""

        key = "pedestrian" if category == "pedestrian" else "vehicle"
        table = self.candidate_index[key]
        half_width = 0.5 * float(self.det.GRID_CELL_SIZE_M)

        lo = int(np.searchsorted(table["grid_s"], target_s - half_width, side="left"))
        hi = int(np.searchsorted(table["grid_s"], target_s + half_width, side="right"))

        if hi <= lo:
            return key, []

        mask = within_fov_mask(
            context["camera_xy"], context["camera_yaw"],
            table["x"][lo:hi], table["y"][lo:hi],
            float(self.det.SPAWN_FOV_HALF_ANGLE_DEG),
        )

        return key, [lo + int(i) for i in np.flatnonzero(mask)]

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    def validate_fov(self, xy, context):
        return within_fov(context["camera_xy"], context["camera_yaw"], xy, float(self.det.SPAWN_FOV_HALF_ANGLE_DEG))

    def validate_spacing(self, obb):
        margin = float(self.det.OBB_OVERLAP_MARGIN)

        if not center_spacing_ok((obb[0], obb[1]), [m["obb"][:2] for m in self.managed_actors], float(self.det.MIN_OBJECT_SPACING)):
            return "spacing"

        for managed in self.managed_actors:
            if obb_overlap_2d(obb, managed["obb"], margin):
                return "obb_overlap"

        return None

    def validate_ego_path_clearance(self, obb, ego_route_index):
        if str(self.det.EGO_PATH_CLEARANCE).lower() == "off":
            return True

        return not self.occupies_ego_path(obb, ego_route_index)

    def occupies_ego_path(self, obb, ego_route_index):
        """Margin-inflated footprint overlaps the lane area ego still has to drive."""

        path = self.ego_path

        if len(path["cx"]) == 0:
            return False

        margin = float(self.det.OBB_OVERLAP_MARGIN)
        start = max(0, int(ego_route_index) - EGO_PATH_BEHIND_INDICES)
        obb_radius = math.hypot(obb[3] + margin, obb[4] + margin)

        dist = np.hypot(path["cx"][start:] - obb[0], path["cy"][start:] - obb[1])
        near = np.flatnonzero(dist <= path["radius"][start:] + obb_radius + margin)

        for i in near:
            j = start + int(i)
            segment = (path["cx"][j], path["cy"][j], path["yaw"][j], path["half_length"][j], path["half_width"][j])

            if _overlap_inflate_first(obb, segment, margin):
                return True

        return False

    def ego_lane_spawn_allowed(self, category, relative_s):
        """Vehicle-like candidate far enough ahead to sit in ego's lane."""

        return (
            category in VEHICLE_LIKE
            and relative_s is not None
            and relative_s >= float(self.det.EGO_LANE_SPAWN_MIN_DISTANCE)
        )

    def ego_collision_risk(self, obb, context):
        return swept_obb_overlap(
            context["ego_obb"], obb, context["ego_displacement"],
            margin=float(self.det.OBB_OVERLAP_MARGIN),
            yaw_change_deg=context["ego_yaw_change"],
            rotation_radius=context["ego_rotation_radius"],
        )

    def ego_vehicle_hazard(self, actor, category):
        """Apply the same obstacle geometry to every detection category.

        The callback's legacy vehicle name is retained for compatibility.
        It passes this actor explicitly to BasicAgent's bbox/route test,
        so pedestrians are checked too instead of using its vehicle filter.
        """
        checker = getattr(self, "vehicle_hazard_checker", None)
        return bool(
            str(self.det.EGO_PATH_CLEARANCE).lower() == "collision"
            and category in DETECTION_CATEGORIES
            and checker is not None
            and checker(actor)
        )

    def validate_candidate(self, obb, context, category=None, relative_s=None):
        """Collision-only ego exclusion by default; preserve legacy lane mode."""
        collision_mode = str(self.det.EGO_PATH_CLEARANCE).lower() == "collision"
        if collision_mode:
            if self.ego_collision_risk(obb, context):
                return "ego_collision"
        elif math.hypot(obb[0] - context["ego_xy"][0], obb[1] - context["ego_xy"][1]) < float(self.det.MIN_EGO_SPACING):
            return "ego_spacing"

        reason = self.validate_spacing(obb)
        if reason is not None:
            return reason
        if (not collision_mode
                and not self.validate_ego_path_clearance(obb, context["ego_route_index"])
                and not self.ego_lane_spawn_allowed(category, relative_s)):
            return "ego_path"
        return None

    # --------------------------------------------------------
    # Spawn
    # --------------------------------------------------------

    def _half_extents(self, blueprint_id, category):
        return self.bbox_extent_cache.get(blueprint_id, DEFAULT_HALF_EXTENTS[category])

    def _ground_z(self, x, y, z, category):
        probe = carla.Location(x=x, y=y, z=z + WALKER_GROUND_PROBE_HEIGHT_M)
        hit = self.world.ground_projection(probe, WALKER_GROUND_SEARCH_DISTANCE_M)
        labels = WALKER_GROUND_LABELS if category == "pedestrian" else VEHICLE_GROUND_LABELS

        if hit is None or hit.label not in labels:
            return None

        return float(hit.location.z)

    @staticmethod
    def _obb_from_bbox(x, y, yaw_deg, bbox):
        yaw = math.radians(yaw_deg)
        c, s = math.cos(yaw), math.sin(yaw)
        ox, oy = bbox.location.x, bbox.location.y

        return (x + c * ox - s * oy, y + s * ox + c * oy, yaw_deg + bbox.rotation.yaw, bbox.extent.x, bbox.extent.y)

    def _make_context(self, ego_route_index):
        ego_tf = self.ego.get_transform()
        cam = self.cfg.SENSOR.CAMERA
        camera_location = ego_tf.transform(carla.Location(x=cam.X, y=0.0, z=cam.Z))
        index = max(0, min(int(ego_route_index), len(self.arc_length) - 1))

        context = {
            "ego_tf": ego_tf,
            "ego_xy": (ego_tf.location.x, ego_tf.location.y),
            "ego_route_index": index,
            "ego_s": self.arc_length[index],
            "camera_xy": (camera_location.x, camera_location.y),
            "camera_yaw": ego_tf.rotation.yaw + cam.YAW,
        }

        if str(self.det.EGO_PATH_CLEARANCE).lower() == "collision":
            # Look only as far as the next update, not along the entire route.
            # Include optional hidden settle ticks conservatively, although
            # detection_settle restores ego after those ticks.
            ticks = int(self.det.UPDATE_INTERVAL_TICKS)
            if self.det.get("PER_FRAME_RANDOMIZATION", False):
                ticks += int(self.det.get("PER_FRAME_SETTLE_TICKS", 0))
            horizon = ticks * float(self.cfg.SIMULATION.FIXED_DELTA_SECONDS)
            if horizon <= 0 or not math.isfinite(horizon):
                raise ValueError("Collision prediction interval must be positive and finite")
            bbox = self.ego.bounding_box
            velocity = self.ego.get_velocity()
            angular_velocity = self.ego.get_angular_velocity()
            context.update({
                "ego_obb": self._obb_from_bbox(ego_tf.location.x, ego_tf.location.y, ego_tf.rotation.yaw, bbox),
                "ego_displacement": (velocity.x * horizon, velocity.y * horizon),
                "ego_yaw_change": angular_velocity.z * horizon,
                # Rotation is around the actor origin, which need not equal
                # the bounding-box center.
                "ego_rotation_radius": math.hypot(bbox.extent.x, bbox.extent.y) + math.hypot(bbox.location.x, bbox.location.y),
            })
        return context

    def spawn_object(self, tick, context, rejected, category=None, frame_index=None):
        """
        One object: up to MAX_SPAWN_RETRIES candidate draws; False if none
        worked. category=None -> the persistent policy's round-robin pick.
        """

        if category is None:
            category = self.choose_category()

        if category is None:
            return False

        blueprint = self.choose_blueprint(category)
        half_extents = self._half_extents(blueprint.id, category)
        rows = self.grid_rows(context, blueprint.id)

        for retry in range(int(self.det.MAX_SPAWN_RETRIES)):
            distance = self.sample_distance(rows)

            if distance is None:
                rejected["no_candidate"] += 1
                continue

            target_s = context["ego_s"] + distance
            key, candidates = self.find_spawn_candidates(category, target_s, context)

            if not candidates:
                rejected["no_candidate"] += 1
                continue

            record = self.candidate_index[key]["records"][candidates[int(self.rngs["placement"].integers(len(candidates)))]]
            yaw_offset, yaw = self.sample_yaw(record["yaw"])

            obb = (record["x"], record["y"], yaw, half_extents[0], half_extents[1])
            relative_s = record["route_s"] - context["ego_s"]
            reason = self.validate_candidate(obb, context, category, relative_s)

            if reason is not None:
                rejected[reason] += 1
                continue

            ground_z = self._ground_z(record["x"], record["y"], record["z"], category)

            if ground_z is None:
                rejected["no_ground"] += 1
                continue

            lift = SPAWN_HEIGHT_OFFSET_M + (1.0 if category == "pedestrian" else 0.0)
            spawn_tf = carla.Transform(
                carla.Location(x=record["x"], y=record["y"], z=max(ground_z, record["z"]) + lift),
                carla.Rotation(yaw=yaw),
            )

            rpc_start = time.perf_counter()
            actor = self.world.try_spawn_actor(blueprint, spawn_tf)
            self.timing["spawn_rpc_s"] += time.perf_counter() - rpc_start
            self.timing["spawn_rpc_calls"] += 1

            if actor is None:
                rejected["spawn_rpc"] += 1
                continue

            bbox = actor.bounding_box
            color = actor.attributes.get("color")
            self.bbox_extent_cache[blueprint.id] = (bbox.extent.x, bbox.extent.y, bbox.extent.z)
            real_obb = self._obb_from_bbox(record["x"], record["y"], yaw, bbox)
            reason = self.validate_candidate(real_obb, context, category, relative_s)

            if reason is not None:
                actor.destroy()
                rejected[reason] += 1
                continue

            root_z = ground_z + bbox.extent.z - bbox.location.z
            final_tf = carla.Transform(
                carla.Location(x=record["x"], y=record["y"], z=root_z),
                carla.Rotation(yaw=yaw),
            )

            # Physics OFF first, then the ground-aligned pose, in one batch
            # applied before the next world tick (no gravity settling).
            rpc_start = time.perf_counter()
            responses = self.client.apply_batch_sync([
                carla.command.SetSimulatePhysics(actor.id, False),
                carla.command.ApplyTransform(actor.id, final_tf),
            ], False)
            self.timing["transform_rpc_s"] += time.perf_counter() - rpc_start

            if any(response.error for response in responses):
                actor.destroy()
                rejected["spawn_rpc"] += 1
                continue

            # The physical sweep alone misses a BasicAgent braking hazard:
            # at rest its displacement is zero. Check this actor separately,
            # before it is registered or any dataset frame is captured.
            try:
                hazard = self.ego_vehicle_hazard(actor, category)
            except Exception:
                actor.destroy()
                raise
            if hazard:
                actor.destroy()
                rejected["ego_hazard"] += 1
                continue

            vertices_world = np.array(
                [[v.x, v.y, v.z] for v in bbox.get_world_vertices(final_tf)], dtype=np.float64,
            )

            # Route occupancy is diagnostic in collision mode. Only legacy
            # lane mode uses it for distance-based early despawning.
            on_ego_path = self.occupies_ego_path(real_obb, context["ego_route_index"])

            managed = {
                "actor_id": actor.id, "actor": actor, "controller": None, "category": category,
                "blueprint_id": blueprint.id, "color": color,
                "road_id": record["road_id"], "lane_id": record["lane_id"],
                "route_s": record["route_s"], "is_junction": record["is_junction"],
                "source": record["source"], "on_ego_path": on_ego_path,
                "transform": final_tf, "obb": real_obb, "vertices_world": vertices_world,
                "spawn_tick": int(tick), "spawn_index": self._next_spawn_index,
            }
            self.managed_actors.append(managed)

            self.total_spawned += 1
            self.spawned_by_category[category] += 1
            self.spawned_by_source[record["source"]] += 1
            self.spawned_in_junction += int(record["is_junction"])
            self.spawned_on_ego_lane += int(on_ego_path)
            self.yaw_offsets.append(yaw_offset)

            self._pending_log.append({
                "event": "spawn",
                "spawn_index": self._next_spawn_index,
                "logical_id": None,
                "actor_id": int(actor.id),
                "category": category,
                "blueprint_id": blueprint.id,
                "color": color,
                "sampled_distance": distance,
                "is_large_object": bool(rows["large"]),
                "grid_s": record["grid_s"],
                "route_s": record["route_s"],
                "relative_s_at_spawn": record["route_s"] - context["ego_s"],
                "road_id": record["road_id"],
                "lane_id": record["lane_id"],
                "is_junction": record["is_junction"],
                "is_ego_lane_candidate": on_ego_path,
                "candidate_source": record["source"],
                "waypoint_yaw": record["yaw"],
                "yaw_offset": yaw_offset,
                "final_yaw": yaw,
                "location": [record["x"], record["y"], root_z],
                "bbox_extent": [bbox.extent.x, bbox.extent.y, bbox.extent.z],
                "spawn_tick": int(tick),
                "retry_count": retry,
            })

            if frame_index is not None:
                self._pending_log[-1]["frame_index"] = int(frame_index)

            self._next_spawn_index += 1

            return True

        self.failed_objects += 1

        return False

    def initial_fill(self, ego_route_index, tick=0):
        """Spawn the first segment's target at once (no camera yet, visible count = 0)."""

        if self.per_frame:
            snapshot = self.reconfigure(tick, ego_route_index, frame_index=0)
            print(
                f"[Detection] initial_fill (per-frame) target={snapshot['target']} "
                f"spawned={snapshot['spawned']} rejected={snapshot['rejected']}"
            )
            return snapshot["spawned"]

        context = self._make_context(ego_route_index)
        target = self.schedule.target_for_tick(tick)
        rejected = Counter()
        spawned = 0

        for _ in range(min(target, int(self.det.MAX_MANAGED_OBJECTS))):
            spawned += int(self.spawn_object(tick, context, rejected))

        self.rejected_spawn_counts.update(rejected)

        print(
            f"[Detection] initial_fill target={target} spawned={spawned} "
            f"rejected={dict(rejected)}"
        )

        return spawned

    # --------------------------------------------------------
    # Lifecycle
    # --------------------------------------------------------

    def _visible_in_camera(self, managed, world_to_ego):
        if self.camera_projector is None:
            return True  # unknown -> never despawn on a guess

        vertices = managed["vertices_world"]
        homo = np.hstack([vertices, np.ones((len(vertices), 1))])
        vertices_ego = (world_to_ego @ homo.T).T[:, :3]
        uv, valid = self.camera_projector.project(self.camera_projector.ego_to_cv(vertices_ego))

        if not np.any(valid):
            return False

        u, v = uv[valid, 0], uv[valid, 1]

        return bool(
            u.max() >= 0.0 and u.min() <= self.camera_projector.width
            and v.max() >= 0.0 and v.min() <= self.camera_projector.height
        )

    def despawn_stale_objects(self, context, tick):
        world_to_ego = np.array(context["ego_tf"].get_inverse_matrix(), dtype=np.float64)
        keep = []
        to_destroy = []

        for managed in self.managed_actors:
            relative_s = managed["route_s"] - context["ego_s"]
            location = managed["transform"].location
            distance = math.hypot(location.x - context["ego_xy"][0], location.y - context["ego_xy"][1])
            visible = self._visible_in_camera(managed, world_to_ego)

            if str(self.det.EGO_PATH_CLEARANCE).lower() == "collision":
                if self.ego_collision_risk(managed["obb"], context):
                    should, reason = True, "ego_collision"
                elif self.ego_vehicle_hazard(managed["actor"], managed["category"]):
                    should, reason = True, "ego_hazard"
                else:
                    should, reason = despawn_decision(
                        visible, relative_s, distance,
                        float(self.det.DESPAWN_BEHIND_DISTANCE), float(self.det.DESPAWN_FAR_DISTANCE),
                    )
            elif ego_lane_early_despawn(
                managed["category"], managed.get("on_ego_path"), relative_s,
                float(self.det.EGO_LANE_EARLY_DESPAWN_DISTANCE),
            ):
                should, reason = True, "ego_lane_early"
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
                "spawn_index": managed["spawn_index"],
                "actor_id": int(managed["actor_id"]),
                "category": managed["category"],
                "reason": reason,
                "visible_in_camera": bool(visible),
                "is_ego_lane_candidate": bool(managed.get("on_ego_path")),
                "relative_s": relative_s,
                "distance_m": distance,
                "despawn_tick": int(tick),
                "lifetime_ticks": int(tick) - managed["spawn_tick"],
            })

        self.managed_actors = keep

        return len(to_destroy)

    # --------------------------------------------------------
    # Blocking-actor recovery (safety net)
    # --------------------------------------------------------

    def blocking_recovery_due(self, ego_route_index, sim_time):
        """
        True once the ego made < cfg.ROUTE_WATCHDOG.MIN_PROGRESS_M of
        dense-route progress for BLOCKING_ACTOR_RECOVERY_NO_PROGRESS_S
        simulation seconds (brief hazard braking never reaches it).
        """

        if self.blocking_recovery_watchdog is None:
            return False

        index = max(0, min(int(ego_route_index), len(self.arc_length) - 1))

        return self.blocking_recovery_watchdog.update(self.arc_length[index], sim_time)

    def front_contact_actor_ids(self, ego_tf, ego_extent):
        """Managed vehicle-like actors whose footprint touches the ego's front probe, nearest first."""

        probe = ego_front_probe_obb(
            ego_tf.location.x, ego_tf.location.y, ego_tf.rotation.yaw,
            float(ego_extent.x), float(ego_extent.y),
        )
        hits = []

        for managed in self.managed_actors:
            if managed["category"] in VEHICLE_LIKE and obb_overlap_2d(managed["obb"], probe, 0.0):
                obb = managed["obb"]
                hits.append((math.hypot(obb[0] - ego_tf.location.x, obb[1] - ego_tf.location.y), managed["actor_id"]))

        return [actor_id for _distance, actor_id in sorted(hits)]

    def recover_blocking_actor(self, tick, ego_route_index, sim_time, hazard_actor_id=None):
        """
        Destroy the one detection-managed vehicle-like actor blocking the
        ego (select_blocking_actor()), log it as despawn reason
        "blocking_recovery", and re-arm the recovery timer either way (the
        next attempt needs another full no-progress period). Returns the
        log entry, or None when no managed blocker was found -- the route
        watchdog then stays the final guard.
        """

        context = self._make_context(ego_route_index)
        stalled_s = self.blocking_recovery_watchdog.no_progress_duration(sim_time)
        self.blocking_recovery_watchdog.reset(context["ego_s"], sim_time)

        contact_ids = self.front_contact_actor_ids(context["ego_tf"], self.ego.bounding_box.extent)
        managed, trigger = select_blocking_actor(self.managed_actors, hazard_actor_id, contact_ids)

        if managed is None:
            print(
                f"[Detection] blocking recovery: no managed vehicle-like blocker "
                f"(hazard_actor_id={hazard_actor_id}, no progress {stalled_s:.1f}s sim); nothing removed"
            )
            return None

        self.client.apply_batch_sync([carla.command.DestroyActor(managed["actor_id"])], False)
        self.managed_actors = [m for m in self.managed_actors if m is not managed]

        location = managed["transform"].location
        world_to_ego = np.array(context["ego_tf"].get_inverse_matrix(), dtype=np.float64)
        entry = {
            "event": "despawn",
            "spawn_index": managed["spawn_index"],
            "actor_id": int(managed["actor_id"]),
            "category": managed["category"],
            "reason": "blocking_recovery",
            "recovery_trigger": trigger,
            "no_progress_sim_s": float(stalled_s),
            "visible_in_camera": bool(self._visible_in_camera(managed, world_to_ego)),
            "is_ego_lane_candidate": bool(managed.get("on_ego_path")),
            "relative_s": managed["route_s"] - context["ego_s"],
            "distance_m": math.hypot(location.x - context["ego_xy"][0], location.y - context["ego_xy"][1]),
            "despawn_tick": int(tick),
            "lifetime_ticks": int(tick) - managed["spawn_tick"],
        }

        self.total_despawned += 1
        self.despawn_reasons["blocking_recovery"] += 1
        self._pending_log.append(entry)

        print(
            f"[Detection] blocking recovery: destroyed {managed['blueprint_id']} "
            f"actor_id={managed['actor_id']} trigger={trigger} "
            f"distance={entry['distance_m']:.1f}m after {stalled_s:.1f}s sim without progress"
        )

        return entry

    def _flush_pending_log(self):
        if self._spawn_log_file is None:
            self._pending_log = []
            return

        for entry in self._pending_log:
            if entry["event"] == "spawn" and self.logical_id_resolver is not None:
                entry["logical_id"] = self.logical_id_resolver(entry["actor_id"])

            self._spawn_log_file.write(json.dumps(entry) + "\n")

        self._pending_log = []

    def reconfigure(self, tick, ego_route_index, frame_index):
        """
        PER_FRAME_RANDOMIZATION: replace the whole object configuration with
        an independent one for canonical frame `frame_index` (full respawn:
        destroy every managed actor in one batch, then place a fresh
        Gamma-count set). All randomness comes from per_frame_rng_streams();
        placement / validation / ego-lane safety / ground alignment are the
        unchanged spawn_object() path. Called right after a record tick's
        capture, so the next record tick (one physics-free tick later)
        captures every sensor on this configuration.
        """

        start = time.perf_counter()
        destroyed = len(self.managed_actors)

        if self.managed_actors:
            self.client.apply_batch_sync(
                [carla.command.DestroyActor(m["actor_id"]) for m in self.managed_actors], False,
            )
            self.managed_actors = []

        self.timing["destroy_s"] += time.perf_counter() - start
        self.total_despawned += destroyed
        self.despawn_reasons["per_frame_reconfigure"] += destroyed

        context = self._make_context(ego_route_index)
        self.rngs = per_frame_rng_streams(self.cfg.SPAWN.SEED, self.det.SEED_STREAM, self.route_key, frame_index)
        target = zero_inflated_truncated_gamma(
            self.rngs["count"],
            float(self.det.OBJECT_COUNT_GAMMA_SHAPE), float(self.det.OBJECT_COUNT_GAMMA_SCALE),
            float(self.det.OBJECT_COUNT_P_EMPTY), int(self.det.OBJECT_COUNT_MAX),
        )
        available = [c for c in DETECTION_CATEGORIES if self.blueprint_pools.get(c)]
        categories = sample_frame_categories(self.rngs["category"], self.category_weights, target, available)

        rejected = Counter()
        spawned = 0
        spawn_start = time.perf_counter()

        for category in categories:
            self.category_picks[category] += 1
            spawned += int(self.spawn_object(tick, context, rejected, category=category, frame_index=frame_index))

        self.timing["spawn_s"] += time.perf_counter() - spawn_start
        self.timing["reconfigure_s"] += time.perf_counter() - start
        self.timing["reconfigure_calls"] += 1
        self.rejected_spawn_counts.update(rejected)
        self.frame_targets.append(int(target))

        self._pending_log.append({
            "event": "reconfigure",
            "frame_index": int(frame_index),
            "tick": int(tick),
            "destroyed": destroyed,
            "target": int(target),
            "categories": categories,
            "spawned": spawned,
        })

        return {
            "tick": int(tick),
            "ego_s": context["ego_s"],
            "target": int(target),
            "spawned": spawned,
            "despawned": destroyed,
            "managed": len(self.managed_actors),
            "rejected": dict(rejected),
            "rejected_total": int(sum(rejected.values())),
        }

    def update(self, tick, ego_route_index, visible_valid_count, rejected_annotation_count=0, next_frame_index=None):
        """
        Runs right after a record tick's annotation (camera-valid count of
        THIS frame). Order: resolve logical ids of last update's spawns ->
        despawn stale -> spawn up to the soft-target deficit.

        PER_FRAME_RANDOMIZATION: reconfigure() for next_frame_index (the
        canonical frame the next record tick captures) instead.
        """

        # Objects spawned by the previous update were recorded (and got
        # their logical id) on this record tick.
        self._flush_pending_log()

        if self.per_frame:
            if next_frame_index is None:
                raise ValueError("PER_FRAME_RANDOMIZATION: update() needs next_frame_index.")

            snapshot = self.reconfigure(tick, ego_route_index, next_frame_index)
            snapshot["visible_valid"] = int(visible_valid_count)
            snapshot["rejected_annotation"] = int(rejected_annotation_count)
            self.visible_counts.append(int(visible_valid_count))
            self.update_index += 1
            self.history.append({k: snapshot[k] for k in ("tick", "target", "visible_valid", "spawned", "despawned", "managed", "rejected_total")})

            return snapshot

        context = self._make_context(ego_route_index)
        despawned = self.despawn_stale_objects(context, tick)

        target = self.schedule.target_for_tick(tick)
        budget = spawn_budget(
            target, visible_valid_count, len(self.managed_actors),
            int(self.det.MAX_NEW_PER_UPDATE), int(self.det.MAX_MANAGED_OBJECTS),
        )

        rejected = Counter()
        spawned = 0

        for _ in range(budget):
            spawned += int(self.spawn_object(tick, context, rejected))

        self.rejected_spawn_counts.update(rejected)
        self.visible_counts.append(int(visible_valid_count))
        self.update_index += 1

        snapshot = {
            "tick": int(tick),
            "ego_s": context["ego_s"],
            "target": int(target),
            "visible_valid": int(visible_valid_count),
            "rejected_annotation": int(rejected_annotation_count),
            "spawned": spawned,
            "despawned": despawned,
            "managed": len(self.managed_actors),
            "rejected": dict(rejected),
            "rejected_total": int(sum(rejected.values())),
        }
        self.history.append({k: snapshot[k] for k in ("tick", "target", "visible_valid", "spawned", "despawned", "managed", "rejected_total")})

        return snapshot

    def write_frame_stats(self, frame_index, carla_frame, snapshot):
        if self._stats_file is None:
            return

        row = [
            frame_index, carla_frame, snapshot["target"], snapshot["managed"],
            snapshot["spawned"], snapshot["despawned"], snapshot["visible_valid"],
            snapshot["rejected_annotation"], snapshot["rejected_total"],
        ] + [snapshot["rejected"].get(reason, 0) for reason in REJECT_REASONS]

        self._stats_file.write(",".join(str(value) for value in row) + "\n")

    def flush(self):
        for handle in (self._spawn_log_file, self._stats_file):
            if handle is not None:
                handle.flush()

    # --------------------------------------------------------
    # Statistics / teardown
    # --------------------------------------------------------

    def collect_statistics(self):
        yaw = np.asarray(self.yaw_offsets, dtype=np.float64)
        targets = self.frame_targets if self.per_frame else [segment["target"] for segment in self.schedule.segments]

        return {
            "collection_mode": "detection",
            "object_policy": "per_frame" if self.per_frame else "persistent",
            "route_key": self.route_key,
            "per_frame_target_histogram": dict(sorted(Counter(self.frame_targets).items())),
            "timing_s": {key: float(value) for key, value in self.timing.items()},
            "total_spawned": self.total_spawned,
            "total_despawned": self.total_despawned,
            "despawn_reasons": dict(self.despawn_reasons),
            "final_managed_population": len(self.managed_actors),
            "failed_objects": self.failed_objects,
            "rejected_spawn_counts": {reason: int(self.rejected_spawn_counts.get(reason, 0)) for reason in REJECT_REASONS},
            "spawned_by_category": dict(self.spawned_by_category),
            "category_picks": dict(self.category_picks),
            "category_weights": self.category_weights,
            "spawned_by_candidate_source": dict(self.spawned_by_source),
            "spawned_in_junction": self.spawned_in_junction,
            "spawned_on_ego_lane": self.spawned_on_ego_lane,
            "yaw_offset_deg": {
                "count": int(yaw.size),
                "min": float(yaw.min()) if yaw.size else None,
                "max": float(yaw.max()) if yaw.size else None,
                "mean": float(yaw.mean()) if yaw.size else None,
                "histogram_8_bins": np.histogram(yaw, bins=8, range=(0.0, 360.0))[0].tolist() if yaw.size else [],
            },
            "target_segments": self.schedule.segments,
            "target_mean": float(np.mean(targets)) if targets else None,
            "visible_valid_mean": float(np.mean(self.visible_counts)) if self.visible_counts else None,
            "visible_valid_histogram": dict(sorted(Counter(self.visible_counts).items())),
            "updates": self.update_index,
            "max_spawned_in_single_update": max((h["spawned"] for h in self.history), default=0),
            "max_managed_population": max((h["managed"] for h in self.history), default=len(self.managed_actors)),
            "candidate_counts": {
                "vehicle_like": len(self.candidate_index["vehicle"]["records"]),
                "pedestrian": len(self.candidate_index["pedestrian"]["records"]),
                "by_source": dict(self.candidate_index["source_counts"]),
                "crosswalk_polygons_used": self.candidate_index["crosswalk_polygons"],
            },
            "bbox_extent_cache": {k: list(v) for k, v in self.bbox_extent_cache.items()},
            "large_object_blueprints": self.large_blueprint_ids(),
            "config": {key: (value if not isinstance(value, dict) else dict(value)) for key, value in self.det.items()},
            "base_seed": int(self.cfg.SPAWN.SEED),
        }

    def close_outputs(self):
        """Flush the spawn log and write detection_spawn_summary.json."""

        self._flush_pending_log()

        if self.output_root is not None:
            with open(os.path.join(self.output_root, SUMMARY_FILENAME), "w", encoding="utf-8") as f:
                json.dump(self.collect_statistics(), f, indent=2)

        for attr in ("_spawn_log_file", "_stats_file"):
            handle = getattr(self, attr)

            if handle is not None:
                handle.close()
                setattr(self, attr, None)

    # Interface parity with the canonical managers (no initial TM actors).
    def register_initial_actors(self, spawn_result=None):
        return None

    def destroy_all(self):
        commands = [carla.command.DestroyActor(m["actor_id"]) for m in self.managed_actors]

        if commands:
            try:
                self.client.apply_batch_sync(commands, False)
            except RuntimeError as exc:
                if not is_stale_actor_error(exc):
                    raise

        self.managed_actors = []


def _overlap_inflate_first(obb, segment, margin):
    """Object inflated by margin vs. the un-inflated lane rectangle."""

    inflated = (obb[0], obb[1], obb[2], obb[3] + margin, obb[4] + margin)

    return obb_overlap_2d(inflated, segment, 0.0)
