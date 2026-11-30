"""
detection_far_simple.py

Simplified far-range vehicle policy built on the detection pipeline
(--background-policy detection_far --detection-far-simple,
cfg.DETECTION_FAR_SIMPLE). Opt-in only: without the flag nothing in this
module is constructed, and the static / motion / refresh variants of
detection_far, the detection policy and canonical / dynamic are unchanged.
The flag turns on the motion and Object Refresh machinery as well.

Goal: vehicles that exist only 40-90 m ahead of the ego, without the
per-band 3/3/4 targets, using the detection mode's candidate search.

What is reused, unchanged (none of these modules is modified):

  DetectionSpawnManager (detection_spawn.py)
    * build_candidate_index()  -- the route-relative 2 m grid, Driving-lane
                                  surface test, INCLUDE_JUNCTIONS (True for
                                  detection), MAX_LATERAL_OFFSET, dedup
    * row sampling             -- a grid row (distance), then a cell of the row
                                  uniformly, from the detection placement RNG
    * validate_candidate()     -- ego swept-footprint collision, center spacing,
                                  OBB overlap; BasicAgent hazard check;
                                  ground_projection; physics OFF + ground
                                  pose in one batch; blueprint colour draw
                                  (prepare_blueprint)
  DetectionFarSpawnManager (detection_far_spawn.py)
    * vehicle-only blueprint pool, lane yaw, image-fraction / small-bbox /
      2D occlusion checks (validate_view), same-lane gap, the exact
      annotation distance (ego origin -> bbox center) for 40-90 m
  DetectionFarMotionManager (detection_far_motion.py)
    * kinematic waypoint motion (batched ApplyTransform before world.tick()),
      reference speed tracking the ego, follow constraint, pose guard,
      lane-end / conflict removal, kinematic velocity for labels
    * the transactional refresh_configuration() (never destroys the previous
      vehicles before a validated replacement exists)
  DetectionFarRefreshSchedule (detection_far_refresh.py)
    * 30-50 saved-frame segments, hidden settle ticks, replay holds

What this module changes (only on its own cfg copy):

  candidates -- detection grid cells on Driving / junction lanes, snapped to
                the lane center of that lane (motion follows the lane center:
                no lateral jump on the first tick), same travel direction
                only by default, cross traffic (|yaw - route yaw| > limit)
                dropped. No lane-walk table, no junction exclusion.
  selection  -- detection row draw (uniform over non-empty grid rows, then
                uniform in the row) instead of least-occupied lane slots.
  range      -- one operating range: spawn in [40 + inset, 90 - inset],
                removed below 40 m or beyond 90 m (maintain range = 40-90).
                Up to MAX_MANAGED_VEHICLES (10) managed vehicles, no per-band
                targets. 40-55 / 55-70 / 70-90 camera-valid counts are
                statistics only.
  lifetime   -- at a refresh, a vehicle that would exceed MAX_LIFETIME_FRAMES
                saved frames by the end of the next segment is not kept.
  stats      -- per saved frame: camera-valid total, per stat band, unique
                objects (detection_far_simple_frame_stats.csv).
"""

import math
import os
from collections import Counter
from copy import deepcopy

import carla
import numpy as np

from src.simulation.detection_far_motion import (
    MOTION_VARIANT,
    DetectionFarMotionManager,
    windowed_route_projection,
)
from src.simulation.detection_far_spawn import (
    DETECTION_FAR_POLICY,
    FAR_CATEGORY,
    count_annotations_by_band,
    lane_direction,
    yaw_difference_deg,
)
from src.simulation.detection_spawn import DetectionSpawnManager, dedup_candidate_indices


SIMPLE_VARIANT = "detection_far_simple"
SIMPLE_KEY = "detection_far_simple"
SIMPLE_FRAME_STATS_FILENAME = "detection_far_simple_frame_stats.csv"
CANDIDATE_POLICY = "detection_grid_lane_center"

# Detection candidate sources that lie on a Driving lane.
DRIVING_SOURCES = ("lane", "junction")

# Route window (m) around a cell's own route_s used to project its snapped
# lane center back onto the route (route loops elsewhere are ignored).
SNAP_PROJECTION_WINDOW_M = 40.0

# DETECTION keys the simple variant must not change: the collection loop's
# policy cadence and the persistent policy are read from the global cfg.
FORBIDDEN_DETECTION_OVERRIDES = ("UPDATE_INTERVAL_TICKS", "PER_FRAME_RANDOMIZATION", "PER_FRAME_SETTLE_TICKS")

STAT_LABEL_NEAR = "near"
STAT_LABEL_BEYOND = "beyond"


# ============================================================
# Config
# ============================================================

def stat_bands(raw, range_min, range_max):
    """((min, max), ...) -> [{"name", "min", "max", "target": 0}] (statistics only), validated."""

    bands = []

    for entry in raw:
        lo, hi = float(entry[0]), float(entry[1])

        if not lo < hi:
            raise ValueError(f"DETECTION_FAR_SIMPLE.STAT_BANDS: {lo} must be < {hi}")

        bands.append({"name": f"{lo:g}_{hi:g}", "min": lo, "max": hi, "target": 0})

    bands.sort(key=lambda b: b["min"])

    if not bands or bands[0]["min"] < range_min - 1e-9 or bands[-1]["max"] > range_max + 1e-9:
        raise ValueError("DETECTION_FAR_SIMPLE.STAT_BANDS must be non-empty and inside the range")

    for a, b in zip(bands, bands[1:]):
        if b["min"] < a["max"] - 1e-9:
            raise ValueError("DETECTION_FAR_SIMPLE.STAT_BANDS overlap")

    return bands


def simple_cfg(cfg):
    """
    Deep copy of cfg with the simple variant applied through the existing
    override hooks: DETECTION_FAR_MOTION.FAR_OVERRIDES (-> DETECTION_FAR),
    DETECTION_FAR.DETECTION_OVERRIDES (-> DETECTION), and the motion
    maintain range. The global cfg is never modified.
    """

    local = deepcopy(cfg)
    simple = local.DETECTION_FAR_SIMPLE
    range_min, range_max = float(simple.RANGE_MIN_M), float(simple.RANGE_MAX_M)
    inset = float(simple.SPAWN_INSET_M)
    max_managed = int(simple.MAX_MANAGED_VEHICLES)

    if not 0.0 <= range_min < range_max:
        raise ValueError("DETECTION_FAR_SIMPLE: need 0 <= RANGE_MIN_M < RANGE_MAX_M")
    # The motion manager requires maintain range strictly outside the spawn
    # range; the inset also keeps a fresh vehicle from being removed by the
    # very next update.
    if not 0.0 < inset < 0.5 * (range_max - range_min):
        raise ValueError("DETECTION_FAR_SIMPLE.SPAWN_INSET_M must be in (0, half the range)")
    if max_managed < 1:
        raise ValueError("DETECTION_FAR_SIMPLE.MAX_MANAGED_VEHICLES must be >= 1")

    for key in simple.DETECTION_OVERRIDES:
        if key in FORBIDDEN_DETECTION_OVERRIDES:
            raise ValueError(f"DETECTION_FAR_SIMPLE.DETECTION_OVERRIDES must not set {key}")

    spawn_min, spawn_max = range_min + inset, range_max - inset

    motion = local.DETECTION_FAR_MOTION
    motion.ENABLED = True
    motion.SEED_STREAM = int(simple.MOTION_SEED_STREAM)
    motion.MAINTAIN_MIN_M = range_min
    motion.MAINTAIN_MAX_M = range_max

    far_overrides = motion.FAR_OVERRIDES
    far_overrides.SPAWN_MIN_DISTANCE_M = spawn_min
    far_overrides.SPAWN_MAX_DISTANCE_M = spawn_max
    # One operating range, target = cap: "as many valid vehicles as the
    # checks allow, at most MAX_MANAGED_VEHICLES" (no per-band targets).
    far_overrides.DISTANCE_BANDS = ((spawn_min, spawn_max, max_managed),)
    far_overrides.MAX_MANAGED_PER_BAND = max_managed
    far_overrides.REFILL_MODE = "direct"
    far_overrides.INCLUDE_OPPOSITE_DIRECTION = bool(simple.INCLUDE_OPPOSITE_DIRECTION)
    # Junction handling = detection's (informational in DETECTION_FAR: the
    # candidate table comes from DetectionSpawnManager.build_candidate_index).
    far_overrides.INCLUDE_JUNCTIONS = bool(local.DETECTION.INCLUDE_JUNCTIONS)
    # Detection's camera acceptance cone (prefilter; validate_view decides).
    far_overrides.SPAWN_FOV_HALF_ANGLE_DEG = float(local.DETECTION.SPAWN_FOV_HALF_ANGLE_DEG)
    far_overrides.MAX_LATERAL_OFFSET_M = float(local.DETECTION.MAX_LATERAL_OFFSET)

    for key, value in simple.FAR_OVERRIDES.items():
        far_overrides[key] = deepcopy(value)

    detection_overrides = local.DETECTION_FAR.DETECTION_OVERRIDES
    detection_overrides.SEED_STREAM = int(simple.SEED_STREAM)
    detection_overrides.MAX_MANAGED_OBJECTS = max_managed
    detection_overrides.YAW_RANDOM_RANGE_DEG = 0.0

    for key, value in simple.DETECTION_OVERRIDES.items():
        detection_overrides[key] = deepcopy(value)

    return local


# ============================================================
# Pure helpers
# ============================================================

def detection_row_order(grid_s, rng, limit):
    """
    Positions into grid_s in the order DetectionSpawnManager.spawn_object()
    would try them: a grid row drawn uniformly (weight 1.0 -- the large-object
    weights only apply below 30 m), then a cell of that row uniformly. Only
    rows that still hold a candidate are drawn, and a tried cell is not drawn
    again (sampling without replacement), so no retry is spent on an empty
    row. At most `limit` positions.
    """

    rows = {}

    for position, value in enumerate(np.asarray(grid_s, dtype=np.float64)):
        rows.setdefault(round(float(value), 6), []).append(position)

    keys = sorted(rows)
    order = []

    while keys and len(order) < int(limit):
        key = keys[int(rng.integers(len(keys)))]
        members = rows[key]
        order.append(members.pop(int(rng.integers(len(members)))))

        if not members:
            keys.remove(key)

    return order


def lifetime_exceeded(saved_frames, next_segment_frames, max_lifetime_frames):
    """True if keeping a vehicle seen in saved_frames frames through a whole next segment exceeds the limit."""

    if max_lifetime_frames is None or int(max_lifetime_frames) <= 0:
        return False

    return int(saved_frames) + int(next_segment_frames) > int(max_lifetime_frames)


# ============================================================
# Manager
# ============================================================

class DetectionFarSimpleManager(DetectionFarMotionManager):
    """
    Same calling surface as DetectionFarMotionManager (initial_fill, update,
    step_motion, refresh_configuration, kinematic_velocity_of, outputs) plus
    note_saved_frame(frame_id, frame_annotations) -- call once per saved
    frame, after its annotation -- and simple_metadata() for sequence.json.
    """

    def __init__(self, world, client, ego, dense_route, cfg, output_root=None, route_key=None,
                 vehicle_hazard_checker=None, ego_cruise_speed_kmh=None):
        local = simple_cfg(cfg)
        self.simple = local.DETECTION_FAR_SIMPLE
        self.range_min = float(self.simple.RANGE_MIN_M)
        self.range_max = float(self.simple.RANGE_MAX_M)
        self.stat_bands = stat_bands(self.simple.STAT_BANDS, self.range_min, self.range_max)
        self.max_lifetime_frames = int(self.simple.MAX_LIFETIME_FRAMES)
        refresh = local.get("DETECTION_FAR_REFRESH", {})
        self.next_segment_frames = int(refresh.get("MAX_FRAMES", 0))
        self.candidate_provenance = {}
        self._simple_stats_file = None

        self.saved_frame_count = 0
        self.frame_camera_valid = []
        self.frame_managed = []
        self.stat_band_valid_sums = Counter()
        self.unique_camera_valid_ids = set()
        self.unique_managed_ids = set()
        self.vehicle_saved_frames = {}
        self.lifetime_not_kept = 0

        super().__init__(
            world, client, ego, dense_route, local,
            output_root=output_root, route_key=route_key,
            vehicle_hazard_checker=vehicle_hazard_checker, ego_cruise_speed_kmh=ego_cruise_speed_kmh,
        )

        print(
            f"[DetectionFarSimple] range=[{self.range_min:g}, {self.range_max:g}] m "
            f"spawn=[{self.spawn_min:g}, {self.spawn_max:g}] m max_managed={self.det.MAX_MANAGED_OBJECTS} "
            f"candidates={self.candidate_provenance.get('candidates')} "
            f"(detection grid vehicle cells={self.candidate_provenance.get('detection_grid_vehicle_cells')}, "
            f"junction={self.candidate_provenance.get('by_source', {}).get('junction', 0)}) "
            f"max_lifetime={self.max_lifetime_frames} frames"
        )

    # --------------------------------------------------------
    # Outputs
    # --------------------------------------------------------

    def _stat_labels(self):
        return [b["name"] for b in self.stat_bands] + [STAT_LABEL_NEAR, STAT_LABEL_BEYOND]

    def open_outputs(self, output_root):
        super().open_outputs(output_root)
        self._simple_stats_file = open(
            os.path.join(output_root, SIMPLE_FRAME_STATS_FILENAME), "w", encoding="utf-8", newline="",
        )
        columns = ["frame_index", "managed", "camera_valid"] + [
            f"camera_valid_{label}" for label in self._stat_labels()
        ] + ["unique_camera_valid_cumulative", "max_vehicle_saved_frames"]
        self._simple_stats_file.write(",".join(columns) + "\n")

    def flush(self):
        super().flush()

        if self._simple_stats_file is not None:
            self._simple_stats_file.flush()

    def close_outputs(self):
        if self._simple_stats_file is not None:
            self._simple_stats_file.close()
            self._simple_stats_file = None

        super().close_outputs()

    # --------------------------------------------------------
    # Candidates: the detection grid, on Driving lanes, lane-centered
    # --------------------------------------------------------

    def build_candidate_index(self):
        """
        DetectionSpawnManager.build_candidate_index() (route grid, surface
        test, junction lanes per cfg.DETECTION.INCLUDE_JUNCTIONS, dedup),
        then for every vehicle-pool cell on a Driving lane: snap to the
        lane center of that lane (carla.Map.get_waypoint, client-side),
        travel direction from the lane yaw, dedup on the snapped point.
        Each record keeps its detection grid row (grid_s) for the row draw.
        """

        grid = DetectionSpawnManager.build_candidate_index(self)
        cells = grid["vehicle"]["records"]
        far = self.far
        max_lateral = float(far.MAX_LATERAL_OFFSET_M)
        include_opposite = bool(far.INCLUDE_OPPOSITE_DIRECTION)
        max_yaw_diff = float(self.simple.MAX_ROUTE_YAW_DIFF_DEG)
        funnel = Counter()
        records = []

        for cell in cells:
            if cell["source"] not in DRIVING_SOURCES:
                funnel["dropped_non_driving_surface"] += 1
                continue

            waypoint = self.carla_map.get_waypoint(
                carla.Location(x=cell["x"], y=cell["y"], z=cell["z"]),
                project_to_road=True, lane_type=carla.LaneType.Driving,
            )

            if waypoint is None:
                funnel["dropped_no_lane"] += 1
                continue

            loc = waypoint.transform.location
            yaw = float(waypoint.transform.rotation.yaw)
            route_s, signed_lateral = windowed_route_projection(
                self.route_xy, self.arc_length, loc.x, loc.y,
                cell["route_s"] - SNAP_PROJECTION_WINDOW_M, cell["route_s"] + SNAP_PROJECTION_WINDOW_M,
            )

            if abs(signed_lateral) > max_lateral:
                funnel["dropped_lateral"] += 1
                continue

            route_index = min(int(np.searchsorted(self.arc_length, route_s, side="left")), len(self.dense_route) - 1)
            route_yaw = float(self.dense_route[route_index][0].transform.rotation.yaw)
            direction = lane_direction(yaw, route_yaw)

            if direction == "opposite" and not include_opposite:
                funnel["dropped_opposite_direction"] += 1
                continue
            if direction == "same" and yaw_difference_deg(yaw, route_yaw) > max_yaw_diff:
                funnel["dropped_cross_traffic"] += 1
                continue

            records.append({
                "x": float(loc.x), "y": float(loc.y), "z": float(loc.z), "yaw": yaw,
                "grid_s": float(cell["grid_s"]), "route_s": float(route_s),
                "lateral": abs(float(signed_lateral)), "signed_lateral": float(signed_lateral),
                "direction": direction,
                "road_id": int(waypoint.road_id), "lane_id": int(waypoint.lane_id),
                "section_id": int(getattr(waypoint, "section_id", 0)),
                "lane_width": float(getattr(waypoint, "lane_width", 0.0)),
                "is_junction": bool(waypoint.is_junction),
                "source": "junction" if waypoint.is_junction else "lane",
            })

        keep = dedup_candidate_indices(
            [r["x"] for r in records], [r["y"] for r in records], float(self.det.CANDIDATE_DEDUP_GRID_M),
        )
        funnel["dropped_duplicate_lane_center"] = len(records) - len(keep)
        records = sorted((records[i] for i in keep), key=lambda r: r["route_s"])

        self.candidate_provenance = {
            "candidate_policy": CANDIDATE_POLICY,
            "detection_grid_vehicle_cells": len(cells),
            "detection_grid_by_source": dict(Counter(c["source"] for c in cells)),
            "include_junctions": bool(self.det.INCLUDE_JUNCTIONS),
            "include_opposite_direction": include_opposite,
            "max_route_yaw_diff_deg": max_yaw_diff,
            "dropped": dict(funnel),
            "candidates": len(records),
            "by_source": dict(Counter(r["source"] for r in records)),
            "by_direction": dict(Counter(r["direction"] for r in records)),
        }
        self.lane_structure = {
            "route_key": self.route_key,
            "route_length_m": float(self.arc_length[-1]) if len(self.arc_length) else 0.0,
            "candidates": len(records),
            "candidates_by_direction": self.candidate_provenance["by_direction"],
            "candidate_provenance": self.candidate_provenance,
        }

        table = self._table(records)
        table["grid_s"] = np.array([r["grid_s"] for r in records], dtype=np.float64)

        return {
            "vehicle": table,
            "pedestrian": self._table([]),
            "source_counts": Counter({f"vehicle:{k}": v for k, v in self.candidate_provenance["by_source"].items()}),
            "crosswalk_polygons": 0,
        }

    # --------------------------------------------------------
    # Selection: detection row draw over the eligible candidates
    # --------------------------------------------------------

    def far_candidates(self, context, lo, hi):
        """
        Eligible candidates of [lo, hi] m (distance / camera cone / lane
        continuity / refresh avoidance: the motion variant's filters), in
        detection draw order (detection_row_order()).
        """

        eligible = super().far_candidates(context, lo, hi)

        if not eligible:
            return eligible

        grid_s = self.candidate_index["vehicle"]["grid_s"][eligible]
        order = detection_row_order(grid_s, self.rngs["placement"], int(self.det.MAX_SPAWN_RETRIES))

        return [eligible[position] for position in order]

    def pick_candidate(self, candidates, occupancy):
        """far_candidates() is already in draw order: try the next one."""

        return 0

    def spawn_far_object(self, tick, context, index, lo, hi, rejected):
        ok = super().spawn_far_object(tick, context, index, lo, hi, rejected)

        if ok:
            self.managed_actors[-1]["saved_frames"] = 0
            self.managed_actors[-1]["camera_valid_frames"] = 0
            self._pending_log[-1]["variant"] = SIMPLE_VARIANT
            self._pending_log[-1]["candidate_policy"] = CANDIDATE_POLICY

        return ok

    # --------------------------------------------------------
    # Range enforcement every tick
    # --------------------------------------------------------

    def step_motion(self, tick, ego_route_index):
        """
        Inherited motion step (poses sent before world.tick()), then the
        range rule on the NEW poses against the ego pose predicted for the
        same tick (current pose + velocity x dt): a vehicle that would be
        < RANGE_MIN_M or > RANGE_MAX_M away is destroyed now, in the same
        pre-tick window, so no captured frame ever holds it. update() keeps
        the inherited maintain_near / maintain_far rule as a backstop.
        """

        moved = super().step_motion(tick, ego_route_index)

        if not self.managed_actors:
            return moved

        ego_tf = self.ego.get_transform()
        velocity = self.ego.get_velocity()
        ego_next = np.array([
            ego_tf.location.x + velocity.x * self.dt,
            ego_tf.location.y + velocity.y * self.dt,
            ego_tf.location.z + velocity.z * self.dt,
        ], dtype=np.float64)
        keep, out = [], []

        for managed in self.managed_actors:
            distance = float(np.linalg.norm(managed["center_world"] - ego_next))

            if distance < self.range_min:
                out.append((managed, "range_near", distance))
            elif distance > self.range_max:
                out.append((managed, "range_far", distance))
            else:
                keep.append(managed)

        if not out:
            return moved

        self.client.apply_batch_sync([carla.command.DestroyActor(m["actor_id"]) for m, _r, _d in out], False)
        index = max(0, min(int(ego_route_index), len(self.arc_length) - 1))
        ego_s = float(self.arc_length[index])

        for managed, reason, distance in out:
            motion = managed.get("motion") or {}
            self.total_despawned += 1
            self.despawn_reasons[reason] += 1
            self._pending_log.append({
                "event": "despawn",
                "policy": DETECTION_FAR_POLICY,
                "variant": SIMPLE_VARIANT,
                "spawn_index": managed["spawn_index"],
                "actor_id": int(managed["actor_id"]),
                "category": managed["category"],
                "reason": reason,
                "relative_s": managed["route_s"] - ego_s,
                "distance_m": distance,
                "distance_reference": "predicted_ego_origin_to_bbox_center_3d",
                "speed_mps": motion.get("speed"),
                "travelled_m": motion.get("travelled_m"),
                "despawn_tick": int(tick),
                "lifetime_ticks": int(tick) - managed["spawn_tick"],
                "saved_frames": int(managed.get("saved_frames", 0)),
            })

        self.managed_actors = keep

        return moved

    # --------------------------------------------------------
    # Refresh: lifetime limit on kept vehicles
    # --------------------------------------------------------

    def _vehicle_saved_frames(self, managed, tick):
        if "saved_frames" in managed:
            return int(managed["saved_frames"])

        stride = max(1, int(self.cfg.RECORDING.STRIDE_TICKS))

        return max(0, int(tick) - int(managed["spawn_tick"])) // stride

    def _keep_reason(self, managed, context):
        reason = super()._keep_reason(managed, context)

        if reason is None and lifetime_exceeded(
            self._vehicle_saved_frames(managed, context.get("tick", 0)),
            self.next_segment_frames, self.max_lifetime_frames,
        ):
            self.lifetime_not_kept += 1
            return "lifetime_limit"

        return reason

    # --------------------------------------------------------
    # Per saved frame statistics
    # --------------------------------------------------------

    def note_saved_frame(self, frame_id, frame_annotations):
        """
        Once per saved frame, after its annotation (AnnotationWriter
        .last_frame_objects). Counts the managed vehicles' saved frames
        (lifetime limit) and writes one stats row. Never spawns / destroys.
        """

        frame_annotations = frame_annotations or {}
        objects = [o for o in frame_annotations.get("objects") or () if o.get("category") == FAR_CATEGORY]
        valid_ids = {int(o["actor_id"]) for o in objects}
        by_band = count_annotations_by_band(objects, frame_annotations.get("rejected_objects"), self.stat_bands)

        for managed in self.managed_actors:
            actor_id = int(managed["actor_id"])
            managed["saved_frames"] = int(managed.get("saved_frames", 0)) + 1
            managed["camera_valid_frames"] = int(managed.get("camera_valid_frames", 0)) + int(actor_id in valid_ids)
            self.vehicle_saved_frames[actor_id] = managed["saved_frames"]
            self.unique_managed_ids.add(actor_id)

        self.unique_camera_valid_ids.update(valid_ids)
        self.saved_frame_count += 1
        self.frame_camera_valid.append(len(valid_ids))
        self.frame_managed.append(len(self.managed_actors))

        for label in self._stat_labels():
            self.stat_band_valid_sums[label] += by_band[label]["camera_valid"]

        if self._simple_stats_file is not None:
            row = [int(frame_id), len(self.managed_actors), len(valid_ids)] + [
                by_band[label]["camera_valid"] for label in self._stat_labels()
            ] + [len(self.unique_camera_valid_ids), max(self.vehicle_saved_frames.values(), default=0)]
            self._simple_stats_file.write(",".join(str(v) for v in row) + "\n")

        return len(valid_ids)

    def simple_metadata(self):
        """sequence.json block (static part; per-frame numbers are in the summary / CSV)."""

        return {
            "variant": SIMPLE_VARIANT,
            "candidate_policy": CANDIDATE_POLICY,
            "range_m": [self.range_min, self.range_max],
            "spawn_range_m": [self.spawn_min, self.spawn_max],
            "max_managed_vehicles": int(self.det.MAX_MANAGED_OBJECTS),
            "stat_bands_m": [[b["min"], b["max"]] for b in self.stat_bands],
            "max_lifetime_frames": self.max_lifetime_frames,
            "frame_stats": SIMPLE_FRAME_STATS_FILENAME,
            "distance_reference": "ego_origin_to_bbox_center_3d (== labels distance_m)",
        }

    def collect_statistics(self):
        stats = super().collect_statistics()
        valid = np.asarray(self.frame_camera_valid, dtype=np.float64)
        frames = max(self.saved_frame_count, 1)
        lifetimes = np.asarray(list(self.vehicle_saved_frames.values()), dtype=np.float64)

        stats.update({
            "background_policy_variant": SIMPLE_VARIANT,
            "motion_variant": MOTION_VARIANT,
            SIMPLE_KEY: {
                **self.simple_metadata(),
                "candidate_provenance": self.candidate_provenance,
                "saved_frames": int(self.saved_frame_count),
                "camera_valid_per_frame": {
                    "mean": float(valid.mean()) if valid.size else None,
                    "min": int(valid.min()) if valid.size else None,
                    "max": int(valid.max()) if valid.size else None,
                    "empty_frames": int((valid == 0).sum()) if valid.size else 0,
                    "histogram": dict(sorted(Counter(int(v) for v in valid).items())),
                },
                "managed_per_frame_mean": float(np.mean(self.frame_managed)) if self.frame_managed else None,
                "stat_band_camera_valid_mean": {
                    label: self.stat_band_valid_sums[label] / frames for label in self._stat_labels()
                },
                "unique_camera_valid_objects": len(self.unique_camera_valid_ids),
                "unique_managed_objects": len(self.unique_managed_ids),
                "vehicle_saved_frames": {
                    "max": int(lifetimes.max()) if lifetimes.size else 0,
                    "mean": float(lifetimes.mean()) if lifetimes.size else None,
                    "over_limit": int((lifetimes > self.max_lifetime_frames).sum()) if lifetimes.size else 0,
                },
                "lifetime_not_kept_at_refresh": int(self.lifetime_not_kept),
                "config": {
                    key: (list(value) if isinstance(value, tuple) else (dict(value) if isinstance(value, dict) else value))
                    for key, value in self.simple.items()
                },
            },
        })
        stats["background_policy"] = DETECTION_FAR_POLICY

        return stats
