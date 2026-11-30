"""
detection_far_motion.py

Moving variant of the far-range vehicle detection policy
(--background-policy detection_far --detection-far-motion,
cfg.DETECTION_FAR_MOTION). Opt-in only: without the flag the static
DetectionFarSpawnManager (src/simulation/detection_far_spawn.py) runs
unchanged, and that module is not modified by this one.

What is reused unchanged from DetectionFarSpawnManager / DetectionSpawnManager:
vehicle-only blueprint pool, lane-center candidates, 40-90 m per-band
camera-valid targets, image-fraction / small-bbox / occlusion / same-lane-gap
spawn checks, ego collision + BasicAgent hazard checks, physics OFF, spawn log,
band stats, persistent spawn -> keep -> despawn -> refill cycle.

What this subclass adds:

  * motion   -- every simulation tick (20 Hz), BEFORE world.tick(), each
                vehicle advances speed * dt along its own Driving lane with
                carla.Waypoint.next() (OpenDRIVE s-coordinate, client-side,
                no RPC); pose = lane-center waypoint location / yaw, z = lane
                z + per-vehicle ground offset. All poses go to the server as
                ONE apply_batch_sync(ApplyTransform...) so they take effect
                with the next tick: the RGB capture, the world_state snapshot
                and the annotation of a frame all see the same pose. This is
                exactly the replay mechanism (src/simulation/replay.py), so a
                replay reproduces the motion bit-for-bit.
  * speed    -- reference speed v_ref (starts at the ego cruise speed, then
                tracks the measured ego speed through a rate-limited filter
                clamped to a band around the cruise speed), per-vehicle ratio,
                soft distance hold towards a slowly re-drawn target distance,
                accel limit, min / max speed, same-lane follow constraint.
  * maintain -- keep while 30 <= distance <= 110 m and in camera; remove when
                out of camera, out of that range, lane ends, a pose guard
                trips, two managed vehicles would overlap, or (any distance)
                ego collision / BasicAgent hazard.
  * velocity -- physics is OFF, so CARLA reports zero velocity for these
                actors; the commanded kinematic velocity is exposed as
                managed["kinematic_velocity"] (world_state) and through
                kinematic_velocity_of() (annotation relative velocity).

Why kinematic waypoint motion instead of Traffic Manager / physics: the
detection policies have no TM traffic, physics-driven vehicles drift off the
lane center and react to each other / the ego (non-deterministic), and the
batched-ApplyTransform path is the one already proven frame-exact in replay.
"""

import math
import os
from collections import Counter
from copy import deepcopy

import carla
import numpy as np

from src.simulation.detection_far_spawn import (
    DEFAULT_HALF_EXTENTS,
    DETECTION_FAR_POLICY,
    FAR_CATEGORY,
    DetectionFarSpawnManager,
    band_index,
    distance_label,
    interleave_requests,
    lane_slot,
    max_pairwise_occlusion,
    plan_spawn_requests,
    project_box_2d,
    same_lane_conflict,
    signed_route_projection,
    transform_matrix,
)
from src.simulation.detection_spawn import obb_overlap_2d, within_fov_mask


MOTION_VARIANT = "detection_far_motion"
MOTION_STATS_FILENAME = "detection_far_motion_stats.csv"

MOTION_DESPAWN_REASONS = (
    "ego_collision",
    "ego_hazard",
    "lane_end",
    "motion_anomaly",
    "rpc_error",
    "maintain_near",
    "maintain_far",
    "out_of_camera",
    "motion_conflict",
)

MOTION_STATS_COLUMNS = (
    "frame_index", "carla_frame", "tick", "ego_speed_mps", "reference_speed_mps",
    "managed", "moving", "speed_min_mps", "speed_mean_mps", "speed_max_mps",
    "distance_min_m", "distance_max_m", "follow_constrained", "anomalies",
)


# ============================================================
# Pure helpers (no CARLA server needed)
# ============================================================

def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def signed_yaw_difference_deg(a, b):
    return (float(a) - float(b) + 180.0) % 360.0 - 180.0


def update_reference_speed(v_ref, measured, cruise, dt, tau, max_accel, min_ratio, max_ratio):
    """
    One tick of the reference-speed filter: target = measured ego speed
    clamped to [min_ratio, max_ratio] x cruise; first-order approach with
    time constant tau, change limited to max_accel * dt.
    """

    target = clamp(float(measured), float(min_ratio) * cruise, float(max_ratio) * cruise)
    alpha = min(1.0, float(dt) / max(float(tau), 1e-9))
    step = clamp((target - v_ref) * alpha, -float(max_accel) * dt, float(max_accel) * dt)

    return v_ref + step


def desired_vehicle_speed(v_ref, ratio, distance, target_distance, gain, max_correction):
    """v_ref * ratio + clamp(-gain * (distance - target), +-max_correction)."""

    correction = clamp(-float(gain) * (float(distance) - float(target_distance)), -max_correction, max_correction)

    return float(v_ref) * float(ratio) + correction


def limit_speed(desired, previous, dt, max_accel, v_min, v_max):
    step = float(max_accel) * float(dt)

    return clamp(clamp(desired, previous - step, previous + step), v_min, v_max)


def apply_follow_constraints(entries, lateral_tol, min_gap, follow_time, v_min):
    """
    Same-lane car following, in place on entries (dicts with direction,
    signed_lateral, route_s, half_length, speed). Front-most vehicles are
    resolved first, so each rear vehicle sees its leader's final speed:

        speed_rear <= max(speed_lead + (bumper_gap - min_gap) / follow_time,
                          min(speed_lead, v_min))

    Never below min(speed_lead, v_min): nobody stops, and a rear vehicle is
    never faster than a min-speed leader once the gap is short. Returns the
    number of vehicles whose speed was reduced.
    """

    def forward(entry):
        return entry["route_s"] if entry["direction"] == "same" else -entry["route_s"]

    constrained = 0
    ordered = sorted(entries, key=forward, reverse=True)

    for rear_index, rear in enumerate(ordered):
        leader = None

        for candidate in ordered[:rear_index]:
            if (
                candidate["direction"] == rear["direction"]
                and abs(candidate["signed_lateral"] - rear["signed_lateral"]) < lateral_tol
                and forward(candidate) > forward(rear)
            ):
                if leader is None or forward(candidate) < forward(leader):
                    leader = candidate

        if leader is None:
            continue

        gap = forward(leader) - forward(rear) - leader["half_length"] - rear["half_length"]
        cap = max(leader["speed"] + (gap - float(min_gap)) / float(follow_time), min(leader["speed"], v_min))

        if rear["speed"] > cap:
            rear["speed"] = cap
            constrained += 1

    return constrained


def choose_successor(candidates, reference_lateral, lateral_of, reference_yaw):
    """
    Successor at a lane split: the one that keeps the vehicle's lateral
    offset to the ego route (stays parallel to the ego), then the smallest
    yaw change; ties -> first (deterministic).
    """

    best, best_score = None, None

    for candidate in candidates:
        lateral = lateral_of(candidate)
        score = abs(lateral - reference_lateral) + 0.05 * abs(
            signed_yaw_difference_deg(candidate.transform.rotation.yaw, reference_yaw)
        )

        if best_score is None or score < best_score - 1e-9:
            best, best_score = candidate, score

    return best


def advance_along_lane(waypoint, distance, max_step, choose):
    """
    (waypoint distance m further along its lane, remaining m that could not
    be travelled because the lane ended). choose(list) picks at splits.
    """

    remaining = float(distance)
    current = waypoint

    while remaining > 1e-6:
        step = min(remaining, float(max_step))
        successors = current.next(step)

        if not successors:
            return current, remaining

        current = successors[0] if len(successors) == 1 else choose(successors)
        remaining -= step

    return current, 0.0


def lane_continues(waypoint, distance, step, choose):
    return advance_along_lane(waypoint, distance, step, choose)[1] <= 1e-6


def windowed_route_projection(route_xy, arc_length, x, y, s_lo, s_hi):
    """signed_route_projection() restricted to route arc length [s_lo, s_hi] (loops elsewhere are ignored)."""

    i0 = int(np.searchsorted(arc_length, s_lo, side="left"))
    i1 = int(np.searchsorted(arc_length, s_hi, side="right"))
    i0 = max(0, min(i0, len(arc_length) - 2))
    i1 = max(i0 + 2, min(i1, len(arc_length)))

    return signed_route_projection(route_xy[i0:i1], arc_length[i0:i1], x, y)


def local_box_corners(bbox):
    """(8, 3) bounding-box corners in the actor frame (bbox.rotation assumed 0, as CARLA vehicles)."""

    loc, ext = bbox.location, bbox.extent

    return np.array([
        [loc.x + sx * ext.x, loc.y + sy * ext.y, loc.z + sz * ext.z]
        for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)
    ], dtype=np.float64)


def pose_vertices(x, y, z, yaw_deg, corners_local):
    matrix = transform_matrix(x, y, z, 0.0, yaw_deg, 0.0)

    return corners_local @ matrix[:3, :3].T + matrix[:3, 3]


def pose_guard(old_xy, new_xy, old_yaw, new_yaw, expected_step, max_extra_step, max_yaw_step):
    """None, or "jump" / "rotation" when the new pose is not a plausible one-tick move."""

    step = math.hypot(new_xy[0] - old_xy[0], new_xy[1] - old_xy[1])

    if step > max(2.0 * expected_step, expected_step + float(max_extra_step)):
        return "jump"

    if abs(signed_yaw_difference_deg(new_yaw, old_yaw)) > float(max_yaw_step):
        return "rotation"

    return None


# ============================================================
# Manager
# ============================================================

class DetectionFarMotionManager(DetectionFarSpawnManager):
    """
    Same calling surface as DetectionFarSpawnManager plus step_motion(tick,
    ego_route_index) (call once per simulation tick, before world.tick())
    and kinematic_velocity_of(actor_id).
    """

    def __init__(self, world, client, ego, dense_route, cfg, output_root=None, route_key=None,
                 vehicle_hazard_checker=None, ego_cruise_speed_kmh=None):
        motion_cfg = deepcopy(cfg)
        self.motion = motion_cfg.DETECTION_FAR_MOTION

        for key, value in self.motion.FAR_OVERRIDES.items():
            motion_cfg.DETECTION_FAR[key] = deepcopy(value)

        cruise_kmh = float(ego_cruise_speed_kmh if ego_cruise_speed_kmh is not None else self.motion.REFERENCE_SPEED_KMH)

        if cruise_kmh <= 0.0:
            raise ValueError("detection_far motion: ego cruise speed must be positive")

        self.dt = float(motion_cfg.SIMULATION.FIXED_DELTA_SECONDS)
        self.cruise_mps = cruise_kmh / 3.6
        self.v_ref = self.cruise_mps
        self.v_min = float(self.motion.MIN_SPEED_KMH) / 3.6
        self.v_max = float(self.motion.MAX_SPEED_KMH) / 3.6
        self.motion_rng = np.random.default_rng([int(motion_cfg.SPAWN.SEED), int(self.motion.SEED_STREAM)])
        self.motion_counts = Counter()
        self.motion_ticks = 0
        self.reference_history = []
        self.max_yaw_step_seen = 0.0
        self.max_center_offset_seen = 0.0
        self._continuity_cache = {}
        self._last_follow_constrained = 0
        self._last_anomalies = 0
        self._last_ego_speed = 0.0
        self._motion_stats_file = None
        # Object Refresh (--detection-far-refresh): avoidance state, only
        # set inside refresh_configuration(); None = every hook is a no-op.
        self._refresh_avoid = None
        self.refresh_count = 0
        self.refresh_history = []
        self._closing_outputs = False
        # --detection-far-refresh diagnostics (collect_dataset.py sets it):
        # every no_candidate spawn failure is attributed to a cause
        # (candidate_funnel()). False = no extra work, outputs unchanged.
        self.refresh_diagnostics = False
        self.no_candidate_causes = Counter()
        self._last_no_candidate_cause = None
        self._update_no_candidate = None
        self._route_junction = None

        if not 0.0 < self.v_min <= self.v_max:
            raise ValueError("DETECTION_FAR_MOTION: need 0 < MIN_SPEED_KMH <= MAX_SPEED_KMH")
        if not float(self.motion.MAINTAIN_MIN_M) < float(motion_cfg.DETECTION_FAR.SPAWN_MIN_DISTANCE_M):
            raise ValueError("DETECTION_FAR_MOTION.MAINTAIN_MIN_M must be < SPAWN_MIN_DISTANCE_M")
        if not float(self.motion.MAINTAIN_MAX_M) > float(motion_cfg.DETECTION_FAR.SPAWN_MAX_DISTANCE_M):
            raise ValueError("DETECTION_FAR_MOTION.MAINTAIN_MAX_M must be > SPAWN_MAX_DISTANCE_M")

        super().__init__(
            world, client, ego, dense_route, motion_cfg,
            output_root=output_root, route_key=route_key, vehicle_hazard_checker=vehicle_hazard_checker,
        )

        print(
            f"[DetectionFarMotion] cruise={cruise_kmh:.1f} km/h "
            f"speed=[{self.motion.MIN_SPEED_KMH}, {self.motion.MAX_SPEED_KMH}] km/h "
            f"ratio={tuple(self.motion.SPEED_RATIO_RANGE)} "
            f"maintain=[{self.motion.MAINTAIN_MIN_M}, {self.motion.MAINTAIN_MAX_M}] m "
            f"far_overrides={dict(self.motion.FAR_OVERRIDES)}"
        )

    # --------------------------------------------------------
    # Outputs
    # --------------------------------------------------------

    def open_outputs(self, output_root):
        super().open_outputs(output_root)
        self._motion_stats_file = open(os.path.join(output_root, MOTION_STATS_FILENAME), "w", encoding="utf-8", newline="")
        self._motion_stats_file.write(",".join(MOTION_STATS_COLUMNS) + "\n")

    def write_frame_stats(self, frame_index, carla_frame, snapshot):
        super().write_frame_stats(frame_index, carla_frame, snapshot)

        motion = snapshot.get("motion")

        if self._motion_stats_file is None or motion is None:
            return

        row = [frame_index, carla_frame, snapshot["tick"]] + [
            motion[key] for key in MOTION_STATS_COLUMNS[3:]
        ]
        self._motion_stats_file.write(
            ",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row) + "\n"
        )

    def flush(self):
        super().flush()

        if self._motion_stats_file is not None:
            self._motion_stats_file.flush()

    def close_outputs(self):
        self._closing_outputs = True

        if self._motion_stats_file is not None:
            self._motion_stats_file.close()
            self._motion_stats_file = None

        super().close_outputs()

    # --------------------------------------------------------
    # Lane helpers
    # --------------------------------------------------------

    def _route_window(self, ego_s):
        return ego_s - float(self.motion.ROUTE_WINDOW_BEHIND_M), ego_s + float(self.motion.ROUTE_WINDOW_AHEAD_M)

    def _project(self, x, y, ego_s):
        s_lo, s_hi = self._route_window(ego_s)

        return windowed_route_projection(self.route_xy, self.arc_length, x, y, s_lo, s_hi)

    def _chooser(self, reference_lateral, reference_yaw, ego_s):
        def lateral_of(waypoint):
            loc = waypoint.transform.location
            return self._project(loc.x, loc.y, ego_s)[1]

        return lambda candidates: choose_successor(candidates, reference_lateral, lateral_of, reference_yaw)

    def _waypoint_at(self, x, y, z):
        return self.carla_map.get_waypoint(
            carla.Location(x=x, y=y, z=z), project_to_road=True, lane_type=carla.LaneType.Driving,
        )

    def _record_continuity(self, index):
        """Lane-center waypoint of candidate record `index` continues LANE_CONTINUITY_CHECK_M ahead (cached)."""

        if index not in self._continuity_cache:
            record = self.candidate_index["vehicle"]["records"][index]
            waypoint = self._waypoint_at(record["x"], record["y"], record["z"])
            ok = waypoint is not None and lane_continues(
                waypoint, float(self.motion.LANE_CONTINUITY_CHECK_M), float(self.motion.WAYPOINT_STEP_M),
                self._chooser(record["signed_lateral"], record["yaw"], record["route_s"]),
            )
            self._continuity_cache[index] = ok

            if not ok:
                self.motion_counts["candidate_lane_discontinuous"] += 1

        return self._continuity_cache[index]

    # --------------------------------------------------------
    # Spawn
    # --------------------------------------------------------

    def far_candidates(self, context, lo, hi):
        candidates = [index for index in super().far_candidates(context, lo, hi) if self._record_continuity(index)]

        if self.refresh_diagnostics:
            # Cause of an empty list, read by spawn_far_object() (computed
            # only when empty: the returned list itself is never changed).
            self._last_no_candidate_cause = (
                None if candidates else self.candidate_funnel(context, lo, hi)["cause"]
            )

        if self._refresh_avoid is None:
            return candidates

        return self._avoid_previous_positions(candidates, context)

    def _route_junction_flags(self):
        if self._route_junction is None:
            self._route_junction = np.array(
                [bool(getattr(waypoint, "is_junction", False)) for waypoint, _option in self.dense_route],
                dtype=bool,
            )

        return self._route_junction

    def candidate_funnel(self, context, lo, hi):
        """
        Diagnostic replay of far_candidates() for [lo, hi] m, stage by
        stage (same formulas as DetectionFarSpawnManager.far_candidates()
        plus the lane-continuity filter; the soft position avoidance is not
        a stage because it never empties the list). Returns the count after
        every stage, the first stage that left nothing ("cause", None when
        candidates remain) and the junction share of the route window.

        Causes:
          route_end                 -- the band lies beyond the route end
          no_lane_records_junction  -- no lane-center candidate in the route
                                       window, which is mostly junction
                                       (INCLUDE_JUNCTIONS=False: no records)
          no_lane_records           -- no lane-center candidate in the window
          out_of_distance           -- records exist but none at [lo, hi] m
          outside_fov               -- none inside SPAWN_FOV_HALF_ANGLE_DEG
          lane_discontinuous        -- every lane ends < LANE_CONTINUITY_CHECK_M
        """

        table = self.candidate_index["vehicle"]
        far = self.far
        s_lo = context["ego_s"] + max(0.0, lo - float(far.MAX_LATERAL_OFFSET_M))
        s_hi = context["ego_s"] + hi + float(far.ROUTE_S_SEARCH_SLACK_M)
        route_end = float(self.arc_length[-1]) if len(self.arc_length) else 0.0
        result = {
            "range_m": [float(lo), float(hi)],
            "route_window_s": [float(s_lo), float(s_hi)],
            "route_window": 0, "distance": 0, "fov": 0, "continuity": 0,
            "route_junction_fraction": 0.0, "cause": None,
        }

        j0 = int(np.searchsorted(self.arc_length, context["ego_s"] + lo, side="left"))
        j1 = int(np.searchsorted(self.arc_length, context["ego_s"] + hi, side="right"))
        flags = self._route_junction_flags()[j0:j1]
        result["route_junction_fraction"] = float(flags.mean()) if flags.size else 0.0

        if len(table["records"]):
            i0 = int(np.searchsorted(table["route_s"], s_lo, side="left"))
            i1 = int(np.searchsorted(table["route_s"], s_hi, side="right"))
        else:
            i0 = i1 = 0

        if i1 > i0:
            ego = context["ego_xyz"]
            hz = DEFAULT_HALF_EXTENTS[FAR_CATEGORY][2]
            xs, ys, zs = table["x"][i0:i1], table["y"][i0:i1], table["z"][i0:i1]
            distance = np.sqrt((xs - ego[0]) ** 2 + (ys - ego[1]) ** 2 + (zs + hz - ego[2]) ** 2)
            in_range = (distance >= lo) & (distance <= hi)
            mask = in_range & within_fov_mask(
                context["camera_xy"], context["camera_yaw"], xs, ys, float(far.SPAWN_FOV_HALF_ANGLE_DEG),
            )
            indices = [i0 + int(i) for i in np.flatnonzero(mask)]
            result.update({
                "route_window": int(i1 - i0),
                "distance": int(in_range.sum()),
                "fov": len(indices),
                "continuity": sum(1 for index in indices if self._record_continuity(index)),
            })

        if result["continuity"] > 0:
            return result

        if result["route_window"] == 0:
            if context["ego_s"] + lo > route_end:
                result["cause"] = "route_end"
            elif result["route_junction_fraction"] >= 0.5:
                result["cause"] = "no_lane_records_junction"
            else:
                result["cause"] = "no_lane_records"
        elif result["distance"] == 0:
            result["cause"] = "out_of_distance"
        elif result["fov"] == 0:
            result["cause"] = "outside_fov"
        else:
            result["cause"] = "lane_discontinuous"

        return result

    def spawn_far_object(self, tick, context, index, lo, hi, rejected):
        if self.refresh_diagnostics:
            before = Counter(rejected)
            self._last_no_candidate_cause = None

        ok = super().spawn_far_object(tick, context, index, lo, hi, rejected)

        if self.refresh_diagnostics:
            delta = Counter(rejected)
            delta.subtract(before)

            if delta["no_candidate"] > 0:
                others = sum(v for k, v in delta.items() if k != "no_candidate")
                # Candidates existed but every one was rejected -> list ran dry.
                cause = "exhausted" if others > 0 else (self._last_no_candidate_cause or "unknown")
                self.no_candidate_causes[cause] += 1
                if self._update_no_candidate is not None:
                    self._update_no_candidate[cause] += 1

        if not ok:
            return False

        managed = self.managed_actors[-1]
        self._attach_motion(managed, context)
        self._pending_log[-1]["motion"] = {
            "variant": MOTION_VARIANT,
            "speed_mps": managed["motion"]["speed"],
            "speed_ratio": managed["motion"]["ratio"],
            "target_distance_m": managed["motion"]["target_distance"],
            "reference_speed_mps": self.v_ref,
        }

        return True

    def _draw_redraw_tick(self, tick):
        interval = self.motion.TARGET_REDRAW_INTERVAL_S

        if interval is None:
            return None

        seconds = float(self.motion_rng.uniform(float(interval[0]), float(interval[1])))

        return int(tick) + max(1, int(round(seconds / self.dt)))

    def _attach_motion(self, managed, context):
        transform = managed["transform"]
        loc = transform.location
        bbox = managed["actor"].bounding_box
        waypoint = self._waypoint_at(loc.x, loc.y, loc.z)
        lo, hi = (float(v) for v in self.motion.SPEED_RATIO_RANGE)
        ratio = float(self.motion_rng.uniform(lo, hi)) if hi > lo else lo
        speed = clamp(self.v_ref * ratio, self.v_min, self.v_max)
        wp_z = waypoint.transform.location.z if waypoint is not None else loc.z
        yaw = math.radians(transform.rotation.yaw)

        managed["motion"] = {
            "waypoint": waypoint,
            "bbox": bbox,
            "corners_local": local_box_corners(bbox),
            "half_length": float(bbox.extent.x),
            "ratio": ratio,
            "speed": speed,
            "target_distance": float(managed["spawn_distance_m"]),
            "next_redraw_tick": self._draw_redraw_tick(context.get("tick", 0)),
            "z_offset": float(loc.z - wp_z),
            "z_offset_target": float(loc.z - wp_z),
            "flag": None if waypoint is not None else "lane_end",
            "travelled_m": 0.0,
        }
        managed["kinematic_velocity"] = (speed * math.cos(yaw), speed * math.sin(yaw), 0.0)

    # --------------------------------------------------------
    # Per-tick motion
    # --------------------------------------------------------

    def kinematic_velocity_of(self, actor_id):
        """carla.Vector3D commanded velocity of a managed moving vehicle (None otherwise)."""

        for managed in self.managed_actors:
            if managed["actor_id"] == actor_id and managed.get("kinematic_velocity") is not None:
                return carla.Vector3D(*managed["kinematic_velocity"])

        return None

    def _reprobe_ground(self, managed):
        motion = managed["motion"]
        waypoint = motion["waypoint"]

        if waypoint is None:
            return

        loc = managed["transform"].location
        ground_z = self._ground_z(loc.x, loc.y, loc.z, managed["category"])

        if ground_z is None:
            return

        bbox = motion["bbox"]
        target = ground_z + bbox.extent.z - bbox.location.z - waypoint.transform.location.z

        if abs(target - motion["z_offset"]) <= float(self.motion.Z_PROBE_MAX_JUMP_M):
            motion["z_offset_target"] = target
        else:
            self.motion_counts["ground_probe_ignored"] += 1

    def _maybe_redraw_target(self, motion, tick):
        if motion["next_redraw_tick"] is None or tick < motion["next_redraw_tick"]:
            return

        shift = float(self.motion.TARGET_MAX_SHIFT_M)
        lo = max(self.spawn_min, motion["target_distance"] - shift)
        hi = min(self.spawn_max, motion["target_distance"] + shift)
        motion["target_distance"] = float(self.motion_rng.uniform(lo, hi)) if hi > lo else lo
        motion["next_redraw_tick"] = self._draw_redraw_tick(tick)

    def step_motion(self, tick, ego_route_index):
        """
        Advance every managed vehicle by one simulation tick. Call right
        before world.tick(): the batched ApplyTransform lands with that tick,
        so the sensors, the world_state snapshot and the labels of the
        resulting frame all describe the new poses.
        """

        motion_cfg = self.motion
        dt = self.dt
        ego_tf = self.ego.get_transform()
        ego_velocity = self.ego.get_velocity()
        ego_speed = math.hypot(ego_velocity.x, ego_velocity.y)
        ego_xyz = np.array([ego_tf.location.x, ego_tf.location.y, ego_tf.location.z], dtype=np.float64)
        index = max(0, min(int(ego_route_index), len(self.arc_length) - 1))
        ego_s = float(self.arc_length[index])

        self.v_ref = update_reference_speed(
            self.v_ref, ego_speed, self.cruise_mps, dt, float(motion_cfg.REFERENCE_TAU_S),
            float(motion_cfg.REFERENCE_MAX_ACCEL_MPS2), float(motion_cfg.MIN_REFERENCE_RATIO),
            float(motion_cfg.MAX_REFERENCE_RATIO),
        )
        self.motion_ticks += 1
        self._last_ego_speed = ego_speed

        moving = [m for m in self.managed_actors if "motion" in m]

        if not moving:
            self._last_follow_constrained = 0
            self._last_anomalies = 0
            return 0

        reprobe = int(motion_cfg.GROUND_REPROBE_INTERVAL_TICKS)

        if reprobe > 0 and int(tick) % reprobe == 0:
            for managed in moving:
                self._reprobe_ground(managed)

        # 1. Speeds (reference x ratio + distance hold, smoothed / limited).
        entries = []

        for managed in moving:
            motion = managed["motion"]
            self._maybe_redraw_target(motion, int(tick))
            distance = float(np.linalg.norm(managed["center_world"] - ego_xyz))
            # Distance hold only makes sense for same-direction traffic;
            # opposite lanes (only if re-enabled) just drive at v_ref x ratio.
            gain = float(motion_cfg.DISTANCE_HOLD_GAIN) if managed["direction"] == "same" else 0.0
            desired = desired_vehicle_speed(
                self.v_ref, motion["ratio"], distance, motion["target_distance"],
                gain, float(motion_cfg.MAX_CORRECTION_MPS),
            )
            speed = limit_speed(desired, motion["speed"], dt, float(motion_cfg.MAX_ACCEL_MPS2), self.v_min, self.v_max)
            entries.append({
                "managed": managed, "speed": speed, "direction": managed["direction"],
                "signed_lateral": managed["signed_lateral"], "route_s": managed["route_s"],
                "half_length": motion["half_length"],
            })

        # 2. Same-lane follow constraint (no rear-end closing).
        constrained = apply_follow_constraints(
            entries, float(self.far.SAME_LANE_LATERAL_TOL_M), float(motion_cfg.MIN_FOLLOW_GAP_M),
            float(motion_cfg.FOLLOW_TIME_S), self.v_min,
        )
        self.motion_counts["follow_constrained"] += constrained
        self._last_follow_constrained = constrained

        # 3. Advance along the lane, guard, update bookkeeping.
        commands, anomalies = [], 0

        for entry in entries:
            managed = entry["managed"]
            anomalies += int(self._advance(managed, entry["speed"], ego_s))
            commands.append(carla.command.ApplyTransform(managed["actor_id"], managed["transform"]))

        self._last_anomalies = anomalies
        responses = self.client.apply_batch_sync(commands, False)

        for entry, response in zip(entries, responses):
            if response.error:
                entry["managed"]["motion"]["flag"] = "rpc_error"
                self.motion_counts["rpc_error"] += 1

        return len(commands)

    def _advance(self, managed, speed, ego_s):
        """New pose of one vehicle (in managed); True if a guard tripped."""

        motion = managed["motion"]
        old_tf = managed["transform"]
        old_x, old_y, old_yaw = old_tf.location.x, old_tf.location.y, old_tf.rotation.yaw
        step = speed * self.dt
        waypoint = motion["waypoint"]
        anomaly = False

        rate = float(self.motion.Z_OFFSET_RATE_MPS) * self.dt
        motion["z_offset"] += clamp(motion["z_offset_target"] - motion["z_offset"], -rate, rate)

        new_wp, remaining = (None, step)

        if waypoint is not None and motion["flag"] is None:
            new_wp, remaining = advance_along_lane(
                waypoint, step, float(self.motion.WAYPOINT_STEP_M),
                self._chooser(managed["signed_lateral"], old_yaw, ego_s),
            )

        if new_wp is not None and remaining <= 1e-6:
            loc = new_wp.transform.location
            x, y, yaw = loc.x, loc.y, new_wp.transform.rotation.yaw
            z = loc.z + motion["z_offset"]
            guard = pose_guard((old_x, old_y), (x, y), old_yaw, yaw, step,
                               float(self.motion.MAX_EXTRA_STEP_M), float(self.motion.MAX_YAW_STEP_DEG))
        else:
            guard = "lane_end"

        if guard is None:
            motion["waypoint"] = new_wp
            self.max_yaw_step_seen = max(self.max_yaw_step_seen, abs(signed_yaw_difference_deg(yaw, old_yaw)))
        else:
            # Never teleport / spin: keep going straight on the last heading
            # and let the next update() remove the vehicle.
            if motion["flag"] is None:
                motion["flag"] = "lane_end" if guard == "lane_end" else "motion_anomaly"
                self.motion_counts[f"guard_{guard}"] += 1
            anomaly = guard != "lane_end"
            yaw = old_yaw
            x = old_x + step * math.cos(math.radians(old_yaw))
            y = old_y + step * math.sin(math.radians(old_yaw))
            z = old_tf.location.z

        new_tf = carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=yaw))
        vertices = pose_vertices(x, y, z, yaw, motion["corners_local"])
        route_s, signed_lateral = self._project(x, y, ego_s)

        managed["kinematic_velocity"] = ((x - old_x) / self.dt, (y - old_y) / self.dt, (z - old_tf.location.z) / self.dt)
        managed["transform"] = new_tf
        managed["vertices_world"] = vertices
        managed["center_world"] = vertices.mean(axis=0)
        managed["obb"] = self._obb_from_bbox(x, y, yaw, motion["bbox"])
        managed["route_s"] = route_s
        managed["signed_lateral"] = signed_lateral
        managed["slot"] = lane_slot(managed["direction"], signed_lateral, float(self.far.LANE_SLOT_WIDTH_M))
        motion["speed"] = speed
        motion["travelled_m"] += math.hypot(x - old_x, y - old_y)

        return anomaly

    # --------------------------------------------------------
    # Maintain / despawn
    # --------------------------------------------------------

    def _lane_ends_soon(self, managed, ego_s):
        motion = managed["motion"]

        if motion["waypoint"] is None:
            return True

        return not lane_continues(
            motion["waypoint"], float(self.motion.LANE_END_LOOKAHEAD_M), float(self.motion.WAYPOINT_STEP_M),
            self._chooser(managed["signed_lateral"], managed["transform"].rotation.yaw, ego_s),
        )

    def motion_despawn_reason(self, managed, context, visible, distance):
        """First matching rule (safety first, then lane / guard, then range, then camera); None = keep."""

        collision_mode = str(self.det.EGO_PATH_CLEARANCE).lower() == "collision"
        motion = managed.get("motion") or {}

        if collision_mode and self.ego_collision_risk(managed["obb"], context):
            return "ego_collision"
        if collision_mode and self.ego_vehicle_hazard(managed["actor"], managed["category"]):
            return "ego_hazard"
        if motion.get("flag") is not None:
            return motion["flag"]
        if motion and self._lane_ends_soon(managed, context["ego_s"]):
            return "lane_end"
        if distance < float(self.motion.MAINTAIN_MIN_M):
            return "maintain_near"
        if distance > float(self.motion.MAINTAIN_MAX_M):
            return "maintain_far"
        if not visible:
            return "out_of_camera"

        return None

    def _conflict_victims(self, managed_list):
        """Rear vehicle of every overlapping (margin-inflated) managed pair."""

        margin = float(self.motion.OBB_CONFLICT_MARGIN_M)
        victims = set()

        for i, a in enumerate(managed_list):
            for b in managed_list[i + 1:]:
                if a["actor_id"] in victims or b["actor_id"] in victims:
                    continue
                if obb_overlap_2d(a["obb"], b["obb"], margin):
                    victims.add((a if a["route_s"] < b["route_s"] else b)["actor_id"])

        return victims

    def despawn_stale_objects(self, context, tick):
        world_to_ego = context["world_to_ego"]
        keep, to_destroy = [], []

        for managed in self.managed_actors:
            relative_s = managed["route_s"] - context["ego_s"]
            distance = self.object_distance(managed, context)
            visible = self._visible_in_camera(managed, world_to_ego)
            reason = self.motion_despawn_reason(managed, context, visible, distance)

            if reason is None:
                keep.append(managed)
            else:
                to_destroy.append((managed, reason, relative_s, distance, visible))

        victims = self._conflict_victims(keep)

        if victims:
            remaining = []

            for managed in keep:
                if managed["actor_id"] in victims:
                    to_destroy.append((
                        managed, "motion_conflict", managed["route_s"] - context["ego_s"],
                        self.object_distance(managed, context), self._visible_in_camera(managed, world_to_ego),
                    ))
                else:
                    remaining.append(managed)

            keep = remaining

        if to_destroy:
            self.client.apply_batch_sync(
                [carla.command.DestroyActor(m["actor_id"]) for m, _r, _s, _d, _v in to_destroy], False,
            )

        for managed, reason, relative_s, distance, visible in to_destroy:
            motion = managed.get("motion") or {}
            self.total_despawned += 1
            self.despawn_reasons[reason] += 1
            self._pending_log.append({
                "event": "despawn",
                "policy": DETECTION_FAR_POLICY,
                "variant": MOTION_VARIANT,
                "spawn_index": managed["spawn_index"],
                "actor_id": int(managed["actor_id"]),
                "category": managed["category"],
                "reason": reason,
                "visible_in_camera": bool(visible),
                "is_ego_lane_candidate": bool(managed.get("on_ego_path")),
                "relative_s": relative_s,
                "distance_m": distance,
                "band": distance_label(distance, self.bands),
                "speed_mps": motion.get("speed"),
                "travelled_m": motion.get("travelled_m"),
                "despawn_tick": int(tick),
                "lifetime_ticks": int(tick) - managed["spawn_tick"],
            })

        self.managed_actors = keep

        return len(to_destroy)

    # --------------------------------------------------------
    # Update / statistics
    # --------------------------------------------------------

    def update(self, tick, ego_route_index, visible_valid_count, rejected_annotation_count=0,
               next_frame_index=None, frame_annotations=None):
        if self.refresh_diagnostics:
            self._update_no_candidate = Counter()

        try:
            snapshot = super().update(
                tick, ego_route_index, visible_valid_count,
                rejected_annotation_count=rejected_annotation_count,
                next_frame_index=next_frame_index, frame_annotations=frame_annotations,
            )
        finally:
            update_causes, self._update_no_candidate = self._update_no_candidate, None

        if update_causes is not None:
            snapshot["no_candidate_causes"] = dict(update_causes)

        ego_loc = self.ego.get_transform().location
        ego_xyz = np.array([ego_loc.x, ego_loc.y, ego_loc.z], dtype=np.float64)
        moving = [m for m in self.managed_actors if "motion" in m]
        speeds = [m["motion"]["speed"] for m in moving]
        distances = [float(np.linalg.norm(m["center_world"] - ego_xyz)) for m in moving]

        snapshot["motion"] = {
            "ego_speed_mps": float(getattr(self, "_last_ego_speed", 0.0)),
            "reference_speed_mps": float(self.v_ref),
            "managed": len(self.managed_actors),
            "moving": len(moving),
            "speed_min_mps": float(min(speeds)) if speeds else 0.0,
            "speed_mean_mps": float(np.mean(speeds)) if speeds else 0.0,
            "speed_max_mps": float(max(speeds)) if speeds else 0.0,
            "distance_min_m": float(min(distances)) if distances else 0.0,
            "distance_max_m": float(max(distances)) if distances else 0.0,
            "follow_constrained": int(self._last_follow_constrained),
            "anomalies": int(self._last_anomalies),
        }
        self.reference_history.append(float(self.v_ref))

        return snapshot

    def collect_statistics(self):
        stats = super().collect_statistics()
        reference = np.asarray(self.reference_history, dtype=np.float64)
        stats.update({
            "background_policy_variant": MOTION_VARIANT,
            "object_motion": "kinematic_lane_following",
            "motion": {
                "ego_cruise_speed_mps": self.cruise_mps,
                "ticks": int(self.motion_ticks),
                "counts": dict(self.motion_counts),
                "max_yaw_step_deg": float(self.max_yaw_step_seen),
                "reference_speed_mps": {
                    "min": float(reference.min()) if reference.size else None,
                    "mean": float(reference.mean()) if reference.size else None,
                    "max": float(reference.max()) if reference.size else None,
                },
                "despawn_reasons": {r: int(self.despawn_reasons.get(r, 0)) for r in MOTION_DESPAWN_REASONS},
                "config": {
                    key: (list(value) if isinstance(value, tuple) else (dict(value) if isinstance(value, dict) else value))
                    for key, value in self.motion.items()
                },
            },
        })

        if self.refresh_count:
            stats["refresh"] = {
                "refresh_count": int(self.refresh_count),
                "removed_total": int(sum(h["removed"] for h in self.refresh_history)),
                "spawned_total": int(sum(h["spawned"] for h in self.refresh_history)),
                "retained_total": int(sum(h.get("retained_vehicles", 0) for h in self.refresh_history)),
                "rolled_back_total": int(sum(h.get("rolled_back", 0) for h in self.refresh_history)),
                "status_counts": dict(Counter(h.get("refresh_status") for h in self.refresh_history)),
                "history": self.refresh_history,
            }

        if self.refresh_diagnostics:
            stats["refresh_no_candidate_causes"] = dict(self.no_candidate_causes)

        return stats

    # --------------------------------------------------------
    # Object Refresh (--detection-far-refresh only; never called otherwise)
    # --------------------------------------------------------

    def _flush_pending_log(self):
        """
        Refresh spawns (spawn entries carrying "refresh_index") stay pending
        until world_state has registered the actor (logical id known), the
        actor is no longer managed, or the outputs close: the first update()
        after a refresh runs inside the settle window, before the new
        vehicles were ever recorded, and would log logical_id None. Without
        a refresh no entry carries the key -> the inherited flush, unchanged.
        """

        if self._closing_outputs or not any(
            e.get("event") == "spawn" and "refresh_index" in e for e in self._pending_log
        ):
            return super()._flush_pending_log()

        managed_ids = {int(m["actor_id"]) for m in self.managed_actors}
        resolver = self.logical_id_resolver
        hold, ready = [], []

        for entry in self._pending_log:
            waiting = (
                entry.get("event") == "spawn"
                and "refresh_index" in entry
                and resolver is not None
                and int(entry["actor_id"]) in managed_ids
                and resolver(entry["actor_id"]) is None
            )
            (hold if waiting else ready).append(entry)

        self._pending_log = ready
        super()._flush_pending_log()
        self._pending_log = hold + self._pending_log

    def choose_blueprint(self, category):
        """Unchanged draw; during a refresh, re-drawn (bounded) while it repeats a previous-configuration blueprint."""

        blueprint = super().choose_blueprint(category)
        avoid = self._refresh_avoid

        if avoid is None or not avoid["blueprints"]:
            return blueprint

        pool_ids = {bp.id for bp in self.blueprint_pools.get(category, [])}

        if pool_ids <= avoid["blueprints"]:
            return blueprint

        redraws = 0

        while blueprint.id in avoid["blueprints"] and redraws < avoid["max_redraws"]:
            blueprint = super().choose_blueprint(category)
            redraws += 1

        avoid["stats"]["blueprint_redraws"] += redraws
        avoid["stats"]["blueprint_repeated" if blueprint.id in avoid["blueprints"] else "blueprint_new"] += 1

        return blueprint

    def _candidate_slot_distance(self, index, context):
        record = self.candidate_index["vehicle"]["records"][index]
        ego = context["ego_xyz"]
        hz = DEFAULT_HALF_EXTENTS[FAR_CATEGORY][2]
        distance = math.sqrt(
            (record["x"] - ego[0]) ** 2 + (record["y"] - ego[1]) ** 2 + (record["z"] + hz - ego[2]) ** 2
        )

        return lane_slot(record["direction"], record["signed_lateral"], float(self.far.LANE_SLOT_WIDTH_M)), distance

    def _avoid_previous_positions(self, candidates, context):
        """
        Drop candidates in the same lane slot within POSITION_AVOID_M
        (ego distance) of a vehicle of the previous configuration; all
        candidates are kept when that would leave none (soft rule -- the
        spawn checks themselves are never relaxed).
        """

        avoid = self._refresh_avoid
        radius = float(avoid["position_avoid_m"])

        if radius <= 0.0 or not avoid["positions"] or not candidates:
            return candidates

        kept = []

        for index in candidates:
            slot, distance = self._candidate_slot_distance(index, context)

            if not any(slot == p_slot and abs(distance - p_dist) < radius for p_slot, p_dist in avoid["positions"]):
                kept.append(index)

        avoid["stats"]["position_candidates_avoided"] += len(candidates) - len(kept)

        if not kept:
            avoid["stats"]["position_fallbacks"] += 1
            return candidates

        return kept

    # ---------------- transactional refresh helpers ----------------

    def _camera_valid_geometric(self, managed, context):
        """
        Camera-valid proxy at refresh time (no image yet): the projected
        3D box exists, its smaller side is >= ANNOTATION.MIN_BBOX_DIM_PX and
        the vehicle is within ANNOTATION.MAX_DISTANCE. Depth occlusion is
        only known after rendering (camera_valid at the next saved frame).
        """

        box = project_box_2d(self._projector(), context["world_to_ego"], managed["vertices_world"])

        if box is None:
            return False

        annotation = self.cfg.get("ANNOTATION", {})
        min_dim = float(annotation.get("MIN_BBOX_DIM_PX", 0.0))
        max_distance = float(annotation.get("MAX_DISTANCE", float("inf")))

        return min(box["width"], box["height"]) >= min_dim and self.object_distance(managed, context) <= max_distance

    def _count_camera_valid(self, managed_list, context):
        return int(sum(1 for m in managed_list if self._camera_valid_geometric(m, context)))

    @staticmethod
    def _annotated_camera_valid(frame_annotations, actor_ids):
        if frame_annotations is None:
            return None

        ids = {int(a) for a in actor_ids}

        return int(sum(
            1 for obj in frame_annotations.get("objects") or ()
            if obj.get("category") == FAR_CATEGORY and int(obj.get("actor_id", -1)) in ids
        ))

    def _keep_reason(self, managed, context):
        """None if a previous vehicle may stay through the refresh (same rules as despawn_stale_objects())."""

        visible = self._visible_in_camera(managed, context["world_to_ego"])

        return self.motion_despawn_reason(managed, context, visible, self.object_distance(managed, context))

    def _coexist(self, managed, others, context):
        """
        None if `managed` (an existing vehicle) may share the scene with
        every vehicle of `others`; otherwise the violated rule: same-lane
        gap, OBB overlap (+ motion conflict margin) or pairwise occlusion
        above MAX_SPAWN_OCCLUSION_RATIO (current pose).
        """

        if not others:
            return None

        far = self.far

        if same_lane_conflict(managed, others, float(far.SAME_LANE_LATERAL_TOL_M), float(far.MIN_SAME_LANE_GAP_M)):
            return "same_lane_gap"

        margin = float(self.motion.OBB_CONFLICT_MARGIN_M)

        if any(obb_overlap_2d(managed["obb"], other["obb"], margin) for other in others):
            return "overlap"

        projector = self._projector()
        world_to_ego = context["world_to_ego"]
        box = project_box_2d(projector, world_to_ego, managed["vertices_world"])

        if box is not None:
            boxes = [project_box_2d(projector, world_to_ego, other["vertices_world"]) for other in others]

            if max_pairwise_occlusion(box, boxes) > float(far.MAX_SPAWN_OCCLUSION_RATIO):
                return "occlusion"

        return None

    def _refresh_fill(self, tick, context):
        """One initial_fill()-style pass over the current (virtual) managed set; returns the _run_requests() tuple."""

        counts = self.band_counts(context)
        requests = plan_spawn_requests(
            self.bands, self._deficits(counts), self.deficit_streaks,
            str(self.far.REFILL_MODE), float(self.far.ENTRY_MIN_DISTANCE_M),
            int(self.far.DIRECT_FILL_PATIENCE_UPDATES), initial=True,
        )
        queue = interleave_requests(requests, int(self.det.MAX_MANAGED_OBJECTS) - len(self.managed_actors))

        return self._run_requests(tick, context, queue)

    def _incremental_swap(self, tick, context, keepable, blueprint_redraws, position_avoid_m):
        """
        Partial replacement that never lowers the count: for every keepable
        previous vehicle in turn, take it out of the validation set and try
        ONE new vehicle in its current band (spawn_far_object(), all checks,
        avoiding its blueprint and its lane slot / distance); success ->
        that previous vehicle is replaced, failure -> it stays. The new
        vehicle is validated against everything that remains (previous +
        new so far). Returns (replaced, new, spawned_by_band,
        failures_by_band, rejected); self.managed_actors = kept + new.
        """

        current = list(keepable)
        replaced, new = [], []
        by_band, failures, rejected = Counter(), Counter(), Counter()

        for old in list(keepable):
            distance = self.object_distance(old, context)
            index = band_index(distance, self.bands)

            if index is None:
                index = 0 if distance < self.bands[0]["min"] else len(self.bands) - 1

            band = self.bands[index]
            others = [m for m in current if m["actor_id"] != old["actor_id"]]
            self.managed_actors = list(others)
            self._refresh_avoid = {
                "blueprints": {old["blueprint_id"]},
                "positions": [(old.get("slot"), distance)],
                "max_redraws": int(blueprint_redraws),
                "position_avoid_m": float(position_avoid_m),
                "stats": Counter(),
            }
            local = Counter()

            try:
                ok = self.spawn_far_object(tick, context, index, band["min"], band["max"], local)
            finally:
                self._refresh_avoid = None

            rejected.update(local)
            self.rejected_spawn_counts.update(local)

            if ok:
                spawned = self.managed_actors[-1]
                current = others + [spawned]
                replaced.append(old)
                new.append(spawned)
                by_band[band["name"]] += 1
            else:
                failures[band["name"]] += 1

        self.managed_actors = current

        return replaced, new, by_band, failures, rejected

    def _destroy_batch(self, managed_list):
        """Destroy in one batch; returns the managed entries whose DestroyActor failed."""

        if not managed_list:
            return []

        responses = self.client.apply_batch_sync(
            [carla.command.DestroyActor(m["actor_id"]) for m in managed_list], False,
        )

        return [m for m, r in zip(managed_list, responses) if getattr(r, "error", "")]

    def _log_refresh_despawn(self, managed, context, tick, refresh_index, reason):
        if reason == "refresh_rollback":
            # Staged, never rendered (no world.tick() in between): its spawn
            # entry is kept but flagged, so committed refresh spawns =
            # spawn entries with refresh_index and without rolled_back.
            for entry in reversed(self._pending_log):
                if entry.get("event") == "spawn" and int(entry["actor_id"]) == int(managed["actor_id"]):
                    entry["rolled_back"] = True
                    break

        distance = self.object_distance(managed, context)
        motion = managed.get("motion") or {}
        self.total_despawned += 1
        self.despawn_reasons[reason] += 1
        self._pending_log.append({
            "event": "despawn",
            "policy": DETECTION_FAR_POLICY,
            "variant": MOTION_VARIANT,
            "spawn_index": managed["spawn_index"],
            "actor_id": int(managed["actor_id"]),
            "category": managed["category"],
            "reason": reason,
            "refresh_index": refresh_index,
            "is_ego_lane_candidate": bool(managed.get("on_ego_path")),
            "relative_s": managed["route_s"] - context["ego_s"],
            "distance_m": distance,
            "band": distance_label(distance, self.bands),
            "speed_mps": motion.get("speed"),
            "travelled_m": motion.get("travelled_m"),
            "despawn_tick": int(tick),
            "lifetime_ticks": int(tick) - managed["spawn_tick"],
        })

    def refresh_configuration(self, tick, ego_route_index, blueprint_redraws=8, position_avoid_m=6.0,
                              frame_annotations=None, min_camera_valid=1, preserve_count=True,
                              min_keep_ratio=0.75, relax_avoidance=True):
        """
        Object Refresh as a staged transaction (build -> validate -> swap).
        Called right after the last saved frame of a segment (its capture,
        world_state and labels are written), before the next world.tick();
        nothing done here is ever rendered until the commit is final.

          0. preflight  -- candidate_funnel() per band. No candidate in any
                           band -> "skipped": nothing is spawned or destroyed.
          1. stage      -- the previous vehicles stay alive in CARLA but are
                           taken out of the validation set; the bands are
                           filled exactly like initial_fill() (same checks,
                           blueprint / position avoidance of the previous
                           configuration). New actors are spawned (physics
                           off, final pose) but not yet committed.
          2. relax      -- staged count < required: one more pass for the
                           remaining deficits with the avoidance rules off
                           (relax_avoidance). Spawn checks are never relaxed.
          3. select     -- staged >= required -> full replacement. Otherwise
                           (preserve_count) keep previous vehicles that are
                           still keepable and coexist with the staged ones
                           (same-lane gap, OBB overlap, occlusion) until the
                           previous count is reached. If conflicts keep that
                           below min_accept, keep EVERY keepable previous
                           vehicle and only add the staged ones that coexist
                           with them (whichever option keeps more vehicles).
          4. gate       -- final geometric camera-valid count must be
                           >= min(min_camera_valid, previous); else abort.
          5. commit     -- one DestroyActor batch for the replaced previous
                           vehicles and the unused staged ones (rollback);
                           a previous vehicle whose destroy failed stays
                           managed. Abort / exception -> every staged actor
                           is destroyed and the previous configuration is
                           restored untouched ("failed").

        required   = min(previous managed count, sum of band targets) when
                     preserve_count (the count a refresh tries to keep), at
                     least min(min_camera_valid, band targets);
        min_accept = max(that floor, ceil(min_keep_ratio x required-without-
                     floor)): the smallest count a refresh may end with.
                     min_keep_ratio=1.0 -> the count never drops (a capacity-
                     bound road then often keeps its previous vehicles);
                     default 0.75 allows e.g. 5 -> 4 for a full replacement.

        refresh_status: success (all previous replaced, count >= required),
        partial (some new vehicles, some previous kept), skipped (preflight:
        no candidate), failed (no new vehicle committed; previous kept).
        """

        self._flush_pending_log()

        context = self._make_context(ego_route_index)
        context["tick"] = int(tick)
        previous = list(self.managed_actors)
        previous_streaks = list(self.deficit_streaks)
        refresh_index = self.refresh_count
        total_target = int(sum(b["target"] for b in self.bands))
        n_prev = len(previous)
        floor = min(int(min_camera_valid), total_target)
        ideal = min(n_prev, total_target) if preserve_count else 0
        required = max(ideal, floor)
        min_accept = max(floor, int(math.ceil(float(min_keep_ratio) * ideal - 1e-9)))
        cv_before = self._count_camera_valid(previous, context)
        cv_before_annotated = self._annotated_camera_valid(frame_annotations, [m["actor_id"] for m in previous])
        fallbacks = []
        no_candidate = Counter()
        avoid_stats = Counter()
        spawned_by_band, failures, rejected = Counter(), Counter(), Counter()
        staged, retained, final_new = [], [], []
        destroy_failed, rolled_back_early = [], []
        status = None

        funnels = {b["name"]: self.candidate_funnel(context, b["min"], b["max"]) for b in self.bands}
        preflight_empty = all(f["continuity"] == 0 for f in funnels.values())

        if preflight_empty:
            status = "skipped"
            fallbacks.append({"fallback": "keep_previous", "reason": "preflight_no_candidate_in_any_band"})
            for band in self.bands:
                no_candidate[funnels[band["name"]]["cause"]] += int(band["target"])

        log_start = len(self._pending_log)
        causes_start = Counter(self.no_candidate_causes)
        diagnostics = self.refresh_diagnostics

        if status is None:
            self.refresh_diagnostics = True
            self.managed_actors = []
            self.deficit_streaks = [0] * len(self.bands)
            self._refresh_avoid = {
                "blueprints": {m["blueprint_id"] for m in previous},
                "positions": [(m.get("slot"), self.object_distance(m, context)) for m in previous],
                "max_redraws": int(blueprint_redraws),
                "position_avoid_m": float(position_avoid_m),
                "stats": Counter(),
            }

            try:
                by_band, fail, _rb, rej = self._refresh_fill(tick, context)
                spawned_by_band.update(by_band)
                failures.update(fail)
                rejected.update(rej)

                if len(self.managed_actors) < required and relax_avoidance and (
                    self._refresh_avoid["positions"] or self._refresh_avoid["blueprints"]
                ):
                    fallbacks.append({
                        "fallback": "relaxed_avoidance",
                        "reason": f"staged {len(self.managed_actors)} < required {required}",
                    })
                    self._refresh_avoid["position_avoid_m"] = 0.0
                    self._refresh_avoid["blueprints"] = set()
                    by_band, fail, _rb, rej = self._refresh_fill(tick, context)
                    spawned_by_band.update(by_band)
                    failures.update(fail)
                    rejected.update(rej)

                staged = list(self.managed_actors)
            except BaseException:
                # Rollback: nothing of the staged configuration survives.
                self._refresh_avoid = None
                self.refresh_diagnostics = diagnostics
                try:
                    self._destroy_batch(list(self.managed_actors))
                finally:
                    self.managed_actors = previous
                    self.deficit_streaks = previous_streaks
                    del self._pending_log[log_start:]
                raise
            finally:
                if self._refresh_avoid is not None:
                    avoid_stats = self._refresh_avoid["stats"]
                self._refresh_avoid = None
                self.refresh_diagnostics = diagnostics

            # ---- select ----
            keepable = [m for m in previous if self._keep_reason(m, context) is None]
            keepable.sort(key=lambda m: (not self._camera_valid_geometric(m, context), m["spawn_index"]))

            if not staged:
                status = "failed"
                fallbacks.append({"fallback": "keep_previous", "reason": "no_replacement_spawned"})
            elif len(staged) >= required:
                final_new = staged
            elif not preserve_count:
                final_new = staged
            else:
                merge = []
                for managed in keepable:
                    if len(staged) + len(merge) >= required:
                        break
                    if self._coexist(managed, staged, context) is None:
                        merge.append(managed)

                merge_count = len(staged) + len(merge)
                keep_all_new = []

                if merge_count < min_accept:
                    # Alternative: every keepable previous vehicle + the
                    # staged ones that fit next to them.
                    for managed in staged:
                        if self._coexist(managed, keepable + keep_all_new, context) is None:
                            keep_all_new.append(managed)

                if merge_count >= min_accept or merge_count >= len(keepable) + len(keep_all_new):
                    final_new, retained = staged, merge
                    fallbacks.append({
                        "fallback": "retain_previous" if merge else "count_drop_accepted",
                        "reason": (
                            f"staged {len(staged)} < required {required}: kept {len(merge)} previous "
                            f"(min_accept {min_accept})"
                        ),
                    })
                else:
                    retained = list(keepable)
                    final_new = keep_all_new
                    fallbacks.append({
                        "fallback": "retain_all_previous",
                        "reason": (
                            f"staged {len(staged)} + coexisting previous {len(merge)} < min_accept {min_accept}: "
                            f"kept {len(retained)} previous, added {len(final_new)} new"
                        ),
                    })
                    if not final_new:
                        status = "failed"

            # ---- incremental swap (partial replacement, count kept) ----
            if (
                preserve_count and staged and keepable
                and (status == "failed" or len(retained) + len(final_new) < min_accept)
            ):
                # The staged vehicles were placed ignoring the previous ones:
                # roll them back, then replace previous vehicles one at a
                # time, each new one validated against everything that stays.
                destroy_failed += self._destroy_batch(staged)
                for managed in staged:
                    self._log_refresh_despawn(managed, context, tick, refresh_index, "refresh_rollback")
                rolled_back_early = list(staged)
                self.refresh_diagnostics = True

                try:
                    replaced, swap_new, by_band, fail, rej = self._incremental_swap(
                        tick, context, keepable, blueprint_redraws, position_avoid_m,
                    )
                except BaseException:
                    self._refresh_avoid = None
                    previous_ids = {m["actor_id"] for m in previous}
                    try:
                        self._destroy_batch([m for m in self.managed_actors if m["actor_id"] not in previous_ids])
                    finally:
                        self.managed_actors = previous
                        self.deficit_streaks = previous_streaks
                        self.refresh_diagnostics = diagnostics
                    raise
                finally:
                    self.refresh_diagnostics = diagnostics

                spawned_by_band.update(by_band)
                failures.update(fail)
                rejected.update(rej)
                staged = list(swap_new)

                if swap_new:
                    replaced_ids = {m["actor_id"] for m in replaced}
                    retained = [m for m in keepable if m["actor_id"] not in replaced_ids]
                    final_new = list(swap_new)
                    status = None
                    fallbacks.append({
                        "fallback": "incremental_swap",
                        "reason": f"replaced {len(replaced)} of {len(keepable)} previous vehicles one by one",
                    })
                else:
                    retained, final_new, status = [], [], "failed"
                    fallbacks.append({"fallback": "keep_previous", "reason": "incremental_swap_found_no_slot"})

            no_candidate = Counter(self.no_candidate_causes)
            no_candidate.subtract(causes_start)
            no_candidate = Counter({k: v for k, v in no_candidate.items() if v > 0})

            if not diagnostics:
                # Diagnostics were only switched on for this refresh.
                self.no_candidate_causes = causes_start

            # ---- gate ----
            if status is None:
                cv_after = self._count_camera_valid(retained + final_new, context)

                if cv_after < min(int(min_camera_valid), cv_before) or not final_new:
                    status = "failed"
                    fallbacks.append({
                        "fallback": "keep_previous",
                        "reason": f"camera_valid after {cv_after} < min({min_camera_valid}, before {cv_before})",
                    })

        if status in ("failed", "skipped"):
            # Previous configuration untouched; every staged actor rolled back.
            rollback = list(staged)
            retained, final_new, removed = list(previous), [], []
        else:
            final_ids = {m["actor_id"] for m in final_new}
            retained_ids = {m["actor_id"] for m in retained}
            rollback = [m for m in staged if m["actor_id"] not in final_ids]
            removed = [m for m in previous if m["actor_id"] not in retained_ids]

        destroy_failed += self._destroy_batch(removed + rollback)
        failed_ids = {m["actor_id"] for m in destroy_failed}
        kept_anyway = [m for m in removed if m["actor_id"] in failed_ids]
        removed = [m for m in removed if m["actor_id"] not in failed_ids]

        for managed in removed:
            self._log_refresh_despawn(managed, context, tick, refresh_index, "refresh")
        for managed in rollback:
            self._log_refresh_despawn(managed, context, tick, refresh_index, "refresh_rollback")

        if status in ("failed", "skipped"):
            self.managed_actors = previous
            self.deficit_streaks = previous_streaks
        else:
            retained = [m for m in previous if m["actor_id"] in {r["actor_id"] for r in retained + kept_anyway}]
            self.managed_actors = retained + list(final_new)
            self.deficit_streaks = [0] * len(self.bands)

            if retained:
                status = "partial"
            else:
                status = "success" if len(self.managed_actors) >= min_accept else "partial"

        for entry in self._pending_log[log_start:]:
            if entry.get("event") == "spawn":
                entry["refresh_index"] = refresh_index

        new = list(final_new)
        new_ids = {m["actor_id"] for m in new}
        cv_after = self._count_camera_valid(self.managed_actors, context)
        result = {
            "refresh_index": refresh_index,
            "tick": int(tick),
            "refresh_status": status,
            "requested_replacements": n_prev,
            "successful_replacements": min(len(removed), len(new)),
            "retained_vehicles": len(retained) if status not in ("failed", "skipped") else n_prev,
            "required_vehicles": required,
            "min_accept_vehicles": min_accept,
            "count_preserved": len(self.managed_actors) >= n_prev,
            "removed": len(removed),
            "spawned": len(new),
            "staged": len(staged),
            "rolled_back": len(rollback) + len(rolled_back_early),
            "destroy_failed": len(destroy_failed),
            "managed_before": n_prev,
            "managed_after": len(self.managed_actors),
            "camera_valid_before": cv_before,
            "camera_valid_before_annotated": cv_before_annotated,
            "camera_valid_after_estimated": cv_after,
            "min_camera_valid": int(min_camera_valid),
            "min_camera_valid_met": cv_after >= floor,
            "fallback_used": bool(fallbacks),
            "fallbacks": fallbacks,
            "no_candidate_by_cause": {k: int(v) for k, v in no_candidate.items()},
            "candidate_funnel": funnels,
            "removed_actor_ids": [int(m["actor_id"]) for m in removed],
            "spawned_actor_ids": [int(m["actor_id"]) for m in new],
            "retained_actor_ids": [int(m["actor_id"]) for m in self.managed_actors if m["actor_id"] not in new_ids],
            "rolled_back_actor_ids": [int(m["actor_id"]) for m in rolled_back_early + rollback],
            "removed_blueprints": [m["blueprint_id"] for m in removed],
            "spawned_blueprints": [m["blueprint_id"] for m in new],
            "spawned_by_band": {k: int(v) for k, v in spawned_by_band.items()},
            "failures_by_band": {k: int(v) for k, v in failures.items()},
            "rejected": {k: int(v) for k, v in rejected.items()},
            "avoidance": {
                **{k: int(v) for k, v in avoid_stats.items()},
                "repeated_blueprints": int(sum(
                    1 for m in new if m["blueprint_id"] in {p["blueprint_id"] for p in previous}
                )),
            },
            "spawn_positions": {
                int(m["actor_id"]): (float(m["transform"].location.x), float(m["transform"].location.y))
                for m in new
            },
        }

        self.refresh_count += 1
        self.refresh_history.append({
            k: result[k] for k in (
                "refresh_index", "tick", "refresh_status", "requested_replacements",
                "successful_replacements", "retained_vehicles", "removed", "spawned", "rolled_back",
                "managed_before", "managed_after", "camera_valid_before", "camera_valid_after_estimated",
                "fallback_used", "no_candidate_by_cause", "spawned_by_band", "failures_by_band", "avoidance",
            )
        })

        print(
            f"[DetectionFarRefresh] #{refresh_index} tick={tick} status={status} "
            f"managed {n_prev}->{len(self.managed_actors)} removed={len(removed)} "
            f"spawned={len(new)} retained={result['retained_vehicles']} rolled_back={result['rolled_back']} "
            f"camera_valid {cv_before}->{cv_after} no_candidate={dict(no_candidate)} "
            f"fallbacks={[f['fallback'] for f in fallbacks]}"
        )

        return result
