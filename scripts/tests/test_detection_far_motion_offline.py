"""
test_detection_far_motion_offline.py

Offline (no CARLA server) tests for --background-policy detection_far
--detection-far-motion (src/simulation/detection_far_motion.py,
cfg.DETECTION_FAR_MOTION). Reuses the synthetic 3+3-lane highway fakes of
test_detection_far_offline.py and adds Waypoint.next() / Map.get_waypoint().

The driver mirrors collect_dataset.py's tick order exactly:

    control -> step_motion (batched ApplyTransform) -> world.tick (ego moves)
    -> record tick: world_state + annotation -> every 4 ticks: update()

   1. vehicles actually move every tick (never stop)
   2. ego-relative distance stays inside the maintain range
   3. per-band camera-valid counts are maintained (40-55 / 55-70 / 70-90)
   4. lane center kept, yaw == lane yaw, bounded per-tick yaw change
      (+ curved-lane helper test)
   5. no OBB overlap between managed vehicles / with the ego, every tick
   6. existing policies untouched (cfg, static manager, CLI / wiring)
   7. motion and refill keep working through --skip-initial-frames
   8. world_state + annotation describe the pose of the same tick; replay
      of the recorded transforms reproduces the trajectory
   9. static detection_far vs motion: explicit behavior differences

Run:
    python -m unittest scripts.tests.test_detection_far_motion_offline -v
"""

import math
import shutil
import sys
import tempfile
import types
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import carla  # noqa: E402

from CFG.config import cfg  # noqa: E402
from scripts.tests import test_detection_far_offline as base  # noqa: E402
from src.data.world_state import WorldStateReader, WorldStateRecorder  # noqa: E402
from src.simulation import detection_far_motion as dfm  # noqa: E402
from src.simulation import detection_far_spawn as dfs  # noqa: E402
from src.simulation import detection_spawn as ds  # noqa: E402


DT = cfg.SIMULATION.FIXED_DELTA_SECONDS
STRIDE = cfg.RECORDING.STRIDE_TICKS
EGO_SPEED = 30.0 / 3.6
LANE_CENTERS = {lane: y for lane, (y, _yaw, kind) in base.LANES.items() if kind == "Driving"}
LANE_YAW = {lane: yaw for lane, (_y, yaw, kind) in base.LANES.items() if kind == "Driving"}


# ------------------------------------------------------------------
# Fakes: waypoints that can move along their lane
# ------------------------------------------------------------------

class MovingWaypoint(base.FakeWaypoint):
    """FakeWaypoint + next(): +x for yaw 0 lanes, -x for yaw 180 lanes; LANE_END[lane] ends a lane at that x."""

    LANE_END = {}

    def _get(self, lane_id):
        return MovingWaypoint(self.x, lane_id) if lane_id in base.LANES else None

    def next(self, distance):
        sign = 1.0 if LANE_YAW.get(self.lane_id, 0.0) == 0.0 else -1.0
        x = self.x + sign * float(distance)
        end = self.LANE_END.get(self.lane_id)
        if end is not None and x > end:
            return []
        return [MovingWaypoint(x, self.lane_id)]


class FakeMap:
    name = "Town12"

    def get_waypoint(self, location, project_to_road=True, lane_type=None):
        lane = min(LANE_CENTERS, key=lambda lane_id: abs(LANE_CENTERS[lane_id] - location.y))
        return MovingWaypoint(location.x, lane)

    def get_crosswalks(self):
        return []


class MotionWorld(base.FakeWorld):
    def get_map(self):
        return FakeMap()


def motion_cfg(**overrides):
    local = deepcopy(cfg)
    local.DETECTION_FAR_MOTION.ENABLED = True
    for key, value in overrides.items():
        local.DETECTION_FAR_MOTION[key] = value
    return local


class MotionManager(dfm.DetectionFarMotionManager):
    def __init__(self, local_cfg=None, seed=None, lane_end=None):
        local_cfg = deepcopy(local_cfg or motion_cfg())
        if seed is not None:
            local_cfg.SPAWN.SEED = seed
        MovingWaypoint.LANE_END = dict(lane_end or {})
        self.all_log = []
        world = MotionWorld()
        route = [(MovingWaypoint(x, base.EGO_LANE), None) for x in range(base.ROUTE_LENGTH * 2)]
        super().__init__(world, base.FakeClient(world), base.FakeEgo(), route, local_cfg,
                         route_key="Town12/5", ego_cruise_speed_kmh=30.0)

    def _flush_pending_log(self):
        self.all_log.extend(self._pending_log)
        self._pending_log = []


class StaticManager(base.LoggingFarManager):
    pass


def ego_xyz(manager):
    loc = manager.ego.get_transform().location
    return np.array([loc.x, loc.y, loc.z])


def run_motion(manager, ticks, ego_speed=lambda tick: EGO_SPEED, skip_ticks=0,
               on_tick=None, on_record=None, on_update=None, static=False):
    """collect_dataset.py loop order; static=True drives the unchanged static manager (no step_motion)."""

    annotations = None
    snapshots = []
    update_ticks = manager.det.UPDATE_INTERVAL_TICKS
    saved = 0

    for tick in range(ticks):
        speed = ego_speed(tick)
        route_index = int(manager.ego.transform.location.x)

        if not static:
            manager.step_motion(tick, route_index)

        # world.tick(): the ego advances, kinematic poses take effect.
        manager.ego.transform.location.x += speed * DT
        manager.ego.speed = speed

        if on_tick is not None:
            on_tick(manager, tick)

        if tick % STRIDE == 0:
            annotations = base.fake_annotations(manager)
            if tick >= skip_ticks and on_record is not None:
                on_record(manager, saved, tick, annotations)
                saved += 1

        if tick % update_ticks == 0:
            snapshot = manager.update(
                tick, int(manager.ego.transform.location.x),
                visible_valid_count=len(annotations["objects"]),
                next_frame_index=saved, frame_annotations=annotations,
            )
            snapshot["in_skip"] = tick < skip_ticks
            snapshots.append(snapshot)
            if on_update is not None:
                on_update(manager, snapshot)

    manager._flush_pending_log()

    return snapshots


# ------------------------------------------------------------------
# Pure helpers
# ------------------------------------------------------------------

class HelperTest(unittest.TestCase):

    def test_reference_speed_filter_never_drops_to_zero(self):
        cruise, v = EGO_SPEED, EGO_SPEED
        history = []
        for _ in range(400):                      # ego stopped for 20 s
            v = dfm.update_reference_speed(v, 0.0, cruise, DT, 2.0, 1.5, 0.5, 1.1)
            history.append(v)
        self.assertAlmostEqual(min(history), 0.5 * cruise, places=3)
        steps = np.abs(np.diff([EGO_SPEED] + history))
        self.assertLessEqual(steps.max(), 1.5 * DT + 1e-9)       # rate limited
        # Measured spikes above cruise are clamped too.
        self.assertLessEqual(dfm.update_reference_speed(cruise, 100.0, cruise, DT, 0.01, 1e9, 0.5, 1.1), 1.1 * cruise + 1e-9)

    def test_desired_speed_and_limits(self):
        self.assertAlmostEqual(dfm.desired_vehicle_speed(8.0, 1.0, 60.0, 60.0, 0.15, 1.5), 8.0)
        self.assertAlmostEqual(dfm.desired_vehicle_speed(8.0, 1.0, 90.0, 60.0, 0.15, 1.5), 6.5)   # too far -> slower, clamped
        self.assertAlmostEqual(dfm.desired_vehicle_speed(8.0, 1.0, 50.0, 60.0, 0.15, 1.5), 9.5)
        self.assertAlmostEqual(dfm.limit_speed(0.0, 8.0, DT, 1.0, 1.0, 20.0), 8.0 - DT)
        self.assertAlmostEqual(dfm.limit_speed(0.0, 1.0, DT, 100.0, 1.4, 20.0), 1.4)   # never below v_min

    def test_follow_constraint(self):
        lead = {"direction": "same", "signed_lateral": 0.0, "route_s": 100.0, "half_length": 2.0, "speed": 5.0}
        rear = {"direction": "same", "signed_lateral": 0.2, "route_s": 84.0, "half_length": 2.0, "speed": 9.0}
        other_lane = {"direction": "same", "signed_lateral": 3.5, "route_s": 90.0, "half_length": 2.0, "speed": 9.0}
        n = dfm.apply_follow_constraints([rear, other_lane, lead], 1.5, 12.0, 2.0, 1.4)
        self.assertEqual(n, 1)
        self.assertAlmostEqual(rear["speed"], max(5.0 + (12.0 - 12.0) / 2.0, 1.4))
        self.assertEqual(other_lane["speed"], 9.0)
        # Gap already too short: rear limited to min(lead, v_min), never 0.
        rear["route_s"], rear["speed"] = 92.0, 9.0
        dfm.apply_follow_constraints([rear, lead], 1.5, 12.0, 2.0, 1.4)
        self.assertAlmostEqual(rear["speed"], 1.4)

    def test_lane_advance_and_end(self):
        MovingWaypoint.LANE_END = {-1: 50.0}
        try:
            wp, rest = dfm.advance_along_lane(MovingWaypoint(10.0, -2), 7.3, 2.0, lambda c: c[0])
            self.assertAlmostEqual(wp.x, 17.3)
            self.assertEqual(rest, 0.0)
            wp, rest = dfm.advance_along_lane(MovingWaypoint(45.0, -1), 10.0, 2.0, lambda c: c[0])
            self.assertAlmostEqual(wp.x, 49.0)                       # 45 -> 47 -> 49, next 2 m step ends
            self.assertAlmostEqual(rest, 6.0)
            self.assertFalse(dfm.lane_continues(MovingWaypoint(45.0, -1), 10.0, 2.0, lambda c: c[0]))
            self.assertTrue(dfm.lane_continues(MovingWaypoint(45.0, -2), 60.0, 2.0, lambda c: c[0]))
        finally:
            MovingWaypoint.LANE_END = {}

    def test_successor_choice_keeps_lateral(self):
        a = types.SimpleNamespace(transform=carla.Transform(carla.Location(0, 3.5, 0), carla.Rotation(yaw=0.0)))
        b = types.SimpleNamespace(transform=carla.Transform(carla.Location(0, 9.0, 0), carla.Rotation(yaw=20.0)))
        pick = dfm.choose_successor([b, a], 3.5, lambda w: w.transform.location.y, 0.0)
        self.assertIs(pick, a)

    def test_pose_guard(self):
        self.assertIsNone(dfm.pose_guard((0, 0), (0.42, 0), 0.0, 0.5, 0.42, 0.5, 10.0))
        self.assertEqual(dfm.pose_guard((0, 0), (5.0, 0), 0.0, 0.0, 0.42, 0.5, 10.0), "jump")
        self.assertEqual(dfm.pose_guard((0, 0), (0.42, 0), 0.0, 30.0, 0.42, 0.5, 10.0), "rotation")
        self.assertIsNone(dfm.pose_guard((0, 0), (0.42, 0), 179.0, -179.0, 0.42, 0.5, 10.0))   # wrap

    def test_curved_lane_yaw_is_smooth(self):
        """Waypoint motion on a circular lane: center kept exactly, yaw changes ~ step / R per tick."""

        radius = 120.0

        class ArcWaypoint:
            def __init__(self, s):
                self.s = s
                angle = s / radius
                self.transform = carla.Transform(
                    carla.Location(radius * math.sin(angle), radius * (1.0 - math.cos(angle)), 0.0),
                    carla.Rotation(yaw=math.degrees(angle)),
                )

            def next(self, distance):
                return [ArcWaypoint(self.s + distance)]

        wp, prev_yaw, step = ArcWaypoint(0.0), 0.0, EGO_SPEED * DT
        for _ in range(600):
            wp, rest = dfm.advance_along_lane(wp, step, 2.0, lambda c: c[0])
            loc = wp.transform.location
            self.assertAlmostEqual(math.hypot(loc.x, loc.y - radius), radius, places=6)   # on the lane center
            delta = abs(dfm.signed_yaw_difference_deg(wp.transform.rotation.yaw, prev_yaw))
            self.assertAlmostEqual(delta, math.degrees(step / radius), delta=1e-4)
            self.assertIsNone(dfm.pose_guard((0, 0), (step, 0), prev_yaw, wp.transform.rotation.yaw, step, 0.5, 10.0))
            prev_yaw = wp.transform.rotation.yaw


# ------------------------------------------------------------------
# 1-5, 7. Motion manager on the synthetic highway
# ------------------------------------------------------------------

class MotionBehaviorTest(unittest.TestCase):
    TICKS = 1200          # 60 s simulated, 300 updates

    @classmethod
    def setUpClass(cls):
        cls.manager = MotionManager()
        cls.manager.initial_fill(0)
        cls.tracks = {}            # actor_id -> list of (tick, x, y, z, yaw, distance, speed)
        cls.obb_violations = []
        cls.ego_violations = []
        cls.min_distance_after_update = []

        def on_tick(manager, tick):
            ego = ego_xyz(manager)
            ego_obb = manager._obb_from_bbox(ego[0], ego[1], 0.0, manager.ego.bounding_box)
            for m in manager.managed_actors:
                actor_tf = manager.world.actors[m["actor_id"]].transform
                cls.tracks.setdefault(m["actor_id"], []).append((
                    tick, actor_tf.location.x, actor_tf.location.y, actor_tf.location.z, actor_tf.rotation.yaw,
                    float(np.linalg.norm(m["center_world"] - ego)), m["motion"]["speed"], m["direction"],
                ))
                if ds.obb_overlap_2d(m["obb"], ego_obb, 0.0):
                    cls.ego_violations.append((tick, m["actor_id"]))
            for i, a in enumerate(manager.managed_actors):
                for b in manager.managed_actors[i + 1:]:
                    if ds.obb_overlap_2d(a["obb"], b["obb"], 0.0):
                        cls.obb_violations.append((tick, a["actor_id"], b["actor_id"]))

        def on_update(manager, snapshot):
            ego = ego_xyz(manager)
            for m in manager.managed_actors:
                cls.min_distance_after_update.append(float(np.linalg.norm(m["center_world"] - ego)))

        cls.snapshots = run_motion(cls.manager, cls.TICKS, on_tick=on_tick, on_update=on_update)
        cls.spawns = [e for e in cls.manager.all_log if e["event"] == "spawn"]
        cls.despawns = [e for e in cls.manager.all_log if e["event"] == "despawn"]

    # 1
    def test_vehicles_move_every_tick(self):
        self.assertTrue(self.tracks)
        v_min = cfg.DETECTION_FAR_MOTION.MIN_SPEED_KMH / 3.6
        for track in self.tracks.values():
            for a, b in zip(track, track[1:]):
                if b[0] != a[0] + 1:
                    continue
                step = math.hypot(b[1] - a[1], b[2] - a[2])
                self.assertGreaterEqual(step, v_min * DT - 1e-9)        # never stops
                self.assertAlmostEqual(step, b[6] * DT, delta=1e-4)       # moved exactly speed * dt
        speeds = [row[6] for track in self.tracks.values() for row in track]
        self.assertGreaterEqual(min(speeds), v_min - 1e-9)
        # Speeds close to the ego (cruise 30 km/h).
        self.assertLess(abs(np.median(speeds) - EGO_SPEED), 1.0)
        self.assertTrue(all(not a.physics for a in self.manager.world.actors.values()))

    # 2
    def test_relative_distance_maintained(self):
        lo, hi = cfg.DETECTION_FAR_MOTION.MAINTAIN_MIN_M, cfg.DETECTION_FAR_MOTION.MAINTAIN_MAX_M
        self.assertGreaterEqual(min(self.min_distance_after_update), lo)
        self.assertLessEqual(max(self.min_distance_after_update), hi)
        # Long-lived vehicles stay in 40-90 m most of the time (distance hold).
        distances = [row[5] for track in self.tracks.values() for row in track]
        inside = np.mean([(40.0 - 2.0) <= d <= (90.0 + 2.0) for d in distances])
        self.assertGreater(inside, 0.95)
        lifetimes = [len(t) for t in self.tracks.values()]
        self.assertGreater(max(lifetimes), self.TICKS // 2)
        # Relative drift per vehicle is slow: |d(distance)/dt| <= max correction + ratio spread + margin.
        for track in self.tracks.values():
            for a, b in zip(track, track[1:]):
                if b[0] == a[0] + 1:
                    self.assertLess(abs(b[5] - a[5]) / DT, cfg.DETECTION_FAR_MOTION.MAX_CORRECTION_MPS + 1.0)

    # 3
    def test_band_counts_maintained(self):
        # The synthetic road has 3 same-direction lanes: with the 25 m
        # same-lane gap and the 0.3 occlusion limit (same-lane vehicles hide
        # each other) ~5 band vehicles is the geometric capacity, below the
        # 3 / 3 / 4 targets (the static policy reaches ~4.2 on the same road
        # with both directions). Checked: every band stays populated, the
        # total is held over time, and every refill shortfall is a capacity
        # rejection, not a motion failure.
        settled = self.snapshots[20:]
        totals = [sum(s["bands"][b]["camera_valid"] for b in ("40_55", "55_70", "70_90")) for s in settled]
        self.assertGreaterEqual(np.mean(totals), 4.5)
        self.assertGreaterEqual(min(totals), 3)
        self.assertLess(np.mean(totals[-50:]) + 0.5, np.mean(totals[:50]) + 1.5)    # no decay over time
        self.assertTrue(set(self.manager.rejected_spawn_counts) <= {"same_lane_gap", "occlusion", "no_candidate"})
        for band in dfs.parse_bands(cfg.DETECTION_FAR.DISTANCE_BANDS, 40.0, 90.0):
            valid = [s["bands"][band["name"]]["camera_valid"] for s in settled]
            self.assertGreaterEqual(np.mean(valid), 0.75, band["name"])
            self.assertLessEqual(np.mean(valid), band["target"] + 1e-9, band["name"])
            self.assertLessEqual(max(s["bands"][band["name"]]["managed"] for s in settled),
                                 cfg.DETECTION_FAR.MAX_MANAGED_PER_BAND)
        self.assertLessEqual(max(s["managed"] for s in self.snapshots), self.manager.det.MAX_MANAGED_OBJECTS)
        self.assertLessEqual(max(s["spawned"] for s in self.snapshots), self.manager.det.MAX_NEW_PER_UPDATE)

    def test_spawn_rules_preserved(self):
        self.assertTrue(self.spawns)
        for entry in self.spawns:
            self.assertGreaterEqual(entry["distance_m"], 40.0)
            self.assertLessEqual(entry["distance_m"], 90.0)
            self.assertEqual(entry["category"], "vehicle")
            self.assertEqual(entry["direction"], "same")                 # opposite lanes excluded
            self.assertEqual(entry["lateral_offset"], 0.0)
            self.assertIn("motion", entry)
        ids = set(self.manager.world.spawn_requests)
        self.assertFalse(ids & {"vehicle.mitsubishi.fusorosa", "vehicle.yamaha.yzf", "vehicle.bh.crossbike"})

    # 4
    def test_lane_center_and_yaw(self):
        same_lanes = {round(y, 6) for lane, y in LANE_CENTERS.items() if LANE_YAW[lane] == 0.0}
        for track in self.tracks.values():
            ys = {round(row[2], 6) for row in track}
            self.assertEqual(len(ys), 1)                                 # never leaves its lane
            self.assertTrue(ys <= same_lanes)
            for row in track:
                self.assertEqual(row[4], 0.0)                            # yaw == lane yaw
        self.assertLessEqual(self.manager.max_yaw_step_seen, cfg.DETECTION_FAR_MOTION.MAX_YAW_STEP_DEG)
        self.assertEqual(self.manager.motion_counts.get("guard_jump", 0), 0)
        self.assertEqual(self.manager.motion_counts.get("guard_rotation", 0), 0)

    # 5
    def test_no_obb_collisions(self):
        self.assertEqual(self.obb_violations, [])
        self.assertEqual(self.ego_violations, [])

    def test_despawn_reasons(self):
        reasons = Counter(e["reason"] for e in self.despawns)
        self.assertTrue(set(reasons) <= set(dfm.MOTION_DESPAWN_REASONS), reasons)
        for entry in self.despawns:
            if entry["reason"] == "maintain_near":
                self.assertLess(entry["distance_m"], 30.0)
            if entry["reason"] == "maintain_far":
                self.assertGreater(entry["distance_m"], 110.0)
            if entry["reason"] == "out_of_camera":
                self.assertFalse(entry["visible_in_camera"])

    def test_persistent_not_respawned(self):
        # Far fewer spawns than updates x managed (no per-frame recreation).
        self.assertLess(len(self.spawns), 0.2 * len(self.snapshots) * 10)

    def test_snapshot_and_summary(self):
        motion = self.snapshots[-1]["motion"]
        self.assertGreater(motion["moving"], 0)
        self.assertGreater(motion["speed_min_mps"], 0.0)
        summary = self.manager.collect_statistics()
        self.assertEqual(summary["collection_mode"], "detection_far")
        self.assertEqual(summary["background_policy_variant"], "detection_far_motion")
        self.assertFalse(summary["far_config"]["INCLUDE_OPPOSITE_DIRECTION"])
        self.assertEqual(summary["far_config"]["REFILL_MODE"], "direct")


class SpeedDisturbanceTest(unittest.TestCase):

    def test_ego_stop_does_not_stop_vehicles(self):
        """Ego cruises, stops for 8 s, accelerates again: vehicles slow smoothly, never stop, band refilled."""

        manager = MotionManager()
        manager.initial_fill(0)
        ego_profile = lambda tick: 0.0 if 300 <= tick < 460 else EGO_SPEED   # noqa: E731
        speeds = {}

        def on_tick(m, tick):
            for managed in m.managed_actors:
                speeds.setdefault(managed["actor_id"], []).append((tick, managed["motion"]["speed"]))

        snapshots = run_motion(manager, 900, ego_speed=ego_profile, on_tick=on_tick)
        v_min = cfg.DETECTION_FAR_MOTION.MIN_SPEED_KMH / 3.6
        for track in speeds.values():
            values = [v for _t, v in track]
            self.assertGreaterEqual(min(values), v_min - 1e-9)
            for (t0, a), (t1, b) in zip(track, track[1:]):
                if t1 == t0 + 1:
                    # accel limit (follow constraint may brake harder, but never to 0)
                    self.assertLess(b - a, cfg.DETECTION_FAR_MOTION.MAX_ACCEL_MPS2 * DT + 1e-9)
        reference = [s["motion"]["reference_speed_mps"] for s in snapshots]
        self.assertGreaterEqual(min(reference), 0.5 * EGO_SPEED - 1e-6)
        # Bands repopulated after the ego resumed.
        tail = snapshots[-40:]
        self.assertGreaterEqual(np.mean([sum(s["bands"][b]["camera_valid"] for b in ("40_55", "55_70", "70_90")) for s in tail]), 4.0)


class LaneEndTest(unittest.TestCase):

    def test_lane_end_removes_without_teleport(self):
        # Right lane (-3) ends at x = 260: no new spawn there close to the end, vehicles removed before it.
        manager = MotionManager(lane_end={-3: 260.0})
        manager.initial_fill(0)
        last_x = {}

        def on_tick(m, tick):
            for managed in m.managed_actors:
                x = m.world.actors[managed["actor_id"]].transform.location.x
                if managed["actor_id"] in last_x:
                    self.assertLess(abs(x - last_x[managed["actor_id"]]), 1.0)     # no jump
                last_x[managed["actor_id"]] = x

        run_motion(manager, 800, on_tick=on_tick)
        lane3 = [e for e in manager.all_log if e["event"] == "spawn" and abs(e["location"][1] - LANE_CENTERS[-3]) < 0.1]
        for entry in lane3:
            self.assertLess(entry["location"][0], 260.0 - cfg.DETECTION_FAR_MOTION.LANE_CONTINUITY_CHECK_M + 1e-6)
        for managed in manager.managed_actors:
            if abs(managed["transform"].location.y - LANE_CENTERS[-3]) < 0.1:
                self.assertLess(managed["transform"].location.x, 260.0)
        self.assertGreater(manager.motion_counts["candidate_lane_discontinuous"], 0)


# ------------------------------------------------------------------
# 7. Skip-initial-frames: motion and policy run through the skip
# ------------------------------------------------------------------

class SkipTest(unittest.TestCase):

    def test_motion_and_refill_during_skip(self):
        skip_samples = 100
        skip_ticks = skip_samples * STRIDE
        manager = MotionManager()
        manager.initial_fill(0)
        saved = []
        positions_at_skip_end = {}

        def on_tick(m, tick):
            if tick == skip_ticks - 1:
                for managed in m.managed_actors:
                    positions_at_skip_end[managed["actor_id"]] = managed["transform"].location.x

        snapshots = run_motion(
            manager, skip_ticks + 150 * STRIDE, skip_ticks=skip_ticks, on_tick=on_tick,
            on_record=lambda m, frame, tick, ann: saved.append((frame, tick)),
        )
        in_skip = [s for s in snapshots if s["in_skip"]]
        self.assertEqual(len(in_skip), skip_ticks // manager.det.UPDATE_INTERVAL_TICKS)
        # Policy active inside the skip: updates, spawns/despawns, moving vehicles.
        self.assertTrue(any(s["motion"]["moving"] > 0 for s in in_skip))
        self.assertGreater(manager.motion_ticks, skip_ticks)
        spawn_ticks = [e["spawn_tick"] for e in manager.all_log if e["event"] == "spawn"]
        # Vehicles travelled during the skip (initial-fill vehicles at x <= 95 are far ahead now).
        self.assertTrue(positions_at_skip_end)
        self.assertGreater(max(positions_at_skip_end.values()), skip_ticks * DT * EGO_SPEED * 0.8)
        # Saving starts after the skip with frame 0 and keeps the 10 Hz phase.
        self.assertEqual(saved[0], (0, skip_ticks))
        self.assertEqual(len(saved), 150)
        self.assertTrue(all(t % STRIDE == 0 for _f, t in saved))
        self.assertTrue(spawn_ticks)
        # Bands populated at the first saved frame.
        first_saved = next(s for s in snapshots if not s["in_skip"])
        self.assertGreaterEqual(sum(first_saved["bands"][b]["camera_valid"] for b in ("40_55", "55_70", "70_90")), 4)


# ------------------------------------------------------------------
# 8. World state / annotation synchronization and replay
# ------------------------------------------------------------------

class FakeSnapshotActor(base.FakeSnapshotActor):
    pass


class SyncReplayTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_world_state_annotation_and_replay_sync(self):
        manager = MotionManager()
        manager.initial_fill(0)
        recorder = WorldStateRecorder(self.tmp)
        manager.set_logical_id_resolver(recorder.logical_id_for)
        expected = []

        def on_record(m, frame, tick, annotations):
            snapshot = base.FakeSnapshot(m.world, m.ego)
            state = recorder.record_frame(frame, tick, tick * DT, snapshot, m.ego, m.managed_actors)
            ego = ego_xyz(m)
            poses = {}
            for managed in m.managed_actors:
                actor_tf = m.world.actors[managed["actor_id"]].transform     # what the sensors render
                logical = recorder.logical_id_for(managed["actor_id"])
                poses[logical] = (actor_tf.location.x, actor_tf.location.y, actor_tf.location.z, actor_tf.rotation.yaw)
                record = state["actors"][str(logical)]
                # world_state pose == rendered pose == manager bookkeeping (same tick).
                self.assertAlmostEqual(record["transform"]["x"], actor_tf.location.x, places=9)
                self.assertAlmostEqual(managed["transform"].location.x, actor_tf.location.x, places=9)
                # Annotation distance of this frame uses this pose.
                obj = next((o for o in annotations["objects"] + annotations["rejected_objects"]
                            if o["actor_id"] == managed["actor_id"]), None)
                if obj is not None:
                    self.assertAlmostEqual(obj["distance_m"], float(np.linalg.norm(managed["center_world"] - ego)), places=9)
                # Recorded velocity == commanded kinematic velocity (not CARLA's zero).
                vx = record["velocity"]["x"]
                self.assertAlmostEqual(vx, managed["kinematic_velocity"][0], places=9)
                if managed["spawn_tick"] < tick - STRIDE:
                    self.assertAlmostEqual(vx, managed["motion"]["speed"], delta=1e-3)
            expected.append(poses)

        run_motion(manager, 400, on_record=on_record)
        recorder.finalize()

        reader = WorldStateReader(self.tmp)
        self.assertEqual(len(reader), len(expected))
        moved = 0
        for frame, poses in enumerate(expected):
            state = reader.load_frame(frame)
            self.assertEqual({int(k) for k in state["actors"]}, set(poses))
            for logical, (x, y, z, yaw) in poses.items():
                record = state["actors"][str(logical)]["transform"]
                # Replay applies exactly these transforms -> identical motion.
                self.assertEqual((record["x"], record["y"], record["z"], record["yaw"]), (x, y, z, yaw))
                if frame and logical in expected[frame - 1]:
                    moved += int(x != expected[frame - 1][logical][0])
        self.assertGreater(moved, 100)

    def test_annotation_velocity_override(self):
        from src.data.annotation import AnnotationWriter

        writer = AnnotationWriter(self.tmp, cfg)
        self.assertIsNone(writer.velocity_override)
        ego = base.FakeEgo()
        ego.speed = EGO_SPEED
        bp = base.BLUEPRINTS[1]
        actor = base.FakeActor(77, bp, carla.Transform(carla.Location(60.0, base.EGO_Y, 0.0), carla.Rotation(yaw=0.0)))
        actor.get_velocity = lambda: carla.Vector3D(0.0, 0.0, 0.0)       # CARLA: physics OFF -> 0
        actor.semantic_tags = []
        actor.get_light_state = lambda: carla.VehicleLightState.NONE if hasattr(carla, "VehicleLightState") else 0

        try:
            plain = writer._make_annotation(actor, "vehicle", None, ego)
        except Exception as exc:                                          # stub without light-state helpers
            self.skipTest(f"annotation stub incomplete: {exc}")
        self.assertAlmostEqual(plain["relative_velocity_ego_mps"][0], -EGO_SPEED, places=6)

        writer.velocity_override = lambda actor_id: carla.Vector3D(EGO_SPEED, 0.0, 0.0) if actor_id == 77 else None
        moving = writer._make_annotation(actor, "vehicle", None, ego)
        self.assertAlmostEqual(moving["relative_velocity_ego_mps"][0], 0.0, places=6)
        self.assertEqual(moving["bbox_3d"], plain["bbox_3d"])

    def test_world_state_unchanged_without_kinematic_key(self):
        manager = base.LoggingFarManager()
        manager.initial_fill(0)
        recorder = WorldStateRecorder(self.tmp)
        state = recorder.record_frame(0, 0, 0.0, base.FakeSnapshot(manager.world, manager.ego), manager.ego, manager.managed_actors)
        for record in state["actors"].values():
            self.assertEqual(record["velocity"], {"x": 0.0, "y": 0.0, "z": 0.0})
        self.assertFalse(any("kinematic_velocity" in m for m in manager.managed_actors))


# ------------------------------------------------------------------
# 6, 9. Isolation from existing policies; static vs motion
# ------------------------------------------------------------------

class IsolationTest(unittest.TestCase):

    def test_cfg_untouched(self):
        before_det = deepcopy(dict(cfg.DETECTION))
        before_far = deepcopy(dict(cfg.DETECTION_FAR))
        MotionManager()
        self.assertEqual(dict(cfg.DETECTION), before_det)
        self.assertEqual(dict(cfg.DETECTION_FAR), before_far)
        self.assertFalse(cfg.DETECTION_FAR_MOTION.ENABLED)               # opt-in default
        self.assertTrue(cfg.DETECTION_FAR.INCLUDE_OPPOSITE_DIRECTION)   # static default kept
        self.assertEqual(cfg.DETECTION_FAR.REFILL_MODE, "entry")
        self.assertNotIn("MOTION", cfg.DETECTION_FAR)                    # static summary keys unchanged

    def test_static_manager_has_no_motion(self):
        self.assertFalse(hasattr(dfs.DetectionFarSpawnManager, "step_motion"))
        manager = StaticManager()
        manager.initial_fill(0)
        self.assertFalse(any("motion" in m or "kinematic_velocity" in m for m in manager.managed_actors))

    def test_static_module_unmodified_api(self):
        # detection_far_spawn.py keeps its own despawn / update; motion overrides live in the subclass only.
        self.assertIsNot(dfm.DetectionFarMotionManager.despawn_stale_objects, dfs.DetectionFarSpawnManager.despawn_stale_objects)
        self.assertIs(dfs.DetectionFarSpawnManager.despawn_stale_objects, dfs.DetectionFarSpawnManager.__dict__["despawn_stale_objects"])

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            MotionManager(motion_cfg(MAINTAIN_MIN_M=45.0))
        with self.assertRaises(ValueError):
            MotionManager(motion_cfg(MAINTAIN_MAX_M=80.0))
        with self.assertRaises(ValueError):
            MotionManager(motion_cfg(MIN_SPEED_KMH=0.0))

    def test_determinism(self):
        def signature(seed):
            manager = MotionManager(seed=seed)
            manager.initial_fill(0)
            run_motion(manager, 200)
            return [(m["blueprint_id"], round(m["transform"].location.x, 6), round(m["transform"].location.y, 6))
                    for m in manager.managed_actors]

        self.assertEqual(signature(3), signature(3))
        self.assertNotEqual(signature(3), signature(4))


class PipelineWiringTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.source = (PROJECT_ROOT / "scripts" / "collect_dataset.py").read_text(encoding="utf-8").replace("\r\n", "\n")

    def test_existing_wiring_unchanged(self):
        self.assertIn('choices=["canonical", "dynamic", "detection", DETECTION_FAR_POLICY]', self.source)
        self.assertIn('DETECTION_POLICIES = ("detection", DETECTION_FAR_POLICY)', self.source)
        self.assertIn("recorded_collection_mode(reader.geometry_root) in DETECTION_POLICIES", self.source)

    def test_flag_gated(self):
        self.assertIn('"--detection-far-motion"', self.source)
        self.assertIn("background_policy == DETECTION_FAR_POLICY\n            and bool(cfg.DETECTION_FAR_MOTION.ENABLED)", self.source)
        self.assertIn("--detection-far-motion requires --background-policy detection_far.", self.source)
        self.assertIn("annotation_writer.velocity_override = spawn_manager.kinematic_velocity_of", self.source)

    def test_step_motion_before_world_tick_every_tick(self):
        loop = self.source[self.source.index("for simulation_tick_idx in range("):]
        step = loop.index("spawn_manager.step_motion(")
        tick = loop.index("carla_frame = (\n                world.tick()")
        record = loop.index("if record_tick:")
        self.assertLess(step, tick)                  # lands with this tick's capture
        self.assertLess(step, record)                # not gated on recording / skip
        guard = loop.rindex("if detection_far_motion:", 0, step)
        self.assertNotIn("in_skip", loop[guard:step])

    def test_resume_guard(self):
        namespace = {"os": __import__("os"), "json": __import__("json"), "DETECTION_FAR_POLICY": "detection_far",
                     "geometry_dir": lambda route: str(Path(route) / "geometry")}
        start = self.source.index('DETECTION_FAR_MOTION_KEY = "detection_far_motion"')
        end = self.source.index("def update_sequence_conditions")
        exec(self.source[start:end], namespace)
        check = namespace["check_detection_far_motion_compat"]
        tmp = Path(tempfile.mkdtemp())
        try:
            check(tmp, True)                                       # nothing there yet
            (tmp / "geometry").mkdir()
            seq = tmp / "geometry" / "sequence.json"
            seq.write_text('{"collection_mode": "detection_far"}')
            check(tmp, False)
            with self.assertRaises(RuntimeError):
                check(tmp, True)
            seq.write_text('{"collection_mode": "detection_far", "detection_far_motion": {"variant": "detection_far_motion"}}')
            check(tmp, True)
            with self.assertRaises(RuntimeError):
                check(tmp, False)
            seq.write_text('{"collection_mode": "detection"}')
            check(tmp, True)                                       # other modes: resume_plan's own guard
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class StaticVsMotionTest(unittest.TestCase):
    """9. Same seed, same ego drive: the static policy parks vehicles, the motion policy drives them."""

    @classmethod
    def setUpClass(cls):
        cls.results = {}
        for name, manager, static in (("static", StaticManager(), True), ("motion", MotionManager(), False)):
            manager.initial_fill(0)
            first = {m["actor_id"]: (m["transform"].location.x, float(np.linalg.norm(m["center_world"] - ego_xyz(manager))))
                     for m in manager.managed_actors}
            run_motion(manager, 200, static=static)
            ego = ego_xyz(manager)
            after = {m["actor_id"]: (manager.world.actors[m["actor_id"]].transform.location.x,
                                     float(np.linalg.norm(m["center_world"] - ego)))
                     for m in manager.managed_actors}
            cls.results[name] = (manager, first, after)

    def test_static_never_moves_and_approaches(self):
        manager, first, after = self.results["static"]
        common = set(first) & set(after)
        self.assertTrue(common)
        for actor_id in common:
            self.assertEqual(first[actor_id][0], after[actor_id][0])                       # parked
            self.assertLess(after[actor_id][1], first[actor_id][1] - 0.8 * 200 * DT * EGO_SPEED * 0.5)
        directions = {e["direction"] for e in manager.all_log if e["event"] == "spawn"}
        self.assertIn("opposite", directions)

    def test_motion_moves_and_holds_distance(self):
        manager, first, after = self.results["motion"]
        common = set(first) & set(after)
        self.assertTrue(common)
        ego_travel = 200 * DT * EGO_SPEED
        for actor_id in common:
            self.assertGreater(after[actor_id][0] - first[actor_id][0], 0.5 * ego_travel)   # drove with the ego
            self.assertLess(abs(after[actor_id][1] - first[actor_id][1]), 0.5 * ego_travel)  # distance held
        directions = {e["direction"] for e in manager.all_log if e["event"] == "spawn"}
        self.assertEqual(directions, {"same"})


if __name__ == "__main__":
    unittest.main()
