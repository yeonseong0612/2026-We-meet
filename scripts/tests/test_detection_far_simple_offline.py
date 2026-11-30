"""
test_detection_far_simple_offline.py

Offline (no CARLA server) tests for --background-policy detection_far
--detection-far-simple (src/simulation/detection_far_simple.py,
cfg.DETECTION_FAR_SIMPLE).

World: the synthetic 3+3-lane highway of test_detection_far_offline.py with
real surfaces (a map that answers get_waypoint(project_to_road=False) only
on a lane / shoulder / sidewalk), optionally with a JUNCTION stretch, and
waypoints that move along their lane (test_detection_far_motion_offline.py).
The driver mirrors collect_dataset.py's tick order: control -> step_motion
-> world.tick (ego moves) -> record tick: world_state + annotation +
note_saved_frame_objects + note_saved_frame -> update (every 4 ticks) ->
refresh (segment boundary) -> hidden settle ticks.

Requirement map (task section 7):
   1 same candidate selection as detection     CandidateReuseTest
   2 spawn only at 40-90 m                     RangeTest
   3 removed below 40 / beyond 90 m            RangeTest
   4 vehicles really move along their lane     MotionTest
   5 composition changes every 30-50 frames    RefreshTest
   6 failed refresh -> no empty scene          RefreshFailureTest
   7 RGB / annotation / world_state in sync    SyncReplayTest
   8 weather replay (world_state + holds)      SyncReplayTest
   9 existing policies unchanged               IsolationTest (+ existing suites)
  10 same seed -> same result                  DeterminismTest

Run:
    python -m unittest scripts.tests.test_detection_far_simple_offline -v
"""

import csv
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import carla  # noqa: E402

from CFG.config import cfg  # noqa: E402
from scripts.tests import test_detection_far_motion_offline as mt  # noqa: E402
from scripts.tests import test_detection_far_offline as base  # noqa: E402
from scripts.tests import test_detection_far_refresh_offline as rt  # noqa: E402
from scripts.tests import test_detection_far_refresh_safety_offline as st  # noqa: E402
from src.data.world_state import WorldStateReader, WorldStateRecorder  # noqa: E402
from src.simulation import detection_far_motion as dfm  # noqa: E402
from src.simulation import detection_far_refresh as dfr  # noqa: E402
from src.simulation import detection_far_simple as dsimple  # noqa: E402
from src.simulation import detection_far_spawn as dfs  # noqa: E402
from src.simulation import detection_spawn as ds  # noqa: E402


STRIDE = cfg.RECORDING.STRIDE_TICKS
DT = cfg.SIMULATION.FIXED_DELTA_SECONDS
EGO_SPEED = 30.0 / 3.6
JUNCTION = (150.0, 330.0)
SIDEWALK_Y, SIDEWALK_HALF = 13.5, 1.5
LANE_HALF = 1.75
REFRESH_KW = dict(st.REFRESH_KW)
RANGE_MIN = cfg.DETECTION_FAR_SIMPLE.RANGE_MIN_M
RANGE_MAX = cfg.DETECTION_FAR_SIMPLE.RANGE_MAX_M


# ============================================================
# Fakes: a map with real surfaces (+ optional junction stretch)
# ============================================================

class SimpleWaypoint(mt.MovingWaypoint):
    JUNCTION = None

    def __init__(self, x, lane_id):
        super().__init__(x, lane_id)
        span = SimpleWaypoint.JUNCTION
        self.is_junction = bool(span is not None and span[0] <= self.x <= span[1])

    def _get(self, lane_id):
        return SimpleWaypoint(self.x, lane_id) if lane_id in base.LANES else None

    def next(self, distance):
        return [SimpleWaypoint(w.x, w.lane_id) for w in super().next(distance)]


def sidewalk_waypoint(x):
    return types.SimpleNamespace(
        lane_type=carla.LaneType.Sidewalk, is_junction=False, road_id=7, lane_id=-6, section_id=0,
        lane_width=2.0 * SIDEWALK_HALF,
        transform=carla.Transform(carla.Location(float(x), SIDEWALK_Y, 0.0), carla.Rotation(yaw=0.0)),
    )


class SurfaceMap:
    name = "Town12"

    def get_waypoint(self, location, project_to_road=True, lane_type=carla.LaneType.Driving):
        mask = int(lane_type) if lane_type is not None else int(carla.LaneType.Any)
        y = float(location.y)

        if project_to_road:
            lanes = [l for l, (_y, _yaw, kind) in base.LANES.items() if int(base.lane_type(kind)) & mask]
            if not lanes:
                return None
            return SimpleWaypoint(location.x, min(lanes, key=lambda l: abs(base.LANES[l][0] - y)))

        hits = [(abs(cy - y), l) for l, (cy, _yaw, _kind) in base.LANES.items() if abs(cy - y) <= LANE_HALF]
        if abs(y - SIDEWALK_Y) <= SIDEWALK_HALF:
            hits.append((abs(y - SIDEWALK_Y), "sidewalk"))
        if not hits:
            return None
        _d, lane = min(hits, key=lambda h: h[0])
        if lane == "sidewalk":
            return sidewalk_waypoint(location.x) if int(carla.LaneType.Sidewalk) & mask else None
        if not int(base.lane_type(base.LANES[lane][2])) & mask:
            return None
        return SimpleWaypoint(location.x, lane)

    def get_crosswalks(self):
        return []


class SimpleWorld(base.FakeWorld):
    def get_map(self):
        return SurfaceMap()


def simple_cfg(**overrides):
    local = deepcopy(cfg)
    local.DETECTION_FAR_REFRESH.ENABLED = True
    for key, value in overrides.items():
        local.DETECTION_FAR_SIMPLE[key] = value
    return local


class SimpleManager(dsimple.DetectionFarSimpleManager):
    def __init__(self, local_cfg=None, seed=None, junction=None, output_root=None):
        local_cfg = deepcopy(local_cfg or simple_cfg())
        if seed is not None:
            local_cfg.SPAWN.SEED = seed
        mt.MovingWaypoint.LANE_END = {}
        SimpleWaypoint.JUNCTION = junction
        self.all_log = []
        world = SimpleWorld()
        route = [(SimpleWaypoint(x, base.EGO_LANE), None) for x in range(base.ROUTE_LENGTH * 2)]
        ego = base.FakeEgo()
        ego.speed = EGO_SPEED
        super().__init__(world, base.FakeClient(world), ego, route, local_cfg, output_root=output_root,
                         route_key="Town12/5", ego_cruise_speed_kmh=30.0)
        self.refresh_diagnostics = True

    def _flush_pending_log(self):
        before = list(self._pending_log)
        super()._flush_pending_log()
        remaining = {id(e) for e in self._pending_log}
        self.all_log.extend(e for e in before if id(e) not in remaining)


def drive(manager, schedule, saved_total, skip_ticks=0, recorder=None, refresh_kw=None, on_tick=None,
          on_refresh=None):
    """collect_dataset.py tick order (see module docstring); returns one record per saved frame."""

    records, annotations, saved = [], None, 0
    total = skip_ticks + saved_total * STRIDE + schedule.extra_simulation_ticks
    kw = dict(REFRESH_KW if refresh_kw is None else refresh_kw)

    for tick in range(total):
        in_skip = tick < skip_ticks
        in_settle = schedule.in_settle(tick)
        route_index = int(manager.ego.transform.location.x)
        manager.step_motion(tick, route_index)
        manager.ego.transform.location.x += EGO_SPEED * DT
        manager.ego.speed = EGO_SPEED
        carla_frame = 5000 + tick
        timestamp = carla_frame * DT

        if on_tick is not None:
            on_tick(manager, tick, in_settle)

        sample = tick % STRIDE == 0
        record = sample and not in_skip and not in_settle

        if sample:
            annotations = base.fake_annotations(manager)

        if in_settle:
            if sample:
                schedule.note_hidden_sample(tick, carla_frame)
            schedule.note_hidden_tick(tick)

        frame_id = None

        if record:
            frame_id = saved
            schedule.on_record(
                frame_id, tick, carla_frame, timestamp, manager.ego.get_transform(),
                managed_positions={
                    int(m["actor_id"]): (m["transform"].location.x, m["transform"].location.y)
                    for m in manager.managed_actors
                },
            )
            state = None
            if recorder is not None:
                state = recorder.record_frame(
                    frame_id, carla_frame, timestamp, base.FakeSnapshot(manager.world, manager.ego),
                    manager.ego, manager.managed_actors,
                )
            camera_valid = dfr.count_camera_valid_vehicles(annotations)
            schedule.note_saved_frame_objects(frame_id, camera_valid)
            manager.note_saved_frame(frame_id, annotations)
            ego = base.ego_xyz(manager)
            records.append({
                "frame": frame_id, "tick": tick, "carla_frame": carla_frame,
                "actor_ids": sorted(int(m["actor_id"]) for m in manager.managed_actors),
                "camera_valid": camera_valid,
                "annotation_ids": sorted(int(o["actor_id"]) for o in annotations["objects"]),
                "distances": [float(np.linalg.norm(m["center_world"] - ego)) for m in manager.managed_actors],
                "alive": sorted(a.id for a in manager.world.alive()),
                "poses": {
                    int(m["actor_id"]): (
                        m["transform"].location.x, m["transform"].location.y,
                        m["transform"].location.z, m["transform"].rotation.yaw,
                    )
                    for m in manager.managed_actors
                },
                "state": state,
            })
            saved += 1

        if tick % manager.det.UPDATE_INTERVAL_TICKS == 0:
            snapshot = manager.update(
                tick, route_index, visible_valid_count=len(annotations["objects"]),
                next_frame_index=saved, frame_annotations=annotations,
            )
            schedule.note_policy_update(tick, snapshot)

        if record and schedule.refresh_due(frame_id):
            if on_refresh is not None:
                result = on_refresh(manager, tick, route_index, annotations, kw)
            else:
                result = manager.refresh_configuration(tick, route_index, frame_annotations=annotations, **kw)
            schedule.begin(frame_id, tick, carla_frame, timestamp, manager.ego.get_transform(), result)

    manager._flush_pending_log()

    return records


def run(seed=1, frames=150, skip=100, junction=None, recorder=None, output_root=None, local_cfg=None, **kw):
    manager = SimpleManager(local_cfg=local_cfg, seed=seed, junction=junction, output_root=output_root)
    if recorder is not None:
        manager.set_logical_id_resolver(recorder.logical_id_for)
    manager.initial_fill(0)
    schedule = dfr.DetectionFarRefreshSchedule(
        manager.cfg.DETECTION_FAR_REFRESH, frames, STRIDE, seed=seed, route_key="Town12/5",
    )
    records = drive(manager, schedule, frames, skip_ticks=skip * STRIDE, recorder=recorder, **kw)
    return manager, schedule, records


def spawns(manager):
    return [e for e in manager.all_log if e["event"] == "spawn" and not e.get("rolled_back")]


def despawns(manager):
    return [e for e in manager.all_log if e["event"] == "despawn"]


# ============================================================
# Pure helpers
# ============================================================

class HelperTest(unittest.TestCase):

    def test_row_order_is_row_uniform_then_cell_uniform(self):
        # Row 50 holds 9 cells, rows 52 / 54 one each: detection draws the
        # ROW uniformly, so each sparse-row cell is first ~1/3 of the time.
        grid_s = [50.0] * 9 + [52.0, 54.0]
        rng = np.random.default_rng(0)
        first = Counter(dsimple.detection_row_order(grid_s, rng, 1)[0] for _ in range(6000))
        self.assertAlmostEqual(first[9] / 6000.0, 1.0 / 3.0, delta=0.03)
        self.assertAlmostEqual(first[10] / 6000.0, 1.0 / 3.0, delta=0.03)
        self.assertAlmostEqual(sum(first[i] for i in range(9)) / 6000.0, 1.0 / 3.0, delta=0.03)

    def test_row_order_without_replacement_and_limit(self):
        rng = np.random.default_rng(3)
        order = dsimple.detection_row_order([60.0, 60.0, 62.0, 64.0, 64.0], rng, 100)
        self.assertEqual(sorted(order), [0, 1, 2, 3, 4])
        self.assertEqual(len(dsimple.detection_row_order([60.0] * 30, rng, 20)), 20)
        self.assertEqual(dsimple.detection_row_order([], rng, 20), [])

    def test_lifetime_rule(self):
        self.assertFalse(dsimple.lifetime_exceeded(50, 50, 100))
        self.assertTrue(dsimple.lifetime_exceeded(51, 50, 100))
        self.assertFalse(dsimple.lifetime_exceeded(10 ** 6, 50, 0))   # 0 = off

    def test_cfg_validation(self):
        for key, value in (("SPAWN_INSET_M", 0.0), ("RANGE_MIN_M", 95.0), ("MAX_MANAGED_VEHICLES", 0)):
            with self.assertRaises(ValueError, msg=key):
                dsimple.simple_cfg(simple_cfg(**{key: value}))
        bad = simple_cfg()
        bad.DETECTION_FAR_SIMPLE.DETECTION_OVERRIDES.UPDATE_INTERVAL_TICKS = 2
        with self.assertRaises(ValueError):
            dsimple.simple_cfg(bad)

    def test_simple_cfg_never_touches_global(self):
        snapshot = deepcopy(cfg)
        local = dsimple.simple_cfg(cfg)
        self.assertEqual(json.dumps(cfg, sort_keys=True, default=str), json.dumps(snapshot, sort_keys=True, default=str))
        self.assertEqual(local.DETECTION_FAR_MOTION.MAINTAIN_MIN_M, RANGE_MIN)
        self.assertEqual(local.DETECTION_FAR_MOTION.MAINTAIN_MAX_M, RANGE_MAX)
        self.assertEqual(local.DETECTION_FAR.DETECTION_OVERRIDES.MAX_MANAGED_OBJECTS, 10)


# ============================================================
# 1. Detection candidate pipeline reused
# ============================================================

class CandidateReuseTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with mock.patch.object(
            ds.DetectionSpawnManager, "build_candidate_index", autospec=True,
            side_effect=ds.DetectionSpawnManager.build_candidate_index,
        ) as spy:
            cls.manager = SimpleManager(junction=JUNCTION)
            cls.grid_calls = spy.call_count
        SimpleWaypoint.JUNCTION = JUNCTION
        cls.grid = ds.DetectionSpawnManager.build_candidate_index(cls.manager)
        SimpleWaypoint.JUNCTION = None

    def test_candidates_come_from_detection_grid(self):
        self.assertEqual(self.grid_calls, 1)
        records = self.manager.candidate_index["vehicle"]["records"]
        self.assertGreater(len(records), 0)
        grid_rows = {round(r["grid_s"], 6) for r in self.grid["vehicle"]["records"]}
        for record in records:
            self.assertIn(round(record["grid_s"], 6), grid_rows)          # a detection grid row
            self.assertIn(record["y"], [mt.LANE_CENTERS[l] for l in (-1, -2, -3)])   # snapped lane center
            self.assertEqual(record["yaw"], 0.0)                          # lane yaw, same direction
        prov = self.manager.candidate_provenance
        self.assertEqual(prov["detection_grid_vehicle_cells"], len(self.grid["vehicle"]["records"]))
        self.assertGreater(prov["dropped"].get("dropped_non_driving_surface", 0), 0)    # sidewalk cells
        self.assertGreater(prov["dropped"].get("dropped_opposite_direction", 0), 0)

    def test_junction_lanes_kept_like_detection(self):
        """The far / motion table (INCLUDE_JUNCTIONS=False) has a candidate desert at the junction; this one does not."""

        records = self.manager.candidate_index["vehicle"]["records"]
        in_junction = [r for r in records if JUNCTION[0] <= r["x"] <= JUNCTION[1]]
        self.assertTrue(in_junction)
        self.assertTrue(all(r["source"] == "junction" and r["is_junction"] for r in in_junction))
        motion = st.SafetyManager(junction=JUNCTION)
        motion_records = motion.candidate_index["vehicle"]["records"]
        self.assertFalse([r for r in motion_records if JUNCTION[0] <= r["x"] <= JUNCTION[1]])

    def test_spawn_uses_detection_checks_and_row_draw(self):
        manager = SimpleManager()
        with mock.patch.object(
            ds.DetectionSpawnManager, "validate_candidate", autospec=True,
            side_effect=ds.DetectionSpawnManager.validate_candidate,
        ) as validate, mock.patch.object(
            dsimple, "detection_row_order", side_effect=dsimple.detection_row_order,
        ) as order:
            spawned = manager.initial_fill(0)
        self.assertGreater(spawned, 0)
        self.assertGreaterEqual(validate.call_count, 2 * spawned)       # before + after the real bbox
        self.assertGreaterEqual(order.call_count, spawned)
        entries = [e for e in manager._pending_log if e["event"] == "spawn"]
        self.assertTrue(all(e["candidate_policy"] == dsimple.CANDIDATE_POLICY for e in entries))
        self.assertTrue(all(e["variant"] == dsimple.SIMPLE_VARIANT for e in entries))

    def test_detection_blueprint_and_colour_diversity(self):
        manager, _schedule, _records = run(frames=150)
        entries = spawns(manager)
        self.assertGreaterEqual(len({e["blueprint_id"] for e in entries}), 3)
        self.assertGreaterEqual(len({e["color"] for e in entries}), 2)
        self.assertTrue(all(e["category"] == "vehicle" for e in entries))
        self.assertFalse({e["blueprint_id"] for e in entries} & {"vehicle.mitsubishi.fusorosa", "vehicle.yamaha.yzf", "vehicle.bh.crossbike"})
        self.assertGreaterEqual(len({e["lane_id"] for e in entries}), 2)


# ============================================================
# 2 / 3. Range: spawn 40-90 m, removed outside
# ============================================================

class RangeTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.manager, cls.schedule, cls.records = run(frames=200)

    def test_spawn_distance_inside_range(self):
        entries = spawns(self.manager)
        self.assertGreater(len(entries), 10)
        for e in entries:
            self.assertGreaterEqual(e["distance_m"], RANGE_MIN + cfg.DETECTION_FAR_SIMPLE.SPAWN_INSET_M - 1e-6)
            self.assertLessEqual(e["distance_m"], RANGE_MAX - cfg.DETECTION_FAR_SIMPLE.SPAWN_INSET_M + 1e-6)

    def test_every_saved_frame_inside_range(self):
        for rec in self.records:
            for distance in rec["distances"]:
                self.assertGreaterEqual(distance, RANGE_MIN - 1e-6, rec["frame"])
                self.assertLessEqual(distance, RANGE_MAX + 1e-6, rec["frame"])

    def test_cap_and_no_band_targets(self):
        self.assertTrue(all(len(rec["actor_ids"]) <= 10 for rec in self.records))
        self.assertEqual(len(self.manager.bands), 1)
        self.assertEqual(self.manager.bands[0]["target"], 10)

    def test_range_exit_removes_vehicle(self):
        """A vehicle held still while the ego drives on is removed by step_motion once < 40 m (before the tick)."""

        manager = SimpleManager()
        manager.initial_fill(0)
        managed = min(manager.managed_actors, key=lambda m: manager.object_distance(m, manager._make_context(0)))
        managed["motion"]["flag"] = None
        gone_tick = None
        for tick in range(400):
            managed["motion"]["speed"] = 0.0
            manager.v_min = 0.0
            manager.v_ref = 0.0
            manager.step_motion(tick, int(manager.ego.transform.location.x))
            ids = {m["actor_id"] for m in manager.managed_actors}
            if managed["actor_id"] not in ids:
                gone_tick = tick
                break
            manager.ego.transform.location.x += EGO_SPEED * DT
            distance = float(np.linalg.norm(managed["center_world"] - base.ego_xyz(manager)))
            self.assertGreaterEqual(distance, RANGE_MIN - 1e-6)
        self.assertIsNotNone(gone_tick)
        manager._flush_pending_log()
        entry = [e for e in manager.all_log if e["event"] == "despawn" and e["actor_id"] == managed["actor_id"]][0]
        self.assertEqual(entry["reason"], "range_near")
        self.assertFalse(manager.world.actors[managed["actor_id"]].is_alive)

    def test_far_exit_reason(self):
        manager = SimpleManager()
        manager.initial_fill(0)
        manager.ego.transform.location.x -= 40.0                      # ego jumps back: vehicles now > 90 m
        manager.step_motion(0, 0)
        manager._flush_pending_log()
        reasons = Counter(e["reason"] for e in despawns(manager))
        self.assertGreater(reasons["range_far"], 0)
        self.assertTrue(all(manager.object_distance(m, manager._make_context(0)) <= RANGE_MAX + 1.0
                            for m in manager.managed_actors))

    def test_refill_after_exit(self):
        removed = [e for e in despawns(self.manager) if e["reason"] in ("range_near", "range_far", "maintain_near", "maintain_far")]
        refresh_free = [e for e in spawns(self.manager) if "refresh_index" not in e]
        self.assertTrue(removed or refresh_free)
        # After any removal the count recovers within a few updates.
        counts = [len(rec["actor_ids"]) for rec in self.records]
        self.assertGreaterEqual(np.mean(counts), 3.0)

    def test_stat_bands_are_statistics_only(self):
        stats = self.manager.collect_statistics()[dsimple.SIMPLE_KEY]
        labels = set(stats["stat_band_camera_valid_mean"])
        self.assertEqual(labels, {"40_55", "55_70", "70_90", "near", "beyond"})
        self.assertGreater(stats["unique_camera_valid_objects"], 0)
        self.assertEqual(stats["camera_valid_per_frame"]["empty_frames"], 0)


# ============================================================
# 4. Motion
# ============================================================

class MotionTest(unittest.TestCase):

    def test_vehicles_follow_lane_at_ego_like_speed(self):
        manager = SimpleManager()
        manager.initial_fill(0)
        tracks = {}
        for tick in range(200):
            manager.step_motion(tick, int(manager.ego.transform.location.x))
            manager.ego.transform.location.x += EGO_SPEED * DT
            for m in manager.managed_actors:
                tracks.setdefault(m["actor_id"], []).append(
                    (m["transform"].location.x, m["transform"].location.y, m["transform"].rotation.yaw))
            if tick % manager.det.UPDATE_INTERVAL_TICKS == 0:
                ann = base.fake_annotations(manager)
                manager.update(tick, int(manager.ego.transform.location.x), len(ann["objects"]), frame_annotations=ann)
        moved = 0
        for track in tracks.values():
            if len(track) < 20:
                continue
            xs = np.array([p[0] for p in track])
            steps = np.diff(xs)
            self.assertTrue(np.all(steps > 0.0))                                      # never stops, never teleports
            self.assertLess(steps.max(), 2.0 * EGO_SPEED * DT)
            self.assertAlmostEqual(np.mean(steps) / DT, EGO_SPEED, delta=0.25 * EGO_SPEED)   # ~ ego speed
            self.assertTrue(all(p[1] in mt.LANE_CENTERS.values() for p in track))      # lane center
            self.assertTrue(all(p[2] == 0.0 for p in track))                           # lane direction
            moved += 1
        self.assertGreaterEqual(moved, 3)


# ============================================================
# 5. Composition refresh every 30-50 saved frames
# ============================================================

class RefreshTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.manager, cls.schedule, cls.records = run(frames=300)

    def test_segments_30_50(self):
        lengths = [s["num_frames"] for s in self.schedule.segments]
        self.assertEqual(sum(lengths), 300)
        self.assertTrue(all(30 <= n <= 50 for n in lengths), lengths)
        self.assertEqual(len(self.schedule.events), len(lengths) - 1)

    def test_configuration_changes_at_each_boundary(self):
        by_frame = {rec["frame"]: rec for rec in self.records}
        for event in self.schedule.events:
            self.assertIn(event["refresh_status"], ("success", "partial"), event["refresh_status"])
            self.assertGreater(event["spawned_vehicles"], 0)
            before = set(by_frame[event["after_frame"]]["actor_ids"])
            after = set(by_frame[event["next_frame"]]["actor_ids"])
            self.assertTrue(after - before)                                         # new vehicles
            self.assertLess(len(before & after), max(1, len(before)))              # not the same set

    def test_no_vehicle_repeats_100_frames(self):
        stats = self.manager.collect_statistics()[dsimple.SIMPLE_KEY]
        self.assertLessEqual(stats["vehicle_saved_frames"]["max"], 100)
        self.assertEqual(stats["vehicle_saved_frames"]["over_limit"], 0)
        runs = Counter()
        for rec in self.records:
            for actor_id in rec["actor_ids"]:
                runs[actor_id] += 1
        self.assertLessEqual(max(runs.values()), 100)

    def test_settle_frames_are_hidden(self):
        frames = [rec["frame"] for rec in self.records]
        self.assertEqual(frames, list(range(300)))
        for event in self.schedule.events:
            self.assertEqual(event["settle"]["actual_settle_ticks"], self.schedule.settle_ticks)
            self.assertEqual(event["settle"]["settle_ticks"], 30)
        hidden = {t for e in self.schedule.events for t in range(e["settle"]["hidden_window_ticks"][0], e["settle"]["hidden_window_ticks"][1] + 1)}
        self.assertFalse(hidden & {rec["tick"] for rec in self.records})

    def test_no_empty_frame(self):
        self.assertTrue(all(rec["camera_valid"] > 0 for rec in self.records))
        self.assertEqual(self.schedule.metadata()["empty_segments"], [])


# ============================================================
# 6. Failed refresh never leaves an empty scene
# ============================================================

class RefreshFailureTest(unittest.TestCase):

    def test_spawn_failure_keeps_previous(self):
        results = []

        def failing_refresh(manager, tick, route_index, annotations, kw):
            with mock.patch.object(manager.world, "try_spawn_actor", return_value=None):
                result = manager.refresh_configuration(tick, route_index, frame_annotations=annotations, **kw)
            results.append((result, sorted(int(m["actor_id"]) for m in manager.managed_actors)))
            return result

        manager, schedule, records = run(frames=150, on_refresh=failing_refresh)
        self.assertTrue(results)
        for result, after_ids in results:
            self.assertEqual(result["refresh_status"], "failed")
            self.assertEqual(result["removed"], 0)
            self.assertEqual(sorted(result["retained_actor_ids"]), after_ids)
        self.assertTrue(all(rec["camera_valid"] > 0 for rec in records))
        alive = {a.id for a in manager.world.alive()}
        self.assertEqual(alive, {int(m["actor_id"]) for m in manager.managed_actors})   # no leaked staged actor

    def test_candidate_desert_still_has_candidates(self):
        """The server failure stretch (junction 40-90 m ahead) keeps refreshing with detection candidates."""

        manager, schedule, records = run(frames=150, junction=JUNCTION)
        statuses = Counter(e["refresh_status"] for e in schedule.events)
        self.assertEqual(statuses["skipped"] + statuses["failed"], 0, statuses)
        self.assertTrue(all(rec["camera_valid"] > 0 for rec in records))


# ============================================================
# 7 / 8. Sync and weather replay inputs
# ============================================================

class SyncReplayTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="far_simple_")
        cls.recorder = WorldStateRecorder(cls.tmp)
        cls.manager, cls.schedule, cls.records = run(frames=150, recorder=cls.recorder, output_root=cls.tmp)
        cls.recorder.finalize()
        cls.manager.close_outputs()
        with open(os.path.join(cls.tmp, "sequence.json"), "w") as f:
            json.dump({dfr.REFRESH_KEY: cls.schedule.metadata(), dsimple.SIMPLE_KEY: cls.manager.simple_metadata()}, f)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_world_state_annotation_and_actors_agree(self):
        reader = WorldStateReader(self.tmp)
        self.assertEqual(len(reader), 150)
        for rec in self.records:
            state = reader.load_frame(rec["frame"])
            canonical = {reader.actors[int(k)]["canonical_actor_id"]: a for k, a in state["actors"].items()}
            self.assertEqual(sorted(canonical), rec["actor_ids"])
            self.assertEqual(sorted(canonical), rec["alive"])                       # rendered set == recorded set
            self.assertTrue(set(rec["annotation_ids"]) <= set(rec["actor_ids"]))     # labels describe these actors
            for actor_id, actor in canonical.items():
                t = actor["transform"]
                self.assertEqual((t["x"], t["y"], t["z"], t["yaw"]), rec["poses"][actor_id])

    def test_replay_holds_and_metadata(self):
        holds = dfr.load_replay_holds(self.tmp, STRIDE)
        self.assertEqual(holds, {e["next_frame"]: self.schedule.settle_ticks for e in self.schedule.events})
        meta = self.schedule.metadata()
        self.assertIn("NOT continuous", meta["temporal_continuity"])
        self.assertTrue(all(dfr.crosses_refresh_boundary(e["after_frame"], e["next_frame"], meta["segments"])
                            for e in self.schedule.events))

    def test_kinematic_velocity_recorded(self):
        reader = WorldStateReader(self.tmp)
        state = reader.load_frame(10)
        self.assertTrue(state["actors"])
        for actor in state["actors"].values():
            velocity = actor.get("velocity") or {}
            self.assertGreater(float(velocity.get("x", 0.0)), 0.5 * EGO_SPEED)

    def test_outputs_written(self):
        with open(os.path.join(self.tmp, dsimple.SIMPLE_FRAME_STATS_FILENAME), newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 150)
        self.assertEqual([int(r["frame_index"]) for r in rows], list(range(150)))
        with open(os.path.join(self.tmp, ds.SUMMARY_FILENAME)) as f:
            summary = json.load(f)
        self.assertEqual(summary["background_policy_variant"], dsimple.SIMPLE_VARIANT)
        self.assertEqual(summary[dsimple.SIMPLE_KEY]["saved_frames"], 150)
        self.assertIn("refresh", summary)


# ============================================================
# 9. Existing policies unchanged
# ============================================================

class IsolationTest(unittest.TestCase):

    def test_cfg_defaults(self):
        self.assertFalse(cfg.DETECTION_FAR_SIMPLE.ENABLED)
        self.assertFalse(cfg.DETECTION_FAR_MOTION.ENABLED)
        self.assertFalse(cfg.DETECTION_FAR_REFRESH.ENABLED)
        self.assertEqual(cfg.DETECTION_FAR_MOTION.MAINTAIN_MIN_M, 30.0)
        self.assertEqual(tuple(tuple(b) for b in cfg.DETECTION_FAR.DISTANCE_BANDS), ((40.0, 55.0, 3), (55.0, 70.0, 3), (70.0, 90.0, 4)))
        self.assertEqual(cfg.DETECTION.MAX_MANAGED_OBJECTS, 40)

    def test_other_managers_have_no_simple_hooks(self):
        for cls in (ds.DetectionSpawnManager, dfs.DetectionFarSpawnManager, dfm.DetectionFarMotionManager):
            for name in ("note_saved_frame", "simple_metadata", "detection_row_order"):
                self.assertFalse(hasattr(cls, name), (cls.__name__, name))
        self.assertIs(dfm.DetectionFarMotionManager.step_motion, dfm.DetectionFarMotionManager.__dict__["step_motion"])

    def test_motion_manager_unchanged_by_simple_run(self):
        a = mt.MotionManager(seed=3)
        a.initial_fill(0)
        run(frames=40)
        b = mt.MotionManager(seed=3)
        b.initial_fill(0)
        strip = lambda m: [(e["blueprint_id"], round(e["distance_m"], 6)) for e in m._pending_log if e["event"] == "spawn"]
        self.assertEqual(strip(a), strip(b))

    def test_collect_wiring_gated(self):
        source = (PROJECT_ROOT / "scripts" / "collect_dataset.py").read_text(encoding="utf-8")
        self.assertIn('"--detection-far-simple"', source)
        self.assertIn("detection_far_motion\n            and bool(cfg.DETECTION_FAR_SIMPLE.ENABLED)", source)
        self.assertIn("DetectionFarSimpleManager\n                if detection_far_simple\n                else DetectionFarMotionManager", source)
        self.assertIn("--detection-far-simple requires --background-policy detection_far.", source)
        self.assertIn("if detection_far_simple:\n                    # Per saved frame", source)
        self.assertEqual(source.count("DetectionFarSimpleManager"), 2)              # import + construction only
        self.assertIn("check_detection_far_simple_compat(", source)


# ============================================================
# 10. Determinism
# ============================================================

class DeterminismTest(unittest.TestCase):

    @staticmethod
    def signature(manager, records):
        return (
            [(e["blueprint_id"], e["color"], round(e["distance_m"], 6), e["lane_id"]) for e in spawns(manager)],
            [(rec["frame"], tuple(rec["actor_ids"]), rec["camera_valid"]) for rec in records],
        )

    def test_same_seed_same_result(self):
        m1, s1, r1 = run(seed=5, frames=120)
        m2, s2, r2 = run(seed=5, frames=120)
        self.assertEqual(self.signature(m1, r1), self.signature(m2, r2))
        self.assertEqual(s1.planned_lengths, s2.planned_lengths)
        m3, _s3, r3 = run(seed=6, frames=120)
        self.assertNotEqual(self.signature(m1, r1)[0], self.signature(m3, r3)[0])


if __name__ == "__main__":
    unittest.main()
