"""
test_detection_far_refresh_offline.py

Offline (no CARLA server) tests for the detection_far motion Object Refresh
(--detection-far-refresh, src/simulation/detection_far_refresh.py,
DetectionFarMotionManager.refresh_configuration(), collect_dataset.py loop +
weather replay hold).

Three levels:

  * pure planner / schedule (segment lengths, settle rounding, boundaries)
  * the REAL DetectionFarMotionManager on the synthetic 3+3-lane highway of
    test_detection_far_offline.py, driven in collect_dataset.py's tick order
    together with the real DetectionFarRefreshSchedule and the real
    WorldStateRecorder / WorldStateReader
  * the REAL generate_canonical_geometry() / replay_condition() with the
    recording fakes of test_skip_initial_frames_offline.py plus a sensor
    queue that only emits on 10 Hz sensor ticks (frame-exact collect)

Requirement map (task section 8):
   1 segment lengths 30..50                -> PlannerTest, PipelineRefreshTest
   2 configuration really changes          -> ManagerRefreshTest
   3 no refresh while a segment records    -> PipelineRefreshTest
   4 no file written in settle             -> PipelineRefreshTest
   5 ego + managed vehicles move in settle -> ManagerRefreshTest, PipelineRefreshTest
   6 sensor frame ids continue after settle-> PipelineRefreshTest
   7 RGB/depth/label/world_state sync      -> PipelineRefreshTest
   8 replay reproduces each segment        -> ManagerRefreshTest, ReplayHoldTest
   9 works with --skip-initial-frames      -> PipelineRefreshTest, ManagerRefreshTest
  10 disabled mode / other policies same   -> DisabledModeTest (+ existing suites)
  11 shortage -> no infinite loop          -> ShortageTest
  12 no refresh after the last segment     -> PipelineRefreshTest, PlannerTest

Run:
    python -m unittest scripts.tests.test_detection_far_refresh_offline -v
"""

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

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from CFG.config import cfg  # noqa: E402

import scripts.collect_dataset as collect_dataset  # noqa: E402
from scripts.tests import test_detection_far_motion_offline as motion_t  # noqa: E402
from scripts.tests import test_detection_far_offline as base  # noqa: E402
from scripts.tests import test_skip_initial_frames_offline as skip_t  # noqa: E402
from src.data.world_state import WorldStateReader, WorldStateRecorder  # noqa: E402
from src.simulation import detection_far_refresh as dfr  # noqa: E402


STRIDE = cfg.RECORDING.STRIDE_TICKS
DT = cfg.SIMULATION.FIXED_DELTA_SECONDS
EGO_SPEED = 30.0 / 3.6


def _ns(**kw):
    return types.SimpleNamespace(**kw)


def refresh_cfg(**overrides):
    local = deepcopy(cfg.DETECTION_FAR_REFRESH)
    local.ENABLED = True
    for key, value in overrides.items():
        local[key] = value
    return local


# ============================================================
# 1 / 12. Planner and schedule
# ============================================================

class PlannerTest(unittest.TestCase):

    def test_lengths_in_range_and_exact_total(self):
        for seed in range(200):
            rng = np.random.default_rng(seed)
            for total in (30, 60, 77, 150, 151, 999, 1000):
                lengths = dfr.plan_segment_lengths(total, 30, 50, rng)
                self.assertEqual(sum(lengths), total)
                self.assertTrue(all(30 <= n <= 50 for n in lengths), (total, lengths))

    def test_lengths_are_varied_and_seeded(self):
        a = dfr.plan_segment_lengths(1000, 30, 50, dfr.refresh_rng(1, 7203, "Town12/5"))
        b = dfr.plan_segment_lengths(1000, 30, 50, dfr.refresh_rng(1, 7203, "Town12/5"))
        c = dfr.plan_segment_lengths(1000, 30, 50, dfr.refresh_rng(2, 7203, "Town12/5"))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertGreater(len(set(a)), 5)

    def test_unsplittable_totals(self):
        rng = np.random.default_rng(0)
        self.assertEqual(dfr.plan_segment_lengths(20, 30, 50, rng), [20])     # < min: one segment, no refresh
        self.assertEqual(dfr.plan_segment_lengths(55, 30, 50, rng), [55])     # 51..59 cannot be split
        self.assertEqual(dfr.plan_segment_lengths(0, 30, 50, rng), [])
        self.assertFalse(dfr.representable(55, 30, 50))
        self.assertTrue(dfr.representable(60, 30, 50))

    def test_settle_rounding(self):
        self.assertEqual(dfr.round_settle_ticks(30, 2), 30)
        self.assertEqual(dfr.round_settle_ticks(31, 2), 32)
        self.assertEqual(dfr.round_settle_ticks(0, 2), 0)
        with self.assertRaises(ValueError):
            dfr.round_settle_ticks(-1, 2)
        with self.assertRaises(ValueError):
            dfr.validate_refresh_range(50, 30)

    def test_refresh_due_only_between_segments(self):
        schedule = dfr.DetectionFarRefreshSchedule(refresh_cfg(), 150, STRIDE, seed=1, route_key="Town12/5")
        ends = [end for _s, end in schedule.planned_bounds]
        self.assertEqual(ends[-1], 149)
        due = [f for f in range(150) if schedule.refresh_due(f)]
        self.assertEqual(due, ends[:-1])                                       # never after the last segment
        self.assertEqual(schedule.extra_simulation_ticks, len(due) * schedule.settle_ticks)

    def test_crosses_boundary_helper(self):
        segments = [{"start_frame": 0, "end_frame": 39}, {"start_frame": 40, "end_frame": 79}]
        self.assertFalse(dfr.crosses_refresh_boundary(38, 39, segments))
        self.assertTrue(dfr.crosses_refresh_boundary(39, 40, segments))


# ============================================================
# Real manager + real schedule, collect_dataset.py tick order
# ============================================================

class RefreshMotionManager(motion_t.MotionManager):
    pass


def run_refresh(manager, schedule, saved_total, skip_ticks=0, recorder=None, on_tick=None):
    """
    collect_dataset.py loop: control -> step_motion -> world.tick (ego moves)
    -> sample tick (record / skip / settle) -> update (4 ticks) -> refresh.
    Returns a dict with per-saved-frame records and hidden-tick info.
    """

    records, hidden_samples, refresh_ticks = [], [], []
    annotations = None
    saved = 0
    total_ticks = skip_ticks + saved_total * STRIDE + schedule.extra_simulation_ticks
    update_ticks = manager.det.UPDATE_INTERVAL_TICKS

    for tick in range(total_ticks):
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
                hidden_samples.append(tick)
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
            records.append({
                "frame": frame_id, "tick": tick, "carla": carla_frame,
                "actor_ids": sorted(int(m["actor_id"]) for m in manager.managed_actors),
                "blueprints": sorted(m["blueprint_id"] for m in manager.managed_actors),
                "poses": {
                    int(m["actor_id"]): (
                        m["transform"].location.x, m["transform"].location.y,
                        m["transform"].location.z, m["transform"].rotation.yaw,
                    )
                    for m in manager.managed_actors
                },
                "label_ids": sorted(o["actor_id"] for o in annotations["objects"] + annotations["rejected_objects"]),
                "state": state,
            })
            saved += 1

        if tick % update_ticks == 0:
            snapshot = manager.update(
                tick, route_index, visible_valid_count=len(annotations["objects"]),
                next_frame_index=saved, frame_annotations=annotations,
            )
            schedule.note_policy_update(tick, snapshot)

        if record and schedule.refresh_due(frame_id):
            result = manager.refresh_configuration(tick, route_index)
            schedule.begin(frame_id, tick, carla_frame, timestamp, manager.ego.get_transform(), result)
            refresh_ticks.append(tick)

    manager._flush_pending_log()

    return {"records": records, "hidden_samples": hidden_samples, "refresh_ticks": refresh_ticks, "saved": saved}


class ManagerRefreshTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="refresh_mgr_")
        cls.manager = RefreshMotionManager()
        cls.manager.initial_fill(0)
        cls.schedule = dfr.DetectionFarRefreshSchedule(refresh_cfg(), 150, STRIDE, seed=1, route_key="Town12/5")
        cls.recorder = WorldStateRecorder(cls.tmp)
        cls.manager.set_logical_id_resolver(cls.recorder.logical_id_for)
        cls.settle_positions = {}

        def on_tick(manager, tick, in_settle):
            if in_settle:
                cls.settle_positions.setdefault(tick, (
                    manager.ego.transform.location.x,
                    {int(m["actor_id"]): m["transform"].location.x for m in manager.managed_actors},
                ))

        cls.driven = run_refresh(cls.manager, cls.schedule, 150, skip_ticks=100 * STRIDE,
                              recorder=cls.recorder, on_tick=on_tick)
        cls.recorder.finalize()
        cls.meta = cls.schedule.metadata()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def segments(self):
        return self.meta["segments"]

    def test_saved_count_and_segments(self):
        self.assertEqual(self.driven["saved"], 150)
        lengths = [s["num_frames"] for s in self.segments()]
        self.assertEqual(lengths, self.schedule.planned_lengths)
        self.assertTrue(all(30 <= n <= 50 for n in lengths))
        self.assertEqual(self.meta["refresh_count"], len(lengths) - 1)
        self.assertEqual(self.meta["completed_refresh_count"], len(lengths) - 1)

    def test_configuration_really_changes(self):
        """2. After every refresh: no actor id survives, positions / blueprints differ."""

        by_frame = {r["frame"]: r for r in self.driven["records"]}
        for event in self.schedule.events:
            before = by_frame[event["after_frame"]]
            after = by_frame[event["next_frame"]]
            self.assertTrue(before["actor_ids"])
            self.assertTrue(after["actor_ids"])
            self.assertFalse(set(before["actor_ids"]) & set(after["actor_ids"]))
            self.assertEqual(event["removed_vehicles"], len(before["actor_ids"]))
            self.assertEqual(sorted(event["removed_actor_ids"]), before["actor_ids"])
            self.assertGreater(event["spawned_vehicles"], 0)
            # Ego-relative layout differs (positions not just shifted along).
            ego_before = event["ego_at_refresh"]["x"]
            rel_before = sorted(round(p[0] - ego_before, 1) for p in before["poses"].values())
            ego_after = event["ego_at_next_frame"]["x"]
            rel_after = sorted(round(p[0] - ego_after, 1) for p in after["poses"].values())
            self.assertNotEqual(rel_before, rel_after)
        despawns = [e for e in self.manager.all_log if e["event"] == "despawn" and e["reason"] == "refresh"]
        self.assertEqual(len(despawns), sum(e["removed_vehicles"] for e in self.schedule.events))
        refresh_spawns = [e for e in self.manager.all_log if e["event"] == "spawn" and "refresh_index" in e]
        self.assertEqual(len(refresh_spawns), sum(e["spawned_vehicles"] for e in self.schedule.events))
        for e in refresh_spawns:
            self.assertGreaterEqual(e["distance_m"], 40.0)
            self.assertLessEqual(e["distance_m"], 90.0)
            self.assertEqual(e["direction"], "same")

    def test_band_targets_used_for_refill(self):
        for event in self.schedule.events:
            bands = Counter(event["spawned_by_band"])
            for band in self.manager.bands:
                self.assertLessEqual(bands.get(band["name"], 0), band["target"])
            self.assertLessEqual(event["spawned_vehicles"], 10)

    def test_settle_moves_ego_and_vehicles(self):
        """5. Ego and refreshed vehicles move during settle; policy updates and hidden samples run."""

        for event in self.schedule.events:
            settle = event["settle"]
            self.assertEqual(settle["actual_settle_ticks"], self.schedule.settle_ticks)
            self.assertEqual(settle["ticks_run"], self.schedule.settle_ticks)
            self.assertEqual(settle["hidden_sensor_samples"], self.schedule.settle_ticks // STRIDE)
            self.assertGreater(settle["policy_updates"], 0)
            expected_ego = (self.schedule.settle_ticks + STRIDE) * DT * EGO_SPEED
            self.assertAlmostEqual(settle["ego_displacement_m"], expected_ego, places=6)
            moved = settle["vehicle_displacement_m"]
            self.assertGreater(moved["count"], 0)
            self.assertGreater(moved["min"], 0.5 * expected_ego)
        # Raw per-tick check: positions differ between first and last settle tick.
        ticks = sorted(self.settle_positions)
        self.assertGreater(self.settle_positions[ticks[-1]][0], self.settle_positions[ticks[0]][0])

    def test_world_state_per_segment_and_replay_source(self):
        """7/8. world_state == bookkeeping per saved frame; reader yields each segment's set unchanged."""

        reader = WorldStateReader(self.tmp)
        self.assertEqual(len(reader), 150)
        records = self.driven["records"]
        logical_by_segment = []
        for segment in self.segments():
            logical = set()
            for frame in range(segment["start_frame"], segment["end_frame"] + 1):
                state = reader.load_frame(frame)
                rec = records[frame]
                self.assertEqual(state["carla_frame"], rec["carla"])
                self.assertEqual(len(state["actors"]), len(rec["actor_ids"]))
                for key, actor in state["actors"].items():
                    canonical = reader.actors[int(key)]["canonical_actor_id"]
                    x, y, z, yaw = rec["poses"][canonical]
                    t = actor["transform"]
                    self.assertEqual((t["x"], t["y"], t["z"], t["yaw"]), (x, y, z, yaw))
                    logical.add(int(key))
                # Labels describe the same actors as world_state (same tick).
                self.assertTrue(set(rec["label_ids"]) <= set(rec["actor_ids"]))
            logical_by_segment.append(logical)
        for a, b in zip(logical_by_segment, logical_by_segment[1:]):
            self.assertFalse(a & b)                                      # new logical ids after a refresh
        for event in self.schedule.events:
            first = reader.load_frame(event["next_frame"])
            last = reader.load_frame(event["after_frame"])
            self.assertEqual(set(first["spawned"]), {int(k) for k in first["actors"]})
            self.assertEqual(set(first["removed"]), {int(k) for k in last["actors"]})

    def test_saved_frames_never_in_settle_and_skip_respected(self):
        """3/9. Saved ticks avoid hidden windows; the skip consumed no period."""

        hidden = set(self.driven["hidden_samples"])
        saved_ticks = [r["tick"] for r in self.driven["records"]]
        self.assertFalse(hidden & set(saved_ticks))
        self.assertEqual(saved_ticks[0], 100 * STRIDE)
        self.assertEqual(self.segments()[0]["start_frame"], 0)
        self.assertEqual(self.segments()[0]["num_frames"], self.schedule.planned_lengths[0])
        for tick in self.driven["refresh_ticks"]:
            self.assertIn(tick, saved_ticks)

    def test_summary_has_refresh_block(self):
        stats = self.manager.collect_statistics()
        self.assertEqual(stats["refresh"]["refresh_count"], len(self.schedule.events))
        self.assertEqual(self.manager.despawn_reasons["refresh"], stats["refresh"]["removed_total"])
        self.assertEqual(stats["refresh"]["removed_total"], sum(e["removed_vehicles"] for e in self.schedule.events))

    def test_events_file(self):
        path = self.schedule.write_events(self.tmp)
        with open(path) as f:
            data = json.load(f)
        self.assertEqual(len(data["events"]), len(self.schedule.events))
        self.assertTrue(all("_spawn_positions" not in e for e in data["events"]))
        self.assertEqual(data["segments"][-1]["end_frame"], 149)


class AvoidanceTest(unittest.TestCase):

    def test_blueprint_redraw_avoids_previous(self):
        manager = RefreshMotionManager()
        pool = [bp.id for bp in manager.blueprint_pools["vehicle"]]
        manager._refresh_avoid = {
            "blueprints": set(pool[:-1]), "positions": [], "max_redraws": 50,
            "position_avoid_m": 0.0, "stats": Counter(),
        }
        picks = Counter(manager.choose_blueprint("vehicle").id for _ in range(50))
        self.assertEqual(set(picks), {pool[-1]})
        # Whole pool avoided -> plain draw, no redraws.
        manager._refresh_avoid["blueprints"] = set(pool)
        manager._refresh_avoid["stats"] = Counter()
        manager.choose_blueprint("vehicle")
        self.assertEqual(manager._refresh_avoid["stats"]["blueprint_redraws"], 0)

    def test_no_avoid_state_keeps_rng_stream(self):
        a, b = RefreshMotionManager(), RefreshMotionManager()
        b._refresh_avoid = None
        self.assertEqual(
            [a.choose_blueprint("vehicle").id for _ in range(20)],
            [b.choose_blueprint("vehicle").id for _ in range(20)],
        )

    def test_position_avoidance_soft(self):
        manager = RefreshMotionManager()
        manager.initial_fill(0)
        context = manager._make_context(0)
        candidates = manager.far_candidates(context, 40.0, 90.0)
        self.assertTrue(candidates)
        slot, dist = manager._candidate_slot_distance(candidates[0], context)
        manager._refresh_avoid = {
            "blueprints": set(), "positions": [(slot, dist)], "max_redraws": 8,
            "position_avoid_m": 6.0, "stats": Counter(),
        }
        kept = manager.far_candidates(context, 40.0, 90.0)
        self.assertLess(len(kept), len(candidates))
        self.assertNotIn(candidates[0], kept)
        # Everything blocked -> falls back to all candidates (never fewer spawn options than none).
        manager._refresh_avoid["positions"] = [
            manager._candidate_slot_distance(i, context) for i in candidates
        ]
        manager._refresh_avoid["position_avoid_m"] = 1000.0
        self.assertEqual(manager.far_candidates(context, 40.0, 90.0), candidates)
        self.assertEqual(manager._refresh_avoid["stats"]["position_fallbacks"], 1)


class SpawnLogTest(unittest.TestCase):
    """Refresh spawn-log entries get the world_state logical id (not None) despite the settle-tick update."""

    class PlainLogManager(RefreshMotionManager):
        # The real (inherited) flush writing detection_spawn_log.jsonl.
        _flush_pending_log = motion_t.dfm.DetectionFarMotionManager._flush_pending_log

    def test_refresh_spawns_logged_with_logical_ids(self):
        tmp = tempfile.mkdtemp(prefix="refresh_log_")
        try:
            manager = self.PlainLogManager()
            manager.open_outputs(tmp)
            manager.initial_fill(0)
            recorder = WorldStateRecorder(os.path.join(tmp, "geometry"))
            manager.set_logical_id_resolver(recorder.logical_id_for)
            schedule = dfr.DetectionFarRefreshSchedule(refresh_cfg(), 100, STRIDE, seed=2)
            run_refresh(manager, schedule, 100, recorder=recorder)
            manager.close_outputs()
            with open(os.path.join(tmp, "detection_spawn_log.jsonl")) as f:
                entries = [json.loads(line) for line in f]
            refresh_spawns = [
                e for e in entries
                if e["event"] == "spawn" and "refresh_index" in e and not e.get("rolled_back")
            ]
            self.assertEqual(len(refresh_spawns), sum(e["spawned_vehicles"] for e in schedule.events))
            rollbacks = [e for e in entries if e["event"] == "despawn" and e["reason"] == "refresh_rollback"]
            self.assertEqual(len(rollbacks), sum(e["rolled_back_vehicles"] for e in schedule.events))
            self.assertEqual(
                len(rollbacks),
                sum(1 for e in entries if e["event"] == "spawn" and e.get("rolled_back")),
            )
            recorded = {v["canonical_actor_id"]: k for k, v in recorder.registry.items()}
            for e in refresh_spawns:
                if e["actor_id"] in recorded:
                    self.assertEqual(e["logical_id"], recorded[e["actor_id"]])
            self.assertTrue(any(e["logical_id"] is not None for e in refresh_spawns))
            refresh_despawns = [e for e in entries if e["event"] == "despawn" and e["reason"] == "refresh"]
            self.assertEqual(len(refresh_despawns), sum(e["removed_vehicles"] for e in schedule.events))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class ShortageTest(unittest.TestCase):

    def test_impossible_targets_terminate(self):
        """11. Targets far above capacity: refresh returns (bounded retries), run completes, no forced spawn."""

        local = motion_t.motion_cfg()
        local.DETECTION_FAR.DISTANCE_BANDS = ((40.0, 55.0, 30), (55.0, 70.0, 30), (70.0, 90.0, 40))
        manager = RefreshMotionManager(local_cfg=local)
        manager.initial_fill(0)
        schedule = dfr.DetectionFarRefreshSchedule(refresh_cfg(), 90, STRIDE, seed=3)
        run = run_refresh(manager, schedule, 90)
        self.assertEqual(run["saved"], 90)
        self.assertTrue(schedule.events)
        for event in schedule.events:
            self.assertLess(event["spawned_vehicles"], 100)
            self.assertTrue(event["spawn_failures_by_band"])
            self.assertTrue(event["spawn_rejections"])
        # Spawn rules still hold for every refreshed vehicle (no overlap in a lane slot gap).
        for e in manager.all_log:
            if e["event"] == "spawn":
                self.assertGreaterEqual(e["distance_m"], 40.0)

    def test_zero_capacity(self):
        """No placeable candidate: the refresh fails and the previous vehicles stay (never an empty scene)."""

        local = motion_t.motion_cfg()
        manager = RefreshMotionManager(local_cfg=local)
        manager.initial_fill(0)
        before = [m["actor_id"] for m in manager.managed_actors]
        self.assertTrue(before)
        manager.far_candidates = lambda context, lo, hi: []
        result = manager.refresh_configuration(0, 0)
        self.assertEqual(result["spawned"], 0)
        self.assertEqual(result["refresh_status"], "failed")
        self.assertEqual([m["actor_id"] for m in manager.managed_actors], before)


# ============================================================
# Pipeline: real generate_canonical_geometry() with fakes
# ============================================================

class QueueWorld(skip_t.FakeWorld):
    """Sensors emit only on 10 Hz sensor ticks counted from the loop start (rig.clear_queues())."""

    def __init__(self, trace, ego_box):
        super().__init__(trace, ego_box)
        self.loop_first = None
        self.sensor_frames = []

    def tick(self):
        frame = super().tick()
        if self.loop_first is not None and (frame - self.loop_first) % STRIDE == 0:
            self.sensor_frames.append(frame)
        return frame


class QueueRig(skip_t.FakeRig):
    def __init__(self, world, trace):
        self.world = world
        self.trace = trace
        self.spawns = 0

    def spawn(self, profile):
        self.spawns += 1
        self.trace.append(("rig_spawn", profile))
        return self

    def clear_queues(self):
        self.world.sensor_frames = []
        self.world.loop_first = self.world.frame + 1


class QueueCollector(skip_t.FakeCollector):
    def __init__(self, trace, world):
        super().__init__(trace)
        self.world = world

    def collect_frame(self, carla_frame):
        queue = self.world.sensor_frames
        discarded = []
        while queue and queue[0] < carla_frame:
            discarded.append(queue.pop(0))
        if not queue or queue[0] != carla_frame:
            raise RuntimeError(f"no sensor packet for CARLA {carla_frame} (queue {queue[:3]})")
        queue.pop(0)
        self.trace.append(("collect", carla_frame))
        self.trace.append(("discarded", carla_frame, tuple(discarded)))
        return {"depth": ("depth", carla_frame)}


class FakeMotionManager(skip_t.FakeSpawnManager):
    def __init__(self, trace, *a, **kw):
        super().__init__(trace)
        self.next_id = 100
        self.refresh_calls = []
        self.managed_actors = self._new_set(0)

    def _new_set(self, tick):
        out = []
        for i in range(5):
            out.append({
                "actor_id": self.next_id, "blueprint_id": f"vehicle.bp{self.next_id % 7}",
                "transform": _ns(location=_ns(x=45.0 + 9.0 * i + (tick % 7), y=0.0)),
            })
            self.next_id += 1
        return out

    def step_motion(self, tick, route_index):
        self.trace.append(("step_motion", tick))
        for m in self.managed_actors:
            m["transform"].location.x += 0.4

    def kinematic_velocity_of(self, actor_id):
        return None

    def refresh_configuration(self, tick, route_index, **kw):
        self.trace.append(("refresh", tick, kw))
        old = self.managed_actors
        self.managed_actors = self._new_set(tick)
        self.refresh_calls.append(tick)
        return {
            "removed": len(old), "spawned": len(self.managed_actors),
            "removed_actor_ids": [m["actor_id"] for m in old],
            "spawned_actor_ids": [m["actor_id"] for m in self.managed_actors],
            "spawn_positions": {m["actor_id"]: (m["transform"].location.x, 0.0) for m in self.managed_actors},
        }

    def update(self, tick, route_index, visible_valid_count=0, rejected_annotation_count=0,
               next_frame_index=None, frame_annotations=None):
        self.trace.append(("policy_update", tick, route_index, visible_valid_count,
                           next_frame_index, frame_annotations))
        return {"spawned": 1 if tick % 8 == 0 else 0, "despawned": 0, "target": 10, "managed": len(self.managed_actors)}


class _WorldStateIds(skip_t.FakeWorldState):
    def record_frame(self, frame_id, carla_frame, timestamp, snapshot, ego, managed_actors):
        self.trace.append(("world_state", frame_id, carla_frame))
        self.trace.append(("world_state_ids", frame_id, tuple(m["actor_id"] for m in managed_actors)))


def run_pipeline(trace, *, max_frames, skip=0, motion=True, refresh=True, policy="detection_far",
                 settle=None, keep_dir=None):
    ego_box, restore_base = skip_t.install_fakes(collect_dataset, trace)
    world = QueueWorld(trace, ego_box)
    rig = QueueRig(world, trace)
    managers = []

    def make_manager(*a, **kw):
        managers.append(FakeMotionManager(trace, *a, **kw))
        return managers[-1]

    overrides = {
        "SensorRig": lambda *a, **kw: rig,
        "Collector": lambda *a, **kw: QueueCollector(trace, world),
        "DetectionFarMotionManager": make_manager,
        "WorldStateRecorder": lambda *a, **kw: _WorldStateIds(trace),
    }
    saved = {name: getattr(collect_dataset, name) for name in overrides}
    for name, value in overrides.items():
        setattr(collect_dataset, name, value)

    flags = (cfg.DETECTION_FAR_MOTION.ENABLED, deepcopy(cfg.DETECTION_FAR_REFRESH))
    cfg.DETECTION_FAR_MOTION.ENABLED = motion
    cfg.DETECTION_FAR_REFRESH.ENABLED = refresh
    if settle is not None:
        cfg.DETECTION_FAR_REFRESH.SETTLE_TICKS = settle
    tmp = keep_dir or tempfile.mkdtemp(prefix="refresh_pipe_")

    try:
        result = collect_dataset.generate_canonical_geometry(
            world=world, client=_ns(set_timeout=lambda t: None), traffic_manager=None,
            town="Town12", route_id=5, dense_route=[None] * 100000,
            source_condition="day_clear", planned_conditions=["day_clear"],
            route_path=os.path.join(tmp, "route_5"), max_frames=max_frames, truncate_ok=True,
            skip_initial_frames=skip, background_policy=policy,
        )
        events_path = os.path.join(tmp, "route_5", "geometry", dfr.REFRESH_EVENTS_FILENAME)
        events = None
        if os.path.isfile(events_path):
            with open(events_path) as f:
                events = json.load(f)
        return {"result": result, "events": events, "managers": managers, "rig": rig, "world": world}
    finally:
        cfg.DETECTION_FAR_MOTION.ENABLED = flags[0]
        cfg.DETECTION_FAR_REFRESH = flags[1]
        for name, value in saved.items():
            setattr(collect_dataset, name, value)
        restore_base()
        if keep_dir is None:
            shutil.rmtree(tmp, ignore_errors=True)


class PipelineRefreshTest(unittest.TestCase):

    SKIP = 100
    SAVE = 150

    @classmethod
    def setUpClass(cls):
        cls.trace = skip_t.Trace()
        cls.out = run_pipeline(cls.trace, max_frames=cls.SAVE, skip=cls.SKIP)
        cls.extra = cls.trace.of("sequence_json")[-1][1]
        cls.meta = cls.extra[dfr.REFRESH_KEY]
        cls.segments = cls.meta["segments"]
        cls.settle = cls.meta["settle_ticks"]
        cls.saved = {e[1]: e[2] for e in cls.trace.of("save_frame")}

    def hidden_carla_frames(self):
        frames = set()
        for event in self.out["events"]["events"]:
            start = event["refresh_carla_frame"] + STRIDE
            frames.update(range(start, start + self.settle))
        return frames

    def test_exact_saved_count_and_contiguous_ids(self):
        self.assertEqual(self.out["result"]["frames"], self.SAVE)
        for kind in ("save_frame", "metadata", "world_state"):
            self.assertEqual([e[1] for e in self.trace.of(kind)], list(range(self.SAVE)), kind)
        self.assertEqual([e[1] for e in self.trace.of("annotation") if e[3]], list(range(self.SAVE)))

    def test_segment_lengths(self):
        """1. 30..50 saved frames per segment, covering 0..max_frames-1."""

        lengths = [s["num_frames"] for s in self.segments]
        self.assertEqual(sum(lengths), self.SAVE)
        self.assertTrue(all(30 <= n <= 50 for n in lengths), lengths)
        self.assertEqual(lengths, self.meta["planned_segment_lengths"])
        self.assertEqual(self.segments[0]["start_frame"], 0)
        self.assertEqual(self.segments[-1]["end_frame"], self.SAVE - 1)
        for a, b in zip(self.segments, self.segments[1:]):
            self.assertEqual(b["start_frame"], a["end_frame"] + 1)
            self.assertEqual(b["carla_frame_start"] - a["carla_frame_end"], STRIDE + self.settle)

    def test_refresh_only_at_segment_end_and_not_after_last(self):
        """3 / 12."""

        refresh_ticks = [e[1] for e in self.trace.of("refresh")]
        self.assertEqual(len(refresh_ticks), len(self.segments) - 1)
        self.assertEqual(self.meta["refresh_count"], len(self.segments) - 1)
        # Each refresh comes right after the save of a segment's last frame and
        # before the next save in the trace order.
        order = [e for e in self.trace if e[0] in ("save_frame", "refresh")]
        for i, event in enumerate(order):
            if event[0] == "refresh":
                previous = order[i - 1]
                self.assertEqual(previous[0], "save_frame")
                self.assertIn(previous[1], [s["end_frame"] for s in self.segments[:-1]])
                if i + 1 < len(order):
                    self.assertEqual(order[i + 1][0], "save_frame")
                    self.assertEqual(order[i + 1][1], previous[1] + 1)
        # Nothing after the last segment.
        last_save_idx = max(i for i, e in enumerate(self.trace) if e[0] == "save_frame")
        self.assertFalse([e for e in self.trace[last_save_idx:] if e[0] == "refresh"])
        # cfg knobs forwarded.
        kw = self.trace.of("refresh")[0][2]
        self.assertEqual(kw["blueprint_redraws"], cfg.DETECTION_FAR_REFRESH.BLUEPRINT_REDRAWS)

    def test_no_files_written_during_settle(self):
        """4."""

        hidden = self.hidden_carla_frames()
        self.assertEqual(len(hidden), self.settle * (len(self.segments) - 1))
        for kind in ("save_frame", "metadata", "world_state", "frame_stats"):
            carla = {e[2] for e in self.trace.of(kind)}
            self.assertFalse(carla & hidden, kind)
        written = {e[2] for e in self.trace.of("annotation") if e[3]}
        self.assertFalse(written & hidden)
        computed = [e for e in self.trace.of("annotation") if not e[3] and e[2] in hidden]
        self.assertEqual(len(computed), (self.settle // STRIDE) * (len(self.segments) - 1))

    def test_settle_drives_ego_motion_and_policy(self):
        """5."""

        hidden = self.hidden_carla_frames()
        first_loop = self.out["world"].loop_first
        hidden_ticks = {f - first_loop for f in hidden}
        motion_ticks = {e[1] for e in self.trace.of("step_motion")}
        self.assertTrue(hidden_ticks <= motion_ticks)
        update_ticks = {e[1] for e in self.trace.of("policy_update")}
        self.assertTrue(update_ticks & hidden_ticks)
        for event in self.out["events"]["events"]:
            settle = event["settle"]
            self.assertTrue(event["completed"])
            self.assertEqual(settle["actual_settle_ticks"], self.settle)
            self.assertEqual(settle["ticks_run"], self.settle)
            self.assertGreater(settle["ego_displacement_m"], 0.0)
            self.assertGreater(settle["vehicle_displacement_m"]["min"], 0.0)
            self.assertGreater(settle["policy_updates"], 0)
            self.assertNotEqual(event["ego_at_refresh"], event["ego_at_next_frame"])
        # No sensor respawn (one rig for the whole run).
        self.assertEqual(len(self.trace.of("rig_spawn")), 1)

    def test_sensor_frames_continue_after_settle(self):
        """6. Every packet is the exact capture frame; nothing from before a boundary is left over."""

        collects = [e[1] for e in self.trace.of("collect")]
        self.assertEqual(collects, sorted(collects))
        self.assertEqual(len(collects), self.SKIP + self.SAVE + len(self.hidden_carla_frames()) // STRIDE)
        # No backlog: no packet was ever skipped (hidden samples were consumed).
        self.assertTrue(all(e[2] == () for e in self.trace.of("discarded")))
        for event in self.out["events"]["events"]:
            hidden = event["settle"]["hidden_sample_carla_frames"]
            self.assertEqual(len(hidden), self.settle // STRIDE)
            self.assertLess(max(hidden), event["next_carla_frame"])
            self.assertGreater(min(hidden), event["refresh_carla_frame"])
            self.assertEqual(self.saved[event["next_frame"]], event["next_carla_frame"])

    def test_modalities_share_carla_frame(self):
        """7."""

        reference = self.saved
        for kind in ("metadata", "world_state", "frame_stats"):
            self.assertEqual({e[1]: e[2] for e in self.trace.of(kind)}, reference, kind)
        self.assertEqual({e[1]: e[2] for e in self.trace.of("annotation") if e[3]}, reference)
        for segment in self.segments:
            self.assertEqual(reference[segment["start_frame"]], segment["carla_frame_start"])
            self.assertEqual(reference[segment["end_frame"]], segment["carla_frame_end"])

    def test_world_state_actor_ids_change_at_boundaries_only(self):
        ids = {e[1]: set(e[2]) for e in self.trace.of("world_state_ids")}
        for segment in self.segments:
            frames = range(segment["start_frame"], segment["end_frame"] + 1)
            self.assertEqual(len({frozenset(ids[f]) for f in frames}), 1)
        for a, b in zip(self.segments, self.segments[1:]):
            self.assertFalse(ids[a["end_frame"]] & ids[b["start_frame"]])

    def test_skip_unaffected(self):
        """9."""

        info = self.extra["initial_skip"]
        self.assertEqual(info["collection_start"]["skip_samples_driven"], self.SKIP)
        self.assertEqual(info["collection_start"]["carla_frame"], self.saved[0])
        self.assertEqual(self.segments[0]["simulation_tick_start"], self.SKIP * STRIDE)
        self.assertEqual(self.segments[0]["num_frames"], self.meta["planned_segment_lengths"][0])

    def test_metadata_fields(self):
        """sequence.json block + events file."""

        for key in ("refresh_enabled", "min_frames", "max_frames", "settle_ticks", "refresh_count",
                    "segments", "refreshes", "replay_hold_ticks", "replay_hold_frames", "temporal_continuity"):
            self.assertIn(key, self.meta)
        self.assertEqual((self.meta["min_frames"], self.meta["max_frames"]), (30, 50))
        self.assertEqual(self.meta["replay_hold_frames"], [s["start_frame"] for s in self.segments[1:]])
        for r in self.meta["refreshes"]:
            for key in ("ego_at_refresh", "ego_at_next_frame", "removed_vehicles", "spawned_vehicles",
                        "actual_settle_ticks"):
                self.assertIsNotNone(r[key], key)
        self.assertEqual(len(self.out["events"]["events"]), self.meta["refresh_count"])


class PipelineEdgeTest(unittest.TestCase):

    def test_settle_rounded_to_stride(self):
        trace = skip_t.Trace()
        out = run_pipeline(trace, max_frames=80, settle=31)
        meta = trace.of("sequence_json")[-1][1][dfr.REFRESH_KEY]
        self.assertEqual(meta["settle_ticks_requested"], 31)
        self.assertEqual(meta["settle_ticks"], 32)
        self.assertEqual(out["result"]["frames"], 80)
        for event in out["events"]["events"]:
            self.assertEqual(event["settle"]["actual_settle_ticks"], 32)

    def test_short_run_no_refresh(self):
        trace = skip_t.Trace()
        out = run_pipeline(trace, max_frames=25)
        self.assertEqual(out["result"]["frames"], 25)
        self.assertFalse(trace.of("refresh"))
        meta = trace.of("sequence_json")[-1][1][dfr.REFRESH_KEY]
        self.assertEqual(meta["refresh_count"], 0)
        self.assertFalse(meta["planned_lengths_in_range"])

    def test_route_completed_mid_segment(self):
        skip_t.FakeController.complete_at_step = 2 * 70
        try:
            trace = skip_t.Trace()
            out = run_pipeline(trace, max_frames=150)
        finally:
            skip_t.FakeController.complete_at_step = None
        frames = out["result"]["frames"]
        self.assertLess(frames, 150)
        meta = trace.of("sequence_json")[-1][1][dfr.REFRESH_KEY]
        self.assertEqual(meta["segments"][-1]["end_frame"], frames - 1)


class DisabledModeTest(unittest.TestCase):
    """10. No flag -> no settle, no refresh, no metadata key, loop length unchanged."""

    def _run(self, **kw):
        trace = skip_t.Trace()
        out = run_pipeline(trace, **kw)
        return trace, out

    def test_motion_without_refresh(self):
        trace, out = self._run(max_frames=120, skip=10, refresh=False)
        self.assertEqual(out["result"]["frames"], 120)
        self.assertFalse(trace.of("refresh"))
        self.assertNotIn(dfr.REFRESH_KEY, trace.of("sequence_json")[-1][1])
        self.assertIsNone(out["events"])
        saved = [e[2] for e in trace.of("save_frame")]
        self.assertEqual(saved, list(range(saved[0], saved[0] + 120 * STRIDE, STRIDE)))
        self.assertEqual(len(trace.of("step_motion")), (10 + 120) * STRIDE)

    def test_refresh_flag_ignored_without_motion(self):
        # Static detection_far: FakeSpawnManager has no refresh hook; enabling
        # cfg refresh without motion must not touch the loop.
        trace, out = self._run(max_frames=60, motion=False, refresh=True)
        self.assertFalse(trace.of("refresh"))
        self.assertFalse(trace.of("step_motion"))
        self.assertNotIn(dfr.REFRESH_KEY, trace.of("sequence_json")[-1][1])

    def test_other_policies(self):
        for policy in ("detection",):
            trace, out = self._run(max_frames=40, refresh=True, policy=policy)
            self.assertEqual(out["result"]["frames"], 40)
            self.assertFalse(trace.of("refresh"))
            self.assertNotIn(dfr.REFRESH_KEY, trace.of("sequence_json")[-1][1])

    def test_motion_manager_summary_unchanged_without_refresh(self):
        manager = RefreshMotionManager()
        manager.initial_fill(0)
        motion_t.run_motion(manager, 200)
        self.assertNotIn("refresh", manager.collect_statistics())
        self.assertNotIn("refresh", manager.despawn_reasons)


# ============================================================
# Weather replay hold
# ============================================================

class FakeReplayer:
    def __init__(self, trace, world):
        self.trace = trace
        self.world = world
        self.ego = _ns(id=1)
        self.actors = {}
        self.ego_errors = _ns(position_max=0.0)

    def start(self, frame):
        pass

    def apply_frame(self, state):
        self.actors = {int(k): v for k, v in state["actors"].items()}
        self.world.applied = state["frame_id"]
        self.trace.append(("apply", state["frame_id"], tuple(sorted(self.actors)),
                           tuple(sorted((int(k), v["transform"]["x"]) for k, v in state["actors"].items()))))

    def verify_frame(self, state):
        self.trace.append(("verify", state["frame_id"], self.world.applied, self.world.frame))

    def summary(self):
        zero = {"position_max_m": 0.0}
        return {"passed": True, "ego": zero, "vehicle_like_actors": zero, "pedestrians": zero,
                "ignored_non_visible_pedestrian_mismatches": {"samples": 0}}

    def destroy_all(self):
        pass


class ReplayWorld:
    def __init__(self, trace):
        self.trace = trace
        self.frame = 9000
        self.applied = None

    def tick(self):
        self.frame += 1
        self.trace.append(("rtick", self.frame, self.applied))
        return self.frame


class ReplayCollector:
    def __init__(self, trace, world):
        self.trace = trace
        self.world = world

    def collect_frame(self, carla_frame):
        return {name: _ns(width=8, height=4, frame=carla_frame) for name in ("rgb_left", "rgb_right")}

    def save_frame(self, frame_id, packet):
        self.trace.append(("rsave", frame_id, packet["rgb_left"].frame, self.world.applied))

    def close(self):
        pass


def run_replay(geometry_root, route_path):
    trace = skip_t.Trace()
    world = ReplayWorld(trace)
    captured = {}
    fakes = {
        "apply_weather": lambda world, condition: None,
        "WorldStateReplayer": lambda *a, **kw: FakeReplayer(trace, world),
        "NonVisiblePedestrianFilter": lambda root: None,
        "SensorRig": lambda *a, **kw: _ns(spawn=lambda profile: _ns(clear_queues=lambda: None, destroy=lambda: None)),
        "get_sensor_actors": lambda rig: {},
        "build_calibration": lambda **kw: {},
        "compare_calibration": lambda a, b, tolerance=None: {"equal": True, "max_abs_difference": 0.0},
        "Collector": lambda *a, **kw: ReplayCollector(trace, world),
        "log_world_sensors": lambda *a, **kw: None,
        "log_runtime_weather": lambda *a, **kw: None,
        "count_files": lambda d, ext: len(trace.of("rsave")),
        "check_condition_frames": lambda d, n: {"ok": len(trace.of("rsave")) == n},
        "write_condition_json": lambda *a, **kw: captured.update(kw),
        "mark_complete": lambda *a, **kw: None,
    }
    saved = {name: getattr(collect_dataset, name) for name in fakes}
    for name, value in fakes.items():
        setattr(collect_dataset, name, value)
    try:
        collect_dataset.replay_condition(
            world, _ns(set_timeout=lambda t: None), WorldStateReader(geometry_root), {},
            "night_clear", "day_clear", route_path,
        )
    finally:
        for name, value in saved.items():
            setattr(collect_dataset, name, value)
    return trace, captured


class ReplayHoldTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="refresh_replay_")
        cls.route = os.path.join(cls.tmp, "route_5")
        cls.geometry = os.path.join(cls.route, "geometry")
        os.makedirs(cls.geometry)
        manager = RefreshMotionManager()
        manager.initial_fill(0)
        cls.schedule = dfr.DetectionFarRefreshSchedule(refresh_cfg(), 120, STRIDE, seed=5, route_key="Town12/5")
        recorder = WorldStateRecorder(cls.geometry)
        manager.set_logical_id_resolver(recorder.logical_id_for)
        run_refresh(manager, cls.schedule, 120, recorder=recorder)
        recorder.finalize()
        cls.meta = cls.schedule.metadata()
        with open(os.path.join(cls.geometry, "sequence.json"), "w") as f:
            json.dump({"collection_mode": "detection_far", dfr.REFRESH_KEY: cls.meta}, f)
        cls.trace, cls.captured = run_replay(cls.geometry, cls.route)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_hold_frames_loaded(self):
        holds = dfr.load_replay_holds(self.geometry, STRIDE)
        self.assertEqual(sorted(holds), [s["start_frame"] for s in self.meta["segments"][1:]])
        self.assertTrue(all(v == self.meta["settle_ticks"] for v in holds.values()))

    def test_saved_frames_match_geometry(self):
        saves = self.trace.of("rsave")
        self.assertEqual([e[1] for e in saves], list(range(120)))
        self.assertTrue(all(e[1] == e[3] for e in saves))       # captured with its own world_state applied

    def test_replay_uses_recorded_world_state_per_segment(self):
        """8. Same actor set / transforms as the geometry for every frame (no resampling)."""

        reader = WorldStateReader(self.geometry)
        applies = [e for e in self.trace.of("apply") if e[1] is not None]
        last_by_frame = {}
        for e in applies:
            last_by_frame[e[1]] = e
        for frame in range(120):
            state = reader.load_frame(frame)
            e = last_by_frame[frame]
            self.assertEqual(e[2], tuple(sorted(int(k) for k in state["actors"])))
            self.assertEqual(e[3], tuple(sorted((int(k), v["transform"]["x"]) for k, v in state["actors"].items())))
        for a, b in zip(self.meta["segments"], self.meta["segments"][1:]):
            self.assertFalse(set(last_by_frame[a["end_frame"]][2]) & set(last_by_frame[b["start_frame"]][2]))

    def test_hold_ticks_and_capture_phase(self):
        saves = {e[1]: e[2] for e in self.trace.of("rsave")}
        holds = dfr.load_replay_holds(self.geometry, STRIDE)
        for frame in range(1, 120):
            gap = saves[frame] - saves[frame - 1]
            self.assertEqual(gap, STRIDE + holds.get(frame, 0), frame)
        self.assertTrue(all((f - saves[0]) % STRIDE == 0 for f in saves.values()))
        # Hold ticks run on the new segment's state (never the previous one).
        for frame in holds:
            ticks = [e for e in self.trace.of("rtick") if saves[frame - 1] < e[1] <= saves[frame]]
            self.assertEqual(len(ticks), STRIDE + holds[frame])
            self.assertTrue(all(e[2] == frame for e in ticks))
        self.assertEqual(
            self.captured["replay_validation"]["detection_far_refresh_hold"]["frames"], sorted(holds),
        )

    def test_no_hold_without_refresh_block(self):
        with open(os.path.join(self.geometry, "sequence.json"), "w") as f:
            json.dump({"collection_mode": "detection_far"}, f)
        try:
            self.assertEqual(dfr.load_replay_holds(self.geometry, STRIDE), {})
            trace, captured = run_replay(self.geometry, self.route)
            saves = [e[2] for e in trace.of("rsave")]
            self.assertTrue(all(b - a == STRIDE for a, b in zip(saves, saves[1:])))
            self.assertNotIn("detection_far_refresh_hold", captured["replay_validation"])
        finally:
            with open(os.path.join(self.geometry, "sequence.json"), "w") as f:
                json.dump({"collection_mode": "detection_far", dfr.REFRESH_KEY: self.meta}, f)


# ============================================================
# CLI / config gating and resume guard
# ============================================================

class CliTest(unittest.TestCase):

    def _args(self, argv):
        old = sys.argv
        try:
            sys.argv = ["collect_dataset.py"] + argv
            return collect_dataset.parse_args()
        finally:
            sys.argv = old

    def _configure(self, argv):
        saved = deepcopy(cfg.DETECTION_FAR_REFRESH)
        try:
            collect_dataset.configure_detection_far_refresh(self._args(argv))
            return deepcopy(cfg.DETECTION_FAR_REFRESH)
        finally:
            cfg.DETECTION_FAR_REFRESH = saved

    def test_defaults(self):
        args = self._args([])
        self.assertFalse(args.detection_far_refresh)
        self.assertIsNone(args.detection_far_refresh_min_frames)
        self.assertFalse(cfg.DETECTION_FAR_REFRESH.ENABLED)
        self.assertEqual(
            (cfg.DETECTION_FAR_REFRESH.MIN_FRAMES, cfg.DETECTION_FAR_REFRESH.MAX_FRAMES,
             cfg.DETECTION_FAR_REFRESH.SETTLE_TICKS), (30, 50, 30),
        )
        self.assertFalse(self._configure([]).ENABLED)

    def test_enabled_only_with_far_motion(self):
        ok = self._configure(["--background-policy", "detection_far", "--detection-far-motion",
                              "--detection-far-refresh", "--detection-far-refresh-min-frames", "35",
                              "--detection-far-refresh-settle-ticks", "40"])
        self.assertTrue(ok.ENABLED)
        self.assertEqual((ok.MIN_FRAMES, ok.MAX_FRAMES, ok.SETTLE_TICKS), (35, 50, 40))
        for argv in (
            ["--background-policy", "detection_far", "--detection-far-refresh"],
            ["--background-policy", "detection", "--detection-far-refresh"],
            ["--detection-far-refresh"],
            ["--background-policy", "detection_far", "--detection-far-motion", "--detection-far-refresh-min-frames", "30"],
            ["--background-policy", "detection_far", "--detection-far-motion", "--detection-far-refresh",
             "--detection-far-refresh-min-frames", "60"],
        ):
            with self.assertRaises(SystemExit, msg=argv):
                self._configure(argv)

    def test_resume_guard(self):
        tmp = tempfile.mkdtemp()
        try:
            route = os.path.join(tmp, "route_5")
            os.makedirs(os.path.join(route, "geometry"))
            path = os.path.join(route, "geometry", "sequence.json")
            with open(path, "w") as f:
                json.dump({"collection_mode": "detection_far", "detection_far_motion": {}}, f)
            collect_dataset.check_detection_far_refresh_compat(route, False)
            with self.assertRaises(RuntimeError):
                collect_dataset.check_detection_far_refresh_compat(route, True)
            with open(path, "w") as f:
                json.dump({"collection_mode": "detection_far", dfr.REFRESH_KEY: {"refresh_enabled": True}}, f)
            collect_dataset.check_detection_far_refresh_compat(route, True)
            with self.assertRaises(RuntimeError):
                collect_dataset.check_detection_far_refresh_compat(route, False)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
