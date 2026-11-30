"""
test_detection_far_refresh_safety_offline.py

Offline tests for the transactional Object Refresh
(DetectionFarMotionManager.refresh_configuration(), detection_far_refresh.py
schedule metadata). Server failure being guarded against (Town12 route_5,
seed 1, 150 frames): planned segments [47, 34, 33, 36], refresh #0 removed=5
spawned=0 no_candidate=10 -> empty segments.

Reproduction: the synthetic 3+3-lane highway of test_detection_far_offline.py
with a JUNCTION stretch (x in [150, 330] m). INCLUDE_JUNCTIONS=False ->
build_candidate_index() has no lane-center record there, so every band
40-90 m ahead of an ego at x ~ 120-280 has NO candidate, while the moving
far vehicles (lane-following, candidate-free) are still in it.

Requirement map (task section 5):
  1 all spawns fail -> previous kept           AllSpawnFailTest, ReproductionTest
  2 only some spawns possible -> partial       PartialReplacementTest
  3 vehicle count does not drop                CountTest, ReproductionTest
  4 previous vehicles keep moving in settle    SettleMotionTest
  5 failed refresh keeps world_state / replay  WorldStateReplayTest, AllSpawnFailTest
  6 normal refresh unchanged                   RegressionTest (+ test_detection_far_refresh_offline)
  7 same seed -> same result                   DeterminismTest
  8 canonical / detection / static far same    IsolationTest (+ existing suites)

Run:
    python -m unittest scripts.tests.test_detection_far_refresh_safety_offline -v
"""

import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from CFG.config import cfg  # noqa: E402

from scripts.tests import test_detection_far_motion_offline as mt  # noqa: E402
from scripts.tests import test_detection_far_offline as base  # noqa: E402
from scripts.tests import test_detection_far_refresh_offline as rt  # noqa: E402
from src.data.world_state import WorldStateReader, WorldStateRecorder  # noqa: E402
from src.simulation import detection_far_motion as dfm  # noqa: E402
from src.simulation import detection_far_refresh as dfr  # noqa: E402
from src.simulation import detection_far_spawn as dfs  # noqa: E402


STRIDE = cfg.RECORDING.STRIDE_TICKS
DT = cfg.SIMULATION.FIXED_DELTA_SECONDS
EGO_SPEED = 30.0 / 3.6
JUNCTION = (150.0, 330.0)
REFRESH_KW = {
    "blueprint_redraws": cfg.DETECTION_FAR_REFRESH.BLUEPRINT_REDRAWS,
    "position_avoid_m": cfg.DETECTION_FAR_REFRESH.POSITION_AVOID_M,
    "min_camera_valid": cfg.DETECTION_FAR_REFRESH.MIN_CAMERA_VALID,
    "preserve_count": cfg.DETECTION_FAR_REFRESH.PRESERVE_COUNT,
    "min_keep_ratio": cfg.DETECTION_FAR_REFRESH.MIN_KEEP_RATIO,
    "relax_avoidance": cfg.DETECTION_FAR_REFRESH.RELAX_AVOIDANCE,
}


# ============================================================
# Fakes
# ============================================================

class JunctionWaypoint(mt.MovingWaypoint):
    """MovingWaypoint whose is_junction is True inside RANGE (route + lane walk)."""

    RANGE = None

    def __init__(self, x, lane_id):
        super().__init__(x, lane_id)
        span = JunctionWaypoint.RANGE
        self.is_junction = span is not None and span[0] <= self.x <= span[1]

    def _get(self, lane_id):
        return JunctionWaypoint(self.x, lane_id) if lane_id in base.LANES else None


class SafetyManager(mt.MotionManager):
    def __init__(self, junction=None, local_cfg=None, seed=None, diagnostics=True):
        local_cfg = deepcopy(local_cfg or mt.motion_cfg())
        if seed is not None:
            local_cfg.SPAWN.SEED = seed
        mt.MovingWaypoint.LANE_END = {}
        JunctionWaypoint.RANGE = junction
        self.all_log = []
        world = mt.MotionWorld()
        route = [(JunctionWaypoint(x, base.EGO_LANE), None) for x in range(base.ROUTE_LENGTH * 2)]
        dfm.DetectionFarMotionManager.__init__(
            self, world, base.FakeClient(world), base.FakeEgo(), route, local_cfg,
            route_key="Town12/5", ego_cruise_speed_kmh=30.0,
        )
        JunctionWaypoint.RANGE = None
        self.refresh_diagnostics = diagnostics


def alive_ids(manager):
    return {a.id for a in manager.world.alive()}


def managed_ids(manager):
    return [int(m["actor_id"]) for m in manager.managed_actors]


def drive(manager, schedule, saved_total, skip_ticks=0, recorder=None, refresh_kw=None, on_tick=None):
    """
    collect_dataset.py tick order (rt.run_refresh) + the new hooks:
    note_saved_frame_objects() after each saved frame's annotation and the
    refresh kwargs collect_dataset.py passes.
    """

    records = []
    annotations = None
    saved = 0
    total = skip_ticks + saved_total * STRIDE + schedule.extra_simulation_ticks
    update_ticks = manager.det.UPDATE_INTERVAL_TICKS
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
            schedule.note_saved_frame_objects(frame_id, dfr.count_camera_valid_vehicles(annotations))
            records.append({
                "frame": frame_id, "tick": tick,
                "actor_ids": sorted(managed_ids(manager)),
                "camera_valid": dfr.count_camera_valid_vehicles(annotations),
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

        if tick % update_ticks == 0:
            snapshot = manager.update(
                tick, route_index, visible_valid_count=len(annotations["objects"]),
                next_frame_index=saved, frame_annotations=annotations,
            )
            schedule.note_policy_update(tick, snapshot)

        if record and schedule.refresh_due(frame_id):
            result = manager.refresh_configuration(tick, route_index, frame_annotations=annotations, **kw)
            schedule.begin(frame_id, tick, carla_frame, timestamp, manager.ego.get_transform(), result)

    manager._flush_pending_log()

    return records


def junction_run(seed=1, recorder=None, on_tick=None, refresh_kw=None):
    manager = SafetyManager(junction=JUNCTION, seed=seed)
    manager.initial_fill(0)
    if recorder is not None:
        manager.set_logical_id_resolver(recorder.logical_id_for)
    schedule = dfr.DetectionFarRefreshSchedule(rt.refresh_cfg(), 150, STRIDE, seed=1, route_key="Town12/5")
    records = drive(manager, schedule, 150, skip_ticks=100 * STRIDE, recorder=recorder,
                    on_tick=on_tick, refresh_kw=refresh_kw)
    return manager, schedule, records


def normal_run(seed=None, refresh_kw=None, frames=150, skip=100):
    """seed=None: cfg SPAWN.SEED (same run as test_detection_far_refresh_offline.ManagerRefreshTest)."""

    manager = SafetyManager(seed=seed)
    manager.initial_fill(0)
    schedule = dfr.DetectionFarRefreshSchedule(
        rt.refresh_cfg(), frames, STRIDE, seed=1 if seed is None else seed, route_key="Town12/5",
    )
    records = drive(manager, schedule, frames, skip_ticks=skip * STRIDE, refresh_kw=refresh_kw)
    return manager, schedule, records


def place_ego(manager, x):
    manager.ego.transform.location.x = float(x)
    return manager._make_context(int(x))


# ============================================================
# no_candidate cause attribution
# ============================================================

class FunnelTest(unittest.TestCase):

    def test_funnel_matches_far_candidates(self):
        manager = SafetyManager()
        manager.initial_fill(0)
        for x in (0.0, 100.0, 400.0, 1500.0):
            context = place_ego(manager, x)
            for band in manager.bands:
                funnel = manager.candidate_funnel(context, band["min"], band["max"])
                self.assertEqual(funnel["continuity"], len(manager.far_candidates(context, band["min"], band["max"])))
                self.assertEqual(funnel["cause"] is None, funnel["continuity"] > 0)
                self.assertGreaterEqual(funnel["route_window"], funnel["distance"])
                self.assertGreaterEqual(funnel["distance"], funnel["fov"])

    def test_junction_gap_is_the_cause(self):
        manager = SafetyManager(junction=JUNCTION)
        context = place_ego(manager, 125.0)
        causes = [manager.candidate_funnel(context, b["min"], b["max"])["cause"] for b in manager.bands]
        self.assertEqual(causes[1:], ["no_lane_records_junction", "no_lane_records_junction"])
        self.assertIn(causes[0], ("no_lane_records_junction", "out_of_distance"))
        # The same position without the junction has candidates in every band.
        clear = SafetyManager()
        context = place_ego(clear, 125.0)
        self.assertTrue(all(clear.candidate_funnel(context, b["min"], b["max"])["continuity"] for b in clear.bands))

    def test_route_end_cause(self):
        manager = SafetyManager()
        context = place_ego(manager, float(manager.arc_length[-1]) - 10.0)
        funnel = manager.candidate_funnel(context, 40.0, 55.0)
        self.assertEqual(funnel["cause"], "route_end")

    def test_spawn_failures_are_attributed(self):
        manager = SafetyManager(junction=JUNCTION)
        place_ego(manager, 125.0)
        manager.initial_fill(125)
        self.assertEqual(manager.managed_actors, [])
        self.assertGreater(manager.no_candidate_causes["no_lane_records_junction"], 0)
        self.assertEqual(
            sum(manager.no_candidate_causes.values()), manager.rejected_spawn_counts["no_candidate"],
        )


# ============================================================
# The server failure, reproduced and fixed
# ============================================================

class ReproductionTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.manager, cls.schedule, cls.records = junction_run()
        cls.meta = cls.schedule.metadata()

    def test_same_plan_as_server(self):
        self.assertEqual(self.schedule.planned_lengths, [47, 34, 33, 36])

    def test_no_empty_frame_or_segment(self):
        self.assertTrue(all(r["actor_ids"] for r in self.records))
        self.assertTrue(all(r["camera_valid"] >= 1 for r in self.records))
        self.assertEqual(self.meta["empty_segments"], [])
        for segment in self.meta["segments"]:
            self.assertGreaterEqual(segment["camera_valid_min"], 1)
            self.assertEqual(segment["empty_frames"], 0)

    def test_refresh_never_destroys_without_replacement(self):
        for event in self.schedule.events:
            self.assertIn(event["refresh_status"], ("skipped", "failed"))
            self.assertEqual(event["removed_vehicles"], 0)
            self.assertEqual(event["successful_replacements"], 0)
            self.assertEqual(event["retained_vehicles"], event["managed_before"])
            self.assertEqual(event["managed_after"], event["managed_before"])
            self.assertTrue(event["fallback_used"])
            self.assertGreaterEqual(event["camera_valid_next_frame"], 1)
        self.assertFalse([e for e in self.manager.all_log if e.get("reason") == "refresh"])

    def test_causes_recorded(self):
        for event in self.schedule.events:
            causes = event["no_candidate_by_cause"]
            self.assertGreater(causes.get("no_lane_records_junction", 0), 0)
            self.assertEqual(set(event["candidate_funnel"]), {b["name"] for b in self.manager.bands})
        # Settle refill fails for the same reason, now visible per event.
        self.assertTrue(any(e["settle"]["no_candidate_by_cause"] for e in self.schedule.events))
        summary = self.meta["refreshes"]
        self.assertEqual([r["refresh_status"] for r in summary], [e["refresh_status"] for e in self.schedule.events])
        self.assertEqual(sum(self.meta["refresh_status_counts"].values()), len(self.schedule.events))


# ============================================================
# 1. every spawn fails
# ============================================================

class AllSpawnFailTest(unittest.TestCase):

    def setUp(self):
        self.manager = SafetyManager(seed=4)
        self.manager.initial_fill(0)
        mt.run_motion(self.manager, 40)
        self.before = [dict(m) for m in self.manager.managed_actors]
        self.assertTrue(self.before)

    def test_spawn_rpc_always_fails(self):
        manager = self.manager
        manager.world.try_spawn_actor = lambda blueprint, transform: None
        ids_before = managed_ids(manager)
        poses_before = {m["actor_id"]: m["transform"] for m in manager.managed_actors}
        result = manager.refresh_configuration(160, int(manager.ego.transform.location.x), **REFRESH_KW)

        self.assertEqual(result["refresh_status"], "failed")
        self.assertGreater(result["rejected"].get("spawn_rpc", 0), 0)
        self.assertEqual(managed_ids(manager), ids_before)
        self.assertEqual({m["actor_id"]: m["transform"] for m in manager.managed_actors}, poses_before)
        for old, now in zip(self.before, manager.managed_actors):
            self.assertIs(old["motion"], now["motion"])           # motion state untouched
        self.assertEqual(alive_ids(manager), set(ids_before))
        self.assertEqual(result["removed"], 0)
        self.assertEqual(result["managed_after"], len(ids_before))
        manager._flush_pending_log()
        self.assertFalse([e for e in manager.all_log if e.get("reason") in ("refresh", "refresh_rollback")])

    def test_exception_rolls_back(self):
        manager = self.manager
        ids_before = managed_ids(manager)
        calls = Counter()
        original = manager.ego_vehicle_hazard

        def flaky(actor, category):
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("simulated RPC failure")
            return original(actor, category)

        manager.ego_vehicle_hazard = flaky
        with self.assertRaises(RuntimeError):
            manager.refresh_configuration(160, int(manager.ego.transform.location.x), **REFRESH_KW)

        self.assertEqual(managed_ids(manager), ids_before)
        self.assertEqual(alive_ids(manager), set(ids_before))     # staged actors destroyed
        self.assertIsNone(manager._refresh_avoid)
        self.assertFalse([e for e in manager._pending_log if "refresh_index" in e])


# ============================================================
# 2. only some spawns possible -> partial replacement
# ============================================================

class LimitedWorld:
    """try_spawn_actor succeeds `limit` more times, then returns None."""

    def __init__(self, world, limit):
        self.world, self.limit, self.original = world, limit, world.try_spawn_actor

    def __call__(self, blueprint, transform):
        if self.limit <= 0:
            return None
        self.limit -= 1
        return self.original(blueprint, transform)


class PartialReplacementTest(unittest.TestCase):

    def run_limited(self, limit, **kw):
        manager = SafetyManager(seed=4)
        manager.initial_fill(0)
        mt.run_motion(manager, 40)
        before = managed_ids(manager)
        manager.world.try_spawn_actor = LimitedWorld(manager.world, limit)
        result = manager.refresh_configuration(160, int(manager.ego.transform.location.x), **{**REFRESH_KW, **kw})
        return manager, before, result

    def check_consistent(self, manager, before, result):
        now = set(managed_ids(manager))
        self.assertEqual(alive_ids(manager), now)                 # no ghost, nothing missing
        self.assertEqual(set(result["spawned_actor_ids"]) | set(result["retained_actor_ids"]), now)
        self.assertTrue(set(result["retained_actor_ids"]) <= set(before))
        self.assertFalse(set(result["removed_actor_ids"]) & now)
        self.assertEqual(len(result["removed_actor_ids"]) + len(result["retained_actor_ids"]), len(before))
        for m in manager.managed_actors:
            if m["actor_id"] in result["spawned_actor_ids"]:
                self.assertTrue(40.0 <= m["spawn_distance_m"] <= 90.0)

    def test_two_spawns_partial(self):
        manager, before, result = self.run_limited(2)
        self.assertEqual(result["refresh_status"], "partial")
        self.assertEqual(result["spawned"], 2)
        self.assertEqual(result["successful_replacements"], 2)
        self.assertGreater(result["retained_vehicles"], 0)
        self.assertGreaterEqual(result["managed_after"], result["min_accept_vehicles"])
        self.assertTrue(result["fallback_used"])
        self.check_consistent(manager, before, result)

    def test_one_spawn_strict_count(self):
        manager, before, result = self.run_limited(1, min_keep_ratio=1.0)
        self.assertIn(result["refresh_status"], ("partial", "failed"))
        self.assertGreaterEqual(result["managed_after"], len(before))
        self.check_consistent(manager, before, result)

    def test_incremental_swap_keeps_count(self):
        """Capacity-bound road + strict count: refreshes become one-by-one swaps, never fewer vehicles."""

        swaps = 0
        for seed in (1, 2, 3):
            manager, schedule, _records = normal_run(seed=seed, refresh_kw={**REFRESH_KW, "min_keep_ratio": 1.0})
            for event in schedule.events:
                self.assertGreaterEqual(event["managed_after"], event["managed_before"])
                kinds = [f["fallback"] for f in event["fallbacks"]]
                if "incremental_swap" in kinds:
                    swaps += 1
                    # partial, or success when every previous vehicle got swapped.
                    self.assertIn(event["refresh_status"], ("partial", "success"))
                    self.assertEqual(event["refresh_status"] == "success", event["retained_vehicles"] == 0)
                    self.assertGreater(event["successful_replacements"], 0)
            self.assertEqual(alive_ids(manager), set(managed_ids(manager)))
        self.assertGreater(swaps, 0)


# ============================================================
# 3. count / camera-valid after refresh
# ============================================================

class CountTest(unittest.TestCase):

    def test_default_policy_bounds(self):
        for seed in (1, 2, 3, 4):
            manager, schedule, records = normal_run(seed=seed)
            by_frame = {r["frame"]: r for r in records}
            for event in schedule.events:
                before, after = event["managed_before"], event["managed_after"]
                if event["refresh_status"] in ("failed", "skipped"):
                    self.assertEqual(after, before)
                else:
                    self.assertGreaterEqual(after, event["min_accept_vehicles"])
                    self.assertGreaterEqual(after, math.ceil(0.75 * before))
                self.assertGreaterEqual(event["camera_valid_after_estimated"],
                                        min(1, event["camera_valid_before_geometric"]))
                self.assertTrue(event["min_camera_valid_met"])
                # Real (annotated) camera-valid of the first frame after the settle.
                self.assertGreaterEqual(event["camera_valid_next_frame"], 1)
                self.assertEqual(event["camera_valid_next_frame"], by_frame[event["next_frame"]]["camera_valid"])
            self.assertEqual(schedule.metadata()["empty_segments"], [])

    def test_strict_policy_never_drops(self):
        for seed in (1, 2, 3, 4):
            _m, schedule, _r = normal_run(seed=seed, refresh_kw={**REFRESH_KW, "min_keep_ratio": 1.0})
            for event in schedule.events:
                self.assertGreaterEqual(event["managed_after"], event["managed_before"])
                self.assertTrue(event["count_preserved"])


# ============================================================
# 4. previous vehicles keep moving through the settle window
# ============================================================

class SettleMotionTest(unittest.TestCase):

    def test_retained_vehicles_move(self):
        positions = {}

        def on_tick(manager, tick, in_settle):
            if in_settle:
                positions[tick] = {
                    int(m["actor_id"]): (m["transform"].location.x, m["motion"]["speed"])
                    for m in manager.managed_actors
                }

        _manager, schedule, _records = junction_run(on_tick=on_tick)
        self.assertTrue(positions)
        for event in schedule.events:
            lo, hi = event["settle"]["hidden_window_ticks"]
            retained = set(event["retained_actor_ids"])
            self.assertTrue(retained)
            for tick in range(lo + 1, hi + 1):
                for actor_id in retained & set(positions[tick]) & set(positions[tick - 1]):
                    x0, _ = positions[tick - 1][actor_id]
                    x1, speed = positions[tick][actor_id]
                    self.assertGreater(x1 - x0, 0.5 * speed * DT)       # moved this tick
                    self.assertGreater(speed, 0.0)
            self.assertEqual(event["settle"]["ticks_run"], schedule.settle_ticks)


# ============================================================
# 5. failed refresh keeps world_state and replay consistent
# ============================================================

class WorldStateReplayTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="refresh_safety_")
        cls.recorder = WorldStateRecorder(cls.tmp)
        cls.manager, cls.schedule, cls.records = junction_run(recorder=cls.recorder)
        cls.recorder.finalize()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_world_state_matches_bookkeeping(self):
        reader = WorldStateReader(self.tmp)
        self.assertEqual(len(reader), 150)
        for rec in self.records:
            state = reader.load_frame(rec["frame"])
            self.assertEqual(len(state["actors"]), len(rec["actor_ids"]))
            for key, actor in state["actors"].items():
                canonical = reader.actors[int(key)]["canonical_actor_id"]
                t = actor["transform"]
                self.assertEqual((t["x"], t["y"], t["z"], t["yaw"]), rec["poses"][canonical])

    def test_retained_logical_ids_continue(self):
        reader = WorldStateReader(self.tmp)
        for event in self.schedule.events:
            last = reader.load_frame(event["after_frame"])
            first = reader.load_frame(event["next_frame"])
            canonical_first = {reader.actors[int(k)]["canonical_actor_id"] for k in first["actors"]}
            survivors = set(event["retained_actor_ids"]) & canonical_first
            self.assertTrue(survivors)
            for key in first["actors"]:
                if reader.actors[int(key)]["canonical_actor_id"] in survivors:
                    self.assertIn(key, last["actors"])                  # same logical id across the boundary
                    self.assertNotIn(int(key), set(first["spawned"]))

    def test_replay_holds_unchanged(self):
        with open(os.path.join(self.tmp, "sequence.json"), "w") as f:
            json.dump({dfr.REFRESH_KEY: self.schedule.metadata()}, f)
        holds = dfr.load_replay_holds(self.tmp, STRIDE)
        self.assertEqual(holds, {e["next_frame"]: self.schedule.settle_ticks for e in self.schedule.events})


# ============================================================
# 6. normal refresh unchanged
# ============================================================

class RegressionTest(unittest.TestCase):

    def test_plenty_of_candidates_full_replacement(self):
        """cfg seed: the run of ManagerRefreshTest -- every refresh is still a full replacement."""

        manager, schedule, records = normal_run()
        by_frame = {r["frame"]: r for r in records}
        self.assertTrue(schedule.events)
        for event in schedule.events:
            self.assertEqual(event["refresh_status"], "success")
            self.assertEqual(event["retained_vehicles"], 0)
            self.assertEqual(event["removed_vehicles"], event["managed_before"])
            self.assertEqual(event["successful_replacements"], min(event["managed_before"], event["spawned_vehicles"]))
            before = set(by_frame[event["after_frame"]]["actor_ids"])
            after = set(by_frame[event["next_frame"]]["actor_ids"])
            self.assertFalse(before & after)
            self.assertEqual(event["rolled_back_vehicles"], 0)

    def test_normal_road_never_fails(self):
        """Candidates everywhere: every refresh replaces vehicles (success, or partial within MIN_KEEP_RATIO)."""

        for seed in (1, 2, 3, 4, 5):
            _m, schedule, _r = normal_run(seed=seed)
            for event in schedule.events:
                self.assertIn(event["refresh_status"], ("success", "partial"))
                self.assertGreater(event["successful_replacements"], 0)
                self.assertEqual(
                    event["successful_replacements"], min(event["removed_vehicles"], event["spawned_vehicles"]),
                )
                self.assertGreaterEqual(event["managed_after"], event["min_accept_vehicles"])

    def test_success_without_fallback_draws_like_initial_fill(self):
        """A strict-pass success places exactly what initial_fill() would on the same (empty) scene."""

        a = SafetyManager(seed=5)
        a.initial_fill(0)
        b = SafetyManager(seed=5)
        b.initial_fill(0)
        result = a.refresh_configuration(0, 0, blueprint_redraws=0, position_avoid_m=0.0,
                                         preserve_count=False, relax_avoidance=False)
        self.assertEqual(result["refresh_status"], "success")
        self.assertFalse(result["fallback_used"])
        removed = list(b.managed_actors)
        b.client.apply_batch_sync([dfm.carla.command.DestroyActor(m["actor_id"]) for m in removed])
        b.managed_actors = []
        b.initial_fill(0)
        layout = lambda m: [(x["blueprint_id"], round(x["transform"].location.x, 6), round(x["transform"].location.y, 6))
                            for x in m.managed_actors]
        self.assertEqual(layout(a), layout(b))


# ============================================================
# 7. determinism
# ============================================================

class DeterminismTest(unittest.TestCase):

    @staticmethod
    def strip(events):
        return json.loads(json.dumps([{k: v for k, v in e.items() if not k.startswith("_")} for e in events]))

    def test_same_seed_same_result(self):
        for runner in (junction_run, lambda: normal_run(seed=2, refresh_kw={**REFRESH_KW, "min_keep_ratio": 1.0})):
            m1, s1, r1 = runner()
            m2, s2, r2 = runner()
            self.assertEqual(self.strip(s1.events), self.strip(s2.events))
            self.assertEqual(s1.metadata(), s2.metadata())
            self.assertEqual([(r["actor_ids"], r["poses"]) for r in r1], [(r["actor_ids"], r["poses"]) for r in r2])
            self.assertEqual(m1.collect_statistics()["refresh"], m2.collect_statistics()["refresh"])


# ============================================================
# 8. isolation
# ============================================================

class IsolationTest(unittest.TestCase):

    def test_diagnostics_do_not_change_motion(self):
        traces = []
        for diagnostics in (False, True):
            manager = SafetyManager(junction=JUNCTION, seed=3, diagnostics=diagnostics)
            manager.initial_fill(0)
            snapshots = mt.run_motion(manager, 600)
            traces.append((
                [(e["event"], e.get("actor_id"), e.get("reason"), e.get("blueprint_id")) for e in manager.all_log],
                [(s["spawned"], s["despawned"], s["managed"]) for s in snapshots],
            ))
            self.assertEqual("no_candidate_causes" in snapshots[-1], diagnostics)
        self.assertEqual(traces[0], traces[1])

    def test_cfg_defaults(self):
        self.assertFalse(cfg.DETECTION_FAR_REFRESH.ENABLED)
        self.assertFalse(cfg.DETECTION_FAR_MOTION.ENABLED)
        for key in ("MIN_CAMERA_VALID", "PRESERVE_COUNT", "MIN_KEEP_RATIO", "RELAX_AVOIDANCE"):
            self.assertIn(key, cfg.DETECTION_FAR_REFRESH)
            self.assertNotIn(key, cfg.DETECTION_FAR)
            self.assertNotIn(key, cfg.DETECTION_FAR_MOTION)
            self.assertNotIn(key, cfg.DETECTION)

    def test_static_manager_untouched(self):
        for name in ("refresh_configuration", "candidate_funnel", "refresh_diagnostics", "_incremental_swap"):
            self.assertFalse(hasattr(dfs.DetectionFarSpawnManager, name), name)
        self.assertIs(dfs.DetectionFarSpawnManager.far_candidates, dfs.DetectionFarSpawnManager.__dict__["far_candidates"])

    def test_collect_wiring_gated(self):
        source = (PROJECT_ROOT / "scripts" / "collect_dataset.py").read_text(encoding="utf-8")
        self.assertIn("if detection_far_refresh:\n                # no_candidate", source)
        self.assertIn("min_keep_ratio=cfg.DETECTION_FAR_REFRESH.MIN_KEEP_RATIO", source)
        self.assertIn("if refresh_schedule is not None:\n                    # Per-segment camera-valid", source)


if __name__ == "__main__":
    unittest.main()
