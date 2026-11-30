"""
scripts/tests/test_skip_initial_frames_offline.py

Offline (no CARLA server) tests for collect_dataset.py --skip-initial-frames.

generate_canonical_geometry() is executed end-to-end with every CARLA-facing
dependency (world, ego, controller, sensor rig, collector, metadata,
world_state, annotation, background-policy manager) replaced by a recording
fake. The fakes log every call into one trace, which the tests check:

    * skip N  -> N * record_stride extra ticks are driven before frame 0
    * skip phase writes nothing (collector / metadata / world_state /
      annotation file / detection frame stats)
    * skip phase still runs control + background-policy updates (with a
      fresh frame_annotations for detection_far)
    * saved ids start at 0 and are identical across RGB/geometry
      (collector), metadata, world_state and annotation
    * --max-frames counts saved samples after the skip
    * sequence metadata records the skip and the collection start
    * the ego at frame 0 is not at its pre-skip position
    * a route completed inside the skip fails loudly
    * skip=0 never adds the metadata key

Run:
    python -m unittest scripts.tests.test_skip_initial_frames_offline -v
"""

import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from CFG.config import cfg  # noqa: E402

import scripts.collect_dataset as collect_dataset  # noqa: E402


# ============================================================
# Recording fakes
# ============================================================

class Trace(list):
    def of(self, kind):
        return [event for event in self if event[0] == kind]


def _ns(**kw):
    return types.SimpleNamespace(**kw)


class FakeWorld:
    def __init__(self, trace, ego_box):
        self.trace = trace
        self.frame = 1000
        self.ego_box = ego_box

    def tick(self):
        self.frame += 1
        self.ego_box["ego"].step()
        self.trace.append(("tick", self.frame))
        return self.frame

    def get_snapshot(self):
        return _ns(frame=self.frame, timestamp=_ns(elapsed_seconds=self.frame * 0.05))

    def get_map(self):
        return _ns(name="Carla/Maps/Town12/Town12")


class FakeEgo:
    id = 1

    def __init__(self):
        self.x = 0.0
        self.throttle = 0.0

    def apply_control(self, control):
        self.throttle = control

    def step(self):
        self.x += self.throttle

    def get_transform(self):
        return _ns(location=_ns(x=self.x, y=0.0, z=0.0), rotation=_ns(yaw=0.0, pitch=0.0, roll=0.0))


class FakeController:
    complete_at_step = None

    def __init__(self, vehicle, **kw):
        self.vehicle = vehicle
        self.route_index = 0
        self.steps = 0

    def run_step(self):
        self.steps += 1
        self.route_index = self.steps
        return 0.5  # metres per tick for FakeEgo

    def get_status(self):
        return {
            "route_index": self.route_index,
            "route_length": 100000,
            "progress": self.route_index / 1000.0,
            "completed": (
                FakeController.complete_at_step is not None
                and self.steps >= FakeController.complete_at_step
            ),
            "stuck": False,
        }

    def vehicle_hazard_actor_id(self, **kw):
        return None


class FakeSpawnManager:
    def __init__(self, trace, *a, **kw):
        self.trace = trace
        self.managed_actors = []
        self.timing = {}
        self.ego_route_index = 0

    def initial_fill(self, route_index):
        self.trace.append(("initial_fill", route_index))

    def register_initial_actors(self, spawn_result):
        pass

    def start_initial_pedestrians(self):
        pass

    def set_camera_projector(self, projector):
        pass

    def set_logical_id_resolver(self, resolver):
        pass

    def blocking_recovery_due(self, *a):
        return False

    def update(self, tick, route_index, visible_valid_count=0, rejected_annotation_count=0,
               next_frame_index=None, frame_annotations=None):
        self.trace.append((
            "policy_update", tick, route_index, visible_valid_count,
            next_frame_index, frame_annotations,
        ))
        return {"spawned": 0, "target": 0, "managed": 0}

    def write_frame_stats(self, frame_index, carla_frame, snapshot):
        self.trace.append(("frame_stats", frame_index, carla_frame))

    def flush(self):
        pass

    def close_outputs(self):
        pass

    def destroy_all(self):
        pass


class FakeRig:
    def __len__(self):
        return 3

    def spawn(self, profile):
        return self

    def get_sensor(self, name):
        return _ns(id=99)

    def clear_queues(self):
        pass

    def destroy(self):
        pass


class FakeCollector:
    def __init__(self, trace):
        self.trace = trace

    def collect_frame(self, carla_frame):
        self.trace.append(("collect", carla_frame))
        return {"depth": ("depth", carla_frame)}

    def save_frame(self, frame_id, packet):
        self.trace.append(("save_frame", frame_id, packet["depth"][1]))

    def flush(self):
        pass

    def close(self):
        pass


class FakeMetadata:
    def __init__(self, trace, sequence_extra):
        self.trace = trace
        self.sequence_extra = sequence_extra
        self.final_extra = None

    def write_frame(self, frame_id, carla_frame, timestamp, ego, route_status=None):
        self.trace.append(("metadata", frame_id, carla_frame, ego.get_transform().location.x))

    def flush(self):
        pass

    def finalize(self):
        import copy
        self.trace.append(("sequence_json", copy.deepcopy(self.sequence_extra)))

    def close(self):
        pass


class FakeWorldState:
    def __init__(self, trace):
        self.trace = trace

    def logical_id_for(self, actor_id):
        return None

    def record_frame(self, frame_id, carla_frame, timestamp, snapshot, ego, managed_actors):
        self.trace.append(("world_state", frame_id, carla_frame))

    def flush(self):
        pass

    def finalize(self):
        pass


class FakeAnnotation:
    def __init__(self, trace):
        self.trace = trace
        self.projector = object()
        self.last_frame_stats = None
        self.last_frame_objects = None

    def write_frame(self, local_frame_id, world, ego, depth_raw=None, write=True):
        self.trace.append(("annotation", local_frame_id, depth_raw[1], write))
        self.last_frame_objects = {"objects": [("carla", depth_raw[1])], "rejected_objects": []}
        self.last_frame_stats = {"valid": 1, "rejected": 0, "rejected_by_reason": {}}
        return {"pedestrian": 0, "vehicle": 1, "cyclist": 0, "motorcyclist": 0}


def install_fakes(module, trace):
    """Replace module globals; returns a restore() callable."""

    ego_box = {"ego": FakeEgo()}
    state = {}

    def make_metadata(*a, sequence_extra=None, **kw):
        state["metadata"] = FakeMetadata(trace, sequence_extra)
        return state["metadata"]

    fakes = {
        "apply_weather": lambda world, condition: None,
        "spawn_ego_at_route_start": lambda world, route, **kw: ego_box["ego"],
        "RouteController": FakeController,
        "log_traffic_light_policy": lambda *a, **kw: None,
        "DetectionFarSpawnManager": lambda *a, **kw: FakeSpawnManager(trace, *a, **kw),
        "DetectionSpawnManager": lambda *a, **kw: FakeSpawnManager(trace, *a, **kw),
        "SensorRig": lambda *a, **kw: FakeRig(),
        "get_sensor_actors": lambda rig: {},
        "save_calibration": lambda **kw: {"disparity": {
            "fx_px": 1.0, "baseline_m": 0.5, "fx_baseline_px_m": 0.5,
            "min_valid_depth_m": 0.1, "rectified": True,
        }},
        "Collector": lambda *a, **kw: FakeCollector(trace),
        "MetadataWriter": make_metadata,
        "WorldStateRecorder": lambda *a, **kw: FakeWorldState(trace),
        "TrafficLightRecorder": lambda world: None,
        "AnnotationWriter": lambda *a, **kw: FakeAnnotation(trace),
        "log_world_sensors": lambda *a, **kw: None,
        "log_runtime_weather": lambda *a, **kw: None,
        "log_stationary_vehicle_diagnostic": lambda *a, **kw: None,
        "build_route_arc_length_table": lambda route: [0.0] * 100000,
        "RouteProgressWatchdog": lambda **kw: _ns(update=lambda s, t: False),
        "validate_geometry": lambda *a, **kw: [],
        "write_condition_json": lambda *a, **kw: None,
        "mark_complete": lambda *a, **kw: None,
    }

    saved = {name: getattr(module, name) for name in fakes}

    for name, value in fakes.items():
        setattr(module, name, value)

    def restore():
        for name, value in saved.items():
            setattr(module, name, value)

    return ego_box, restore


def run_canonical(module, trace, *, max_frames, skip=None, policy="detection_far",
                  truncate_ok=True):
    """skip=None calls without the keyword (pre-change signature)."""

    ego_box, restore = install_fakes(module, trace)
    tmp = tempfile.mkdtemp(prefix="skip_test_")
    world = FakeWorld(trace, ego_box)

    try:
        kwargs = dict(
            world=world,
            client=_ns(set_timeout=lambda t: None),
            traffic_manager=None,
            town="Town12",
            route_id=5,
            dense_route=[None] * 100000,
            source_condition="day_clear",
            planned_conditions=["day_clear"],
            route_path=os.path.join(tmp, "route_5"),
            max_frames=max_frames,
            truncate_ok=truncate_ok,
            background_policy=policy,
        )
        if skip is not None:
            kwargs["skip_initial_frames"] = skip
        return module.generate_canonical_geometry(**kwargs)
    finally:
        restore()
        FakeController.complete_at_step = None
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# Tests
# ============================================================

STRIDE = collect_dataset.record_stride_ticks(cfg)
SKIP = 100
SAVE = 150


class SkipInitialFramesTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.trace = Trace()
        cls.result = run_canonical(collect_dataset, cls.trace, max_frames=SAVE, skip=SKIP)
        # Loop tick 0 is the first record tick (first sensor collect).
        cls.first_loop_frame = cls.trace.of("collect")[0][1]
        cls.first_saved_carla = cls.first_loop_frame + SKIP * STRIDE

    def test_saved_frame_count_is_max_frames(self):
        self.assertEqual(self.result["frames"], SAVE)

    def test_total_driven_ticks(self):
        # spawn tick + sensor-resolve tick + warmup + loop + cleanup tick
        ticks = len(self.trace.of("tick"))
        fixed = 2 + cfg.SPAWN.PRE_RECORD_WARMUP_TICKS + 1
        self.assertEqual(ticks, fixed + (SKIP + SAVE) * STRIDE)
        loop = [e for e in self.trace.of("tick") if e[1] >= self.first_loop_frame]
        self.assertEqual(len(loop), (SKIP + SAVE) * STRIDE + 1)

    def test_saved_ids_start_at_zero_and_are_contiguous(self):
        for kind in ("save_frame", "metadata", "world_state"):
            ids = [e[1] for e in self.trace.of(kind)]
            self.assertEqual(ids, list(range(SAVE)), kind)
        written = [e[1] for e in self.trace.of("annotation") if e[3]]
        self.assertEqual(written, list(range(SAVE)))

    def test_no_dataset_write_during_skip(self):
        for kind in ("save_frame", "metadata", "world_state", "frame_stats"):
            carla_frames = [e[2] for e in self.trace.of(kind)]
            self.assertTrue(carla_frames, kind)
            self.assertGreaterEqual(min(carla_frames), self.first_saved_carla, kind)

    def test_modalities_share_carla_frame_per_id(self):
        by_kind = {}
        for kind in ("save_frame", "metadata", "world_state"):
            by_kind[kind] = {e[1]: e[2] for e in self.trace.of(kind)}
        by_kind["annotation"] = {e[1]: e[2] for e in self.trace.of("annotation") if e[3]}
        by_kind["frame_stats"] = {e[1]: e[2] for e in self.trace.of("frame_stats")}
        reference = by_kind["save_frame"]
        self.assertEqual(reference[0], self.first_saved_carla)
        for kind, mapping in by_kind.items():
            self.assertEqual(mapping, reference, kind)
        self.assertEqual(
            sorted(reference.values()),
            list(range(self.first_saved_carla, self.first_saved_carla + SAVE * STRIDE, STRIDE)),
        )

    def test_skip_annotation_is_computed_but_not_written(self):
        skipped = [e for e in self.trace.of("annotation") if not e[3]]
        self.assertEqual(len(skipped), SKIP)
        self.assertTrue(all(e[2] < self.first_saved_carla for e in skipped))
        # Skip samples drain the sensor queues too (no backlog at frame 0).
        collected = [e[1] for e in self.trace.of("collect")]
        self.assertEqual(len(collected), SKIP + SAVE)

    def test_policy_updates_run_during_skip_with_fresh_annotations(self):
        updates = self.trace.of("policy_update")
        skip_updates = [u for u in updates if u[1] < SKIP * STRIDE]
        self.assertEqual(
            len(skip_updates), SKIP * STRIDE // cfg.DETECTION.UPDATE_INTERVAL_TICKS,
        )
        for u in skip_updates:
            # frame_annotations comes from the same tick's skip annotation.
            carla_of_tick = self.first_loop_frame + u[1]
            self.assertEqual(u[5]["objects"], [("carla", carla_of_tick)])
            self.assertEqual(u[3], 1)
            self.assertEqual(u[4], 0)  # next_frame_index stays 0 until frame 0
        # Route index keeps advancing (ego really drives in the skip).
        self.assertGreater(skip_updates[-1][2], skip_updates[0][2])
        # Tick numbering is continuous across the skip boundary.
        ticks = [u[1] for u in updates]
        self.assertEqual(ticks, list(range(0, (SKIP + SAVE) * STRIDE, cfg.DETECTION.UPDATE_INTERVAL_TICKS)))

    def test_metadata_records_skip_and_start(self):
        extra = self.trace.of("sequence_json")[-1][1]
        info = extra["initial_skip"]
        self.assertEqual(info["skip_initial_frames"], SKIP)
        self.assertEqual(info["skip_simulation_ticks"], SKIP * STRIDE)
        start = info["collection_start"]
        self.assertEqual(start["carla_frame"], self.first_saved_carla)
        self.assertEqual(start["simulation_tick_idx"], SKIP * STRIDE)
        self.assertEqual(start["skip_samples_driven"], SKIP)
        first_meta = self.trace.of("metadata")[0]
        self.assertEqual(first_meta[2], start["carla_frame"])
        self.assertAlmostEqual(first_meta[3], start["ego"]["x"])

    def test_ego_moved_before_frame_zero(self):
        info = self.trace.of("sequence_json")[-1][1]["initial_skip"]
        self.assertGreater(info["collection_start"]["displacement_from_pre_skip_m"], 1.0)
        self.assertNotEqual(info["collection_start"]["ego"]["x"], info["pre_skip_ego"]["x"])


class SkipEdgeCasesTest(unittest.TestCase):

    def test_skip_zero_adds_no_metadata_key(self):
        trace = Trace()
        run_canonical(collect_dataset, trace, max_frames=20, skip=0)
        self.assertNotIn("initial_skip", trace.of("sequence_json")[-1][1])
        self.assertTrue(all(e[3] for e in trace.of("annotation")))

    def test_route_completed_inside_skip_raises(self):
        FakeController.complete_at_step = 10
        with self.assertRaisesRegex(RuntimeError, "completed during --skip-initial-frames"):
            run_canonical(collect_dataset, Trace(), max_frames=20, skip=50)

    def test_negative_skip_rejected(self):
        with self.assertRaises(ValueError):
            run_canonical(collect_dataset, Trace(), max_frames=20, skip=-1)

    def test_detection_policy_skip(self):
        trace = Trace()
        result = run_canonical(collect_dataset, trace, max_frames=30, skip=10, policy="detection")
        self.assertEqual(result["frames"], 30)
        self.assertEqual([e[1] for e in trace.of("world_state")], list(range(30)))

    def test_cli_default_is_zero(self):
        argv = sys.argv
        try:
            sys.argv = ["collect_dataset.py"]
            args = collect_dataset.parse_args()
        finally:
            sys.argv = argv
        self.assertEqual(args.skip_initial_frames, 0)


if __name__ == "__main__":
    unittest.main()
