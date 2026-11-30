"""
test_detection_far_offline.py

Offline (no CARLA server) tests for --background-policy detection_far
(src/simulation/detection_far_spawn.py, cfg.DETECTION_FAR):

   1. new vehicles spawn only at 40-90 m (annotation distance_m definition)
   2. no pedestrian / bicycle / motorcycle / bus is ever spawned
   3. vehicle yaw == driving-lane waypoint yaw (no random rotation)
   4. vehicles are kept / removed / refilled as the ego drives
   5. no OBB overlap between managed vehicles
   6. per-band camera-valid counts are computable (annotation dicts)
   7. no excessive 2D occlusion for newly spawned vehicles
   8. world_state round trip restores the same vehicles
   +  config isolation (cfg.DETECTION untouched), determinism, CLI wiring

A synthetic straight 3+3-lane highway along +x is used (no map). The real
DetectionSpawnManager code paths (validate_candidate, _obb_from_bbox,
_ground_z, despawn_decision, occupies_ego_path, ...) run unmodified; only
the CARLA world / client / actors are faked.

Run:
    python -m unittest scripts.tests.test_detection_far_offline -v
"""

import json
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
from src.data.world_state import WorldStateReader, WorldStateRecorder  # noqa: E402
from src.simulation import detection_far_spawn as dfs  # noqa: E402
from src.simulation import detection_spawn as ds  # noqa: E402
from src.simulation.traffic import get_traffic_blueprints, is_bus_blueprint  # noqa: E402


# ------------------------------------------------------------------
# Synthetic highway: route on lane -2 (y = 3.5), heading +x
# ------------------------------------------------------------------

LANES = {
    # lane_id: (y, yaw, lane_type)
    -1: (0.0, 0.0, "Driving"),
    -2: (3.5, 0.0, "Driving"),
    -3: (7.0, 0.0, "Driving"),
    -4: (10.0, 0.0, "Shoulder"),
    1: (-4.0, 180.0, "Driving"),
    2: (-7.5, 180.0, "Driving"),
    3: (-11.0, 180.0, "Driving"),
}
EGO_LANE = -2
EGO_Y = LANES[EGO_LANE][0]
ROUTE_LENGTH = 900


def lane_type(name):
    return carla.LaneType.Driving if name == "Driving" else carla.LaneType.Shoulder


class FakeWaypoint:
    def __init__(self, x, lane_id):
        y, yaw, kind = LANES[lane_id]
        self.lane_id = lane_id
        self.road_id = 7
        self.section_id = 0
        self.lane_width = 3.5
        self.is_junction = False
        self.lane_type = lane_type(kind)
        self.transform = carla.Transform(carla.Location(float(x), y, 0.0), carla.Rotation(yaw=yaw))
        self.x = float(x)

    def _get(self, lane_id):
        return FakeWaypoint(self.x, lane_id) if lane_id in LANES else None

    # CARLA: left/right relative to the lane's own travel direction.
    def get_left_lane(self):
        if self.lane_id == -1:
            return self._get(1)
        if self.lane_id < 0:
            return self._get(self.lane_id + 1)
        if self.lane_id == 1:
            return self._get(-1)
        return self._get(self.lane_id - 1)

    def get_right_lane(self):
        return self._get(self.lane_id - 1) if self.lane_id < 0 else self._get(self.lane_id + 1)


class FakeAttr:
    def __init__(self, value=None, values=None):
        self.value = value
        self.recommended_values = values or []

    def as_str(self):
        return self.value


class FakeBlueprint:
    def __init__(self, bp_id, base_type, extent):
        self.id = bp_id
        self.base_type = base_type
        self.extent = extent
        self.attrs = {}
        self.colors = ["255,0,0", "0,0,255", "20,20,20"]

    def has_attribute(self, name):
        return name in ("color", "base_type") if self.base_type is not None else name == "color"

    def get_attribute(self, name):
        if name == "base_type":
            return FakeAttr(self.base_type)
        return FakeAttr(values=self.colors)

    def set_attribute(self, name, value):
        self.attrs[name] = str(value)


BLUEPRINTS = [
    FakeBlueprint("vehicle.audi.a2", "car", (1.85, 0.9, 0.78)),
    FakeBlueprint("vehicle.tesla.model3", "car", (2.4, 1.08, 0.75)),
    FakeBlueprint("vehicle.mercedes.sprinter", "van", (2.96, 1.0, 1.28)),
    FakeBlueprint("vehicle.carlamotors.european_hgv", "truck", (4.0, 1.4, 1.9)),
    FakeBlueprint("vehicle.mitsubishi.fusorosa", "bus", (5.1, 1.4, 1.9)),
    FakeBlueprint("vehicle.yamaha.yzf", "motorcycle", (1.1, 0.43, 0.6)),
    FakeBlueprint("vehicle.bh.crossbike", "bicycle", (0.75, 0.4, 0.5)),
]


WALKERS = [FakeBlueprint(f"walker.pedestrian.{i:04d}", None, (0.35, 0.35, 0.9)) for i in range(3)]


class FakeLibrary:
    def filter(self, pattern):
        prefix = pattern.rstrip("*")
        return [bp for bp in BLUEPRINTS + WALKERS if bp.id.startswith(prefix)]


class FakeActor:
    def __init__(self, actor_id, blueprint, transform):
        self.id = actor_id
        self.type_id = blueprint.id
        self.attributes = dict(blueprint.attrs)
        self.attributes["base_type"] = blueprint.base_type
        self.bounding_box = carla.BoundingBox(carla.Location(0.0, 0.0, blueprint.extent[2]), carla.Vector3D(*blueprint.extent))
        self.transform = transform
        self.is_alive = True
        self.physics = True

    def destroy(self):
        self.is_alive = False

    def get_transform(self):
        return self.transform

    def get_light_state(self):
        return 0


class FakeWorld:
    def __init__(self):
        self.next_id = 1000
        self.actors = {}
        self.spawn_requests = []

    def get_blueprint_library(self):
        return FakeLibrary()

    def get_map(self):
        return types.SimpleNamespace(name="Town12")

    def try_spawn_actor(self, blueprint, transform):
        self.next_id += 1
        self.spawn_requests.append(blueprint.id)
        actor = FakeActor(self.next_id, blueprint, transform)
        self.actors[actor.id] = actor
        return actor

    def ground_projection(self, location, distance):
        return types.SimpleNamespace(label=carla.CityObjectLabel.Roads, location=carla.Location(location.x, location.y, 0.0))

    def alive(self):
        return [a for a in self.actors.values() if a.is_alive]


class FakeClient:
    def __init__(self, world):
        self.world = world

    def apply_batch_sync(self, commands, do_tick=False):
        for command in commands:
            name = type(command).__name__
            actor = self.world.actors[command.actor_id]
            if name == "DestroyActor":
                actor.is_alive = False
            elif name == "ApplyTransform":
                actor.transform = command.transform
            elif name == "SetSimulatePhysics":
                actor.physics = bool(command.enabled)

        return [types.SimpleNamespace(error="") for _ in commands]


class FakeEgo:
    id = 1

    def __init__(self):
        self.transform = carla.Transform(carla.Location(0.0, EGO_Y, 0.0), carla.Rotation(yaw=0.0))
        self.bounding_box = carla.BoundingBox(carla.Location(0.0, 0.0, 0.75), carla.Vector3D(2.4, 1.08, 0.75))
        self.speed = 0.0
        self.is_alive = True

    def get_transform(self):
        return carla.Transform(
            carla.Location(self.transform.location.x, self.transform.location.y, self.transform.location.z),
            carla.Rotation(yaw=self.transform.rotation.yaw),
        )

    def get_velocity(self):
        return carla.Vector3D(self.speed, 0.0, 0.0)

    def get_angular_velocity(self):
        return carla.Vector3D()

    def get_location(self):
        return self.transform.location


def far_cfg(**overrides):
    local = deepcopy(cfg)

    for key, value in overrides.items():
        local.DETECTION_FAR[key] = value

    return local


class FarManager(dfs.DetectionFarSpawnManager):
    """Runs the real __init__ on fake world / client / ego / route."""

    def __init__(self, local_cfg=None, seed=None):
        local_cfg = deepcopy(local_cfg or cfg)
        if seed is not None:
            local_cfg.SPAWN.SEED = seed
        world = FakeWorld()
        route = [(FakeWaypoint(x, EGO_LANE), None) for x in range(ROUTE_LENGTH)]
        super().__init__(world, FakeClient(world), FakeEgo(), route, local_cfg, route_key="Town12/5")


def drive(manager, updates, step_m=None, annotate=True, on_update=None):
    """Ego moves along the route; one update per cfg UPDATE_INTERVAL_TICKS."""

    dt = manager.det.UPDATE_INTERVAL_TICKS * manager.cfg.SIMULATION.FIXED_DELTA_SECONDS
    speed = 30.0 / 3.6
    step_m = speed * dt if step_m is None else step_m
    manager.ego.speed = speed
    snapshots = []

    for n in range(updates):
        manager.ego.transform.location.x += step_m
        index = int(manager.ego.transform.location.x)
        tick = (n + 1) * manager.det.UPDATE_INTERVAL_TICKS
        annotations = fake_annotations(manager) if annotate else None
        snapshot = manager.update(
            tick, index, visible_valid_count=len((annotations or {}).get("objects", [])),
            next_frame_index=n + 1, frame_annotations=annotations,
        )
        snapshots.append(snapshot)
        if on_update is not None:
            on_update(manager, snapshot)

    return snapshots


def ego_xyz(manager):
    loc = manager.ego.get_transform().location
    return np.array([loc.x, loc.y, loc.z])


def fake_annotations(manager):
    """Stand-in for AnnotationWriter: distance_m = ego origin -> bbox center; valid = projects with min dim >= 8 px."""

    projector = manager._projector()
    w2e = dfs.world_to_ego_matrix(manager.ego.get_transform())
    objects, rejected = [], []

    for m in manager.managed_actors:
        distance = float(np.linalg.norm(m["center_world"] - ego_xyz(manager)))
        if distance > cfg.ANNOTATION.MAX_DISTANCE:
            continue
        box = dfs.project_box_2d(projector, w2e, m["vertices_world"])
        obj = {"actor_id": int(m["actor_id"]), "category": "vehicle", "distance_m": distance}
        if box is None:
            obj["camera_projection"] = {"invalid_reason": "outside_fov"}
            rejected.append(obj)
        elif min(box["width"], box["height"]) < cfg.ANNOTATION.MIN_BBOX_DIM_PX:
            obj["camera_projection"] = {"invalid_reason": "bbox_too_small"}
            rejected.append(obj)
        else:
            objects.append(obj)

    return {"objects": objects, "rejected_objects": rejected}


def spawn_entries(manager):
    return [e for e in manager._pending_log if e["event"] == "spawn"]


class LoggingFarManager(FarManager):
    """Keeps every spawn / despawn log entry (no output files)."""

    def __init__(self, *args, **kwargs):
        self.all_log = []
        super().__init__(*args, **kwargs)

    def _flush_pending_log(self):
        self.all_log.extend(self._pending_log)
        self._pending_log = []


def run_route(updates=250, local_cfg=None, seed=None, on_update=None):
    manager = LoggingFarManager(local_cfg, seed=seed)
    manager.initial_fill(int(manager.ego.transform.location.x))
    snapshots = drive(manager, updates, on_update=on_update)
    manager._flush_pending_log()
    return manager, snapshots


# ------------------------------------------------------------------
# Pure helpers
# ------------------------------------------------------------------

class HelperTest(unittest.TestCase):

    def test_bands_parse_and_lookup(self):
        bands = dfs.parse_bands(cfg.DETECTION_FAR.DISTANCE_BANDS, 40.0, 90.0)
        self.assertEqual([b["name"] for b in bands], ["40_55", "55_70", "70_90"])
        self.assertEqual(dfs.distance_label(39.99, bands), "near")
        self.assertEqual(dfs.distance_label(40.0, bands), "40_55")
        self.assertEqual(dfs.distance_label(55.0, bands), "55_70")
        self.assertEqual(dfs.distance_label(90.0, bands), "70_90")
        self.assertEqual(dfs.distance_label(90.01, bands), "beyond")

    def test_bands_validated(self):
        with self.assertRaises(ValueError):
            dfs.parse_bands(((30.0, 55.0, 3),), 40.0, 90.0)
        with self.assertRaises(ValueError):
            dfs.parse_bands(((40.0, 60.0, 3), (55.0, 90.0, 3)), 40.0, 90.0)
        with self.assertRaises(ValueError):
            dfs.parse_bands(((50.0, 50.0, 3),), 40.0, 90.0)

    def test_occlusion_ratio(self):
        far = {"box": (0, 0, 10, 10), "depth": 80.0}
        near = {"box": (5, 0, 15, 10), "depth": 50.0}
        self.assertAlmostEqual(dfs.occlusion_ratio(far["box"], near["box"]), 0.5)
        # Candidate far behind a near object, and candidate near in front of a far object.
        self.assertAlmostEqual(dfs.max_pairwise_occlusion(far, [near]), 0.5)
        self.assertAlmostEqual(dfs.max_pairwise_occlusion(near, [far]), 0.5)
        self.assertEqual(dfs.max_pairwise_occlusion(far, [{"box": (20, 0, 30, 10), "depth": 50.0}, None]), 0.0)

    def test_signed_lateral(self):
        route = np.array([[x, 0.0] for x in range(10)], dtype=float)
        arc = np.arange(10, dtype=float)
        s, lat = dfs.signed_route_projection(route, arc, 4.2, 3.0)
        self.assertEqual(s, 4.0)
        self.assertAlmostEqual(lat, math.hypot(0.2, 3.0))   # +y = right of +x heading
        self.assertLess(dfs.signed_route_projection(route, arc, 4.0, -3.0)[1], 0.0)

    def test_lane_enumeration_crosses_center(self):
        lanes = dfs.enumerate_driving_lanes(FakeWaypoint(10, EGO_LANE), 10, 25.0, carla.LaneType.Driving)
        self.assertEqual(sorted(w.lane_id for w in lanes), [-3, -2, -1, 1, 2, 3])   # shoulder skipped

    def test_plan_requests_entry_mode(self):
        bands = dfs.parse_bands(cfg.DETECTION_FAR.DISTANCE_BANDS, 40.0, 90.0)
        requests = dfs.plan_spawn_requests(bands, [1, 2, 3], [1, 1, 1], "entry", 75.0, 10)
        self.assertEqual(requests, [(2, 75.0, 90.0, 3)])                  # near bands wait
        requests = dfs.plan_spawn_requests(bands, [1, 0, 3], [10, 0, 1], "entry", 75.0, 10)
        self.assertIn((0, 40.0, 55.0, 1), requests)                       # patience reached
        self.assertEqual(len(dfs.plan_spawn_requests(bands, [1, 2, 3], [0, 0, 0], "direct", 75.0, 10)), 3)
        self.assertEqual(len(dfs.plan_spawn_requests(bands, [1, 2, 3], [0, 0, 0], "entry", 75.0, 10, initial=True)), 3)

    def test_interleave_and_deficit_caps(self):
        queue = dfs.interleave_requests([(0, 40, 55, 2), (2, 75, 90, 2)], 3)
        self.assertEqual([q[0] for q in queue], [2, 0, 2])
        self.assertEqual(dfs.band_deficit(3, 1, 2, 6), 2)
        self.assertEqual(dfs.band_deficit(3, 1, 6, 6), 0)    # band full
        self.assertEqual(dfs.band_deficit(3, 5, 0, 6), 0)    # never removes

    def test_count_annotations_by_band(self):
        bands = dfs.parse_bands(cfg.DETECTION_FAR.DISTANCE_BANDS, 40.0, 90.0)
        counts = dfs.count_annotations_by_band(
            [{"actor_id": 1, "category": "vehicle", "distance_m": 45.0},
             {"actor_id": 2, "category": "vehicle", "distance_m": 89.0},
             {"actor_id": 3, "category": "pedestrian", "distance_m": 45.0},
             {"actor_id": 4, "category": "vehicle", "distance_m": 20.0}],
            [{"actor_id": 5, "category": "vehicle", "distance_m": 60.0,
              "camera_projection": {"invalid_reason": "too_occluded"}}],
            bands,
        )
        self.assertEqual(counts["40_55"]["camera_valid"], 1)
        self.assertEqual(counts["70_90"]["camera_valid"], 1)
        self.assertEqual(counts["near"]["camera_valid"], 1)
        self.assertEqual(counts["55_70"]["rejected_by_reason"]["too_occluded"], 1)

    def test_fallback_projector_matches_calibration_formula(self):
        projector = dfs.cfg_camera_projector(cfg)
        fx = cfg.SENSOR.CAMERA.WIDTH / (2.0 * math.tan(math.radians(cfg.SENSOR.CAMERA.FOV) / 2.0))
        self.assertAlmostEqual(projector.K[0, 0], fx)
        # A point straight ahead of the left camera projects onto the principal point.
        point = np.array([[50.0 + cfg.SENSOR.CAMERA.X, cfg.SENSOR.STEREO.LEFT_Y, cfg.SENSOR.CAMERA.Z]])
        uv, valid = projector.project(projector.ego_to_cv(point))
        self.assertTrue(valid[0])
        self.assertAlmostEqual(uv[0, 0], cfg.SENSOR.CAMERA.WIDTH / 2.0, places=6)
        self.assertAlmostEqual(uv[0, 1], cfg.SENSOR.CAMERA.HEIGHT / 2.0, places=6)


# ------------------------------------------------------------------
# Config isolation
# ------------------------------------------------------------------

class ConfigIsolationTest(unittest.TestCase):

    def test_detection_cfg_untouched(self):
        before = deepcopy(dict(cfg.DETECTION))
        manager = FarManager()
        self.assertEqual(dict(cfg.DETECTION), before)
        self.assertEqual(cfg.DETECTION.YAW_RANDOM_RANGE_DEG, 360.0)
        self.assertEqual(cfg.DETECTION.UPDATE_INTERVAL_TICKS, 2)
        # The manager runs on the overridden copy.
        self.assertEqual(manager.det.UPDATE_INTERVAL_TICKS, 4)
        self.assertEqual(manager.det.SEED_STREAM, 7201)
        self.assertFalse(manager.det.PER_FRAME_RANDOMIZATION)
        self.assertFalse(manager.per_frame)

    def test_overrides_multiple_of_record_stride(self):
        self.assertEqual(cfg.DETECTION_FAR.DETECTION_OVERRIDES.UPDATE_INTERVAL_TICKS % cfg.RECORDING.STRIDE_TICKS, 0)

    def test_apply_overrides_in_place(self):
        local = deepcopy(cfg)
        applied = dfs.apply_detection_far_overrides(local)
        self.assertEqual(local.DETECTION.UPDATE_INTERVAL_TICKS, 4)
        self.assertIn("SEED_STREAM", applied)


# ------------------------------------------------------------------
# 1-8. Manager behavior on the synthetic highway
# ------------------------------------------------------------------

class SpawnRuleTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.occlusion_at_spawn = []

        def record_occlusion(manager, snapshot):
            fresh = [m for m in manager.managed_actors if m["spawn_tick"] == snapshot["tick"]]
            projector = manager._projector()
            w2e = dfs.world_to_ego_matrix(manager.ego.get_transform())
            for m in fresh:
                box = dfs.project_box_2d(projector, w2e, m["vertices_world"])
                others = [dfs.project_box_2d(projector, w2e, o["vertices_world"]) for o in manager.managed_actors if o is not m]
                cls.occlusion_at_spawn.append(dfs.max_pairwise_occlusion(box, others))
            # 5. OBB overlap, every update.
            for i, a in enumerate(manager.managed_actors):
                for b in manager.managed_actors[i + 1:]:
                    assert not ds.obb_overlap_2d(a["obb"], b["obb"]), (a["actor_id"], b["actor_id"])

        cls.manager, cls.snapshots = run_route(250, on_update=record_occlusion)
        cls.spawns = [e for e in cls.manager.all_log if e["event"] == "spawn"]
        cls.despawns = [e for e in cls.manager.all_log if e["event"] == "despawn"]

    def test_spawns_happened(self):
        self.assertGreater(len(self.spawns), 30)

    # 1
    def test_spawn_distance_40_90(self):
        for entry in self.spawns:
            self.assertGreaterEqual(entry["distance_m"], 40.0)
            self.assertLessEqual(entry["distance_m"], 90.0)
            self.assertEqual(entry["distance_reference"], "ego_origin_to_bbox_center_3d")
            self.assertIn(entry["band"], ("40_55", "55_70", "70_90"))
        stats = self.manager.collect_statistics()["spawn_distance_m"]
        self.assertGreaterEqual(stats["min"], 40.0)
        self.assertLessEqual(stats["max"], 90.0)

    def test_refill_enters_far(self):
        # After the initial fill, entry mode places new vehicles mostly at >= 75 m.
        later = [e for e in self.spawns if e["spawn_tick"] > 0]
        self.assertTrue(later)
        far_share = np.mean([e["distance_m"] >= cfg.DETECTION_FAR.ENTRY_MIN_DISTANCE_M for e in later])
        self.assertGreater(far_share, 0.7)

    # 2
    def test_vehicles_only(self):
        self.assertEqual({e["category"] for e in self.spawns}, {"vehicle"})
        ids = set(self.manager.world.spawn_requests)
        self.assertFalse(ids & {"vehicle.mitsubishi.fusorosa", "vehicle.yamaha.yzf", "vehicle.bh.crossbike"})
        self.assertTrue(all(i.startswith("vehicle.") for i in ids))
        pools = self.manager.blueprint_pools
        self.assertEqual(pools["pedestrian"], [])
        self.assertEqual(pools["cyclist"], [])
        self.assertEqual(pools["motorcyclist"], [])
        self.assertEqual(
            sorted(bp.id for bp in pools["vehicle"]),
            ["vehicle.audi.a2", "vehicle.carlamotors.european_hgv", "vehicle.mercedes.sprinter", "vehicle.tesla.model3"],
        )

    def test_vehicle_pool_consistent_with_traffic_categories(self):
        pool = get_traffic_blueprints(self.manager.world)["vehicle"]
        expected = sorted(bp.id for bp in pool if not is_bus_blueprint(bp))
        self.assertEqual(sorted(bp.id for bp in self.manager.blueprint_pools["vehicle"]), expected)

    # 3
    def test_yaw_equals_lane_yaw(self):
        lane_by_y = {round(y, 3): yaw for y, yaw, kind in LANES.values() if kind == "Driving"}
        for entry in self.spawns:
            self.assertEqual(entry["yaw_offset"], 0.0)
            self.assertEqual(entry["final_yaw"], entry["waypoint_yaw"])
            y = round(entry["location"][1], 3)
            self.assertIn(y, lane_by_y)          # lane center (LATERAL_OFFSET_MAX_M = 0)
            self.assertEqual(entry["final_yaw"], lane_by_y[y])
            self.assertEqual(entry["direction"], "same" if lane_by_y[y] == 0.0 else "opposite")
        for actor in self.manager.world.actors.values():
            self.assertFalse(actor.physics)       # static
        self.assertEqual(set(e["direction"] for e in self.spawns), {"same", "opposite"})

    # 4
    def test_lifecycle_keep_despawn_refill(self):
        self.assertTrue(self.despawns)
        reasons = Counter(e["reason"] for e in self.despawns)
        self.assertTrue(set(reasons) <= {"behind", "far", "ego_lane_near", "ego_collision", "ego_hazard", "retain_limit"})
        self.assertIn("behind", reasons)
        # Removed only once out of camera, except the ego-lane / safety rules.
        for entry in self.despawns:
            if entry["reason"] in ("behind", "far"):
                self.assertFalse(entry["visible_in_camera"])
        # Vehicles persisted across many updates and came closer than 40 m.
        lifetimes = [e["lifetime_ticks"] for e in self.despawns if e["reason"] == "behind"]
        self.assertGreater(np.median(lifetimes), 20 * self.manager.det.UPDATE_INTERVAL_TICKS)
        self.assertGreater(sum(s["bands"]["near"]["managed"] for s in self.snapshots), 0)
        # Refill: more spawned than the initial fill, managed count bounded.
        self.assertGreater(len([e for e in self.spawns if e["spawn_tick"] > 0]), 10)
        self.assertLessEqual(max(s["managed"] for s in self.snapshots), self.manager.det.MAX_MANAGED_OBJECTS)
        self.assertLessEqual(max(s["spawned"] for s in self.snapshots), self.manager.det.MAX_NEW_PER_UPDATE)

    def test_ego_lane_vehicles_removed_before_hazard_distance(self):
        for entry in self.despawns:
            if entry["is_ego_lane_candidate"]:
                self.assertGreaterEqual(entry["relative_s"], 0.0 if entry["reason"] == "ego_lane_near" else -1e9)
        ego_lane_alive_close = [
            m for m in self.manager.managed_actors
            if m["on_ego_path"] and 0.0 <= m["route_s"] - self.manager.ego.transform.location.x < 15.0
        ]
        self.assertEqual(ego_lane_alive_close, [])

    def test_static_poses_never_move(self):
        for m in self.manager.managed_actors:
            loc = self.manager.world.actors[m["actor_id"]].transform.location
            self.assertAlmostEqual(loc.x, m["transform"].location.x)
            self.assertAlmostEqual(loc.y, m["transform"].location.y)

    # 6
    def test_band_counts_reported(self):
        for snapshot in self.snapshots:
            for label in ("40_55", "55_70", "70_90", "near", "beyond"):
                self.assertTrue(set(dfs.BAND_STAT_FIELDS) <= set(snapshot["bands"][label]))
        mean_valid = {
            label: np.mean([s["bands"][label]["camera_valid"] for s in self.snapshots[20:]])
            for label in ("40_55", "55_70", "70_90")
        }
        # Every band is populated on average (targets 3 / 3 / 4).
        for label, value in mean_valid.items():
            self.assertGreater(value, 1.0, label)
        summary = self.manager.collect_statistics()
        self.assertEqual(summary["collection_mode"], "detection_far")
        self.assertIn("occlusion_rejection", summary["bands"]["70_90"])
        self.assertIn("small_bbox_rejection", summary["bands"]["70_90"])
        self.assertIn("spawn_failure", summary["bands"]["70_90"])

    # 7
    def test_no_excessive_occlusion_at_spawn(self):
        self.assertTrue(self.occlusion_at_spawn)
        self.assertLessEqual(max(self.occlusion_at_spawn), cfg.DETECTION_FAR.MAX_SPAWN_OCCLUSION_RATIO + 1e-9)

    def test_same_lane_gap(self):
        managed = self.manager.managed_actors
        for i, a in enumerate(managed):
            for b in managed[i + 1:]:
                if a["direction"] == b["direction"] and abs(a["signed_lateral"] - b["signed_lateral"]) < 1.5:
                    self.assertGreaterEqual(abs(a["route_s"] - b["route_s"]), cfg.DETECTION_FAR.MIN_SAME_LANE_GAP_M)

    def test_multiple_lanes_used(self):
        self.assertGreaterEqual(len({round(e["signed_lateral"], 1) for e in self.spawns}), 5)


class OcclusionRejectTest(unittest.TestCase):

    def test_candidate_behind_existing_vehicle_rejected(self):
        manager = FarManager(far_cfg(MIN_SAME_LANE_GAP_M=0.0))
        context = manager._make_context(0)
        # Vehicle at 50 m in the lane next to the ego.
        rejected = Counter()
        self.assertTrue(manager.spawn_far_object(0, context, 0, 49.0, 51.0, rejected))
        existing = manager.managed_actors[0]
        y, yaw = existing["transform"].location.y, existing["transform"].rotation.yaw
        # The same line of sight 12 m farther: hidden behind it.
        x = existing["transform"].location.x * 62.0 / 50.0
        vertices = dfs.box_vertices_world(x, EGO_Y + (y - EGO_Y) * 62.0 / 50.0, 0.75, yaw, 2.4, 1.08, 0.75)
        self.assertEqual(manager.validate_view(vertices, context), "occlusion")

    def test_small_bbox_rejected(self):
        manager = FarManager(far_cfg(MIN_SPAWN_BBOX_DIM_PX=500))
        rejected = Counter()
        self.assertFalse(manager.spawn_far_object(0, manager._make_context(0), 2, 75.0, 90.0, rejected))
        self.assertGreater(rejected["small_bbox"], 0)
        self.assertEqual(manager.band_totals["70_90"]["spawned"], 0)

    def test_retry_limit(self):
        manager = FarManager(far_cfg(MIN_SPAWN_BBOX_DIM_PX=500))
        rejected = Counter()
        manager.spawn_far_object(0, manager._make_context(0), 2, 75.0, 90.0, rejected)
        self.assertLessEqual(sum(rejected.values()), manager.det.MAX_SPAWN_RETRIES)
        self.assertEqual(manager.failed_objects, 1)

    def test_exclude_ego_lane(self):
        manager, _ = run_route(80, local_cfg=far_cfg(EGO_LANE_POLICY="exclude"))
        spawns = [e for e in manager.all_log if e["event"] == "spawn"]
        self.assertTrue(spawns)
        self.assertFalse(any(e["is_ego_lane_candidate"] for e in spawns))


class DeterminismTest(unittest.TestCase):

    def signature(self, manager):
        return [
            (e["blueprint_id"], e["color"], round(e["location"][0], 4), round(e["location"][1], 4), e["final_yaw"], e["spawn_tick"])
            for e in manager.all_log if e["event"] == "spawn"
        ]

    def test_same_seed_same_scene(self):
        a, _ = run_route(60, seed=3)
        b, _ = run_route(60, seed=3)
        c, _ = run_route(60, seed=4)
        self.assertEqual(self.signature(a), self.signature(b))
        self.assertNotEqual(self.signature(a), self.signature(c))


# ------------------------------------------------------------------
# 8. World-state round trip
# ------------------------------------------------------------------

class FakeSnapshotActor:
    def __init__(self, actor):
        self.actor = actor

    def get_transform(self):
        return self.actor.transform

    def get_velocity(self):
        return carla.Vector3D(0, 0, 0)

    def get_angular_velocity(self):
        return carla.Vector3D(0, 0, 0)


class FakeSnapshot:
    def __init__(self, world, ego):
        self.world = world
        self.ego = ego

    def find(self, actor_id):
        if actor_id == self.ego.id:
            return FakeSnapshotActor(self.ego)
        actor = self.world.actors.get(actor_id)
        return FakeSnapshotActor(actor) if actor is not None and actor.is_alive else None


class WorldStateReplayTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_world_state_restores_same_vehicles(self):
        manager = LoggingFarManager()
        manager.initial_fill(0)
        recorder = WorldStateRecorder(self.tmp)
        manager.set_logical_id_resolver(recorder.logical_id_for)
        recorded = []

        for frame in range(40):
            if frame:
                drive(manager, 1)
            recorder.record_frame(frame, frame, 0.1 * frame, FakeSnapshot(manager.world, manager.ego), manager.ego, manager.managed_actors)
            recorded.append({
                recorder.logical_id_for(m["actor_id"]): (m["blueprint_id"], m["color"], m["transform"])
                for m in manager.managed_actors
            })

        recorder.finalize()
        reader = WorldStateReader(self.tmp)
        self.assertEqual(len(reader), 40)

        for frame, expected in enumerate(recorded):
            state = reader.load_frame(frame)
            self.assertEqual({int(k) for k in state["actors"]}, set(expected))
            for logical_id, (bp_id, color, transform) in expected.items():
                info = reader.actors[logical_id]
                self.assertEqual(info["blueprint_id"], bp_id)
                self.assertEqual(info["category"], "vehicle")
                self.assertEqual(info["attributes"].get("color"), color)
                pose = state["actors"][str(logical_id)]["transform"]
                self.assertAlmostEqual(pose["x"], transform.location.x, places=5)
                self.assertAlmostEqual(pose["y"], transform.location.y, places=5)
                self.assertAlmostEqual(pose["z"], transform.location.z, places=5)
                self.assertAlmostEqual(pose["yaw"], transform.rotation.yaw, places=5)

        # A vehicle keeps one logical id for its whole life (persistent policy).
        first = set(recorded[0])
        self.assertTrue(first & set(recorded[5]))


# ------------------------------------------------------------------
# Pipeline wiring (source level; collect_dataset needs CARLA to run)
# ------------------------------------------------------------------

class PipelineWiringTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.source = (PROJECT_ROOT / "scripts" / "collect_dataset.py").read_text(encoding="utf-8")

    def test_cli_and_modes(self):
        self.assertIn('choices=["canonical", "dynamic", "detection", DETECTION_FAR_POLICY]', self.source)
        self.assertIn('DETECTION_POLICIES = ("detection", DETECTION_FAR_POLICY)', self.source)
        self.assertIn("recorded_collection_mode(reader.geometry_root) in DETECTION_POLICIES", self.source)
        self.assertIn("apply_detection_far_overrides(cfg)", self.source)

    def test_collection_mode_mapping(self):
        namespace = {"DETECTION_FAR_POLICY": "detection_far"}
        start = self.source.index("DETECTION_POLICIES = (")
        end = self.source.index("def write_json")
        exec(self.source[start:end], namespace)
        mode = namespace["collection_mode_for"]
        self.assertEqual(mode("canonical"), "canonical")
        self.assertEqual(mode("dynamic"), "canonical")
        self.assertEqual(mode("detection"), "detection")
        self.assertEqual(mode("detection_far"), "detection_far")

    def test_annotations_forwarded_only_for_far(self):
        self.assertIn('{"frame_annotations": annotation_writer.last_frame_objects}', self.source)
        self.assertIn("if background_policy == DETECTION_FAR_POLICY", self.source)


if __name__ == "__main__":
    unittest.main()
