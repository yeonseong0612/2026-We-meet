"""
scripts/tests/test_visualize_town12_fog_offline.py

Offline (no CARLA server) checks for scripts/tests/visualize_town12_fog.py:
the weather table, CLI, collection / GPU / busy-server guards, output-dir
protection, frame-exact sensor matching, frame selection, contrast metrics,
scene comparison, the contact sheet, and a whole run against a fake CARLA
(real WorldStateReplayer on a synthetic dataset).

It cannot say anything about real Unreal rendering: exposure locking, TAA
isolation and fog appearance need the live run.

Run:
    python -m unittest scripts.tests.test_visualize_town12_fog_offline -v
"""

import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.tests import visualize_town12_fog as fog

H, W = 768, 1024


# ------------------------------------------------------------
# Fake CARLA
# ------------------------------------------------------------

class Location:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z


class Rotation:
    def __init__(self, pitch=0.0, yaw=0.0, roll=0.0):
        self.pitch, self.yaw, self.roll = pitch, yaw, roll


class Transform:
    def __init__(self, location=None, rotation=None):
        self.location = location or Location()
        self.rotation = rotation or Rotation()


class Weather:
    FIELDS = dict(fog.COMMON_WEATHER, cloudiness=0.0, fog_density=0.0, fog_distance=0.0,
                  scattering_intensity=0.0, mie_scattering_scale=0.0, dust_storm=0.0)

    def __init__(self):
        for name in self.FIELDS:
            setattr(self, name, 0.0)

    def copy(self):
        other = Weather()
        other.__dict__.update(self.__dict__)
        return other


class Command:
    def __init__(self, name, *args):
        self.name, self.args = name, args


class Response:
    error = ""


def make_carla():
    module = types.ModuleType("carla")
    module.Location, module.Rotation, module.Transform = Location, Rotation, Transform
    module.Vector3D = Location
    module.WeatherParameters = Weather
    module.WalkerControl = lambda direction, speed: ("walker", speed)
    module.VehicleLightState = lambda value: value
    module.TrafficLightState = types.SimpleNamespace(Red="Red", Green="Green")
    module.CityObjectLabel = types.SimpleNamespace(
        Car=1, Bus=2, Truck=3, Motorcycle=4, Bicycle=5, Train=6, Pedestrians=7, Rider=8)
    module.command = types.SimpleNamespace(
        SetSimulatePhysics=lambda *a: Command("physics", *a),
        ApplyTransform=lambda *a: Command("transform", *a),
        ApplyWalkerControl=lambda *a: Command("walker", *a),
        SetVehicleLightState=lambda *a: Command("light", *a),
    )
    return module


class Blueprint:
    def __init__(self, blueprint_id):
        self.id = blueprint_id
        self.attrs = {}
        if blueprint_id.startswith("sensor.camera"):
            self.attrs = {"image_size_x": "", "image_size_y": "", "fov": "", "sensor_tick": "",
                          "exposure_mode": "histogram", "exposure_min_bright": "10", "exposure_max_bright": "12"}
        elif blueprint_id.startswith("vehicle."):
            self.attrs = {"color": "0,0,0", "role_name": ""}

    def has_attribute(self, name):
        return name in self.attrs

    def set_attribute(self, name, value):
        self.attrs[name] = value


class Library:
    def find(self, blueprint_id):
        return Blueprint(blueprint_id)


class Actor:
    def __init__(self, world, actor_id, blueprint, transform, parent=None):
        self.world, self.id, self.type_id = world, actor_id, blueprint.id
        self.transform, self.parent = transform, parent
        self.attributes = dict(blueprint.attrs)
        self.is_alive = True
        self.callback = None
        self.spawn_frame = world.frame

    def get_transform(self):
        if self.parent is None:
            return self.transform
        p, r = self.parent.transform.location, self.transform.location
        return Transform(Location(p.x + r.x, p.y + r.y, p.z + r.z), self.parent.transform.rotation)

    def get_location(self):
        return self.get_transform().location

    def set_simulate_physics(self, _value):
        pass

    def listen(self, callback):
        self.callback = callback

    def stop(self):
        self.callback = None

    def destroy(self):
        self.is_alive = False
        self.world.actors.pop(self.id, None)


class ActorList(list):
    def filter(self, _pattern):
        return ActorList()


class Image:
    def __init__(self, frame, pixels):
        self.frame, self.height, self.width = frame, pixels.shape[0], pixels.shape[1]
        self.raw_data = pixels.tobytes()


class Snapshot:
    def __init__(self, world):
        self.frame, self.world = world.frame, world

    def find(self, actor_id):
        return self.world.actors.get(actor_id)


class Settings:
    def __init__(self):
        self.synchronous_mode, self.fixed_delta_seconds, self.no_rendering_mode = False, None, False


class World:
    def __init__(self, semantic):
        self.actors, self.frame, self.next_id = {}, 1000, 1
        self.weather, self.settings = Weather(), Settings()
        self.semantic = semantic
        self.break_weather = False
        self.rgb_cameras = []
        self.weather_at_spawn = []
        self.events = []

    # --- API used by the script ---
    def get_settings(self):
        out = Settings()
        out.__dict__.update(self.settings.__dict__)
        return out

    def apply_settings(self, settings):
        self.settings = settings

    def get_weather(self):
        got = self.weather.copy()
        if self.break_weather:
            got.fog_density += 1.0
        return got

    def set_weather(self, weather):
        self.weather = weather.copy()
        self.events.append("set_weather")

    def get_map(self):
        return types.SimpleNamespace(name="Carla/Maps/Town12/Town12")

    def get_blueprint_library(self):
        return Library()

    def get_actors(self):
        return ActorList(self.actors.values())

    def get_snapshot(self):
        return Snapshot(self)

    def get_environment_objects(self, _label):
        return []

    def enable_environment_objects(self, _ids, _state):
        pass

    def freeze_all_traffic_lights(self, _state):
        pass

    def try_spawn_actor(self, blueprint, transform, attach_to=None):
        actor = Actor(self, self.next_id, blueprint, transform, attach_to)
        self.actors[actor.id] = actor
        self.next_id += 1
        if blueprint.id == "sensor.camera.rgb":
            self.rgb_cameras.append(actor)
            self.weather_at_spawn.append(self.weather.fog_density)
        return actor

    def _rgb(self):
        fog_amount = self.weather.fog_density / 100.0
        background = 150.0
        vehicle = background - 100.0 * (1.0 - fog_amount)
        pixels = np.full((H, W, 4), 255, dtype=np.uint8)
        gray = np.where(np.isin(self.semantic, fog.VEHICLE_SEMANTIC_TAGS), vehicle, background)
        pixels[..., :3] = np.clip(gray, 0, 255).astype(np.uint8)[..., None]
        return pixels

    def tick(self, _timeout=None):
        self.frame += 1

        for actor in list(self.actors.values()):
            if actor.callback is None or (self.frame - actor.spawn_frame) % 2:
                continue
            if actor.type_id == "sensor.camera.rgb":
                actor.callback(Image(self.frame, self._rgb()))
            elif actor.type_id == "sensor.camera.semantic_segmentation":
                pixels = np.zeros((H, W, 4), dtype=np.uint8)
                pixels[..., 2] = self.semantic
                actor.callback(Image(self.frame, pixels))

        return self.frame


class Client:
    def __init__(self, world):
        self.world, self.load_calls = world, 0

    def set_timeout(self, _value):
        pass

    def get_server_version(self):
        return "0.9.15"

    def get_client_version(self):
        return "0.9.15"

    def get_world(self):
        return self.world

    def get_available_maps(self):
        return ["/Game/Carla/Maps/Town12/Town12"]

    def load_world(self, _name):
        self.load_calls += 1
        return self.world

    def apply_batch_sync(self, commands, _do_tick=False):
        for command in commands:
            if command.name == "transform":
                self.world.actors[command.args[0]].transform = command.args[1]
        return [Response() for _ in commands]


# ------------------------------------------------------------
# Synthetic dataset
# ------------------------------------------------------------

def tf(x, y=0.0, z=0.5):
    return {"x": x, "y": y, "z": z, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}


def write_dataset(route):
    from src.data.calibration import camera_intrinsic_matrix

    geometry = route / "geometry"
    for name in ("world_state", "labels/object_3d", "semantic", "conditions_placeholder"):
        (geometry / name).mkdir(parents=True, exist_ok=True)
    (geometry / "conditions_placeholder").rmdir()
    (route / "conditions" / "day_fog" / "rgb_left").mkdir(parents=True)
    (route / "conditions" / "day_fog" / "rgb_left" / "000000.png").write_bytes(b"png")
    (geometry / "COMPLETE").write_text("{}")
    (geometry / "sequence.json").write_text(json.dumps({"town": "Town12", "collection_mode": "detection_far"}))

    T = np.eye(4)
    T[:3, 3] = [-2.0, 0.12, -1.1]
    K = camera_intrinsic_matrix(W, H, 60.0)
    (geometry / "calibration.json").write_text(json.dumps({
        "cameras": {"rgb_left": {"K": K.tolist(), "T_camera_from_ego": T.tolist(), "width": W, "height": H,
                                 "fov_deg": 60.0}},
        "coordinate_systems": {"T_cv_from_carla": np.eye(4).tolist()},
        "stereo": {"baseline_m": 0.24},
    }))
    (geometry / "actors.json").write_text(json.dumps({
        "1": {"category": "vehicle", "blueprint_id": "vehicle.audi.a2", "attributes": {"color": "10,20,30"}},
        "2": {"category": "vehicle", "blueprint_id": "vehicle.audi.tt", "attributes": {"color": "40,50,60"}},
    }))

    for frame in range(3):
        state = {"frame_id": frame, "carla_frame": 50 + frame, "timestamp": 1.0 * frame,
                 "ego": {"transform": tf(100.0)}, "spawned": [], "removed": [], "traffic_lights": {},
                 "actors": {"1": {"transform": tf(150.0), "velocity": {"x": 3.0, "y": 0.0, "z": 0.0}},
                            "2": {"transform": tf(175.0, 3.0), "velocity": {"x": 0.0, "y": 0.0, "z": 0.0}}}}
        (geometry / "world_state" / f"{frame:06d}.json").write_text(json.dumps(state))
        far = [{"category": "vehicle", "distance_m": 50.0, "logical_id": 1,
                "camera_projection": {"camera_valid": True, "bbox_2d_xyxy": [300, 300, 340, 330], "visible_area_px": 1200}}]
        if frame == 1:
            far.append({"category": "vehicle", "distance_m": 75.0, "logical_id": 2,
                        "camera_projection": {"camera_valid": True, "bbox_2d_xyxy": [600, 300, 630, 320], "visible_area_px": 600}})
        (geometry / "labels" / "object_3d" / f"{frame:06d}.json").write_text(json.dumps({"objects": far}))

        semantic = np.zeros((H, W), dtype=np.uint8)
        semantic[300:330, 300:340] = 14
        if frame == 1:
            semantic[300:320, 600:630] = 14
        np.save(str(geometry / "semantic" / f"{frame:06d}.npy"), semantic)

    return np.load(str(geometry / "semantic" / "000001.npy"))


def tree_digest(root):
    out = {}
    for directory, _dirs, names in os.walk(str(root)):
        for name in names:
            path = os.path.join(directory, name)
            with open(path, "rb") as f:
                out[path] = (hashlib.sha256(f.read()).hexdigest(), os.stat(path).st_mtime_ns)
    return out


class TempCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, str(self.root), True)


# ------------------------------------------------------------
# Pure pieces
# ------------------------------------------------------------

class WeatherTableTest(unittest.TestCase):
    def test_table_matches_request(self):
        table = {"A": (80, 25, 10, 0, 0), "B": (80, 25, 10, 1, 0.03), "C": (40, 25, 10, 1, 0.03),
                 "D": (40, 40, 10, 1, 0.03), "E": (40, 40, 5, 1, 0.03), "F": (40, 60, 5, 1, 0.03)}
        self.assertEqual([c["id"] for c in fog.CASES], list("ABCDEF"))
        for case in fog.CASES:
            self.assertEqual(tuple(case[n] for n in fog.VARIED_FIELDS), tuple(float(v) for v in table[case["id"]]))

    def test_common_settings(self):
        for case in fog.CASES:
            w = fog.case_weather(case)
            self.assertEqual((w["sun_altitude_angle"], w["sun_azimuth_angle"], w["fog_falloff"]), (45.0, 0.0, 0.1))
            self.assertEqual(w["rayleigh_scattering_scale"], 0.0331)
            for name in ("precipitation", "precipitation_deposits", "wetness", "wind_intensity"):
                self.assertEqual(w[name], 0.0)

    def test_output_names(self):
        self.assertEqual(set(fog.OUTPUT_FILES), {
            "A_baseline.png", "B_scattering.png", "C_cloudiness.png", "D_density40.png", "E_distance5.png",
            "F_density60.png", "comparison_grid.png", "weather_parameters.json"})

    def test_mismatch_detection(self):
        self.assertEqual(fog.weather_mismatches({"a": 1.0}, {"a": 1.0005}), {})
        self.assertIn("a", fog.weather_mismatches({"a": 1.0}, {"a": 1.1}))
        self.assertIn("a", fog.weather_mismatches({"a": 1.0}, {}))

    def test_labels_show_single_change(self):
        lines = fog.case_label_lines(fog.CASES[2], fog.CASES[1])
        self.assertEqual(lines[0], "C  cloudiness")
        self.assertIn("cloud=40", lines[1])
        self.assertEqual(lines[2], "vs B: cloud 80->40")


class CliTest(unittest.TestCase):
    def test_defaults(self):
        args = fog.parse_args([])
        self.assertEqual((args.port, args.gpu, args.frame), (7000, 6, None))
        self.assertEqual(args.output_dir, "visualizations/fog_town12_route5")
        self.assertEqual(args.route_root, "/home/gpuadmin/Dataset/carla/Town12/Town12/route_5")

    def test_overrides(self):
        args = fog.parse_args(["--port", "7100", "--frame", "42", "--output-dir", "x"])
        self.assertEqual((args.port, args.frame, args.output_dir), (7100, 42, "x"))

    def test_invalid(self):
        for argv in (["--frame", "-1"], ["--grid-scale", "0"], ["--near-m", "90", "--far-m", "40"], ["--settle-ticks", "1"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                fog.parse_args(argv)


class GuardTest(TempCase):
    def add_proc(self, pid, argv, environ=b""):
        d = self.root / str(pid)
        d.mkdir()
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
        (d / "environ").write_bytes(environ)

    def test_scan_reads_port_and_ignores_others(self):
        self.add_proc(10, ["python", "scripts/collect_dataset.py", "--port", "7000"])
        self.add_proc(11, ["/usr/bin/python3", "scripts/run_doptimal_dataset.py", "--port=2100"])
        self.add_proc(12, ["python", "scripts/collect_dataset.py"])
        self.add_proc(13, ["vim", "scripts/collect_dataset.py"])
        self.add_proc(14, ["python", "train.py"])
        found = fog.scan_collection_processes(str(self.root), own_pid=1)
        self.assertEqual([(p["pid"], p["port"]) for p in found], [(10, 7000), (11, 2100), (12, 2000)])

    def test_same_port_never_overridable(self):
        procs = [{"pid": 1, "script": "collect_dataset.py", "port": 7000, "cmdline": ""}]
        for allow in (False, True):
            refusal, _ = fog.collection_guard(procs, 7000, allow)
            self.assertIn("Not running", refusal)

    def test_other_port_needs_flag(self):
        procs = [{"pid": 1, "script": "collect_dataset.py", "port": 2000, "cmdline": ""}]
        self.assertIsNotNone(fog.collection_guard(procs, 7000, False)[0])
        refusal, warnings = fog.collection_guard(procs, 7000, True)
        self.assertIsNone(refusal)
        self.assertEqual(len(warnings), 1)

    def test_no_proc_warns(self):
        self.assertIsNone(fog.scan_collection_processes(str(self.root / "missing")))
        refusal, warnings = fog.collection_guard(None, 7000, False)
        self.assertIsNone(refusal)
        self.assertEqual(len(warnings), 1)

    def test_gpu(self):
        self.add_proc(20, ["/opt/CarlaUE4-Linux-Shipping", "-carla-rpc-port=7000", "-graphicsadapter=6"],
                      b"CUDA_VISIBLE_DEVICES=6\0")
        server = fog.find_server_process(7000, str(self.root))
        self.assertEqual((server["pid"], server["cuda_visible_devices"]), (20, "6"))
        self.assertEqual(fog.gpu_guard(server, 6), (None, []))
        self.assertIn("expected 3", fog.gpu_guard(server, 3)[0])
        self.assertIsNone(fog.find_server_process(7001, str(self.root)))
        self.assertIsNone(fog.gpu_guard(None, 6)[0])

    def test_world_busy(self):
        world = World(np.zeros((H, W), dtype=np.uint8))
        self.assertEqual(fog.world_busy_reasons(world, sleep=lambda _s: None), [])
        world.try_spawn_actor(Blueprint("vehicle.audi.a2"), Transform())
        self.assertEqual(len(fog.world_busy_reasons(world, sleep=lambda _s: None)), 1)

    def test_world_ticked_by_other_client(self):
        world = World(np.zeros((H, W), dtype=np.uint8))
        world.settings.synchronous_mode = True
        self.assertEqual(fog.world_busy_reasons(world, sleep=lambda _s: None), [])
        reasons = fog.world_busy_reasons(world, sleep=lambda _s: world.tick())
        self.assertIn("another client", reasons[0])


class OutputDirTest(TempCase):
    def test_refuses_dataset(self):
        route = self.root / "route_5"
        (route / "geometry").mkdir(parents=True)
        with self.assertRaises(fog.Refused):
            fog.prepare_output_dir(route / "viz", route, False)

    def test_refuses_nonempty_without_overwrite(self):
        out = self.root / "out"
        out.mkdir()
        (out / "x.txt").write_text("keep")
        with self.assertRaises(fog.Refused):
            fog.prepare_output_dir(out, self.root / "route_5", False)

    def test_overwrite_only_own_files(self):
        out = self.root / "out"
        out.mkdir()
        (out / "x.txt").write_text("keep")
        (out / "A_baseline.png").write_text("old")
        fog.prepare_output_dir(out, self.root / "route_5", True)
        self.assertTrue((out / "x.txt").is_file())
        self.assertFalse((out / "A_baseline.png").exists())


class StreamTest(unittest.TestCase):
    @staticmethod
    def img(frame):
        return types.SimpleNamespace(frame=frame)

    def test_exact_match(self):
        s = fog.FrameMatchedStream(2, 0.01, first_wait=0.01)
        s.queue.put(self.img(10))
        self.assertEqual(s.poll(10).frame, 10)
        self.assertEqual(s.next_expected, 12)

    def test_off_phase_tick_returns_at_once(self):
        s = fog.FrameMatchedStream(2, 30.0, first_wait=0.01)
        s.queue.put(self.img(10))
        s.poll(10)
        self.assertIsNone(s.poll(11))

    def test_stale_image_never_returned(self):
        s = fog.FrameMatchedStream(2, 0.01, first_wait=0.01)
        s.queue.put(self.img(8))
        s.queue.put(self.img(10))
        self.assertEqual(s.poll(10).frame, 10)
        self.assertEqual(s.render_count, 2)

    def test_late_image_does_not_match_later_tick(self):
        s = fog.FrameMatchedStream(2, 30.0, first_wait=0.01)
        s.queue.put(self.img(10))
        self.assertIsNone(s.poll(11))
        self.assertEqual(s.next_expected, 12)

    def test_missing_image_relearns_phase(self):
        s = fog.FrameMatchedStream(2, 0.01, first_wait=0.01)
        s.next_expected = 10
        self.assertIsNone(s.poll(10))
        self.assertIsNone(s.next_expected)


class MetricsTest(unittest.TestCase):
    @staticmethod
    def label(distance, box, valid=True, category="vehicle"):
        return {"category": category, "distance_m": distance, "logical_id": 7,
                "camera_projection": {"camera_valid": valid, "bbox_2d_xyxy": box, "visible_area_px": 100}}

    def test_range_filter_inclusive(self):
        box = [0, 0, 10, 10]
        labels = {"objects": [self.label(39.9, box), self.label(40.0, box), self.label(90.0, box), self.label(90.1, box),
                              self.label(50.0, box, valid=False), self.label(50.0, box, category="pedestrian")]}
        self.assertEqual([o["distance_m"] for o in fog.far_vehicles_in_labels(labels, 40, 90)], [40.0, 90.0])

    def test_contrast_values(self):
        semantic = np.zeros((100, 100), dtype=np.uint8)
        semantic[40:60, 40:60] = 14
        labels = {"objects": [self.label(50.0, [40, 40, 60, 60])]}
        rois, skipped = fog.build_vehicle_rois(labels, (100, 100), 40, 90, semantic)
        self.assertEqual((len(rois), skipped), (1, {}))
        gray = np.full((100, 100), 100.0)
        gray[40:60, 40:60] = 50.0
        row = fog.roi_contrast(gray, rois[0])
        self.assertEqual((row["object_luma"], row["background_luma"]), (50.0, 100.0))
        self.assertEqual(row["weber_contrast"], -0.5)
        self.assertAlmostEqual(row["michelson_contrast"], 50.0 / 150.0, places=4)

    def test_depth_removes_nearer_vehicle(self):
        semantic = np.zeros((100, 100), dtype=np.uint8)
        semantic[40:60, 40:60] = 14
        depth = np.full((100, 100), 50.0)
        depth[40:60, 40:50] = 10.0  # a nearer car covers half of the box
        rois, _ = fog.build_vehicle_rois({"objects": [self.label(50.0, [40, 40, 60, 60])]}, (100, 100), 40, 90, semantic, depth)
        self.assertEqual(int(rois[0]["object_mask"].sum()), 200)
        self.assertEqual(rois[0]["kind"], "semantic_depth")

    def test_tiny_roi_skipped(self):
        semantic = np.zeros((100, 100), dtype=np.uint8)
        semantic[40:42, 40:42] = 14
        rois, skipped = fog.build_vehicle_rois({"objects": [self.label(50.0, [40, 40, 42, 42])]}, (100, 100), 40, 90, semantic)
        self.assertEqual((rois, skipped), ([], {"too_few_pixels": 1}))

    def test_bins_include_far_edge(self):
        rows = [{"distance_m": d, "weber_contrast": 0.1, "michelson_contrast": 0.1} for d in (40.0, 60.0, 75.0, 90.0)]
        summary = fog.summarize_contrast(rows, 40.0, 90.0)
        self.assertEqual([summary[k]["objects"] for k in ("40-60m", "60-75m", "75-90m", "all")], [1, 1, 2, 4])

    def test_semantic_agreement(self):
        a = np.zeros((10, 10), dtype=np.uint8)
        a[:5, :5] = 14
        self.assertTrue(fog.semantic_agreement(a, a.copy())["passed"])
        b = np.zeros((10, 10), dtype=np.uint8)
        b[5:, 5:] = 14
        self.assertFalse(fog.semantic_agreement(a, b)["passed"])
        self.assertFalse(fog.semantic_agreement(a, a[:5])["passed"])

    def test_settle_summary(self):
        self.assertTrue(fog.settle_summary([90, 100, 100, 100, 100, 100.5])["stable"])
        self.assertFalse(fog.settle_summary([100, 103, 106, 109, 112])["stable"])

    def test_png_roundtrip_is_lossless(self):
        import cv2

        pixels = np.random.RandomState(0).randint(0, 255, (H, W, 4), dtype=np.uint8)
        bgr = fog.image_bgr(Image(1, pixels))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.png")
            cv2.imwrite(path, bgr)
            self.assertTrue(np.array_equal(cv2.imread(path), pixels[..., :3]))


class SceneTest(unittest.TestCase):
    def scene(self):
        return {"ego": tf(1.0), "camera": tf(3.0),
                "actors": {"1": {"actor_id": 9, "type_id": "vehicle.a", "attributes": {"color": "1,2,3"}, "transform": tf(50.0)}}}

    def record(self):
        return ({"ego": {"transform": tf(1.0)}, "actors": {"1": {"transform": tf(50.0)}}},
                {1: {"blueprint_id": "vehicle.a", "attributes": {"color": "1,2,3"}}})

    def test_identical(self):
        self.assertEqual(fog.scene_cross_problems(self.scene(), self.scene()), [])
        self.assertEqual(fog.scene_vs_record_problems(self.scene(), *self.record()), [])

    def test_camera_moved(self):
        other = self.scene()
        other["camera"]["x"] += 0.01
        self.assertIn("camera", fog.scene_cross_problems(self.scene(), other)[0])

    def test_vehicle_type_changed(self):
        other = self.scene()
        other["actors"]["1"]["type_id"] = "vehicle.b"
        self.assertTrue(fog.scene_cross_problems(self.scene(), other))
        self.assertTrue(fog.scene_vs_record_problems(other, *self.record()))

    def test_color_and_pose_vs_record(self):
        other = self.scene()
        other["actors"]["1"]["attributes"]["color"] = "9,9,9"
        other["actors"]["1"]["transform"]["x"] += 1.0
        self.assertEqual(len(fog.scene_vs_record_problems(other, *self.record())), 2)

    def test_missing_actor(self):
        other = self.scene()
        other["actors"] = {}
        self.assertIn("actor set differs", fog.scene_vs_record_problems(other, *self.record())[0])

    def test_freeze_does_not_touch_source_or_pose(self):
        state = {"actors": {"1": {"transform": tf(5.0), "velocity": {"x": 2.0, "y": 0.0, "z": 0.0}}}}
        frozen = fog.freeze_walker_motion(state)
        self.assertEqual(state["actors"]["1"]["velocity"]["x"], 2.0)
        self.assertEqual(frozen["actors"]["1"]["velocity"]["x"], 0.0)
        self.assertEqual(frozen["actors"]["1"]["transform"], state["actors"]["1"]["transform"])


class ExposureTest(unittest.TestCase):
    def test_modes(self):
        bp = Blueprint("sensor.camera.rgb")
        self.assertEqual(fog.apply_exposure(bp, "production", 11.0), {})
        self.assertEqual(bp.attrs["exposure_min_bright"], "10")
        fog.apply_exposure(bp, "locked", 11.0)
        self.assertEqual((bp.attrs["exposure_mode"], bp.attrs["exposure_min_bright"], bp.attrs["exposure_max_bright"]),
                         ("histogram", "11.0", "11.0"))
        fog.apply_exposure(bp, "manual", 11.0)
        self.assertEqual(bp.attrs["exposure_mode"], "manual")

    def test_missing_attribute_refused(self):
        with self.assertRaises(fog.Refused):
            fog.apply_exposure(Blueprint("vehicle.x"), "locked", 11.0)


class GridTest(unittest.TestCase):
    def labels(self):
        return [fog.case_label_lines(c, fog.CASES[i - 1] if i else None) for i, c in enumerate(fog.CASES)]

    def test_layout_keeps_images_untouched(self):
        images = [np.full((H, W, 3), 40 * (i + 1), dtype=np.uint8) for i in range(6)]
        sheet = fog.compose_grid(images, self.labels())
        gap, header = 6, 112
        self.assertEqual(sheet.shape, (2 * (H + header) + 3 * gap, 3 * W + 4 * gap, 3))
        for index, image in enumerate(images):
            row, col = divmod(index, 3)
            x, y = gap + col * (W + gap), gap + row * (H + header + gap) + header
            self.assertTrue(np.array_equal(sheet[y:y + H, x:x + W], image))

    def test_scaled(self):
        images = [np.zeros((H, W, 3), dtype=np.uint8) for _ in range(6)]
        self.assertLess(fog.compose_grid(images, self.labels(), 0.5).shape[1], 3 * W // 2 + 40)

    def test_requires_six(self):
        with self.assertRaises(ValueError):
            fog.compose_grid([np.zeros((H, W, 3), dtype=np.uint8)], self.labels())


class InspectTest(TempCase):
    def test_missing_route(self):
        info = fog.inspect_dataset(str(self.root / "nope"), "Town12", 40, 90)
        self.assertFalse(info["exists"])
        self.assertTrue(info["problems"])

    def test_usable_and_best_frame(self):
        route = self.root / "route_5"
        write_dataset(route)
        info = fog.inspect_dataset(str(route), "Town12", 40, 90)
        self.assertEqual(info["problems"], [])
        self.assertEqual(info["world_state_frames"], 3)
        self.assertEqual(info["best_frames"][0]["frame"], 1)
        self.assertEqual(fog.choose_frame(info, None), (1, "auto_max_far_vehicles"))
        self.assertEqual(fog.choose_frame(info, 2), (2, "cli"))
        with self.assertRaises(fog.Refused):
            fog.choose_frame(info, 3)

    def test_wrong_town_rejected(self):
        route = self.root / "route_5"
        write_dataset(route)
        self.assertTrue(fog.inspect_dataset(str(route), "Town03", 40, 90)["problems"])

    def test_inspect_only_writes_nothing(self):
        route = self.root / "route_5"
        write_dataset(route)
        before = tree_digest(self.root)
        args = fog.parse_args(["--inspect-only", "--route-root", str(route), "--output-dir", str(self.root / "out")])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(fog.run(args), fog.EXIT_OK)
        self.assertEqual(json.loads(out.getvalue().split("\n[fog]")[0])["world_state_frames"], 3)
        self.assertEqual(tree_digest(self.root), before)


# ------------------------------------------------------------
# Whole run on a fake server
# ------------------------------------------------------------

class FakeRunTest(TempCase):
    def setUp(self):
        super().setUp()
        self.route = self.root / "Town12" / "route_5"
        self.semantic = write_dataset(self.route)
        self.out = self.root / "viz"
        self.world = World(self.semantic)
        self.client = Client(self.world)
        self.carla = make_carla()
        self.carla.Client = lambda _host, _port: self.client
        stale = [name for name in sys.modules
                 if name in ("src.simulation.replay", "src.simulation.environment", "src.sensors.camera")]
        patcher = mock.patch.dict(sys.modules, {"carla": self.carla})
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in stale:
            del sys.modules[name]
        for target, value in (("scan_collection_processes", lambda *a, **k: []),
                              ("find_server_process", lambda *a, **k: {"pid": 1, "argv": ["-graphicsadapter=6"],
                                                                       "cuda_visible_devices": "6"})):
            p = mock.patch.object(fog, target, value)
            p.start()
            self.addCleanup(p.stop)

    def args(self, *extra):
        return fog.parse_args(["--route-root", str(self.route), "--output-dir", str(self.out), "--frame", "1",
                               "--settle-ticks", "8", "--map-load-ticks", "2", "--streaming-warmup-ticks", "4",
                               "--image-timeout", "0.05", *extra])

    def run_quiet(self, args):
        with contextlib.redirect_stdout(io.StringIO()):
            return fog.run(args)

    def result(self):
        return json.loads((self.out / fog.JSON_NAME).read_text())

    def test_success(self):
        before = tree_digest(self.route)
        self.assertEqual(self.run_quiet(self.args()), fog.EXIT_OK)
        data = self.result()
        for name in fog.OUTPUT_FILES:
            self.assertTrue((self.out / name).is_file(), name)
        self.assertEqual(tree_digest(self.route), before)
        verification = data["verification"]
        self.assertTrue(verification["passed"], verification)
        self.assertTrue(verification["dataset_unchanged"])
        self.assertEqual(verification["semantic_geometry"]["status"], "checked")
        self.assertEqual(verification["order_control"]["mean_abs_rgb_difference"], 0.0)
        for case, spec in zip(data["cases"], fog.CASES):
            self.assertEqual(case["weather_read_back"]["fog_density"], spec["fog_density"])
            self.assertEqual(case["sensor_frame"], case["world_frame"])
            self.assertEqual(case["camera_attributes"]["exposure_min_bright"], "11.0")

    def test_full_resolution_png(self):
        import cv2

        self.run_quiet(self.args())
        self.assertEqual(cv2.imread(str(self.out / "A_baseline.png")).shape, (H, W, 3))

    def test_new_camera_per_case_spawned_after_weather(self):
        self.run_quiet(self.args())
        # anchor + A..F + A repeat
        self.assertEqual(len({c.id for c in self.world.rgb_cameras}), 8)
        self.assertEqual(self.world.weather_at_spawn[1:], [25.0, 25.0, 25.0, 40.0, 40.0, 60.0, 25.0])

    def test_contrast_falls_with_density(self):
        self.run_quiet(self.args())
        values = [c["vehicle_contrast"]["summary"]["all"]["mean_michelson"] for c in self.result()["cases"]]
        self.assertEqual(self.result()["vehicle_contrast"]["objects"], 2)
        self.assertGreater(values[0], values[3])
        self.assertGreater(values[3], values[5])

    def test_cleanup(self):
        self.run_quiet(self.args())
        self.assertEqual(self.world.actors, {})
        self.assertFalse(self.world.settings.synchronous_mode)
        self.assertEqual(self.world.weather.fog_density, 0.0)

    def test_weather_read_back_failure(self):
        self.world.break_weather = True
        self.assertEqual(self.run_quiet(self.args()), fog.EXIT_VERIFY)
        self.assertIn("weather_read_back_ok", self.result()["verification"]["failed_checks"])

    def test_order_control_fails_on_leak(self):
        original_rgb = World._rgb

        def drifting(world):
            pixels = original_rgb(world)
            if len(world.rgb_cameras) == 8:  # only the repeat of case A
                pixels[..., :3] = np.clip(pixels[..., :3].astype(np.int16) + 5, 0, 255).astype(np.uint8)
            return pixels

        with mock.patch.object(World, "_rgb", drifting):
            self.assertEqual(self.run_quiet(self.args()), fog.EXIT_VERIFY)
        self.assertIn("order_control", self.result()["verification"]["failed_checks"])

    def test_busy_server_not_touched(self):
        self.world.try_spawn_actor(Blueprint("vehicle.audi.a2"), Transform())
        self.assertEqual(self.run_quiet(self.args()), fog.EXIT_SETUP)
        self.assertEqual(self.client.load_calls, 0)
        self.assertEqual(self.world.events, [])
        self.assertFalse((self.out / fog.JSON_NAME).exists())

    def test_running_collection_blocks_before_connect(self):
        procs = [{"pid": 5, "script": "collect_dataset.py", "port": 7000, "cmdline": ""}]
        self.carla.Client = mock.Mock(side_effect=AssertionError("must not connect"))
        with mock.patch.object(fog, "scan_collection_processes", lambda *a, **k: procs):
            self.assertEqual(self.run_quiet(self.args()), fog.EXIT_SETUP)
        self.assertFalse(self.out.exists())

    def test_wrong_gpu_blocks(self):
        server = {"pid": 1, "argv": ["-graphicsadapter=2"], "cuda_visible_devices": None}
        self.carla.Client = mock.Mock(side_effect=AssertionError("must not connect"))
        with mock.patch.object(fog, "find_server_process", lambda *a, **k: server):
            self.assertEqual(self.run_quiet(self.args()), fog.EXIT_SETUP)

    def test_production_port_refused(self):
        self.assertEqual(self.run_quiet(self.args("--port", "2000")), fog.EXIT_SETUP)

    def test_wrong_version_refused(self):
        self.client.get_server_version = lambda: "0.9.14"
        self.assertEqual(self.run_quiet(self.args()), fog.EXIT_SETUP)
        self.assertEqual(self.client.load_calls, 0)

    def test_retry_after_refusal_needs_no_overwrite(self):
        self.client.get_server_version = lambda: "0.9.14"
        self.run_quiet(self.args())
        self.client.get_server_version = lambda: "0.9.15"
        self.assertEqual(self.run_quiet(self.args()), fog.EXIT_OK)

    def test_error_still_cleans_and_records(self):
        with mock.patch.object(fog, "compose_grid", side_effect=RuntimeError("boom")), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.run_quiet(self.args()), fog.EXIT_ERROR)
        self.assertEqual(self.world.actors, {})
        self.assertEqual(self.result()["status"], "error")

    def test_calibration_mismatch_fails(self):
        path = self.route / "geometry" / "calibration.json"
        calibration = json.loads(path.read_text())
        calibration["cameras"]["rgb_left"]["T_camera_from_ego"][0][3] = -1.0
        path.write_text(json.dumps(calibration))
        self.assertEqual(self.run_quiet(self.args()), fog.EXIT_VERIFY)
        self.assertIn("camera_calibration_ok", self.result()["verification"]["failed_checks"])

    def test_semantic_mismatch_fails(self):
        self.world.semantic = np.roll(self.semantic, 100, axis=1)
        self.assertEqual(self.run_quiet(self.args()), fog.EXIT_VERIFY)
        self.assertIn("semantic_geometry", self.result()["verification"]["failed_checks"])


# ------------------------------------------------------------
# White fog experiment
# ------------------------------------------------------------

WHITE = fog.EXPERIMENTS["white_fog"]


class WhiteFogTableTest(unittest.TestCase):
    def test_table_matches_request(self):
        table = {"E_reference": (40, 45, 40, 5), "G_less_cloud": (20, 45, 40, 5), "H_high_sun": (20, 60, 40, 5),
                 "I_dense_white_fog": (20, 60, 55, 5)}
        self.assertEqual([c["id"] for c in WHITE["cases"]], list(table))
        for case in WHITE["cases"]:
            self.assertEqual(tuple(case[n] for n in WHITE["varied"]), tuple(float(v) for v in table[case["id"]]))

    def test_common_settings(self):
        expected = {"fog_falloff": 0.1, "scattering_intensity": 1.0, "mie_scattering_scale": 0.03,
                    "rayleigh_scattering_scale": 0.0331, "sun_azimuth_angle": 0.0, "wind_intensity": 0.0,
                    "precipitation": 0.0, "precipitation_deposits": 0.0, "wetness": 0.0}
        for case in WHITE["cases"]:
            weather = fog.case_weather(case, WHITE)
            self.assertEqual({k: weather[k] for k in expected}, expected)
            self.assertEqual(set(weather), set(fog.WEATHER_FIELDS))

    def test_each_step_changes_one_field(self):
        cases = WHITE["cases"]
        changed = [fog.changed_fields(cases[i], cases[i - 1], WHITE) for i in range(1, len(cases))]
        self.assertEqual(changed, [["cloudiness"], ["sun_altitude_angle"], ["fog_density"]])

    def test_output_names_disjoint_from_af(self):
        self.assertFalse(set(WHITE["output_files"]) & set(fog.OUTPUT_FILES))
        self.assertNotEqual(WHITE["output_dir"], fog.DEFAULT_OUTPUT_DIR)

    def test_cli_selects_output_dir(self):
        self.assertEqual(fog.parse_args(["--experiment", "white_fog"]).output_dir, WHITE["output_dir"])
        self.assertEqual(fog.parse_args(["--experiment", "white_fog", "--output-dir", "x"]).output_dir, "x")

    def test_labels(self):
        cases = WHITE["cases"]
        lines = fog.case_label_lines(cases[2], cases[1], WHITE)
        self.assertEqual(lines[0], "H_high_sun")
        self.assertEqual(lines[1], "cloud=20 sun=60 density=40 dist=5")
        self.assertEqual(lines[2], "vs G_less_cloud: sun 45->60")

    def test_grid_is_2x2(self):
        images = [np.full((H, W, 3), 40 * (i + 1), dtype=np.uint8) for i in range(4)]
        cases = WHITE["cases"]
        labels = [fog.case_label_lines(c, cases[i - 1] if i else None, WHITE) for i, c in enumerate(cases)]
        sheet = fog.compose_grid(images, labels, 1.0, 2, 2)
        gap, header = 6, 112
        self.assertEqual(sheet.shape, (2 * (H + header) + 3 * gap, 2 * W + 3 * gap, 3))
        for index, image in enumerate(images):
            row, col = divmod(index, 2)
            x, y = gap + col * (W + gap), gap + row * (H + header + gap) + header
            self.assertTrue(np.array_equal(sheet[y:y + H, x:x + W], image))


class EffectAnalysisTest(unittest.TestCase):
    @staticmethod
    def record(case_id, sky, non_sky=50.0, michelson=0.2):
        def region(value):
            return {"mean_luma": value, "mean_chroma": 3.0, "mean_rgb": [value] * 3, "white_ge_250": 0.0}

        return {"id": case_id, "regions": {"full": region((sky + non_sky) / 2), "sky": region(sky), "non_sky": region(non_sky)},
                "vehicle_contrast": {"summary": {"all": {"mean_michelson": michelson, "mean_abs_weber": 0.3}}}}

    def records(self):
        return [self.record("E_reference", 100.0), self.record("G_less_cloud", 130.0),
                self.record("H_high_sun", 140.0), self.record("I_dense_white_fog", 150.0, michelson=0.1)]

    def test_regions_split_by_sky(self):
        bgr = np.zeros((20, 20, 3), dtype=np.uint8)
        bgr[:10] = (200, 100, 50)
        semantic = np.zeros((20, 20), dtype=np.uint8)
        semantic[:10] = fog.SKY_SEMANTIC_TAG
        regions = fog.image_regions(bgr, semantic)
        self.assertEqual(regions["sky"]["pixels"], 200)
        self.assertEqual(regions["sky"]["mean_rgb"], [50.0, 100.0, 200.0])
        self.assertEqual(regions["sky"]["mean_chroma"], 150.0)
        self.assertEqual(regions["non_sky"]["mean_luma"], 0.0)

    def test_no_sky_is_unavailable(self):
        regions = fog.image_regions(np.zeros((20, 20, 3), dtype=np.uint8), np.zeros((20, 20), dtype=np.uint8))
        self.assertIsNone(regions["sky"])
        self.assertIsNotNone(regions["full"])
        self.assertIsNone(fog.image_regions(np.zeros((20, 20, 3), dtype=np.uint8), None)["sky"])

    def test_attribution(self):
        analysis = fog.analyze_effects(self.records(), self.record("E_reference_repeat", 100.5), WHITE)
        row = analysis["cloud_vs_sun"]["sky_luma"]
        self.assertEqual((row["cloudiness_delta"], row["sun_altitude_delta"]), (30.0, 10.0))
        self.assertEqual((row["cloudiness_per_unit"], round(row["sun_altitude_per_unit"], 4)), (1.5, 0.6667))
        self.assertEqual((row["cloudiness_share"], row["sun_altitude_share"]), (0.75, 0.25))
        self.assertFalse(row["cloudiness_within_noise"])
        self.assertIn("Cloudiness의 변화가 더 크다", fog.sky_conclusion(analysis["cloud_vs_sun"]))
        self.assertEqual(analysis["steps"][2]["field"], "fog_density")
        self.assertAlmostEqual(analysis["steps"][2]["deltas"]["vehicle_michelson"], -0.1)

    def test_changes_within_noise_name_no_factor(self):
        records = [self.record("E_reference", 100.0), self.record("G_less_cloud", 100.2),
                   self.record("H_high_sun", 100.3), self.record("I_dense_white_fog", 100.3)]
        analysis = fog.analyze_effects(records, self.record("E_reference_repeat", 101.0), WHITE)
        self.assertIn("노이즈 이내", fog.sky_conclusion(analysis["cloud_vs_sun"]))

    def test_missing_sky_gives_no_verdict(self):
        records = self.records()
        for record in records:
            record["regions"]["sky"] = record["regions"]["non_sky"] = None
        analysis = fog.analyze_effects(records, None, WHITE)
        self.assertIsNone(analysis["cloud_vs_sun"]["sky_luma"]["cloudiness_share"])
        self.assertIn("판정할 수 없다", fog.sky_conclusion(analysis["cloud_vs_sun"]))


class WhiteFogRunTest(FakeRunTest):
    """Whole white_fog run; inherited A..F tests are not repeated here."""

    SKY_ROWS = 200

    def setUp(self):
        super().setUp()
        self.semantic = self.semantic.copy()
        self.semantic[:self.SKY_ROWS] = fog.SKY_SEMANTIC_TAG
        np.save(str(self.route / "geometry" / "semantic" / "000001.npy"), self.semantic)
        self.world.semantic = self.semantic
        original = World._rgb

        def weather_rgb(world):
            pixels = original(world)
            weather = world.weather
            sky = 100.0 + (100.0 - weather.cloudiness) * 0.5 + weather.sun_altitude_angle * 0.2
            pixels[:self.SKY_ROWS, :, :3] = int(round(sky))
            return pixels

        patcher = mock.patch.object(World, "_rgb", weather_rgb)
        patcher.start()
        self.addCleanup(patcher.stop)

    def white_args(self, *extra):
        return self.args("--experiment", "white_fog", *extra)

    def white_result(self):
        return json.loads((self.out / WHITE["json_name"]).read_text())

    def test_white_run(self):
        before = tree_digest(self.route)
        self.assertEqual(self.run_quiet(self.white_args()), fog.EXIT_OK)
        self.assertEqual(tree_digest(self.route), before)
        for name in WHITE["output_files"]:
            self.assertTrue((self.out / name).is_file(), name)
        data = self.white_result()
        self.assertTrue(data["verification"]["passed"], data["verification"])
        self.assertEqual(data["frame"]["id"], 1)
        for record, case in zip(data["cases"], WHITE["cases"]):
            self.assertEqual(record["id"], case["id"])
            self.assertEqual(record["weather_read_back"], fog.case_weather(case, WHITE))
            self.assertEqual(record["settle_ticks"], 8)
            self.assertEqual(record["camera_attributes"]["exposure_min_bright"], "11.0")
        row = data["analysis"]["cloud_vs_sun"]["sky_luma"]
        self.assertEqual((row["cloudiness_delta"], row["sun_altitude_delta"]), (10.0, 3.0))
        self.assertEqual(data["analysis"]["steps"][2]["deltas"]["sky_luma"], 0.0)
        self.assertLess(data["analysis"]["steps"][2]["deltas"]["vehicle_michelson"], 0.0)
        report = (self.out / WHITE["report_name"]).read_text(encoding="utf-8")
        self.assertIn("I_dense_white_fog", report)
        self.assertIn("sun_altitude_angle", report)

    def test_new_camera_per_case(self):
        self.run_quiet(self.white_args())
        self.assertEqual(len({c.id for c in self.world.rgb_cameras}), 6)  # anchor + 4 + repeat
        self.assertEqual(self.world.weather_at_spawn[1:], [40.0, 40.0, 40.0, 55.0, 40.0])

    def test_af_results_survive_overwrite_in_same_dir(self):
        self.out.mkdir()
        protected = {name: name.encode() for name in fog.OUTPUT_FILES}
        for name, content in protected.items():
            (self.out / name).write_bytes(content)
        self.assertEqual(self.run_quiet(self.white_args("--overwrite")), fog.EXIT_OK)
        for name, content in protected.items():
            self.assertEqual((self.out / name).read_bytes(), content, name)

    def test_nonempty_dir_refused_without_overwrite(self):
        self.out.mkdir()
        (self.out / "comparison_grid.png").write_bytes(b"af")
        self.assertEqual(self.run_quiet(self.white_args()), fog.EXIT_SETUP)
        self.assertEqual(self.client.load_calls, 0)

    def test_weather_mismatch_reported(self):
        self.world.break_weather = True
        self.assertEqual(self.run_quiet(self.white_args()), fog.EXIT_VERIFY)
        self.assertIn("weather_read_back_ok", self.white_result()["verification"]["failed_checks"])
        self.assertIn("실패", (self.out / WHITE["report_name"]).read_text(encoding="utf-8"))

    def test_skip_order_control(self):
        self.assertEqual(self.run_quiet(self.white_args("--skip-order-control")), fog.EXIT_OK)
        self.assertIsNone(self.white_result()["analysis"]["order_control_noise"])


for _name in [n for n in vars(FakeRunTest) if n.startswith("test_")]:
    if _name not in vars(WhiteFogRunTest):
        setattr(WhiteFogRunTest, _name, None)
del _name


if __name__ == "__main__":
    unittest.main()
