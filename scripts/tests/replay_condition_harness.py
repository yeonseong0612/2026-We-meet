"""
replay_condition_harness.py

Runs the REAL scripts/collect_dataset.py replay_condition() with the REAL
Collector, WorldStateReader and frame checks; only what talks to CARLA is
faked. The fake sensors keep CARLA's 10 Hz phase (one packet on every second
world tick, counted from the rig spawn), so tick arithmetic is exercised too.
Shared by the replay frame-count and street-light offline tests.
"""

import json
import os
import queue
import sys
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import carla  # noqa: E402

if not hasattr(carla, "LightGroup"):  # throwaway offline stub only
    carla.LightGroup = types.SimpleNamespace(Street="Street", Vehicle="Vehicle", Building="Building")

import scripts.collect_dataset as collect_dataset  # noqa: E402
from src.data.layout import condition_dir, geometry_dir, mark_complete  # noqa: E402
from src.data.world_state import WorldStateReader  # noqa: E402


POSE = {"x": 1.0, "y": 2.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}


def write_geometry(route, num_frames, world_state_frames=None, sequence_extra=None, skip_frames=()):
    """A COMPLETE geometry declaring num_frames, optionally with fewer world_state files."""

    geometry = geometry_dir(route)
    state_dir = os.path.join(geometry, "world_state")
    os.makedirs(state_dir)

    for frame_id in range(num_frames if world_state_frames is None else world_state_frames):
        if frame_id in skip_frames:
            continue

        with open(os.path.join(state_dir, f"{frame_id:06d}.json"), "w", encoding="utf-8") as f:
            json.dump({
                "frame_id": frame_id,
                "carla_frame": 1000 + 2 * frame_id,
                "ego": {"transform": dict(POSE, x=float(frame_id))},
                "actors": {},
                "traffic_lights": {},
            }, f)

    with open(os.path.join(geometry, "actors.json"), "w", encoding="utf-8") as f:
        json.dump({}, f)

    with open(os.path.join(geometry, "sequence.json"), "w", encoding="utf-8") as f:
        json.dump(dict({"num_frames": num_frames, "collection_mode": "canonical"}, **(sequence_extra or {})), f)

    mark_complete(geometry, {"num_frames": num_frames})

    return geometry


class FakePacket:
    def __init__(self, frame, name, world):
        self.frame = frame
        self.timestamp = frame * 0.05
        self.width = 8
        self.height = 4
        self.name = name
        self.world = world

    def save_to_disk(self, path):
        frame_id = int(os.path.basename(path)[:-4])
        self.world.saved_packets.setdefault(self.name, {})[frame_id] = self.frame

        if (self.name, frame_id) in self.world.drop_writes:
            return
        if (self.name, frame_id) in self.world.raise_writes:
            raise OSError("disk full")

        with open(path, "wb") as f:
            if (self.name, frame_id) not in self.world.empty_writes:
                f.write(b"png")


class FakeWorld:
    """Counts ticks and emits 10 Hz packets; light_manager is optional."""

    def __init__(self, light_manager=None):
        self.frame = 500
        self.rig = None
        self.ticks_since_spawn = 0
        self.saved_packets = {}
        self.drop_sensor_ticks = set()   # (name, nth emitted packet) never delivered
        self.shift_sensor_ticks = set()  # nth emitted packet delivered with frame + 1
        self.drop_writes = set()
        self.empty_writes = set()
        self.raise_writes = set()
        self.emitted = 0
        self.on_capture = []
        self.tick_listeners = []
        if light_manager is not None:
            self.get_lightmanager = lambda: light_manager

    def tick(self):
        self.frame += 1

        for listener in self.tick_listeners:
            listener()

        if self.rig is not None:
            self.ticks_since_spawn += 1

            if self.ticks_since_spawn % 2 == 0:
                self.emitted += 1

                for name, sensor_queue in self.rig.queues.items():
                    if (name, self.emitted) in self.drop_sensor_ticks:
                        continue

                    frame = self.frame + (1 if self.emitted in self.shift_sensor_ticks else 0)
                    sensor_queue.put(FakePacket(frame, name, self))

                for callback in self.on_capture:
                    callback(self.frame)

        return self.frame


class FakeRig:
    def __init__(self, world, ego, cfg):
        self.world = world
        self.queues = {"rgb_left": queue.Queue(), "rgb_right": queue.Queue()}

    def spawn(self, profile=None):
        self.world.rig = self
        self.world.ticks_since_spawn = 0
        self.world.emitted = 0
        return self

    def clear_queues(self):
        for sensor_queue in self.queues.values():
            while not sensor_queue.empty():
                sensor_queue.get_nowait()

    def destroy(self):
        self.world.rig = None


def make_fake_replayer(log):
    class FakeReplayer:
        def __init__(self, world, client, reader, blueprint, **kwargs):
            self.kwargs = kwargs
            self.ego = types.SimpleNamespace(id=1)
            self.actors = {}
            self.ego_errors = types.SimpleNamespace(position_max=0.0)
            self.verified = 0
            log.append(("replayer", kwargs))

        def start(self, first_frame):
            pass

        def apply_frame(self, frame_state):
            pass

        def verify_frame(self, frame_state):
            self.verified += 1

        def summary(self):
            group = {"position_max_m": 0.0, "passed": True}
            return {
                "passed": True,
                "frames_verified": self.verified,
                "ego": group,
                "vehicle_like_actors": group,
                "pedestrians": group,
                "actor_id_set_mismatch_frames": 0,
                "actors_missing_in_world": 0,
                "ignored_non_visible_pedestrian_mismatches": {"samples": 0},
            }

        def destroy_all(self):
            pass

    return FakeReplayer


def run_replay(route, world, condition="night_clear", weather_hook=None, **kwargs):
    """replay_condition() on `route`; returns (result, log). Fakes are always removed."""

    log = []

    def fake_apply_weather(target_world, name):
        log.append(("weather", name))

        if weather_hook is not None:
            weather_hook(name)

        return types.SimpleNamespace(wind_intensity=0.0)

    overrides = {
        "apply_weather": fake_apply_weather,
        "WorldStateReplayer": make_fake_replayer(log),
        "SensorRig": FakeRig,
        "build_calibration": lambda **_: {},
        "get_sensor_actors": lambda rig: {},
        "compare_calibration": lambda *a, **k: {"equal": True, "max_abs_difference": 0.0},
        "calibration_tolerance": lambda *_: 1.0,
        "log_world_sensors": lambda *a: None,
        "log_runtime_weather": lambda *a: None,
        "weather_to_dict": lambda weather: {},
        "COLLECTOR_TIMEOUT": 0.02,
    }
    saved = {name: getattr(collect_dataset, name) for name in overrides}

    for name, value in overrides.items():
        setattr(collect_dataset, name, value)

    try:
        reader = WorldStateReader(geometry_dir(route))
        result = collect_dataset.replay_condition(
            world=world,
            client=types.SimpleNamespace(set_timeout=lambda *_: None),
            reader=reader,
            canonical_calibration={},
            condition=condition,
            source_condition="day_clear",
            route_path=route,
            **kwargs,
        )
    finally:
        for name, value in saved.items():
            setattr(collect_dataset, name, value)

    return result, log


def rgb_ids(route, condition, camera="rgb_left"):
    directory = os.path.join(condition_dir(route, condition), camera)

    return sorted(int(name[:-4]) for name in os.listdir(directory))
