"""
test_street_lights_offline.py

Offline tests of the night street-light policy
(src/simulation/street_lights.py) through the real replay_condition(). The
fake LightManager buffers changes until the next tick, as CARLA's does, and a
fake day-night blueprint can reproduce a night condition that leaves the
lights off. This validates the control logic, NOT CARLA's rendering or its
real blueprint: see scripts/tools/diagnose_street_lights.py for that.

Run:
    python -m unittest scripts.tests.test_street_lights_offline -v
"""

import contextlib
import io
import itertools
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import carla  # noqa: E402

from scripts.tests.replay_condition_harness import (  # noqa: E402
    FakeWorld,
    rgb_ids,
    run_replay,
    write_geometry,
)
from scripts.tools.diagnose_street_lights import interpret, light_state_label  # noqa: E402
from src.data.layout import condition_dir, is_complete  # noqa: E402
from src.simulation.street_lights import StreetLightController, light_counts  # noqa: E402


NIGHT = ["night_clear", "night_rain", "night_fog"]
DAY_REPLAYED = ["day_rain", "day_fog"]  # day_clear comes from the canonical run
STREET = carla.LightGroup.Street
BUILDING = carla.LightGroup.Building


class FakeLight:
    def __init__(self, manager, light_id, group, on=False):
        self.manager = manager
        self.id = light_id
        self.group = group
        self.server_on = on
        self.intensity = 100.0 + light_id
        self.color = ("warm", light_id)
        self.broken = False
        self.turn_on_raises = False

    @property
    def is_on(self):
        if self.broken:
            raise RuntimeError("light gone")
        return self.manager.pending.get(self.id, self.server_on)

    def turn_on(self):
        if self.turn_on_raises:
            raise RuntimeError("cannot switch")
        self.manager.pending[self.id] = True


class FakeLightManager:
    def __init__(self, street=6, building=2):
        self.lights = [FakeLight(self, i, STREET) for i in range(street)]
        self.lights += [FakeLight(self, 100 + i, BUILDING) for i in range(building)]
        self.pending = {}
        self.cycle = True
        self.calls = []
        self.batch_raises = False

    def street(self):
        return [light for light in self.lights if light.group == STREET]

    def get_all_lights(self, group):
        self.calls.append(("get_all_lights", group))
        return [light for light in self.lights if light.group == group]

    def set_day_night_cycle(self, active):
        self.calls.append(("cycle", active))
        self.cycle = active

    def turn_on(self, lights):
        self.calls.append(("turn_on", [light.id for light in lights]))
        if self.batch_raises:
            raise RuntimeError("batch failed")
        self.pending.update({light.id: True for light in lights})

    def turn_off(self, lights):
        self.calls.append(("turn_off", [light.id for light in lights]))
        self.pending.update({light.id: False for light in lights})

    def flush(self):
        for light in self.lights:
            if light.id in self.pending:
                light.server_on = self.pending[light.id]
        self.pending.clear()


class FakeDayNightBlueprint:
    """
    Worst case for order dependence: the first night condition after a day
    condition leaves the street lights off; later night conditions light
    them; a day condition switches them off.
    """

    def __init__(self, manager):
        self.manager = manager
        self.was_night = False

    def __call__(self, condition):
        if not self.manager.cycle:
            return

        night = condition.startswith("night")

        for light in self.manager.street():
            light.server_on = night and self.was_night

        self.was_night = night


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.route = os.path.join(self.tmp, "Town01", "route_0")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        write_geometry(self.route, 4)
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.stdout = self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)
        self.manager = FakeLightManager()
        self.world = self.make_world(self.manager)

    def make_world(self, manager):
        world = FakeWorld(light_manager=manager)
        world.tick_listeners.append(manager.flush)
        world.lights_at_capture = []
        world.on_capture.append(
            lambda _frame: world.lights_at_capture.append([l.server_on for l in manager.street()])
        )
        return world

    def replay(self, condition, **kwargs):
        self.world.lights_at_capture.clear()
        blueprint = getattr(self, "blueprint", None)
        return run_replay(self.route, self.world, condition=condition, weather_hook=blueprint, **kwargs)

    def saved_capture_states(self):
        # Warmup emits 10 packets; the saved frames are the ones after them.
        return self.world.lights_at_capture[10:]


class NightActivationTest(Base):
    def check_night(self, condition):
        self.replay(condition)
        states = self.saved_capture_states()
        self.assertEqual(len(states), 4)
        self.assertTrue(all(all(frame) for frame in states))

    def test_night_clear(self):
        self.check_night("night_clear")

    def test_night_rain(self):
        self.check_night("night_rain")

    def test_night_fog(self):
        self.check_night("night_fog")

    def test_lights_are_on_before_warmup_ends(self):
        self.replay("night_clear")
        self.assertTrue(all(self.world.lights_at_capture[0]))

    def test_activation_follows_every_weather_refresh(self):
        # A sensor spawn re-runs the weather blueprint: activation must come after it.
        order = []
        original = self.manager.set_day_night_cycle

        def record(active):
            order.append(("cycle", active, self.world.rig is not None))
            original(active)

        self.manager.set_day_night_cycle = record
        self.replay("night_clear")
        self.assertEqual(order[0], ("cycle", False, True))


class OrderIndependenceTest(Base):
    def setUp(self):
        super().setUp()
        self.blueprint = FakeDayNightBlueprint(self.manager)

    def test_blueprint_reproduces_the_bug_under_map_policy(self):
        self.replay("day_fog", street_light_policy="map")
        self.replay("night_clear", street_light_policy="map")
        self.assertFalse(any(self.saved_capture_states()[0]))
        self.replay("night_rain", street_light_policy="map")
        self.assertTrue(all(self.saved_capture_states()[0]))

    def test_every_order_lights_every_night_condition(self):
        for order in itertools.permutations(["day_fog"] + NIGHT):
            self.blueprint.was_night = False

            for light in self.manager.street():
                light.server_on = False

            for condition in order:
                self.replay(condition)
                states = self.saved_capture_states()

                if condition in NIGHT:
                    self.assertTrue(all(all(f) for f in states), (order, condition))
                else:
                    self.assertFalse(any(any(f) for f in states), (order, condition))

    def test_cycle_is_restored_between_conditions(self):
        self.replay("night_clear")
        self.assertTrue(self.manager.cycle)

    def test_next_route_day_run_sees_restored_lights(self):
        self.replay("day_fog")
        self.replay("night_clear")
        self.assertFalse(any(l.server_on for l in self.manager.street()))


class ApiFailureTest(Base):
    def test_missing_api_keeps_replay_working(self):
        world = FakeWorld()
        run_replay(self.route, world, condition="night_clear")
        self.assertTrue(is_complete(condition_dir(self.route, "night_clear")))
        self.assertIn("LightManager unavailable", self.stdout.getvalue())

    def test_raising_api_is_recorded_as_unavailable(self):
        class World:
            def get_lightmanager(self):
                raise RuntimeError("no manager")

        controller = StreetLightController(World(), True, STREET)
        controller.activate()
        controller.maintain(0)
        controller.restore()
        self.assertEqual(controller.summary()["status"], "unavailable")
        self.assertIn("no manager", controller.summary()["error"])

    def test_map_without_street_lights(self):
        manager = FakeLightManager(street=0)
        controller = StreetLightController(self.make_world(manager), True, STREET)
        controller.activate()
        self.assertEqual(controller.status, "no_street_lights")

    def test_inaccessible_light_does_not_stop_the_others(self):
        self.manager.street()[0].broken = True
        controller = StreetLightController(self.world, True, STREET)
        controller.activate()
        self.manager.flush()
        self.assertEqual(controller.initial_counts["inaccessible"], 1)
        self.assertTrue(all(l.server_on for l in self.manager.street()[1:]))

    def test_batch_failure_falls_back_to_each_light(self):
        self.manager.batch_raises = True
        self.manager.street()[2].turn_on_raises = True
        controller = StreetLightController(self.world, True, STREET)
        controller.activate()
        self.manager.flush()
        on = [l.server_on for l in self.manager.street()]
        self.assertEqual(on, [True, True, False, True, True, True])
        self.assertEqual(controller.summary()["failed"], 1)

    def test_light_missing_at_restore_is_tolerated(self):
        controller = StreetLightController(self.world, True, STREET)
        controller.activate()
        del self.manager.lights[0]
        controller.restore()
        self.manager.flush()
        self.assertFalse(any(l.server_on for l in self.manager.street()))

    def test_late_streamed_lights_are_switched_on(self):
        controller = StreetLightController(self.world, True, STREET, maintain_interval=2)
        controller.activate()
        self.manager.lights.append(FakeLight(self.manager, 50, STREET))
        controller.maintain(1)
        self.manager.flush()
        self.assertFalse(self.manager.lights[-1].server_on)
        controller.maintain(2)
        self.manager.flush()
        self.assertTrue(self.manager.lights[-1].server_on)

    def test_lights_restored_when_replay_fails(self):
        self.world.raise_writes = {("rgb_left", 1)}

        with self.assertRaises(OSError):
            self.replay("night_clear")

        self.assertTrue(self.manager.cycle)
        self.assertFalse(any(l.server_on for l in self.manager.street()))


class DayRegressionTest(Base):
    def test_day_conditions_make_no_light_manager_call(self):
        for condition in DAY_REPLAYED:
            self.replay(condition)
        self.assertEqual(self.manager.calls, [])

    def test_doe_conditions_make_no_light_manager_call(self):
        self.replay("doe_C017_sun-30_rain-Light_fog-Heavy")
        self.assertEqual(self.manager.calls, [])

    def test_map_policy_makes_no_light_manager_call(self):
        self.replay("night_clear", street_light_policy="map")
        self.assertEqual(self.manager.calls, [])

    def test_tick_count_is_the_same_with_and_without_the_policy(self):
        self.replay("night_clear", street_light_policy="map")
        without = self.world.frame
        self.world.frame = 500
        self.replay("night_clear")
        self.assertEqual(self.world.frame, without)


class ScopeTest(Base):
    def test_only_the_street_group_is_touched(self):
        self.replay("night_clear")
        groups = {call[1] for call in self.manager.calls if call[0] == "get_all_lights"}
        self.assertEqual(groups, {STREET})
        self.assertFalse(any(l.server_on for l in self.manager.lights if l.group == BUILDING))

    def test_intensity_and_color_are_kept(self):
        before = [(l.intensity, l.color) for l in self.manager.lights]
        self.replay("night_clear")
        self.assertEqual([(l.intensity, l.color) for l in self.manager.lights], before)

    def test_vehicle_headlamp_policy_is_unchanged(self):
        for condition, expected in (("night_clear", True), ("day_rain", False)):
            _result, log = self.replay(condition)
            kwargs = next(entry[1] for entry in log if entry[0] == "replayer")
            self.assertEqual(kwargs["night_vehicle_lights"], expected)

    def test_replay_still_saves_every_frame(self):
        self.replay("night_clear")
        self.assertEqual(rgb_ids(self.route, "night_clear"), [0, 1, 2, 3])

    def test_summary_lands_in_condition_json(self):
        import json

        self.replay("night_clear")

        with open(os.path.join(condition_dir(self.route, "night_clear"), "condition.json"), encoding="utf-8") as f:
            summary = json.load(f)["replay_validation"]["street_lights"]

        self.assertEqual(summary["status"], "active")
        self.assertEqual(summary["switched_on"], 6)
        self.assertEqual(summary["after_warmup"]["on"], 6)


class InterpretTest(unittest.TestCase):
    @staticmethod
    def record(state, tick_1=None, luminance=8.0, toggle=2.0, in_view=4):
        on = {"ON": 10, "OFF": 0}

        def probe(value):
            return {"total": 10, "on": on[value], "off": 10 - on[value], "in_view": in_view}

        return {
            "probes": {"before_capture": probe(state), "tick_1": probe(tick_1 or state)},
            "image": {"mean_luminance": luminance},
            "toggle": {"mean_abs_difference": toggle},
        }

    def runs(self, a, b, alone, other="ON"):
        night = {"night_rain": self.record(other), "night_fog": self.record(other)}
        return {
            "A": dict(night, night_clear=a),
            "B": dict(night, night_clear=b),
            "standalone": {"night_clear": alone},
        }

    def test_state_label(self):
        self.assertEqual(light_state_label({"total": 2, "on": 2}), "ON")
        self.assertEqual(light_state_label({"total": 2, "on": 0}), "OFF")
        self.assertEqual(light_state_label({"total": 2, "on": 1}), "MIXED")
        self.assertEqual(light_state_label({"total": 0, "on": 0}), "NONE")

    def test_off_everywhere_is_the_weather_itself(self):
        result = interpret(self.runs(self.record("OFF"), self.record("OFF"), self.record("OFF")))
        self.assertTrue(result["night_clear_weather_itself"])
        self.assertFalse(result["previous_condition_state_leaks"])

    def test_order_dependence(self):
        result = interpret(self.runs(self.record("OFF"), self.record("ON"), self.record("ON")))
        self.assertTrue(result["previous_condition_state_leaks"])
        self.assertFalse(result["night_clear_weather_itself"])

    def test_late_update(self):
        late = self.record("ON", tick_1="OFF")
        self.assertTrue(interpret(self.runs(late, late, late))["late_update_after_weather_change"])

    def test_on_but_dark_is_exposure_not_state(self):
        on = self.record("ON", luminance=5.0, toggle=1.0)
        result = interpret(self.runs(on, on, on))
        self.assertTrue(result["on_but_dark_exposure"])
        self.assertFalse(result["light_manager_vs_rendered_mismatch"])

    def test_on_with_no_visible_effect_is_a_mismatch(self):
        on = self.record("ON", toggle=0.0)
        result = interpret(self.runs(on, on, on))
        self.assertTrue(result["light_manager_vs_rendered_mismatch"])

    def test_counts_helper(self):
        manager = FakeLightManager(street=2, building=0)
        manager.street()[0].server_on = True
        self.assertEqual(light_counts(manager.street()), {"total": 2, "on": 1, "off": 1, "inaccessible": 0})


if __name__ == "__main__":
    unittest.main()
