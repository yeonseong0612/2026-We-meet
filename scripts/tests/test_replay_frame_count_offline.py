"""
test_replay_frame_count_offline.py

Offline tests of replay frame accounting: replay_condition() produces exactly
the geometry's frame ids or fails without COMPLETE. See
replay_condition_harness.py for what is real and what is faked.

Run:
    python -m unittest scripts.tests.test_replay_frame_count_offline -v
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from scripts.tests.replay_condition_harness import (  # noqa: E402
    FakeWorld,
    collect_dataset,
    rgb_ids,
    run_replay,
    write_geometry,
)
from scripts.tools import diagnose_replay_frame_counts as diagnose  # noqa: E402
from src.data.layout import condition_dir, geometry_dir, is_complete, mark_complete  # noqa: E402
from src.data.replay_frames import (  # noqa: E402
    ReplayFrameError,
    ReplayFrameTracker,
    check_condition_frames,
    validate_replay_source,
)
from src.data.resume_plan import plan_route_work  # noqa: E402
from src.data.world_state import WorldStateReader  # noqa: E402
from src.simulation.detection_far_refresh import plan_segment_lengths, round_settle_ticks  # noqa: E402


CONDITION = "night_clear"
WARMUP_AND_RESOLVE = 1 + collect_dataset.WARMUP_FRAMES


def fill_condition(route, condition, ids, complete=True, right_ids=None):
    path = condition_dir(route, condition)

    for camera, frames in (("rgb_left", ids), ("rgb_right", ids if right_ids is None else right_ids)):
        os.makedirs(os.path.join(path, camera), exist_ok=True)

        for frame_id in frames:
            with open(os.path.join(path, camera, f"{frame_id:06d}.png"), "wb") as f:
                f.write(b"png")

    if complete:
        mark_complete(path, {"num_frames": len(ids)})

    return path


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.route = os.path.join(self.tmp, "Town01", "route_0")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.stdout = self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)

    def assertFailedWithoutComplete(self, world, exc_type=RuntimeError, **kwargs):
        with self.assertRaises(exc_type) as caught:
            run_replay(self.route, world, **kwargs)
        self.assertFalse(is_complete(condition_dir(self.route, CONDITION)))
        return caught.exception


class FrameBoundaryTest(Base):
    def check(self, num_frames):
        write_geometry(self.route, num_frames)
        world = FakeWorld()
        result, _log = run_replay(self.route, world)

        expected = list(range(num_frames))
        self.assertEqual(result["frames"], num_frames)
        self.assertEqual(rgb_ids(self.route, CONDITION, "rgb_left"), expected)
        self.assertEqual(rgb_ids(self.route, CONDITION, "rgb_right"), expected)
        self.assertTrue(is_complete(condition_dir(self.route, CONDITION)))

        with open(os.path.join(condition_dir(self.route, CONDITION), "condition.json"), encoding="utf-8") as f:
            meta = json.load(f)

        self.assertEqual(meta["num_frames"], num_frames)
        self.assertTrue(meta["replay_validation"]["rgb_frame_check"]["ok"])

        # Last frame really saved, on the expected tick.
        first_capture = 501 + WARMUP_AND_RESOLVE
        last_capture = first_capture + 2 * (num_frames - 1)
        self.assertEqual(world.saved_packets["rgb_left"][num_frames - 1], last_capture)
        self.assertEqual(world.saved_packets["rgb_right"][num_frames - 1], last_capture)

    def test_1(self):
        self.check(1)

    def test_2(self):
        self.check(2)

    def test_10(self):
        self.check(10)

    def test_100(self):
        self.check(100)

    def test_2000(self):
        self.check(2000)


class WorldStateIntegrityTest(Base):
    def test_middle_world_state_missing_is_detected(self):
        write_geometry(self.route, 10, skip_frames={4})

        with self.assertRaises(RuntimeError):
            WorldStateReader(geometry_dir(self.route))

    def test_last_world_state_missing_fails_before_any_render(self):
        write_geometry(self.route, 2000, world_state_frames=1999)
        exc = self.assertFailedWithoutComplete(FakeWorld(), exc_type=ReplayFrameError)

        self.assertIn("1999", str(exc))
        self.assertFalse(os.path.exists(condition_dir(self.route, CONDITION)))

    def test_truncated_geometry_keeps_an_existing_render(self):
        write_geometry(self.route, 5, world_state_frames=4)
        path = fill_condition(self.route, CONDITION, range(5))

        with self.assertRaises(ReplayFrameError):
            run_replay(self.route, FakeWorld())

        self.assertEqual(rgb_ids(self.route, CONDITION), list(range(5)))
        self.assertTrue(is_complete(path))

    def test_world_state_with_wrong_frame_id_fails(self):
        geometry = write_geometry(self.route, 5)
        path = os.path.join(geometry, "world_state", "000003.json")

        with open(path, encoding="utf-8") as f:
            state = json.load(f)

        state["frame_id"] = 7

        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f)

        self.assertFailedWithoutComplete(FakeWorld(), exc_type=ReplayFrameError)
        self.assertEqual(rgb_ids(self.route, CONDITION), [0, 1, 2])

    def test_legacy_geometry_without_counts_still_replays(self):
        geometry = write_geometry(self.route, 3)
        os.remove(os.path.join(geometry, "COMPLETE"))

        with open(os.path.join(geometry, "sequence.json"), "w", encoding="utf-8") as f:
            json.dump({"collection_mode": "canonical"}, f)

        self.assertEqual(validate_replay_source(geometry, 3)["world_state_frames"], 3)


class SensorPacketTest(Base):
    def test_last_packet_lost_fails_and_names_the_frame(self):
        write_geometry(self.route, 5)
        world = FakeWorld()
        # Warmup: 21 ticks emit 10 packets; frame k is the (11 + k)th.
        world.drop_sensor_ticks = {("rgb_left", 11 + 4)}
        self.assertFailedWithoutComplete(world)

        self.assertEqual(rgb_ids(self.route, CONDITION), [0, 1, 2, 3])
        log = self.stdout.getvalue()
        self.assertIn("failed_frame=4 stage=capture", log)
        self.assertIn("expected=5", log)
        self.assertIn("saved=4", log)

    def test_middle_packet_lost_fails(self):
        write_geometry(self.route, 5)
        world = FakeWorld()
        world.drop_sensor_ticks = {("rgb_right", 11 + 2)}
        self.assertFailedWithoutComplete(world)
        self.assertEqual(rgb_ids(self.route, CONDITION), [0, 1])

    def test_packet_with_wrong_frame_id_is_never_saved(self):
        write_geometry(self.route, 5)
        world = FakeWorld()
        world.shift_sensor_ticks = {11 + 2}
        exc = self.assertFailedWithoutComplete(world)

        self.assertIn("skipped", str(exc))
        self.assertNotIn(2, world.saved_packets["rgb_left"])
        self.assertEqual(rgb_ids(self.route, CONDITION), [0, 1])

    def test_each_saved_frame_has_its_own_capture_tick(self):
        write_geometry(self.route, 6)
        world = FakeWorld()
        run_replay(self.route, world)

        frames = [world.saved_packets["rgb_left"][i] for i in range(6)]
        self.assertEqual(frames, [frames[0] + 2 * i for i in range(6)])
        self.assertEqual(world.saved_packets["rgb_left"], world.saved_packets["rgb_right"])


class CompleteMarkerTest(Base):
    def test_write_that_produces_no_file_blocks_complete(self):
        write_geometry(self.route, 5)
        world = FakeWorld()
        world.drop_writes = {("rgb_right", 4)}
        self.assertFailedWithoutComplete(world)

    def test_empty_file_blocks_complete(self):
        write_geometry(self.route, 5)
        world = FakeWorld()
        world.empty_writes = {("rgb_left", 2)}
        self.assertFailedWithoutComplete(world)

    def test_write_error_is_reported_as_save_stage(self):
        write_geometry(self.route, 5)
        world = FakeWorld()
        world.raise_writes = {("rgb_left", 3)}
        self.assertFailedWithoutComplete(world, exc_type=OSError)
        self.assertIn("failed_frame=3 stage=save", self.stdout.getvalue())

    def test_debug_report_is_opt_in_and_outside_the_condition(self):
        write_geometry(self.route, 3)
        run_replay(self.route, FakeWorld())
        report = os.path.join(self.route, "replay_diagnostics", f"{CONDITION}.json")
        self.assertFalse(os.path.exists(report))

        run_replay(self.route, FakeWorld(), debug_replay_frames=True)

        with open(report, encoding="utf-8") as f:
            data = json.load(f)

        self.assertEqual(data["saved_frames"], 3)
        self.assertEqual(data["last_saved_frame_id"], 2)
        self.assertEqual(data["frame_check"]["cameras"]["rgb_left"]["missing_ids"], [])
        self.assertTrue(data["complete_marker"])
        self.assertNotIn("replay_diagnostics", os.listdir(condition_dir(self.route, CONDITION)))

    def test_tracker_rejects_out_of_order_save(self):
        tracker = ReplayFrameTracker("c", 3, 3)
        tracker.note_saved(0)

        with self.assertRaises(ReplayFrameError):
            tracker.note_saved(2)


class RefreshBoundaryTest(Base):
    def test_hold_ticks_keep_every_frame_and_the_capture_phase(self):
        holds = [3, 7]
        settle = 30
        write_geometry(self.route, 10, sequence_extra={
            "detection_far_refresh": {
                "refresh_enabled": True,
                "replay_hold_ticks": settle,
                "replay_hold_frames": holds,
            },
        })
        world = FakeWorld()
        run_replay(self.route, world)
        self.assertEqual(rgb_ids(self.route, CONDITION), list(range(10)))

        frames = [world.saved_packets["rgb_left"][i] for i in range(10)]

        for frame_id in range(1, 10):
            expected = 2 + (settle if frame_id in holds else 0)
            self.assertEqual(frames[frame_id] - frames[frame_id - 1], expected)

    def test_canonical_budget_saves_exactly_max_frames_with_refresh(self):
        # Mirrors collect_dataset.py: budget, settle windows, record ticks.
        for seed in range(50):
            stride = 2
            settle = round_settle_ticks(30, stride)
            lengths = plan_segment_lengths(2000, 30, 50, np.random.default_rng(seed))
            self.assertEqual(sum(lengths), 2000)
            refresh_after = set(np.cumsum(lengths)[:-1] - 1)
            budget = 2000 * stride + len(refresh_after) * settle
            saved = 0
            window = None

            for tick in range(budget):
                hidden = window is not None and window[0] <= tick < window[1]

                if tick % stride == 0 and not hidden:
                    frame_id = saved
                    saved += 1

                    if frame_id in refresh_after:
                        window = (tick + stride, tick + stride + settle)

            self.assertEqual(saved, 2000)


class ResumeTest(Base):
    conditions = ["day_clear", "night_clear", "night_rain"]

    def plan(self, **kwargs):
        return plan_route_work(self.route, self.conditions, "day_clear", verify_condition_frames=True, **kwargs)

    def setUp(self):
        super().setUp()
        write_geometry(self.route, 5)
        fill_condition(self.route, "day_clear", range(5))

    def test_exact_condition_is_skipped(self):
        fill_condition(self.route, "night_clear", range(5))
        fill_condition(self.route, "night_rain", range(5))
        plan = self.plan()
        self.assertEqual(plan["skip"], ["night_clear", "night_rain"])
        self.assertEqual(plan["invalid_complete"], [])

    def test_complete_but_short_is_reported_and_not_deleted(self):
        fill_condition(self.route, "night_clear", range(4))
        fill_condition(self.route, "night_rain", range(5))
        plan = self.plan()

        self.assertEqual([name for name, _ in plan["invalid_complete"]], ["night_clear"])
        report = plan["invalid_complete"][0][1]
        self.assertEqual(report["cameras"]["rgb_left"]["missing_ids"], [4])
        self.assertNotIn("night_clear", plan["replay"])
        self.assertNotIn("night_clear", plan["skip"])

    def test_explicit_rerender_replaces_a_short_condition(self):
        fill_condition(self.route, "night_clear", range(4))
        fill_condition(self.route, "night_rain", range(5))
        plan = self.plan(rerender_conditions=["night_clear"])
        self.assertEqual(plan["replay"], ["night_clear"])
        self.assertEqual(plan["invalid_complete"], [])

    def test_partial_without_complete_is_replayed(self):
        fill_condition(self.route, "night_clear", range(4), complete=False)
        fill_condition(self.route, "night_rain", range(5))
        self.assertEqual(self.plan()["replay"], ["night_clear"])

    def test_default_plan_is_unchanged_without_the_flag(self):
        fill_condition(self.route, "night_clear", range(4))
        fill_condition(self.route, "night_rain", range(5))
        plan = plan_route_work(self.route, self.conditions, "day_clear")
        self.assertEqual(plan["skip"], ["night_clear", "night_rain"])

    def test_same_count_different_ids_is_invalid(self):
        fill_condition(self.route, "night_clear", [0, 1, 2, 3, 9])
        report = check_condition_frames(condition_dir(self.route, "night_clear"), 5)
        self.assertFalse(report["ok"])
        self.assertEqual(report["cameras"]["rgb_left"]["missing_ids"], [4])
        self.assertEqual(report["cameras"]["rgb_left"]["extra"], ["000009"])


class DiagnosticToolTest(Base):
    def verdict(self, condition="night_clear", expected=None):
        report = diagnose.inspect_route(self.route, expected_frames=expected)
        return report["conditions"][condition]["verdict"]

    def test_ok(self):
        write_geometry(self.route, 5)
        fill_condition(self.route, "night_clear", range(5))
        self.assertEqual(self.verdict(expected=5), "OK")

    def test_route_ended_short_is_not_a_replay_bug(self):
        write_geometry(self.route, 1999)
        fill_condition(self.route, "night_clear", range(1999))
        self.assertEqual(self.verdict(expected=2000), "ROUTE_ENDED_SHORT")

    def test_partial(self):
        write_geometry(self.route, 5)
        fill_condition(self.route, "night_clear", range(4), complete=False)
        self.assertEqual(self.verdict(), "PARTIAL_NOT_COMPLETE")

    def test_complete_but_missing(self):
        write_geometry(self.route, 5)
        fill_condition(self.route, "night_clear", range(4))
        self.assertEqual(self.verdict(), "COMPLETE_BUT_MISSING")

    def test_world_state_missing(self):
        write_geometry(self.route, 5, world_state_frames=4)
        fill_condition(self.route, "night_clear", range(4))
        self.assertEqual(self.verdict(), "WORLD_STATE_MISSING")

    def test_left_right_mismatch(self):
        write_geometry(self.route, 5)
        fill_condition(self.route, "night_clear", range(5), right_ids=range(4))
        self.assertEqual(self.verdict(), "LEFT_RIGHT_MISMATCH")

    def test_scan_changes_nothing(self):
        write_geometry(self.route, 5)
        fill_condition(self.route, "night_clear", range(4))

        def digest():
            sha = hashlib.sha256()
            for current, dirs, files in sorted(os.walk(self.tmp)):
                dirs.sort()
                for name in sorted(files):
                    path = os.path.join(current, name)
                    sha.update(path.encode())
                    with open(path, "rb") as f:
                        sha.update(f.read())
                    sha.update(str(os.stat(path).st_mtime_ns).encode())
            return sha.hexdigest()

        before = digest()
        report = diagnose.scan([self.tmp], expected_frames=5)
        self.assertEqual(report["verdict_counts"], {"COMPLETE_BUT_MISSING": 1})
        self.assertEqual(digest(), before)

    def test_output_inside_root_is_refused(self):
        self.assertTrue(diagnose.output_inside_roots(os.path.join(self.tmp, "r.json"), [self.tmp]))
        self.assertFalse(diagnose.output_inside_roots(os.path.join(tempfile.gettempdir(), "r.json"), [self.tmp]))


class ProcessRouteResumeTest(Base):
    def test_invalid_complete_counts_as_failed_and_is_left_alone(self):
        write_geometry(self.route, 5, sequence_extra={
            "recording_hz": collect_dataset.cfg.RECORDING.FPS,
            "geometry_sensors": ["disparity", "lidar", "lidar_channel", "radar", "radar_sensor_id"],
        })
        fill_condition(self.route, "day_clear", range(5))
        fill_condition(self.route, "night_clear", range(4))
        saved = {
            name: getattr(collect_dataset, name)
            for name in ("validate_route", "update_sequence_conditions", "replay_condition")
        }
        collect_dataset.validate_route = lambda *a, **k: {"passed": True, "errors": [], "num_frames": 5}
        collect_dataset.update_sequence_conditions = lambda *a, **k: None
        collect_dataset.replay_condition = lambda **k: self.fail("must not replay")

        try:
            counts = collect_dataset.process_route(
                None, None, None, "Town01", 0, None, ["day_clear", "night_clear"], "day_clear", self.tmp,
                types.SimpleNamespace(
                    rerender_conditions=None, overwrite=False, background_policy="canonical",
                ),
            )
        finally:
            for name, value in saved.items():
                setattr(collect_dataset, name, value)

        self.assertEqual(counts["failed"], 1)
        self.assertEqual(rgb_ids(self.route, "night_clear"), [0, 1, 2, 3])
        self.assertIn("[Invalid COMPLETE]", self.stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
