"""
detection_far_refresh.py

Object Refresh for the moving far-vehicle policy
(--background-policy detection_far --detection-far-motion
--detection-far-refresh, cfg.DETECTION_FAR_REFRESH). Opt-in only: without
the flag nothing in this module is constructed and collection / replay are
unchanged.

Motivation: moving far vehicles keep pace with the ego, so the same few
vehicles stay in view for hundreds of frames. Refresh splits the saved
frames into segments of 30-50 saved frames (seeded draw per segment) and
replaces the whole managed far-vehicle configuration between two segments.

State machine (driven by collect_dataset.py, one simulation tick at a time):

    RECORDING  -- normal saved frames of segment k
        | last saved frame of segment k recorded (and its policy update done)
        v
    REFRESH    -- DetectionFarMotionManager.refresh_configuration():
        |         destroy every managed vehicle, place a new configuration
        |         (same spawn rules, new blueprints / colours / slots)
        v
    SETTLE     -- settle_ticks hidden simulation ticks: ego drives, motion
        |         + spawn/despawn policy keep running, sensor samples are
        |         consumed (queues drained, annotation computed, NOT written),
        |         nothing is saved, no sensor is respawned
        v
    RECORDING  -- segment k+1 starts at the next record tick

Saved frame ids stay contiguous (000000 ...) across segments, but the
simulation time is NOT continuous across a boundary: the ego (and every
vehicle) moved settle_ticks extra ticks and the far-vehicle set is new.
Frame pairs that straddle a boundary must never be used as temporally
consecutive samples; sequence.json "detection_far_refresh.segments" and
detection_far_refresh_events.json list the boundaries.

Settle ticks are rounded up to a multiple of the record stride so the
record-tick / sensor_tick phase and every policy cadence (keyed on the
simulation tick index) are unchanged.

Replay: segments are reproduced from the recorded world_state only (no new
sampling). At the first frame of every later segment the replay holds that
frame's recorded state for the same number of hidden ticks before the
capture (load_replay_holds()), the replay counterpart of the canonical
settle (TAA / exposure history is rebuilt on the new scene instead of the
previous segment's one).
"""

import json
import math
import os
import zlib

import numpy as np


REFRESH_KEY = "detection_far_refresh"
REFRESH_EVENTS_FILENAME = "detection_far_refresh_events.json"
REFRESH_DESPAWN_REASON = "refresh"
REFRESH_SCHEMA_VERSION = 2
REFRESH_STATUSES = ("success", "partial", "skipped", "failed")


# ============================================================
# Pure helpers
# ============================================================

def validate_refresh_range(min_frames, max_frames):
    min_frames, max_frames = int(min_frames), int(max_frames)

    if not 1 <= min_frames <= max_frames:
        raise ValueError(
            f"detection_far refresh: need 1 <= min_frames ({min_frames}) "
            f"<= max_frames ({max_frames})"
        )

    return min_frames, max_frames


def round_settle_ticks(settle_ticks, record_stride):
    """Smallest multiple of record_stride >= settle_ticks (>= 0)."""

    settle_ticks, record_stride = int(settle_ticks), int(record_stride)

    if settle_ticks < 0:
        raise ValueError(f"detection_far refresh: settle ticks must be >= 0 (got {settle_ticks})")
    if record_stride <= 0:
        raise ValueError("record stride must be positive")

    return int(math.ceil(settle_ticks / record_stride) * record_stride)


def representable(total, min_frames, max_frames):
    """True if total (>= 0) is a sum of segment lengths all in [min_frames, max_frames] (0 = empty sum)."""

    total = int(total)

    if total == 0:
        return True

    k_lo = int(math.ceil(total / max_frames))
    k_hi = total // min_frames

    return k_lo <= k_hi


def plan_segment_lengths(total_frames, min_frames, max_frames, rng):
    """
    Segment lengths summing exactly to total_frames. Each length is drawn
    uniformly (rng.integers) from [min_frames, max_frames], restricted to
    the lengths that leave a remainder still splittable into in-range
    segments, so every segment is in range whenever total_frames allows it.
    Totals that cannot be split (e.g. < min_frames, or 51..59 for 30..50)
    end with one out-of-range tail segment (flagged in the metadata).
    """

    min_frames, max_frames = validate_refresh_range(min_frames, max_frames)
    remaining = int(total_frames)
    lengths = []

    if remaining < 0:
        raise ValueError("total_frames must be >= 0")

    while remaining > 0:
        valid = [
            length for length in range(min_frames, min(max_frames, remaining) + 1)
            if representable(remaining - length, min_frames, max_frames)
        ]

        if not valid:
            # Not splittable into in-range segments: one last segment.
            lengths.append(remaining)
            break

        length = valid[int(rng.integers(len(valid)))]
        lengths.append(int(length))
        remaining -= length

    return lengths


def segment_bounds(lengths):
    """[(start_frame, end_frame)] (inclusive saved-frame ids) of consecutive segments."""

    bounds, start = [], 0

    for length in lengths:
        bounds.append((start, start + int(length) - 1))
        start += int(length)

    return bounds


def refresh_rng(seed, seed_stream, route_key=None):
    route_hash = 0 if route_key is None else zlib.crc32(str(route_key).encode("utf-8"))

    return np.random.default_rng([int(seed), int(seed_stream), int(route_hash)])


def ego_pose_dict(transform):
    if transform is None:
        return None

    return {
        "x": float(transform.location.x),
        "y": float(transform.location.y),
        "z": float(transform.location.z),
        "yaw": float(transform.rotation.yaw),
    }


def count_camera_valid_vehicles(frame_annotations, category="vehicle"):
    """Camera-valid vehicles of one annotated frame (AnnotationWriter.last_frame_objects)."""

    if not frame_annotations:
        return 0

    return int(sum(
        1 for obj in frame_annotations.get("objects") or ()
        if isinstance(obj, dict) and obj.get("category") == category
    ))


def crosses_refresh_boundary(frame_a, frame_b, segments):
    """True if saved frames a and b are not in the same segment (never temporally consecutive)."""

    def segment_of(frame):
        for index, segment in enumerate(segments):
            if segment["start_frame"] <= frame <= segment["end_frame"]:
                return index
        return None

    a, b = segment_of(int(frame_a)), segment_of(int(frame_b))

    return a is None or b is None or a != b


# ============================================================
# Schedule / state machine (one canonical run)
# ============================================================

class DetectionFarRefreshSchedule:
    """
    Pre-planned segment lengths + the RECORDING / SETTLE state of one
    canonical run, keyed on SAVED frame ids (skip samples never consume a
    period) and on the 20 Hz simulation tick index of collect_dataset.py.

    Collected metadata: self.segments (one dict per actual segment) and
    self.events (one dict per refresh). metadata() is the sequence.json
    block; write_events() the separate events file.
    """

    def __init__(self, refresh_cfg, max_frames, record_stride, seed, route_key=None):
        self.min_frames, self.max_frames = validate_refresh_range(
            refresh_cfg.MIN_FRAMES, refresh_cfg.MAX_FRAMES,
        )
        self.record_stride = int(record_stride)
        self.settle_ticks_requested = int(refresh_cfg.SETTLE_TICKS)
        self.settle_ticks = round_settle_ticks(self.settle_ticks_requested, self.record_stride)
        self.seed = int(seed)
        self.seed_stream = int(refresh_cfg.SEED_STREAM)
        self.route_key = route_key
        self.replay_hold = bool(refresh_cfg.get("REPLAY_HOLD", True))

        rng = refresh_rng(self.seed, self.seed_stream, route_key)
        self.planned_lengths = plan_segment_lengths(int(max_frames), self.min_frames, self.max_frames, rng)
        self.planned_bounds = segment_bounds(self.planned_lengths)
        self._refresh_after = {end for _start, end in self.planned_bounds[:-1]}

        self.segments = []
        self.events = []
        self._last_closed = None    # event whose next_frame awaits its camera-valid count
        self._settle_start = None   # first hidden tick (inclusive)
        self._settle_end = None     # first tick after the hidden window (next record tick)
        self._pending = None        # event awaiting the first frame of the next segment

    # ---------------- planning ----------------

    @property
    def planned_refresh_count(self):
        return max(0, len(self.planned_lengths) - 1)

    @property
    def extra_simulation_ticks(self):
        """Hidden ticks added to the loop budget (the saved-frame budget is unchanged)."""

        return self.planned_refresh_count * self.settle_ticks

    def refresh_due(self, frame_id):
        """True right after saving frame_id if it closes a segment that is NOT the last one."""

        return int(frame_id) in self._refresh_after

    # ---------------- settle window ----------------

    def in_settle(self, simulation_tick_idx):
        return (
            self._settle_start is not None
            and self._settle_start <= int(simulation_tick_idx) < self._settle_end
        )

    @property
    def settling(self):
        return self._pending is not None

    def note_hidden_sample(self, simulation_tick_idx, carla_frame):
        if self._pending is not None and self.in_settle(simulation_tick_idx):
            self._pending["settle"]["hidden_sensor_samples"] += 1
            self._pending["settle"]["hidden_sample_carla_frames"].append(int(carla_frame))

    def note_hidden_tick(self, simulation_tick_idx):
        if self._pending is not None and self.in_settle(simulation_tick_idx):
            self._pending["settle"]["ticks_run"] += 1

    def note_policy_update(self, simulation_tick_idx, snapshot):
        if self._pending is not None and self.in_settle(simulation_tick_idx):
            settle = self._pending["settle"]
            settle["policy_updates"] += 1
            settle["spawned"] += int(snapshot.get("spawned", 0))
            settle["despawned"] += int(snapshot.get("despawned", 0))
            settle["managed_min"] = (
                int(snapshot.get("managed", 0)) if settle["managed_min"] is None
                else min(settle["managed_min"], int(snapshot.get("managed", 0)))
            )

            for cause, count in (snapshot.get("no_candidate_causes") or {}).items():
                settle["no_candidate_by_cause"][cause] = settle["no_candidate_by_cause"].get(cause, 0) + int(count)

    def note_saved_frame_objects(self, frame_id, camera_valid):
        """
        Every saved frame, after its annotation: camera-valid vehicle count.
        Per segment min / mean / empty-frame count; for the first frame of a
        segment after a refresh also the event's camera_valid_next_frame.
        """

        frame_id, camera_valid = int(frame_id), int(camera_valid)

        if self.segments and self.segments[-1]["end_frame"] == frame_id:
            segment = self.segments[-1]
            segment["camera_valid_min"] = (
                camera_valid if segment.get("camera_valid_min") is None
                else min(segment["camera_valid_min"], camera_valid)
            )
            segment["camera_valid_sum"] = segment.get("camera_valid_sum", 0) + camera_valid
            segment["camera_valid_frames"] = segment.get("camera_valid_frames", 0) + 1
            segment["empty_frames"] = segment.get("empty_frames", 0) + int(camera_valid == 0)

        if self._last_closed is not None and self._last_closed.get("next_frame") == frame_id:
            self._last_closed["camera_valid_next_frame"] = camera_valid
            self._last_closed = None

    # ---------------- transitions ----------------

    def on_record(self, frame_id, simulation_tick_idx, carla_frame, timestamp, ego_transform=None,
                  managed_positions=None):
        """
        Every saved frame. Opens / extends the current segment; on the first
        frame after a refresh it closes the pending event and verifies that
        the capture is exactly settle_ticks + stride CARLA frames after the
        refresh frame (no sensor packet from before the boundary can be
        taken for it). Raises RuntimeError on a violation.
        """

        frame_id, tick, carla_frame = int(frame_id), int(simulation_tick_idx), int(carla_frame)

        if self.in_settle(tick):
            raise RuntimeError(f"detection_far refresh: frame {frame_id} recorded inside a settle window (tick {tick})")

        if self._pending is not None:
            self._close_event(frame_id, tick, carla_frame, timestamp, ego_transform, managed_positions)

        if not self.segments or self.segments[-1]["closed"]:
            if self.segments and frame_id != self.segments[-1]["end_frame"] + 1:
                raise RuntimeError(
                    f"detection_far refresh: segment starts at frame {frame_id}, "
                    f"expected {self.segments[-1]['end_frame'] + 1}"
                )
            self.segments.append({
                "segment_index": len(self.segments),
                "start_frame": frame_id,
                "end_frame": frame_id,
                "num_frames": 1,
                "carla_frame_start": carla_frame,
                "carla_frame_end": carla_frame,
                "simulation_tick_start": tick,
                "simulation_tick_end": tick,
                "timestamp_start": float(timestamp),
                "timestamp_end": float(timestamp),
                "planned_num_frames": (
                    self.planned_lengths[len(self.segments)]
                    if len(self.segments) < len(self.planned_lengths) else None
                ),
                "closed": False,
            })
        else:
            segment = self.segments[-1]

            if frame_id != segment["end_frame"] + 1:
                raise RuntimeError(f"detection_far refresh: non-contiguous frame {frame_id} after {segment['end_frame']}")
            if carla_frame != segment["carla_frame_end"] + self.record_stride:
                raise RuntimeError(
                    f"detection_far refresh: frame {frame_id} is CARLA {carla_frame}, expected "
                    f"{segment['carla_frame_end'] + self.record_stride} inside segment {segment['segment_index']}"
                )

            segment.update({
                "end_frame": frame_id,
                "num_frames": segment["num_frames"] + 1,
                "carla_frame_end": carla_frame,
                "simulation_tick_end": tick,
                "timestamp_end": float(timestamp),
            })

    def begin(self, frame_id, simulation_tick_idx, carla_frame, timestamp, ego_transform, refresh_result):
        """
        Right after the refresh of the configuration (frame_id = last saved
        frame of the closing segment, recorded on this tick). Opens the
        hidden window: the next settle_ticks sample/record ticks are hidden,
        the next record tick is simulation_tick_idx + stride + settle_ticks.
        """

        if not self.segments or self.segments[-1]["end_frame"] != int(frame_id):
            raise RuntimeError(f"detection_far refresh: refresh after frame {frame_id} which was not just recorded")
        if self._pending is not None:
            raise RuntimeError("detection_far refresh: refresh requested while settling")

        tick = int(simulation_tick_idx)
        self.segments[-1]["closed"] = True
        self._settle_start = tick + self.record_stride
        self._settle_end = self._settle_start + self.settle_ticks
        self._pending = {
            "refresh_index": len(self.events),
            "after_frame": int(frame_id),
            "next_frame": None,
            "segment_before": self.segments[-1]["segment_index"],
            "segment_after": self.segments[-1]["segment_index"] + 1,
            "refresh_simulation_tick": tick,
            "refresh_carla_frame": int(carla_frame),
            "refresh_timestamp": float(timestamp),
            "ego_at_refresh": ego_pose_dict(ego_transform),
            "removed_vehicles": int(refresh_result.get("removed", 0)),
            "spawned_vehicles": int(refresh_result.get("spawned", 0)),
            "removed_actor_ids": list(refresh_result.get("removed_actor_ids", [])),
            "spawned_actor_ids": list(refresh_result.get("spawned_actor_ids", [])),
            "removed_blueprints": list(refresh_result.get("removed_blueprints", [])),
            "spawned_blueprints": list(refresh_result.get("spawned_blueprints", [])),
            "spawned_by_band": dict(refresh_result.get("spawned_by_band", {})),
            "spawn_failures_by_band": dict(refresh_result.get("failures_by_band", {})),
            "spawn_rejections": dict(refresh_result.get("rejected", {})),
            "avoidance": dict(refresh_result.get("avoidance", {})),
            "refresh_status": refresh_result.get("refresh_status"),
            "requested_replacements": int(refresh_result.get("requested_replacements", 0)),
            "successful_replacements": int(refresh_result.get("successful_replacements", 0)),
            "retained_vehicles": int(refresh_result.get("retained_vehicles", 0)),
            "retained_actor_ids": list(refresh_result.get("retained_actor_ids", [])),
            "required_vehicles": refresh_result.get("required_vehicles"),
            "min_accept_vehicles": refresh_result.get("min_accept_vehicles"),
            "rolled_back_vehicles": int(refresh_result.get("rolled_back", 0)),
            "managed_before": refresh_result.get("managed_before"),
            "managed_after": refresh_result.get("managed_after"),
            "count_preserved": refresh_result.get("count_preserved"),
            "camera_valid_before": refresh_result.get("camera_valid_before_annotated"),
            "camera_valid_before_geometric": refresh_result.get("camera_valid_before"),
            "camera_valid_after_estimated": refresh_result.get("camera_valid_after_estimated"),
            "camera_valid_next_frame": None,
            "min_camera_valid": refresh_result.get("min_camera_valid"),
            "min_camera_valid_met": refresh_result.get("min_camera_valid_met"),
            "fallback_used": bool(refresh_result.get("fallback_used", False)),
            "fallbacks": list(refresh_result.get("fallbacks", [])),
            "no_candidate_by_cause": dict(refresh_result.get("no_candidate_by_cause", {})),
            "candidate_funnel": dict(refresh_result.get("candidate_funnel", {})),
            "_spawn_positions": dict(refresh_result.get("spawn_positions", {})),
            "settle": {
                "settle_ticks_requested": self.settle_ticks_requested,
                "settle_ticks": self.settle_ticks,
                "hidden_window_ticks": [self._settle_start, self._settle_end - 1] if self.settle_ticks else [],
                "ticks_run": 0,
                "hidden_sensor_samples": 0,
                "hidden_sample_carla_frames": [],
                "policy_updates": 0,
                "spawned": 0,
                "despawned": 0,
                "managed_min": None,
                "no_candidate_by_cause": {},
                "actual_settle_ticks": None,
                "carla_frame_gap": None,
                "ego_displacement_m": None,
                "vehicle_displacement_m": None,
            },
            "completed": False,
        }
        self.events.append(self._pending)

    def _close_event(self, frame_id, tick, carla_frame, timestamp, ego_transform, managed_positions):
        event = self._pending
        settle = event["settle"]
        expected_carla = event["refresh_carla_frame"] + self.record_stride + self.settle_ticks

        if tick != self._settle_end:
            raise RuntimeError(f"detection_far refresh: first frame after refresh at tick {tick}, expected {self._settle_end}")
        if carla_frame != expected_carla:
            raise RuntimeError(
                f"detection_far refresh: first frame after refresh is CARLA {carla_frame}, "
                f"expected {expected_carla} (refresh CARLA {event['refresh_carla_frame']} + "
                f"stride {self.record_stride} + settle {self.settle_ticks})"
            )
        if settle["hidden_sample_carla_frames"] and max(settle["hidden_sample_carla_frames"]) >= carla_frame:
            raise RuntimeError("detection_far refresh: hidden sensor sample at/after the next saved frame")

        ego_after = ego_pose_dict(ego_transform)
        before = event["ego_at_refresh"]
        spawn_positions = event.pop("_spawn_positions")
        moved = []

        for actor_id, (x, y) in (managed_positions or {}).items():
            start = spawn_positions.get(actor_id)
            if start is not None:
                moved.append(math.hypot(x - start[0], y - start[1]))

        event.update({
            "next_frame": int(frame_id),
            "managed_next_frame": len(managed_positions or {}),
            "next_simulation_tick": int(tick),
            "next_carla_frame": int(carla_frame),
            "next_timestamp": float(timestamp),
            "ego_at_next_frame": ego_after,
            "completed": True,
        })
        settle.update({
            # Ticks between the refresh record tick and the next record tick,
            # minus the stride the two record ticks are normally apart.
            "actual_settle_ticks": int(carla_frame - event["refresh_carla_frame"] - self.record_stride),
            "carla_frame_gap": int(carla_frame - event["refresh_carla_frame"]),
            "simulated_gap_s": float(timestamp - event["refresh_timestamp"]),
            "ego_displacement_m": (
                float(math.hypot(ego_after["x"] - before["x"], ego_after["y"] - before["y"]))
                if ego_after and before else None
            ),
            "vehicle_displacement_m": {
                "count": len(moved),
                "min": float(min(moved)) if moved else None,
                "mean": float(np.mean(moved)) if moved else None,
                "max": float(max(moved)) if moved else None,
            },
        })
        self._pending = None
        self._last_closed = event
        self._settle_start = self._settle_end = None

    # ---------------- outputs ----------------

    def metadata(self, events_filename=REFRESH_EVENTS_FILENAME):
        segments = [{k: v for k, v in s.items() if k != "closed"} for s in self.segments]
        events = [e for e in self.events if e.get("completed")]

        return {
            "schema_version": REFRESH_SCHEMA_VERSION,
            "refresh_enabled": True,
            "min_frames": self.min_frames,
            "max_frames": self.max_frames,
            "settle_ticks_requested": self.settle_ticks_requested,
            "settle_ticks": self.settle_ticks,
            "record_stride_ticks": self.record_stride,
            "seed": self.seed,
            "seed_stream": self.seed_stream,
            "planned_segment_lengths": list(self.planned_lengths),
            "planned_lengths_in_range": all(
                self.min_frames <= length <= self.max_frames for length in self.planned_lengths
            ),
            "refresh_count": len(self.events),
            "completed_refresh_count": len(events),
            "refresh_status_counts": {
                status: sum(1 for e in self.events if e.get("refresh_status") == status)
                for status in REFRESH_STATUSES
            },
            "empty_segments": [
                s["segment_index"] for s in self.segments
                if s.get("camera_valid_frames") and s.get("camera_valid_sum", 0) == 0
            ],
            "segments": segments,
            "refreshes": [
                {
                    "refresh_index": e["refresh_index"],
                    "after_frame": e["after_frame"],
                    "next_frame": e["next_frame"],
                    "refresh_carla_frame": e["refresh_carla_frame"],
                    "next_carla_frame": e.get("next_carla_frame"),
                    "ego_at_refresh": e["ego_at_refresh"],
                    "ego_at_next_frame": e.get("ego_at_next_frame"),
                    "removed_vehicles": e["removed_vehicles"],
                    "spawned_vehicles": e["spawned_vehicles"],
                    "refresh_status": e.get("refresh_status"),
                    "requested_replacements": e.get("requested_replacements"),
                    "successful_replacements": e.get("successful_replacements"),
                    "retained_vehicles": e.get("retained_vehicles"),
                    "managed_before": e.get("managed_before"),
                    "managed_after": e.get("managed_after"),
                    "camera_valid_before": e.get("camera_valid_before"),
                    "camera_valid_after_estimated": e.get("camera_valid_after_estimated"),
                    "camera_valid_next_frame": e.get("camera_valid_next_frame"),
                    "fallback_used": e.get("fallback_used"),
                    "no_candidate_by_cause": e.get("no_candidate_by_cause"),
                    "actual_settle_ticks": e["settle"]["actual_settle_ticks"],
                    "completed": e["completed"],
                }
                for e in self.events
            ],
            "replay_hold_ticks": self.settle_ticks if self.replay_hold else 0,
            "replay_hold_frames": [e["next_frame"] for e in events] if self.replay_hold else [],
            "events_file": events_filename,
            "temporal_continuity": (
                "Saved frame ids are contiguous, but simulation time is NOT "
                "continuous across a segment boundary (settle ticks + a new "
                "vehicle set). Never pair frames from different segments as "
                "temporally consecutive samples."
            ),
        }

    def write_events(self, geometry_root, filename=REFRESH_EVENTS_FILENAME):
        events = []

        for event in self.events:
            event = {k: v for k, v in event.items() if not k.startswith("_")}
            events.append(event)

        path = os.path.join(geometry_root, filename)

        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "schema_version": REFRESH_SCHEMA_VERSION,
                "settle_ticks": self.settle_ticks,
                "record_stride_ticks": self.record_stride,
                "segments": [{k: v for k, v in s.items() if k != "closed"} for s in self.segments],
                "events": events,
            }, f, indent=2)

        return path


# ============================================================
# Replay
# ============================================================

def load_replay_holds(geometry_root, record_stride):
    """
    {saved frame id: hidden hold ticks} for the weather replay: the first
    frame of every segment after the first one. {} when the geometry has
    no refresh block (every pre-existing dataset) -> replay unchanged.
    """

    path = os.path.join(geometry_root, "sequence.json")

    if not os.path.isfile(path):
        return {}

    with open(path, "r", encoding="utf-8") as f:
        block = json.load(f).get(REFRESH_KEY)

    if not block or not block.get("refresh_enabled"):
        return {}

    ticks = int(block.get("replay_hold_ticks", 0))

    if ticks <= 0:
        return {}
    if ticks % int(record_stride) != 0:
        raise RuntimeError(
            f"{path}: detection_far_refresh.replay_hold_ticks={ticks} is not a "
            f"multiple of the record stride {record_stride}"
        )

    return {int(frame): ticks for frame in block.get("replay_hold_frames", []) if int(frame) > 0}
