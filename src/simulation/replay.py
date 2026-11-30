"""
replay.py

Deterministic weather replay of a canonical geometry sequence.

Purpose: canonical geometry and GT sensors are collected ONCE; weather replay
regenerates ONLY the stereo RGB pair (rgb_left / rgb_right) under the recorded
geometry. Replay is therefore not a full-sensor reproduction: depth,
semantic, optical flow, LiDAR, radar, labels, pose and calibration are never
recreated or saved here (the replay rig spawns RGB only), so equality of those
modalities between replay and canonical is not a goal.

The recorded world state (src/data/world_state.py) is the source of truth.
Replay never runs BasicAgent / RouteController / Traffic Manager / Gamma
spawning: every frame it

    reconcile actor lifecycle  (spawn newly present, destroy removed)
        -> set ego transform
        -> set every actor transform (+ vehicle lights / walker animation)
        -> apply recorded traffic-light states
        -> [caller ticks + captures sensors]
        -> verify_frame(): post-tick transforms == recorded transforms

Every per-frame mutation (transform, physics flag, walker control, vehicle
lights) is sent as ONE apply_batch_sync() so it is applied atomically with
the next tick. Do not go back to individual actor.set_transform() calls:
those RPCs were measured to occasionally take effect one tick late (the actor
then sits at the previous frame's pose for that tick -- see
scripts/tools/diagnose_replay_fidelity.py); batched commands showed 0 such
events in 30000 samples.

Physics is disabled for EVERY replay actor -- ego, vehicle-like actors and
pedestrians -- so nothing moves them between the transform being set and the
sensors capturing: replay is playback, not re-simulation. Walkers used to keep
physics on, and a walker recorded mid-fall (canonical spawn-settling) was then
pulled down again by gravity during the replay ticks (Town02 route_1,
logical_id 23/26: 0.147 / 0.245 m pure -z error). Measured on CARLA 0.9.15
(scratchpad walker_physics_probe.py): with physics off the walker skeletal
animation still plays from ApplyWalkerControl (standing renders pixel-identical
to physics on; walking keeps its per-frame pose changes) while the pose stays
exactly at the applied transform. The post-tick pose is still verified for
every actor rather than assumed.
"""

import json
import math
import os

import carla
import numpy as np

from src.data.projection import CameraProjector
from src.data.world_state import (
    ErrorAccumulator,
    pose_error,
    traffic_light_key,
    transform_to_dict,
)


DEFAULT_POSITION_TOLERANCE_M = 0.05
DEFAULT_ROTATION_TOLERANCE_DEG = 0.5

# Recorded z is the actor's own resting height; a few centimetres of lift
# avoids spawn-time collisions with the road before set_transform snaps the
# actor to its exact recorded pose.
SPAWN_Z_RETRY_OFFSETS_M = (0.0, 0.1, 0.3, 0.6, 1.0)

# Last resort when every SPAWN_Z_RETRY_OFFSETS_M attempt collides: the
# recorded footprint is occupied by another replay actor. Spawn-time
# collision is checked against the replay world AS IT IS BEFORE this frame's
# batch, i.e. every existing actor still at its PREVIOUS-frame pose (and the
# canonical recorded pose may itself overlap after a contact; canonical
# spawned at a lifted spawn point and physics moved it). The actor is then
# spawned straight above its recorded x/y, out of every footprint, and the
# same apply_frame() batch (physics off + ApplyTransform) puts it on its exact
# recorded pose before the tick, so no frame is ever rendered at the staging
# height; verify_frame() still checks the post-tick pose. Distinct heights
# keep two staged actors of one frame from colliding with each other.
SPAWN_STAGING_Z_OFFSETS_M = tuple(200.0 + 10.0 * i for i in range(10))

# Replay actors (and the ego) within this distance of a failed spawn pose are
# logged as possible blockers (diagnostics only).
SPAWN_BLOCKER_LOG_RADIUS_M = 10.0

WALKER_MIN_SPEED_MPS = 0.05

# Non-visible pedestrian exemption (detection mode only, see
# NonVisiblePedestrianFilter): the bbox is grown by this much on every side
# before the both-camera projection test, so a knocked-down walker's limbs
# reaching past its capsule bbox are still treated as possibly visible.
NON_VISIBLE_BBOX_MARGIN_M = 0.5
NON_VISIBLE_CAMERAS = ("rgb_left", "rgb_right")

# Label reject reasons that mean "no pixel of the left RGB image" (annotation
# projection, src/data/annotation.py): outside_fov = nothing projects into
# the image; too_truncated = the clipped 2D box has zero pixel width/height.
NON_VISIBLE_REJECT_REASONS = ("outside_fov", "too_truncated")

# Near plane (camera-frame depth, m) the box is clipped to before
# projecting; must stay above src.data.projection.Z_CV_EPS.
NON_VISIBLE_NEAR_PLANE_M = 0.01

# CARLA semantic tag of walkers (src/data/annotation.py SEMANTIC_TO_CATEGORY).
SEMANTIC_PEDESTRIAN_TAG = 12

# Edges of a box whose 8 corners are ordered like _inflated_vertices()
# (index = 4*x_bit + 2*y_bit + z_bit): corners differing in one bit.
_BOX_EDGES = tuple((i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1)

# Night replay vehicle lights (RGB illumination only; see
# WorldStateReplayer night_vehicle_lights). Canonical is recorded in daylight
# with every light off, so night replay adds Position + LowBeam to the ego and
# to every vehicle / motorcycle that drives during the canonical run (detection
# mode: to every vehicle / motorcycle, see detection_vehicle_logical_ids).
NIGHT_CONDITIONS = ("night_clear", "night_rain", "night_fog")

# actors.json categories (src/simulation/traffic.get_vehicle_category) that
# carry headlamps. "cyclist" (CARLA bicycles have no lamps) and "pedestrian"
# are never lit.
NIGHT_LIGHT_CATEGORIES = ("vehicle", "motorcyclist")

# Horizontal recorded speed above which an actor counts as moving traffic.
# The decision is latched over the WHOLE recorded lifetime (see
# moving_vehicle_logical_ids), so a car waiting at a red light keeps its
# lamps on; the threshold only has to reject settling / contact jitter of a
# vehicle that never actually drives, hence well above 0.1 m/s.
MOVING_VEHICLE_SPEED_THRESHOLD_MPS = 0.5


class ReplayError(RuntimeError):
    pass


def dict_to_transform(data):
    return carla.Transform(
        carla.Location(x=data["x"], y=data["y"], z=data["z"]),
        carla.Rotation(roll=data["roll"], pitch=data["pitch"], yaw=data["yaw"]),
    )


def weather_to_dict(weather):
    fields = (
        "cloudiness", "precipitation", "precipitation_deposits",
        "wind_intensity", "sun_azimuth_angle", "sun_altitude_angle",
        "fog_density", "fog_distance", "fog_falloff", "wetness",
        "scattering_intensity", "mie_scattering_scale",
        "rayleigh_scattering_scale", "dust_storm",
    )

    return {name: float(getattr(weather, name)) for name in fields if hasattr(weather, name)}


def is_night_condition(condition):
    return condition in NIGHT_CONDITIONS


def night_vehicle_light_state():
    return int(carla.VehicleLightState.Position | carla.VehicleLightState.LowBeam)


def has_night_headlamps(actor_info):
    """actors.json entry -> True for vehicle / motorcycle, never walker / bicycle."""

    return (
        actor_info.get("category") in NIGHT_LIGHT_CATEGORIES
        and actor_info.get("blueprint_id", "").startswith("vehicle.")
    )


def moving_vehicle_logical_ids(reader, threshold_mps=MOVING_VEHICLE_SPEED_THRESHOLD_MPS):
    """
    Logical ids of headlamp vehicles whose recorded horizontal speed exceeds
    threshold_mps in ANY canonical frame. Fixed for the whole replay, so a lit
    vehicle never switches off while queued, and a vehicle that never drives
    (static / parked) is never lit. Reads world_state only.
    """

    candidates = {
        logical_id for logical_id, info in reader.actors.items() if has_night_headlamps(info)
    }
    moving = set()

    for frame_id in range(len(reader)):
        if moving == candidates:
            break

        for key, record in reader.load_frame(frame_id)["actors"].items():
            logical_id = int(key)

            if logical_id not in candidates or logical_id in moving:
                continue

            velocity = record.get("velocity") or {}

            if math.hypot(velocity.get("x", 0.0), velocity.get("y", 0.0)) > threshold_mps:
                moving.add(logical_id)

    return frozenset(moving)


def detection_vehicle_logical_ids(reader):
    """
    Detection mode: logical ids of ALL headlamp vehicles. Detection actors
    are static by construction (physics off, never moved), so the
    moving_vehicle_logical_ids() filter would leave every one unlit.
    """

    return frozenset(
        logical_id for logical_id, info in reader.actors.items() if has_night_headlamps(info)
    )


def replay_vehicle_light_state(recorded_light_state, night_lit):
    """Recorded bits (brake / blinkers) are kept; night only adds lamps."""

    if night_lit:
        return int(recorded_light_state) | night_vehicle_light_state()

    return int(recorded_light_state)


def _pose_matrix(transform_dict):
    return np.asarray(dict_to_transform(transform_dict).get_matrix(), dtype=np.float64)


def clip_box_to_near_plane(points_cv, near_m=NON_VISIBLE_NEAR_PLANE_M):
    """
    Corners of (box corners in camera/cv frame, _inflated_vertices order)
    intersected with the half-space depth >= near_m: the in-front corners
    plus every box edge's crossing of the near plane. Their projections
    bound the box's whole image footprint (empty array: fully behind).
    """

    points_cv = np.asarray(points_cv, dtype=np.float64)
    in_front = points_cv[:, 2] >= near_m
    clipped = [point for point in points_cv[in_front]]

    for i, j in _BOX_EDGES:
        if in_front[i] != in_front[j]:
            t = (near_m - points_cv[i, 2]) / (points_cv[j, 2] - points_cv[i, 2])
            point = points_cv[i] + t * (points_cv[j] - points_cv[i])
            point[2] = near_m
            clipped.append(point)

    return np.asarray(clipped, dtype=np.float64).reshape(-1, 3)


def _inflated_vertices(vertices, margin_m):
    """Corners of the ego-frame axis-aligned box enclosing `vertices`, grown by margin_m."""

    vertices = np.asarray(vertices, dtype=np.float64)
    low = vertices.min(axis=0) - margin_m
    high = vertices.max(axis=0) + margin_m

    return np.array(
        [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])],
        dtype=np.float64,
    )


class NonVisiblePedestrianFilter:
    """
    Detection mode only: decides whether a pedestrian's out-of-tolerance
    replay pose may be tallied separately instead of failing replay.

    Town05 route_3 (detection) logical_id 319: ego brushed a crosswalk
    walker, which fell (canonical roll/pitch up to ~130 deg) while beside /
    behind the forward cameras; replay of that tumbling pose differed by up
    to 0.27 m in every weather, but the walker was never in the replayed
    RGB pair and its labels were outside_fov rejects.

    A sample is exempt only when ALL of these hold:
      * the actor is a walker;
      * that frame's labels/object_3d entry for the logical id is in
        rejected_objects with a no-pixel projection reason
        (NON_VISIBLE_REJECT_REASONS: outside_fov / too_truncated) and the id
        is not among the valid objects;
      * the label bbox, grown by NON_VISIBLE_BBOX_MARGIN_M, projects to no
        pixel of EITHER rgb_left or rgb_right (annotation only checks the
        left camera) -- both at its recorded pose and moved rigidly to the
        replay's measured pose. A box crossing a camera plane is clipped
        to the near plane and its in-front part is projected (Town15
        route_4 logical_id 360: a walker beside the ego's front wheel,
        behind the cameras, whose margin-grown box poked 0.2 m past the
        camera plane and used to count as "maybe visible").
    When that conservative box test still reaches into rgb_left, the
    canonical semantic frame (same pose / intrinsics as rgb_left, checked)
    is used as evidence: no pedestrian-tag pixel inside the box's image
    rectangle -> no walker pixel in rgb_left. Any pedestrian pixel there
    (this walker or another), a missing semantic frame or a semantic camera
    that is not co-located with rgb_left keeps "maybe visible". rgb_right
    has no semantic camera and is decided geometrically only.
    Anything else (missing label, other reject reason, valid object, any
    possible overlap) stays a strict failure.
    """

    def __init__(self, geometry_root, margin_m=NON_VISIBLE_BBOX_MARGIN_M):
        self.label_dir = os.path.join(geometry_root, "labels", "object_3d")
        self.margin_m = float(margin_m)

        with open(os.path.join(geometry_root, "calibration.json"), "r", encoding="utf-8") as f:
            calibration = json.load(f)

        self.projectors = [
            CameraProjector.from_calibration(calibration, name) for name in NON_VISIBLE_CAMERAS
        ]
        self._label_cache = {}

        # rgb_left semantic evidence (see class docstring): only when the
        # recorded semantic camera is co-located with rgb_left.
        self.semantic_dir = os.path.join(geometry_root, "semantic")
        cameras = calibration.get("cameras", {})
        self.semantic_matches_left = "semantic" in cameras and all(
            np.allclose(np.asarray(cameras["semantic"][key], dtype=np.float64),
                        np.asarray(cameras["rgb_left"][key], dtype=np.float64))
            for key in ("K", "T_camera_from_ego")
        ) and all(cameras["semantic"][key] == cameras["rgb_left"][key] for key in ("width", "height"))
        self._semantic_cache = {}

    def _rejected_outside_fov_entry(self, frame_id, logical_id):
        if frame_id not in self._label_cache:
            path = os.path.join(self.label_dir, f"{int(frame_id):06d}.json")

            try:
                with open(path, "r", encoding="utf-8") as f:
                    self._label_cache = {frame_id: json.load(f)}
            except (OSError, ValueError):
                self._label_cache = {frame_id: None}

        labels = self._label_cache[frame_id]

        if labels is None:
            return None

        if any(obj.get("logical_id") == logical_id for obj in labels.get("objects", [])):
            return None

        for obj in labels.get("rejected_objects", []):
            projection = obj.get("camera_projection") or {}

            if (
                obj.get("logical_id") == logical_id
                and projection.get("invalid_reason") in NON_VISIBLE_REJECT_REASONS
                and projection.get("camera_valid") is False
            ):
                return obj

        return None

    def _semantic_frame(self, frame_id):
        if frame_id not in self._semantic_cache:
            try:
                self._semantic_cache = {
                    frame_id: np.load(os.path.join(self.semantic_dir, f"{int(frame_id):06d}.npy")),
                }
            except (OSError, ValueError):
                self._semantic_cache = {frame_id: None}

        return self._semantic_cache[frame_id]

    def _semantic_rules_out_left(self, frame_id, uv, projector):
        """True only when the canonical semantic frame has no pedestrian pixel in the box's rgb_left rectangle."""

        if frame_id is None or not self.semantic_matches_left:
            return False

        semantic = self._semantic_frame(frame_id)

        if semantic is None or semantic.shape[:2] != (projector.height, projector.width):
            return False

        u0 = int(math.floor(max(uv[:, 0].min(), 0.0)))
        u1 = int(math.ceil(min(uv[:, 0].max(), projector.width)))
        v0 = int(math.floor(max(uv[:, 1].min(), 0.0)))
        v1 = int(math.ceil(min(uv[:, 1].max(), projector.height)))

        return not np.any(semantic[v0:v1, u0:u1] == SEMANTIC_PEDESTRIAN_TAG)

    def _may_be_visible(self, vertices_ego, frame_id=None):
        for camera_name, projector in zip(NON_VISIBLE_CAMERAS, self.projectors):
            points_cv = clip_box_to_near_plane(projector.ego_to_cv(vertices_ego))

            if len(points_cv) == 0:
                continue  # entirely behind this camera

            # Conservative: the image-space AABB of the clipped box's
            # projection is tested, never its exact silhouette.
            uv, _ = projector.project(points_cv)

            if (
                uv[:, 0].max() >= 0.0 and uv[:, 0].min() <= projector.width
                and uv[:, 1].max() >= 0.0 and uv[:, 1].min() <= projector.height
            ):
                if camera_name == "rgb_left" and self._semantic_rules_out_left(frame_id, uv, projector):
                    continue

                return True

        return False

    def is_exempt(self, frame_id, logical_id, recorded_ego, recorded_actor, live_actor):
        entry = self._rejected_outside_fov_entry(frame_id, logical_id)

        if entry is None:
            return False

        vertices = (entry.get("bbox_3d") or {}).get("vertices_ego_m")

        if vertices is None or np.asarray(vertices).shape != (8, 3):
            return False

        # Same box moved rigidly from the recorded to the replayed pose.
        world_from_ego = _pose_matrix(recorded_ego)
        delta = _pose_matrix(live_actor) @ np.linalg.inv(_pose_matrix(recorded_actor))
        homo = np.hstack([np.asarray(vertices, dtype=np.float64), np.ones((8, 1))])
        live_vertices = (np.linalg.inv(world_from_ego) @ delta @ world_from_ego @ homo.T).T[:, :3]

        return not (
            self._may_be_visible(_inflated_vertices(vertices, self.margin_m), frame_id)
            or self._may_be_visible(_inflated_vertices(live_vertices, self.margin_m), frame_id)
        )


class WorldStateReplayer:
    def __init__(
        self,
        world,
        client,
        reader,
        ego_blueprint_id,
        position_tolerance_m=DEFAULT_POSITION_TOLERANCE_M,
        rotation_tolerance_deg=DEFAULT_ROTATION_TOLERANCE_DEG,
        non_visible_pedestrian_filter=None,
        night_vehicle_lights=False,
        detection_mode=False,
    ):
        self.world = world
        self.client = client
        self.reader = reader
        self.ego_blueprint_id = ego_blueprint_id
        self.position_tolerance_m = float(position_tolerance_m)
        self.rotation_tolerance_deg = float(rotation_tolerance_deg)
        # Detection mode only (NonVisiblePedestrianFilter); None = every
        # out-of-tolerance sample fails replay.
        self.non_visible_pedestrian_filter = non_visible_pedestrian_filter
        # night_* conditions: Position + LowBeam on the ego and on every
        # moving_vehicle_logical_ids() actor (resolved in start()). Lights
        # only -- no pose / physics / lifecycle effect. False = day, the
        # recorded light_state is replayed unchanged.
        self.night_vehicle_lights = bool(night_vehicle_lights)
        # Detection-mode geometry: night lights go on every headlamp vehicle
        # (detection_vehicle_logical_ids), not only the moving ones.
        self.detection_mode = bool(detection_mode)
        self.night_lit_logical_ids = frozenset()

        self.blueprint_library = world.get_blueprint_library()

        self.ego = None
        self.actors = {}  # logical_id -> replay carla actor

        self._light_actors = {}
        self._applied_light_states = {}
        self._applied_vehicle_lights = {}
        self._ego_physics_off_sent = False
        self._ego_night_lights_sent = False

        self.ego_errors = ErrorAccumulator()
        self.vehicle_errors = ErrorAccumulator()
        self.pedestrian_errors = ErrorAccumulator()

        self.worst_errors = []  # (position_m, rotation_deg, frame_id, logical_id, blueprint)
        self.non_visible_pedestrian_errors = ErrorAccumulator()
        self.non_visible_pedestrian_samples = []  # same tuple layout as worst_errors
        self.frames_verified = 0
        self.id_mismatch_frames = 0
        self.actors_missing_in_world = 0
        self.frames_with_unmatched_traffic_lights = 0
        self.total_actor_spawns = 0
        self.total_actor_destroys = 0
        self.total_staged_actor_spawns = 0  # SPAWN_STAGING_Z_OFFSETS_M fallback

    # ------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------

    def start(self, first_frame_state):
        """Spawn the ego and index / freeze traffic lights."""

        self.world.freeze_all_traffic_lights(True)

        for actor in self.world.get_actors().filter("traffic.traffic_light*"):
            self._light_actors[traffic_light_key(actor.get_transform().location)] = actor

        blueprint = self.blueprint_library.find(self.ego_blueprint_id)

        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute("role_name", "hero")

        self.ego = self._spawn(blueprint, first_frame_state["ego"]["transform"])

        if self.ego is None:
            raise ReplayError("Failed to spawn replay ego at its recorded frame-0 pose.")

        # Pose and physics flag are (re)applied atomically by the first
        # apply_frame() batch.
        self.ego.set_simulate_physics(False)

        if self.night_vehicle_lights:
            if self.detection_mode:
                self.night_lit_logical_ids = detection_vehicle_logical_ids(self.reader)
            else:
                self.night_lit_logical_ids = moving_vehicle_logical_ids(self.reader)
            print(
                f"[Replay] night vehicle lights: ego + "
                f"{len(self.night_lit_logical_ids)} "
                f"{'detection' if self.detection_mode else 'moving'} vehicle(s) "
                f"Position|LowBeam"
            )

    def _spawn(self, blueprint, transform_dict, z_offsets=SPAWN_Z_RETRY_OFFSETS_M):
        for z_offset in z_offsets:
            transform = dict_to_transform(transform_dict)
            transform.location.z += z_offset

            actor = self.world.try_spawn_actor(blueprint, transform)

            if actor is not None:
                return actor

        return None

    def _spawn_replay_actor(self, logical_id, transform_dict, frame_state=None):
        info = self.reader.actors[logical_id]
        blueprint = self.blueprint_library.find(info["blueprint_id"])

        for name, value in info.get("attributes", {}).items():
            if blueprint.has_attribute(name):
                blueprint.set_attribute(name, value)

        if blueprint.has_attribute("is_invincible"):
            blueprint.set_attribute("is_invincible", "false")

        actor = self._spawn(blueprint, transform_dict)

        if actor is None:
            # See SPAWN_STAGING_Z_OFFSETS_M. The caller's batch moves the
            # actor onto transform_dict before the next tick.
            frame_id = None if frame_state is None else frame_state.get("frame_id")
            print(
                f"[Replay] frame={frame_id} logical_id={logical_id} "
                f"({info['blueprint_id']}) recorded pose occupied; nearby: "
                f"{self._spawn_blockers(logical_id, transform_dict, frame_state)}"
            )
            actor = self._spawn(blueprint, transform_dict, SPAWN_STAGING_Z_OFFSETS_M)

            if actor is not None:
                self.total_staged_actor_spawns += 1
                print(
                    f"[Replay] frame={frame_id} logical_id={logical_id} spawned "
                    f"above its recorded pose; set to the recorded pose in this "
                    f"frame's batch"
                )

        if actor is None:
            raise ReplayError(
                f"Failed to spawn replay actor logical_id={logical_id} "
                f"({info['blueprint_id']}) at its recorded pose."
            )

        self.total_actor_spawns += 1

        return actor

    def _spawn_blockers(self, logical_id, transform_dict, frame_state):
        """
        Diagnostics only: replay actors / ego near a failed spawn pose, with
        their live distance (= previous-frame pose, the world the spawn was
        checked against) and their distance at THIS frame's recorded pose.
        live close but recorded_now far -> blocked by a stale previous-frame
        pose; both close -> the recorded poses themselves overlap.
        """

        target = dict_to_transform(transform_dict).location
        recorded = {} if frame_state is None else frame_state.get("actors", {})
        found = []
        candidates = list(self.actors.items())

        if self.ego is not None:
            candidates.append(("ego", self.ego))

        for other_id, actor in candidates:
            try:
                live = actor.get_transform().location.distance(target)
            except RuntimeError:
                continue

            if other_id == "ego":
                record = None if frame_state is None else frame_state.get("ego")
            else:
                record = recorded.get(str(other_id))

            now = (
                None if record is None
                else dict_to_transform(record["transform"]).location.distance(target)
            )

            if live <= SPAWN_BLOCKER_LOG_RADIUS_M or (now is not None and now <= SPAWN_BLOCKER_LOG_RADIUS_M):
                found.append(
                    f"{other_id}:"
                    f"{'ego' if other_id == 'ego' else self.reader.actors[other_id]['blueprint_id']}"
                    f" live={live:.2f}m recorded_now="
                    f"{'n/a' if now is None else f'{now:.2f}m'}"
                )

        return found or "none within 10 m"

    # ------------------------------------------------------------
    # Per-frame application (call BEFORE world.tick())
    # ------------------------------------------------------------

    def apply_frame(self, frame_state):
        recorded = frame_state["actors"]
        recorded_ids = {int(key) for key in recorded}
        commands = []

        for logical_id in [lid for lid in self.actors if lid not in recorded_ids]:
            self._destroy_actor(logical_id)

        for logical_id in sorted(recorded_ids - set(self.actors)):
            actor = self._spawn_replay_actor(
                logical_id, recorded[str(logical_id)]["transform"], frame_state,
            )
            self.actors[logical_id] = actor

            # Walkers too: a recorded airborne walker must not fall away from
            # its recorded pose before capture (see module docstring).
            commands.append(carla.command.SetSimulatePhysics(actor.id, False))

        if not self._ego_physics_off_sent:
            commands.append(carla.command.SetSimulatePhysics(self.ego.id, False))
            self._ego_physics_off_sent = True

        if self.night_vehicle_lights and not self._ego_night_lights_sent:
            commands.append(carla.command.SetVehicleLightState(
                self.ego.id, carla.VehicleLightState(night_vehicle_light_state()),
            ))
            self._ego_night_lights_sent = True

        commands.append(
            carla.command.ApplyTransform(self.ego.id, dict_to_transform(frame_state["ego"]["transform"]))
        )

        for logical_id, actor in self.actors.items():
            record = recorded[str(logical_id)]

            if self._is_walker(logical_id):
                commands.append(carla.command.ApplyWalkerControl(actor.id, self._walker_control(record)))
            elif "light_state" in record or logical_id in self.night_lit_logical_ids:
                commands.extend(self._vehicle_light_commands(
                    logical_id, actor,
                    replay_vehicle_light_state(
                        record.get("light_state", 0),
                        logical_id in self.night_lit_logical_ids,
                    ),
                ))

            commands.append(carla.command.ApplyTransform(actor.id, dict_to_transform(record["transform"])))

        self._apply_batch(commands)

        # carla.command has no traffic-light state command, so lights go
        # through individual RPCs (state changes are rare; worst case a light
        # colour is one tick late -- it is not scene geometry).
        self._apply_traffic_lights(frame_state.get("traffic_lights", {}))

    def _is_walker(self, logical_id):
        return self.reader.actors[logical_id]["blueprint_id"].startswith("walker.")

    def _apply_batch(self, commands):
        for response in self.client.apply_batch_sync(commands, False):
            if response.error:
                raise ReplayError(f"CARLA command failed during replay: {response.error}")

    def _walker_control(self, record):
        velocity = record["velocity"]
        speed = math.hypot(velocity["x"], velocity["y"])

        if speed > WALKER_MIN_SPEED_MPS:
            direction = carla.Vector3D(velocity["x"] / speed, velocity["y"] / speed, 0.0)
        else:
            direction = carla.Vector3D(1.0, 0.0, 0.0)
            speed = 0.0

        return carla.WalkerControl(direction=direction, speed=speed)

    def _vehicle_light_commands(self, logical_id, actor, light_state):
        if self._applied_vehicle_lights.get(logical_id) == light_state:
            return []

        self._applied_vehicle_lights[logical_id] = light_state

        return [carla.command.SetVehicleLightState(actor.id, carla.VehicleLightState(light_state))]

    def _apply_traffic_lights(self, states):
        unmatched = False

        for key, state_name in states.items():
            light = self._light_actors.get(key)

            if light is None:
                unmatched = True
                continue

            if self._applied_light_states.get(key) != state_name:
                light.set_state(getattr(carla.TrafficLightState, state_name))
                self._applied_light_states[key] = state_name

        if unmatched:
            self.frames_with_unmatched_traffic_lights += 1

    def _destroy_actor(self, logical_id):
        actor = self.actors.pop(logical_id)
        self._applied_vehicle_lights.pop(logical_id, None)

        try:
            if actor.is_alive:
                actor.destroy()
        except RuntimeError:
            pass

        self.total_actor_destroys += 1

    # ------------------------------------------------------------
    # Verification (call AFTER world.tick())
    # ------------------------------------------------------------

    def verify_frame(self, frame_state):
        snapshot = self.world.get_snapshot()
        recorded = frame_state["actors"]

        if set(self.actors) != {int(key) for key in recorded}:
            self.id_mismatch_frames += 1

        ego_snapshot = snapshot.find(self.ego.id)

        if ego_snapshot is None:
            raise ReplayError("Replay ego missing from world snapshot.")

        ego_position, ego_rotation = pose_error(
            frame_state["ego"]["transform"], transform_to_dict(ego_snapshot.get_transform()),
        )
        self.ego_errors.add(ego_position, ego_rotation)

        for logical_id, actor in self.actors.items():
            actor_snapshot = snapshot.find(actor.id)

            if actor_snapshot is None:
                self.actors_missing_in_world += 1
                continue

            position, rotation = pose_error(
                recorded[str(logical_id)]["transform"],
                transform_to_dict(actor_snapshot.get_transform()),
            )

            is_walker = self._is_walker(logical_id)
            sample = (
                position, rotation, frame_state["frame_id"], logical_id,
                self.reader.actors[logical_id]["blueprint_id"],
            )

            if position > self.position_tolerance_m or rotation > self.rotation_tolerance_deg:
                if (
                    is_walker
                    and self.non_visible_pedestrian_filter is not None
                    and self.non_visible_pedestrian_filter.is_exempt(
                        frame_state["frame_id"], logical_id,
                        frame_state["ego"]["transform"],
                        recorded[str(logical_id)]["transform"],
                        transform_to_dict(actor_snapshot.get_transform()),
                    )
                ):
                    # Out of both RGB views and an outside_fov reject: tallied
                    # apart, never mixed into the strict pedestrian group.
                    self.non_visible_pedestrian_errors.add(position, rotation)
                    self.non_visible_pedestrian_samples.append(sample)
                    continue

                self.worst_errors.append(sample)

            if is_walker:
                self.pedestrian_errors.add(position, rotation)
            else:
                self.vehicle_errors.add(position, rotation)

        self.frames_verified += 1

    def summary(self):
        tolerance_position = self.position_tolerance_m
        tolerance_rotation = self.rotation_tolerance_deg

        groups = {
            "ego": self.ego_errors,
            "vehicle_like_actors": self.vehicle_errors,
            "pedestrians": self.pedestrian_errors,
        }

        result = {
            "frames_verified": self.frames_verified,
            "position_tolerance_m": tolerance_position,
            "rotation_tolerance_deg": tolerance_rotation,
            "actor_id_set_mismatch_frames": self.id_mismatch_frames,
            "actors_missing_in_world": self.actors_missing_in_world,
            "frames_with_unmatched_traffic_lights": self.frames_with_unmatched_traffic_lights,
            "total_actor_spawns": self.total_actor_spawns,
            "total_actor_destroys": self.total_actor_destroys,
            "total_staged_actor_spawns": self.total_staged_actor_spawns,
        }

        passed = (
            self.frames_verified > 0
            and self.id_mismatch_frames == 0
            and self.actors_missing_in_world == 0
        )

        for name, accumulator in groups.items():
            stats = accumulator.summary()
            group_passed = (
                stats["position_max_m"] <= tolerance_position
                and stats["rotation_max_deg"] <= tolerance_rotation
            )
            stats["passed"] = group_passed
            result[name] = stats
            passed = passed and group_passed

        result["passed"] = passed
        result["non_visible_pedestrian_exemption_enabled"] = self.non_visible_pedestrian_filter is not None
        ignored = self.non_visible_pedestrian_errors.summary()
        ignored["logical_ids"] = sorted({sample[3] for sample in self.non_visible_pedestrian_samples})
        ignored["worst"] = [
            {"position_m": p, "rotation_deg": r, "frame_id": f, "logical_id": l, "blueprint": b}
            for p, r, f, l, b in sorted(self.non_visible_pedestrian_samples, reverse=True)[:10]
        ]
        result["ignored_non_visible_pedestrian_mismatches"] = ignored
        result["out_of_tolerance_samples"] = len(self.worst_errors)
        result["worst_out_of_tolerance"] = [
            {"position_m": p, "rotation_deg": r, "frame_id": f, "logical_id": l, "blueprint": b}
            for p, r, f, l, b in sorted(self.worst_errors, reverse=True)[:10]
        ]

        return result

    # ------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------

    def destroy_all(self):
        for logical_id in list(self.actors):
            try:
                self._destroy_actor(logical_id)
            except Exception:
                pass

        if self.ego is not None:
            try:
                if self.ego.is_alive:
                    self.ego.destroy()
            except RuntimeError:
                pass

            self.ego = None

        try:
            self.world.freeze_all_traffic_lights(False)
        except RuntimeError:
            pass
