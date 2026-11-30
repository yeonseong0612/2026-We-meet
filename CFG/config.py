from pathlib import Path

from easydict import EasyDict

cfg = EasyDict()

cfg.CARLA = EasyDict()
cfg.CARLA.HOST = "localhost"
cfg.CARLA.PORT = 2000
cfg.CARLA.TIMEOUT = 60.0

cfg.TRAFFIC_MANAGER = EasyDict()
cfg.TRAFFIC_MANAGER.PORT = 8000

cfg.SIMULATION = EasyDict()
cfg.SIMULATION.FPS = 20
cfg.SIMULATION.FIXED_DELTA_SECONDS = 1.0 / cfg.SIMULATION.FPS

#################################################################
### Dataset recording rate (10 Hz-recording task)
###
### World / physics / controller / Traffic Manager / Gamma all stay on
### cfg.SIMULATION's 20 Hz clock above -- untouched by this section. Only
### the final saved dataset SAMPLE rate is lower: every RECORD_STRIDE_TICKS
### -th world tick is written to disk (RGB/depth/semantic/flow/LiDAR/radar/
### annotation/world_state/pose), the ticks in between still run controller/
### traffic/physics but are never collected or saved. See
### src/simulation/timing.py is_record_tick() / scripts/collect_dataset.py.
#################################################################
cfg.RECORDING = EasyDict()
cfg.RECORDING.FPS = 10
cfg.RECORDING.SAMPLE_INTERVAL_SECONDS = 1.0 / cfg.RECORDING.FPS

# = SAMPLE_INTERVAL_SECONDS / FIXED_DELTA_SECONDS (0.1 / 0.05 = 2). Must be
# an exact integer -- RECORDING.FPS is required to evenly divide
# SIMULATION.FPS; see the assertion in src/simulation/timing.py.
cfg.RECORDING.STRIDE_TICKS = round(
    cfg.RECORDING.SAMPLE_INTERVAL_SECONDS / cfg.SIMULATION.FIXED_DELTA_SECONDS
)

cfg.PROJECT = EasyDict()
cfg.PROJECT.ROOT = str(Path(__file__).resolve().parents[1])

cfg.MAP = EasyDict()
cfg.MAP.NAME = "Town01"
cfg.MAP.LIST = ["Town01", "Town02", "Town03", "Town04", "Town05", "Town07", "Town10", "Town12", "Town15"]

cfg.RANDOM = EasyDict()
cfg.RANDOM.SEED = 42


cfg.SENSOR = EasyDict()

#################################################################
### Camera
#################################################################

cfg.SENSOR.CAMERA = EasyDict()
# cfg.SENSOR.CAMERA.WIDTH = 640
# cfg.SENSOR.CAMERA.HEIGHT = 375
cfg.SENSOR.CAMERA.WIDTH = 1024
cfg.SENSOR.CAMERA.HEIGHT = 768
cfg.SENSOR.CAMERA.FOV = 60.0
cfg.SENSOR.CAMERA.FPS = 20

cfg.SENSOR.CAMERA.X = 2.0
cfg.SENSOR.CAMERA.Z = 1.10

cfg.SENSOR.CAMERA.ROLL = 0.0
cfg.SENSOR.CAMERA.PITCH = 0.0
cfg.SENSOR.CAMERA.YAW = 0.0

cfg.SENSOR.STEREO = EasyDict()
cfg.SENSOR.STEREO.BASELINE = 0.24
cfg.SENSOR.STEREO.LEFT_Y = -cfg.SENSOR.STEREO.BASELINE / 2.0
cfg.SENSOR.STEREO.RIGHT_Y = cfg.SENSOR.STEREO.BASELINE / 2.0

#############################a####################################
###  LiDAR
#################################################################
cfg.SENSOR.LIDAR = EasyDict()

# 64-channel task (docs/lidar_64ch_implementation.md): was 16. Each saved
# point's CARLA-native channel id (0 = upper_fov beam, CHANNELS-1 =
# lower_fov beam) is written row-aligned to geometry/lidar_channel/ as uint8,
# so CHANNELS must stay <= 256.
cfg.SENSOR.LIDAR.CHANNELS = 64

cfg.SENSOR.LIDAR.RANGE = 130.0

# CARLA casts round(PPS * dt / CHANNELS) rays per channel per capture, where
# dt is the world tick (FIXED_DELTA_SECONDS = 0.05 s), not sensor_tick, and
# sweeps rotation_frequency * HORIZONTAL_FOV * dt degrees per capture.
#
# rotation_frequency = SIMULATION.FPS (20) -> 20 * 180 * 0.05 = 180 deg, i.e.
# every 10 Hz capture (sensor_tick = RECORDING.SAMPLE_INTERVAL_SECONDS) covers
# the full front HORIZONTAL_FOV. Do not lower it to RECORDING.FPS (10): each
# capture would then cover only 90 deg and alternate left/right sectors
# between frames (see scripts/tools/check_lidar_azimuth.py).
#
# POINTS_PER_SECOND scales with CHANNELS (16 ch / 200k -> 64 ch / 800k) so
# the horizontal density stays 800000 * 0.05 / 64 = 625 rays per channel per
# capture = 180 / 625 = 0.288 deg, same as the old 16-channel config; only
# the vertical spacing changes (2.0 deg -> 30 / 63 = 0.476 deg).
cfg.SENSOR.LIDAR.POINTS_PER_SECOND = 800000
cfg.SENSOR.LIDAR.ROTATION_FREQUENCY = float(cfg.SIMULATION.FPS)

# Explicitly pinned to the CARLA 0.9.15 sensor.lidar.ray_cast blueprint
# defaults (previously left implicit) so the stochastic dropoff / intensity
# characteristics stay exactly what the 16-channel datasets had.
cfg.SENSOR.LIDAR.ATMOSPHERE_ATTENUATION_RATE = 0.004
cfg.SENSOR.LIDAR.DROPOFF_GENERAL_RATE = 0.45
cfg.SENSOR.LIDAR.DROPOFF_INTENSITY_LIMIT = 0.8
cfg.SENSOR.LIDAR.DROPOFF_ZERO_INTENSITY = 0.4
cfg.SENSOR.LIDAR.NOISE_STDDEV = 0.0

cfg.SENSOR.LIDAR.HORIZONTAL_FOV = 180.0

cfg.SENSOR.LIDAR.UPPER_FOV = 15.0
cfg.SENSOR.LIDAR.LOWER_FOV = -15.0

cfg.SENSOR.LIDAR.ROI_FRONT_MIN = 0.0
cfg.SENSOR.LIDAR.ROI_FRONT_MAX = 120.0
cfg.SENSOR.LIDAR.ROI_SIDE = 40.0

cfg.SENSOR.LIDAR.X = 2.0
cfg.SENSOR.LIDAR.Y = 0.35
cfg.SENSOR.LIDAR.Z = 1.10

cfg.SENSOR.LIDAR.ROLL = 0.0
cfg.SENSOR.LIDAR.PITCH = 0.0
cfg.SENSOR.LIDAR.YAW = 0.0

#################################################################
### Radar
#################################################################

cfg.SENSOR.RADAR = EasyDict()
cfg.SENSOR.RADAR.HORIZONTAL_FOV = 60.0
cfg.SENSOR.RADAR.VERTICAL_FOV = 20.0
cfg.SENSOR.RADAR.RANGE =120.0

cfg.SENSOR.RADAR.POINTS_PER_SECOND = 100000

cfg.SENSOR.RADAR.X = 2.3
cfg.SENSOR.RADAR.Y = 0.0
cfg.SENSOR.RADAR.Z = 0.7

cfg.SENSOR.RADAR.ROLL = 0.0
cfg.SENSOR.RADAR.PITCH = 0.0
cfg.SENSOR.RADAR.YAW = 0.0

cfg.SENSOR.RADAR.FPS = 20

cfg.SENSOR.RADAR_FRONT_LEFT = EasyDict()
cfg.SENSOR.RADAR_FRONT_LEFT.HORIZONTAL_FOV = 90.0
cfg.SENSOR.RADAR_FRONT_LEFT.VERTICAL_FOV = 20.0
cfg.SENSOR.RADAR_FRONT_LEFT.RANGE = 60.0
cfg.SENSOR.RADAR_FRONT_LEFT.POINTS_PER_SECOND = 60000

cfg.SENSOR.RADAR_FRONT_LEFT.X = 2.0
cfg.SENSOR.RADAR_FRONT_LEFT.Y = -0.9
cfg.SENSOR.RADAR_FRONT_LEFT.Z = 0.5

cfg.SENSOR.RADAR_FRONT_LEFT.ROLL = 0.0
cfg.SENSOR.RADAR_FRONT_LEFT.PITCH = 0.0
cfg.SENSOR.RADAR_FRONT_LEFT.YAW = -45.0

cfg.SENSOR.RADAR_FRONT_LEFT.FPS = 20

cfg.SENSOR.RADAR_FRONT_RIGHT = EasyDict()
cfg.SENSOR.RADAR_FRONT_RIGHT.HORIZONTAL_FOV = 90.0
cfg.SENSOR.RADAR_FRONT_RIGHT.VERTICAL_FOV = 20.0
cfg.SENSOR.RADAR_FRONT_RIGHT.RANGE = 60.0
cfg.SENSOR.RADAR_FRONT_RIGHT.POINTS_PER_SECOND = 60000

cfg.SENSOR.RADAR_FRONT_RIGHT.X = 2.0
cfg.SENSOR.RADAR_FRONT_RIGHT.Y = 0.9
cfg.SENSOR.RADAR_FRONT_RIGHT.Z = 0.5

cfg.SENSOR.RADAR_FRONT_RIGHT.ROLL = 0.0
cfg.SENSOR.RADAR_FRONT_RIGHT.PITCH = 0.0
cfg.SENSOR.RADAR_FRONT_RIGHT.YAW = 45.0

cfg.SENSOR.RADAR_FRONT_RIGHT.FPS = 20



#################################################################
### Traffic
#################################################################

cfg.TRAFFIC = EasyDict()
cfg.TRAFFIC.NUM_VEHICLES = 40
cfg.TRAFFIC.NUM_CYCLISTS = 4
cfg.TRAFFIC.NUM_MOTORCYCLISTS = 4

cfg.TRAFFIC.SEED = 42
cfg.TRAFFIC.MIN_DISTANCE_TO_EGO = 15.0

cfg.TRAFFIC.SPEED_DIFFERENCE = 0.0
cfg.TRAFFIC.AUTO_LANE_CHANGE = True

cfg.TRAFFIC.IGNORE_LIGHTS_PERCENTAGE = 0.0
cfg.TRAFFIC.IGNORE_SIGNS_PERCENTAGE = 0.0
cfg.TRAFFIC.IGNORE_VEHICLES_PERCENTAGE = 0.0
cfg.TRAFFIC.IGNORE_WALKERS_PERCENTAGE = 0.0

# Canonical-geometry driving policy: vehicles do not use the traffic-light
# signal state for driving decisions. Traffic-light actors, meshes and state
# cycling are untouched; vehicle/walker avoidance and stop signs are
# unaffected. Only consulted while generating canonical geometry -- weather
# replay never runs Traffic Manager / BasicAgent.
#   NPC: True -> traffic_manager.ignore_lights_percentage(actor, 100.0)
#        (False falls back to IGNORE_LIGHTS_PERCENTAGE above)
#   Ego: True -> RouteController(traffic_light_policy="ignore")
#        -> BasicAgent.ignore_traffic_lights(active=True)
cfg.TRAFFIC.NPC_IGNORE_TRAFFIC_LIGHTS = True
cfg.TRAFFIC.EGO_IGNORE_TRAFFIC_LIGHTS = True

#################################################################
### Pedestrian
#################################################################

cfg.PEDESTRIAN = EasyDict()
cfg.PEDESTRIAN.NUM_WALKERS = 80
cfg.PEDESTRIAN.SEED = 42
cfg.PEDESTRIAN.RUN_PERCENTAGE = 0.0
cfg.PEDESTRIAN.CROSS_PERCENTAGE = 0.1

#################################################################
### Spawn Policy (Phase 1 -- route-relative Gamma initial placement)
#################################################################

cfg.SPAWN = EasyDict()

cfg.SPAWN.SEED = 42

cfg.SPAWN.GAMMA_SHAPE = 2.0
cfg.SPAWN.GAMMA_SCALE = 15.0

cfg.SPAWN.MIN_DISTANCE = 10.0
cfg.SPAWN.MAX_DISTANCE = 100.0

cfg.SPAWN.N_VEHICLES = 8
cfg.SPAWN.N_MOTORCYCLES = 4
cfg.SPAWN.N_BICYCLES = 2
cfg.SPAWN.N_PEDESTRIANS = 8

cfg.SPAWN.MIN_EGO_SPACING = 10.0

cfg.SPAWN.MIN_VEHICLE_SPACING = 12.0
cfg.SPAWN.MIN_CROSS_LANE_SPACING = 3.0

# Same-lane, in-front-of-ego candidates closer than this (route-relative
# longitudinal distance, not Euclidean) are rejected at spawn time only --
# see src.simulation.spawn_policy.same_lane_front_gap_ok(), shared by
# initial placement (GammaSpawnPolicy) and canonical runtime buffer
# replenishment (CanonicalBackgroundTraffic). Adjacent/opposite lanes and
# actors behind ego are unaffected. Does not despawn/teleport actors that
# later approach ego naturally while driving.
# Raised 25.0 -> 80.0 (traffic-generation final tuning task) to further
# reduce how often a single same-lane lead vehicle dominates the camera
# view; the rule/paths are unchanged, only this threshold moved.
cfg.SPAWN.MIN_SAME_LANE_FRONT_GAP_M = 60.0

# Ticks to advance the simulation (world.tick(), no controls/recording)
# after ego + initial traffic + traffic-manager configuration are all in
# place, but before frame_id=0 is recorded -- lets background traffic
# leave its just-spawned at-rest state before the dataset starts, without
# moving ego or writing any warm-up frame to disk. See
# scripts/collect_dataset.py generate_canonical_geometry(). At
# cfg.SIMULATION.FIXED_DELTA_SECONDS (1/20 s), 20 ticks = 1 simulation
# second.
cfg.SPAWN.PRE_RECORD_WARMUP_TICKS = 20

cfg.SPAWN.MIN_PEDESTRIAN_SPACING = 2.5

cfg.SPAWN.MAX_ATTEMPTS = 20

#################################################################
### Spawn Policy Phase 2 -- dynamic density maintenance
#################################################################

cfg.SPAWN.BIN_SIZE = 10.0

cfg.SPAWN.UPDATE_INTERVAL_FRAMES = 20
cfg.SPAWN.MAX_NEW_ACTORS_PER_UPDATE = 3

cfg.SPAWN.DESPAWN_BEHIND_DISTANCE = 40.0
cfg.SPAWN.FORWARD_CLEANUP_DISTANCE = 150.0

#################################################################
### Spawn Policy Phase 2.5 -- dynamic spawn stability fixes
#################################################################

cfg.SPAWN.MAX_PROJECTION_FAILURE_UPDATES = 10


cfg.SPAWN.MAX_ROUTE_PROJECTION_DISTANCE = 20.0


cfg.SPAWN.MIN_SAME_LANE_EGO_SPAWN_DISTANCE = 30.0

#################################################################
### Canonical Background Traffic Policy
### (src/simulation/canonical_traffic.py -- replaces Phase 2/2.5's
### per-bin Gamma-deficit replenishment as the production default;
### DynamicSpawnManager above is kept unmodified/unused, not deleted)
#################################################################

# Visible/training ROI reuses cfg.SENSOR.LIDAR.ROI_FRONT_MAX (0-120m) --
# not duplicated here. New actors are never spawned inside it; they only
# ever enter it by natural forward motion after being placed in the
# buffer zone ahead (120m < relative_s <= CANONICAL_BUFFER_MAX).
# Despawn-behind reuses cfg.SPAWN.DESPAWN_BEHIND_DISTANCE (40m).
cfg.SPAWN.CANONICAL_BUFFER_MAX = 150.0

# Each background vehicle gets one fixed +/- this percent TM
# vehicle_percentage_speed_difference, drawn once at spawn time from the
# seeded RNG (deterministic, not TM's own randomization) -- enough that a
# stream of vehicles isn't perfectly lockstep, without introducing
# cut-in/lane-change interactions (auto_lane_change is forced OFF).
cfg.SPAWN.CANONICAL_SPEED_JITTER_PCT = 10.0

# Bus is excluded from spawn eligibility entirely (task: "Remove Bus
# Completely from Canonical Dataset Traffic") -- see is_bus_blueprint in
# src/simulation/traffic.py, applied in both GammaSpawnPolicy.__init__
# (src/simulation/spawn_policy.py) and CanonicalBackgroundTraffic.
# __init__ (src/simulation/canonical_traffic.py). No config parameter
# needed for a hard exclusion; a prior frequency-management version of
# this policy (BUS_SUBTYPE_WEIGHT/MAX_MANAGED_BUSES/MAX_VISIBLE_BUSES/
# BUS_SAME_LANE_MIN_DISTANCE) was tried and removed after live
# validation showed an unweighted Phase-1 bus could still dominate the
# scene -- see outputs/bus_policy_live_validation/ for that record.

#################################################################
### Frame-Level Gamma Object Count Policy
### (src/simulation/canonical_traffic.py FrameObjectGammaSchedule --
### THIS is the production density target: Gamma is applied to
### N_objects(frame), NOT to object distance. cfg.SPAWN.GAMMA_SHAPE/
### GAMMA_SCALE/MIN_DISTANCE/MAX_DISTANCE above stay distance-domain and
### are kept only for Phase 1's lane/waypoint sampling + backward
### compatibility -- they are no longer the density-shaping target in
### canonical production mode.)
#################################################################

# target ~ round(Gamma(shape, scale)), clipped to
# [FRAME_OBJECT_MIN, FRAME_OBJECT_MAX]. mode = (shape-1)*scale = 8,
# mean = shape*scale = 9 -- tune against the actual histogram in
# outputs/frame_object_gamma_validation/, not hard-coded.
#
# Recalibration ("Recalibrate Gamma Target to Camera-Valid Object
# Count" task): the prior shape=5.0/scale=2.0/min=2/max=18 (mode=8,
# mean=10) was calibrated BEFORE the Gamma controller's actual_count
# input switched to the camera-valid annotation count (see
# src/data/annotation.py AnnotationWriter._compute_camera_validity /
# get_annotation_candidate_count). Camera-valid filtering roughly halves
# the visible count vs. the old distance-only basis (~50% retention,
# see outputs/final_integration_validation/), so the OLD target (mean
# 12.03 once segment sampling is included) sat far above what the new,
# stricter count could ever reach -- observed live: mean_actual=5.45,
# within +/-2 only 12.8%, controller stuck in a near-permanent
# under-target/spawn-more state (population drifting upward, 11->30
# over 1500 frames, 0 prunes the entire run -- see CLAUDE.md task
# history / outputs/final_integration_validation/final_integration_
# summary.json for the full diagnosis). shape/scale/min/max are the
# ONLY things this recalibration changes -- FrameObjectGammaSchedule's
# sampling code, the spawn/prune controller, and the camera-valid
# filtering pipeline are all untouched.
cfg.SPAWN.FRAME_OBJECT_GAMMA_SHAPE = 6.0
cfg.SPAWN.FRAME_OBJECT_GAMMA_SCALE = 1.0

cfg.SPAWN.FRAME_OBJECT_MIN = 3
cfg.SPAWN.FRAME_OBJECT_MAX = 10

# A single Gamma-drawn target is held for a whole segment of consecutive
# frames (segment length itself uniform-random in this range), never
# resampled every frame -- resampling every frame makes the target
# whiplash frame-to-frame, which the spawn/despawn control loop can never
# actually track and just produces unnatural traffic churn.
#
# Controller-fix task: long-run validation (outputs/frame_object_gamma_
# longrun_3000/) measured actor lifetime ~15-16s against the old 2-5s
# (40-100 frame) segment duration -- a 4-5x time-scale mismatch that let
# managed population grow unboundedly across segments (11->33) and
# eventually hard-stalled ego around frame ~780. Raised to bring segment
# duration close to the measured actor lifetime instead.
cfg.SPAWN.FRAME_OBJECT_TARGET_INTERVAL_MIN = 240
cfg.SPAWN.FRAME_OBJECT_TARGET_INTERVAL_MAX = 400

# Gradual convergence: caps how many new buffer-zone actors
# CanonicalBackgroundTraffic may spawn in a single update() call to close
# a frame-object deficit (never spawns the whole deficit in one update).
cfg.SPAWN.FRAME_OBJECT_MAX_NEW_PER_UPDATE = 1

# Symmetric downward control (controller-fix task): caps how many
# not-yet-visible ("future entrant") buffer-zone actors
# CanonicalBackgroundTraffic may prune in a single update() call to close
# an over-target excess. Visible-ROI actors are never eligible -- see
# CanonicalBackgroundTraffic.update()'s pruning block.
cfg.SPAWN.FRAME_OBJECT_MAX_PRUNE_PER_UPDATE = 2

#################################################################
### Object Detection Dataset Collection Mode
### (--background-policy detection; src/simulation/detection_spawn.py).
### Only read when that policy is selected -- canonical / dynamic / replay
### never consult this group. Every object is static (physics OFF, no TM,
### no walker controller), placed route-relative 5-100 m ahead of ego
### on the centers of a 2 m route-relative grid.
#################################################################

cfg.DETECTION = EasyDict()

# np.random.SeedSequence([cfg.SPAWN.SEED, SEED_STREAM]) -> separate count /
# placement / blueprint RNG streams (canonical RNG flow is untouched).
cfg.DETECTION.SEED_STREAM = 7101

# Zero-inflated Gamma target of camera-valid objects per frame:
# P(0) = P_EMPTY, else round(Gamma(shape, scale)) resampled while > MAX
# (never clipped). Soft target -- see DetectionObjectCountSchedule.
cfg.DETECTION.OBJECT_COUNT_GAMMA_SHAPE = 8.0
cfg.DETECTION.OBJECT_COUNT_GAMMA_SCALE = 0.9
cfg.DETECTION.OBJECT_COUNT_P_EMPTY = 0.03
cfg.DETECTION.OBJECT_COUNT_MAX = 15

# One target is held for U[MIN, MAX] simulation ticks (20 Hz).
cfg.DETECTION.TARGET_INTERVAL_MIN_TICKS = 120
cfg.DETECTION.TARGET_INTERVAL_MAX_TICKS = 200

# Route-relative spawn range [MIN, MAX] ahead of ego_s: the grid rows
# whose center lies in it are the placement rows.
cfg.DETECTION.SPAWN_MIN_DISTANCE = 5.0
cfg.DETECTION.SPAWN_MAX_DISTANCE = 100.0

# Spawn positions are the centers of GRID_CELL_SIZE_M x GRID_CELL_SIZE_M
# cells of a (route_s, lateral) grid anchored at route_s = 0 and the route
# centerline (built once per route; cells off Driving / Sidewalk /
# crosswalk surface are dropped). One row (2 m band of route_s) is drawn
# per placement attempt, then a cell of that row inside the camera cone.
cfg.DETECTION.GRID_CELL_SIZE_M = 2.0

# Large object = a "vehicle.*" blueprint whose ID contains any of these
# (case-insensitive) substrings, decided from the ID alone. CARLA 0.9.15:
# carlamotors.carlacola / european_hgv / firetruck, tesla.cybertruck
# (truck), ford.ambulance / mercedes.sprinter (large van),
# mitsubishi.fusorosa (bus). volkswagen.t2 / t2_2021 (microbus), cars,
# SUVs, motorcycles, bicycles and pedestrians are never large.
cfg.DETECTION.LARGE_VEHICLE_BLUEPRINT_PATTERNS = (
    "truck",
    "bus",
    "fusorosa",
    "hgv",
    "firetruck",
    "ambulance",
    "sprinter",
    "carlacola",
)
# Row weight of a LARGE object by route distance d ahead of ego_s:
# (upper_bound_m, weight) -> weight for d < upper_bound_m (first match);
# 1.0 beyond the last bound. Every other object always has weight 1.0
# (uniform over rows), so near-field cars / bikes / pedestrians are kept.
cfg.DETECTION.LARGE_OBJECT_DISTANCE_WEIGHTS = (
    (10.0, 0.001),
    (20.0, 0.1),
    (30.0, 0.5),
)

# Candidate acceptance cone around the camera forward axis (HFOV 60 deg
# + margin).
cfg.DETECTION.SPAWN_FOV_HALF_ANGLE_DEG = 40.0

cfg.DETECTION.CANDIDATE_DEDUP_GRID_M = 1.0
# Candidates farther than this from the route centerline are dropped
# (same value as cfg.SPAWN.MAX_ROUTE_PROJECTION_DISTANCE).
cfg.DETECTION.MAX_LATERAL_OFFSET = 20.0

cfg.DETECTION.INCLUDE_JUNCTIONS = True

# yaw = waypoint_yaw + U[0, YAW_RANDOM_RANGE_DEG)
cfg.DETECTION.YAW_RANDOM_RANGE_DEG = 360.0

cfg.DETECTION.MIN_OBJECT_SPACING = 3.0
# Each 2D OBB is inflated by this (m, per side) before the SAT overlap
# test, also used for ego collision prediction.
cfg.DETECTION.OBB_OVERLAP_MARGIN = 0.2

# "collision" (default): allow the ego lane for all categories. Reject
# current/predicted ego footprint collisions over the next update interval
# (plus optional per-frame settle ticks), using current linear/angular velocity.
# Persistent actors are rechecked each update; an impending collision removes
# the actor instead of applying the old fixed 20 m ego-lane exclusion.
# "lane" reproduces the previous whole-lane exclusion and 25/20 m exception.
# "off" is the legacy disabled lane-clearance mode.
cfg.DETECTION.EGO_PATH_CLEARANCE = "collision"

# Legacy lane/off modes only. Collision mode uses physical footprints rather
# than this ego-center radius. SPAWN_MIN_DISTANCE/MAX_DISTANCE are unchanged.
cfg.DETECTION.MIN_EGO_SPACING = 10.0
cfg.DETECTION.EGO_LANE_SPAWN_MIN_DISTANCE = 25.0
cfg.DETECTION.EGO_LANE_EARLY_DESPAWN_DISTANCE = 20.0

cfg.DETECTION.MAX_SPAWN_RETRIES = 20
cfg.DETECTION.MAX_NEW_PER_UPDATE = 2
cfg.DETECTION.MAX_MANAGED_OBJECTS = 40

# Must stay a multiple of cfg.RECORDING.STRIDE_TICKS (asserted).
cfg.DETECTION.UPDATE_INTERVAL_TICKS = 2
cfg.DETECTION.SPAWN_SETTLE_TICKS = 0

# Despawn = (not visible in camera AND route_s - ego_s <= -BEHIND) OR
# (not visible AND distance to ego > FAR).
cfg.DETECTION.DESPAWN_BEHIND_DISTANCE = 10.0
cfg.DETECTION.DESPAWN_FAR_DISTANCE = 120.0

# Blocking-actor recovery (safety net, detection mode only): when the ego
# has not advanced cfg.ROUTE_WATCHDOG.MIN_PROGRESS_M along the dense route
# for this many SIMULATION seconds, the one detection-managed vehicle-like
# actor blocking it (BasicAgent's current vehicle hazard, else a managed
# vehicle-like footprint touching the ego's front) is destroyed. Detection
# mode has no Traffic Manager traffic and the ego ignores traffic lights,
# so a legitimate stop of this length cannot happen; produced datasets
# showed at most 0.8 s of hazard braking. Town04 route_1 (BasicAgent kept
# braking for a static audi.a2 4 m beside the route) otherwise sat 120 s
# until RouteNoProgressError.
cfg.DETECTION.BLOCKING_ACTOR_RECOVERY_ENABLED = True
cfg.DETECTION.BLOCKING_ACTOR_RECOVERY_NO_PROGRESS_S = 10.0

# Object persistence policy. False (persistent): objects live until they
# leave the camera / fall behind; the count target is held 120-200 ticks.
# True (per-frame): every recorded canonical frame gets an independent
# configuration (all objects destroyed + re-placed with the same placement
# rules; count ~ the same zero-inflated Gamma, drawn per frame; categories
# i.i.d. with CATEGORY_WEIGHTS), seeded by (SPAWN.SEED, SEED_STREAM,
# town/route, frame_index). Weather replay is unchanged (world_state).
# Requires UPDATE_INTERVAL_TICKS == cfg.RECORDING.STRIDE_TICKS.
# CLI override: collect_dataset.py --detection-object-policy.
cfg.DETECTION.PER_FRAME_RANDOMIZATION = False

# PER_FRAME_RANDOMIZATION only: hidden render-settle ticks run right after
# each reconfigure(), before the next record tick (see
# src/simulation/detection_settle.py): ego held kinematic, every camera
# render inside them (one per RECORDING.STRIDE_TICKS) sees the new
# configuration; nothing saved, frame index / logical timestamp unchanged.
# Must be a multiple of RECORDING.STRIDE_TICKS (sensor phase). 0 = previous
# behavior.
# CLI override: collect_dataset.py --detection-settle-ticks.
cfg.DETECTION.PER_FRAME_SETTLE_TICKS = 0

# None -> reuse the cfg.SPAWN.N_* ratio (vehicle:motorcycle:bicycle:
# pedestrian = 8:4:2:8). Otherwise a dict keyed by vehicle /
# motorcyclist / cyclist / pedestrian.
cfg.DETECTION.CATEGORY_WEIGHTS = None

#################################################################
### Far-range vehicle detection collection mode
### (--background-policy detection_far; src/simulation/
### detection_far_spawn.py). Only read when that policy is selected:
### canonical / dynamic / detection never consult this group, and
### cfg.DETECTION above is NOT modified in place for them.
###
### For detection_far, DETECTION_OVERRIDES is applied on top of
### cfg.DETECTION (collect_dataset.py main() for the global cadence;
### DetectionFarSpawnManager on its own deep copy), so every shared
### DetectionSpawnManager rule (OBB overlap, ego collision / BasicAgent
### hazard check, ground alignment, physics OFF, blocking recovery,
### camera-visibility despawn) runs with these values.
###
### Distance reference: Euclidean 3D distance from the EGO ACTOR ORIGIN
### to the vehicle's bounding-box center -- exactly the annotation
### "distance_m" (src/data/annotation.py _make_annotation), so spawn bands
### and label distances are directly comparable.
#################################################################

cfg.DETECTION_FAR = EasyDict()

cfg.DETECTION_FAR.SPAWN_MIN_DISTANCE_M = 40.0
cfg.DETECTION_FAR.SPAWN_MAX_DISTANCE_M = 90.0

# (min_m, max_m, target camera-valid vehicle count). Contiguous, inside
# [SPAWN_MIN_DISTANCE_M, SPAWN_MAX_DISTANCE_M]; the last band includes its
# max. Targets are per-band camera-valid counts (annotation objects of
# this frame), not spawned counts. Default density ~0.2 vehicles / m of
# range (3 per 15 m, 4 per 20 m): with ~3 lanes per direction visible
# this is about one vehicle per lane per band, which together with
# MIN_SAME_LANE_GAP_M keeps line-of-sight overlap low. Verify against
# detection_far_lane_structure.json of the trial run (Town12 route_5)
# and retune here if the highway has fewer / more lanes.
cfg.DETECTION_FAR.DISTANCE_BANDS = (
    (40.0, 55.0, 3),
    (55.0, 70.0, 3),
    (70.0, 90.0, 4),
)

# Hard cap of managed vehicles per band (by current distance).
cfg.DETECTION_FAR.MAX_MANAGED_PER_BAND = 6

# Candidates = lane centers of every Driving lane reachable from the
# route waypoint by get_left_lane() / get_right_lane() (both travel
# directions), sampled every LANE_SAMPLE_STEP_M of route arc length.
cfg.DETECTION_FAR.LANE_SAMPLE_STEP_M = 2.0
cfg.DETECTION_FAR.MAX_LATERAL_OFFSET_M = 25.0
cfg.DETECTION_FAR.MAX_LANE_WALK = 10
cfg.DETECTION_FAR.INCLUDE_OPPOSITE_DIRECTION = True
cfg.DETECTION_FAR.INCLUDE_JUNCTIONS = False

# Arc length vs Euclidean distance: candidates are pre-selected by route_s
# in [ego_s + min - MAX_LATERAL_OFFSET_M, ego_s + max + this] and then
# filtered by the actual Euclidean distance (chord <= arc on curves).
cfg.DETECTION_FAR.ROUTE_S_SEARCH_SLACK_M = 20.0

# Lateral offset from the lane center, U[-max, max] (0 = lane center; no
# RNG draw is made when 0).
cfg.DETECTION_FAR.LATERAL_OFFSET_MAX_M = 0.0

# Vehicle yaw = lane waypoint yaw (no random rotation). Opposite-direction
# lanes keep their own travel direction.

# "allow": the ego lane is a valid lane; such a vehicle is removed once it
# is EGO_LANE_DESPAWN_DISTANCE_M (route-relative) ahead, before BasicAgent
# would brake for it (5 m + speed[m/s] = ~13 m at 30 km/h).
# "exclude": never spawn on the ego route footprint.
cfg.DETECTION_FAR.EGO_LANE_POLICY = "allow"
cfg.DETECTION_FAR.EGO_LANE_DESPAWN_DISTANCE_M = 20.0

# Same lane (same travel direction, |signed lateral difference| <
# SAME_LANE_LATERAL_TOL_M): route-s gap must be >= MIN_SAME_LANE_GAP_M.
cfg.DETECTION_FAR.MIN_SAME_LANE_GAP_M = 25.0
cfg.DETECTION_FAR.SAME_LANE_LATERAL_TOL_M = 1.5
# Lane slot width for spreading vehicles across lanes (least-occupied
# slot of the band is chosen first).
cfg.DETECTION_FAR.LANE_SLOT_WIDTH_M = 3.5

# Camera-view checks on the left-RGB projection (live CameraProjector
# once the rig exists; before that the same pinhole model from
# cfg.SENSOR.CAMERA / STEREO).
cfg.DETECTION_FAR.SPAWN_FOV_HALF_ANGLE_DEG = 30.0
cfg.DETECTION_FAR.MIN_SPAWN_IMAGE_FRACTION = 0.9
cfg.DETECTION_FAR.MIN_SPAWN_BBOX_DIM_PX = 10
# Max fraction of a farther box covered by a nearer box (2D, either
# direction) for any pair involving the new vehicle, checked at the
# current ego pose and at route poses this far ahead (parallax: static
# vehicles slide across each other as the ego approaches). Not zero:
# partial occlusion is kept on purpose.
cfg.DETECTION_FAR.MAX_SPAWN_OCCLUSION_RATIO = 0.3
cfg.DETECTION_FAR.OCCLUSION_LOOKAHEAD_M = (0.0, 15.0, 30.0)

# Refill (after the initial fill, which fills every band directly):
#   "entry"  -- new vehicles enter only at [ENTRY_MIN_DISTANCE_M, max]
#               (smallest on screen) and reach the nearer bands by ego
#               motion; a nearer band is filled directly only after
#               DIRECT_FILL_PATIENCE_UPDATES consecutive deficit updates
#               (ego slowed down / curve / failures).
#   "direct" -- every band in deficit is filled directly.
cfg.DETECTION_FAR.REFILL_MODE = "entry"
cfg.DETECTION_FAR.ENTRY_MIN_DISTANCE_M = 75.0
cfg.DETECTION_FAR.DIRECT_FILL_PATIENCE_UPDATES = 10

# Retention: spawn range and retention are separate. 0 = keep a vehicle
# that came closer than 40 m until it leaves the camera / falls behind
# (shared despawn rule, see DESPAWN_* overrides). > 0 = also remove it
# below this distance even if visible.
cfg.DETECTION_FAR.RETAIN_MIN_DISTANCE_M = 0.0

# QA only: camera-valid vehicles younger than this many recorded frames
# are counted as "fresh" (TAA history) in detection_far_band_stats.csv.
cfg.DETECTION_FAR.FRESH_SPAWN_FRAMES = 2

# Extra blueprint-ID substrings to exclude (bus is always excluded, and
# only blueprints the shared traffic pool classifies as "vehicle" --
# base_type car / van / truck -- are used; no motorcycle / bicycle).
cfg.DETECTION_FAR.BLUEPRINT_EXCLUDE_PATTERNS = ()

# Applied on top of cfg.DETECTION for detection_far only.
cfg.DETECTION_FAR.DETECTION_OVERRIDES = EasyDict()
cfg.DETECTION_FAR.DETECTION_OVERRIDES.SEED_STREAM = 7201
cfg.DETECTION_FAR.DETECTION_OVERRIDES.PER_FRAME_RANDOMIZATION = False
cfg.DETECTION_FAR.DETECTION_OVERRIDES.PER_FRAME_SETTLE_TICKS = 0
cfg.DETECTION_FAR.DETECTION_OVERRIDES.EGO_PATH_CLEARANCE = "collision"
# 0.2 s: two recorded frames per update (multiple of RECORDING.STRIDE_TICKS).
cfg.DETECTION_FAR.DETECTION_OVERRIDES.UPDATE_INTERVAL_TICKS = 4
cfg.DETECTION_FAR.DETECTION_OVERRIDES.MAX_SPAWN_RETRIES = 20
cfg.DETECTION_FAR.DETECTION_OVERRIDES.MAX_NEW_PER_UPDATE = 3
cfg.DETECTION_FAR.DETECTION_OVERRIDES.MAX_MANAGED_OBJECTS = 24
# Out of camera AND 5 m behind, or out of camera AND > 110 m away.
cfg.DETECTION_FAR.DETECTION_OVERRIDES.DESPAWN_BEHIND_DISTANCE = 5.0
cfg.DETECTION_FAR.DETECTION_OVERRIDES.DESPAWN_FAR_DISTANCE = 110.0
cfg.DETECTION_FAR.DETECTION_OVERRIDES.CATEGORY_WEIGHTS = {
    "vehicle": 1.0, "motorcyclist": 0.0, "cyclist": 0.0, "pedestrian": 0.0,
}

#################################################################
### detection_far MOTION variant (opt-in: --background-policy
### detection_far --detection-far-motion; src/simulation/
### detection_far_motion.py). The static detection_far policy above never
### reads this group (kept separate so its summary JSON is unchanged).
###
### Vehicles spawn exactly like detection_far (40-90 m, lane center, lane
### yaw, per-band targets) and then drive kinematically along their
### Driving lane at about the ego speed: physics OFF, one batched
### ApplyTransform per simulation tick sent BEFORE world.tick() -- the same
### mechanism weather replay uses, so the rendered pose, world_state and
### labels of a frame are one and the same pose.
#################################################################

cfg.DETECTION_FAR_MOTION = EasyDict()

# Set by --detection-far-motion; False = static detection_far (unchanged).
cfg.DETECTION_FAR_MOTION.ENABLED = False
cfg.DETECTION_FAR_MOTION.SEED_STREAM = 7202

# Applied on top of cfg.DETECTION_FAR (motion manager's own copy only).
# Same-direction lanes only, lane center, every band refilled directly
# (moving vehicles do not drift in from 90 m like static ones), occlusion
# checked at the current pose only (static look-ahead assumes the ego
# approaches parked vehicles).
cfg.DETECTION_FAR_MOTION.FAR_OVERRIDES = EasyDict()
cfg.DETECTION_FAR_MOTION.FAR_OVERRIDES.INCLUDE_OPPOSITE_DIRECTION = False
cfg.DETECTION_FAR_MOTION.FAR_OVERRIDES.INCLUDE_JUNCTIONS = False
cfg.DETECTION_FAR_MOTION.FAR_OVERRIDES.LATERAL_OFFSET_MAX_M = 0.0
cfg.DETECTION_FAR_MOTION.FAR_OVERRIDES.REFILL_MODE = "direct"
cfg.DETECTION_FAR_MOTION.FAR_OVERRIDES.OCCLUSION_LOOKAHEAD_M = (0.0,)

# --- Speed -----------------------------------------------------
# Reference speed v_ref [m/s]: starts at the ego TARGET (cruise) speed
# (collect_dataset.py CRUISE_SPEED_KMH; this value only when none is
# passed), then follows the measured ego speed through a first-order
# filter (time constant REFERENCE_TAU_S) with a rate limit
# (REFERENCE_MAX_ACCEL_MPS2), clamped to
# [MIN_REFERENCE_RATIO, MAX_REFERENCE_RATIO] x cruise. An ego that stops
# for a moment therefore never stops the far vehicles.
cfg.DETECTION_FAR_MOTION.REFERENCE_SPEED_KMH = 30.0
cfg.DETECTION_FAR_MOTION.REFERENCE_TAU_S = 2.0
cfg.DETECTION_FAR_MOTION.REFERENCE_MAX_ACCEL_MPS2 = 1.5
cfg.DETECTION_FAR_MOTION.MIN_REFERENCE_RATIO = 0.5
cfg.DETECTION_FAR_MOTION.MAX_REFERENCE_RATIO = 1.1

# Per-vehicle nominal speed = v_ref x ratio, ratio ~ U[min, max] drawn
# once at spawn ("speed difference" knob; (1.0, 1.0) = exactly v_ref).
cfg.DETECTION_FAR_MOTION.SPEED_RATIO_RANGE = (0.97, 1.03)

# Distance hold: speed += clamp(-GAIN * (distance - target_distance),
# +-MAX_CORRECTION_MPS). target_distance starts at the spawn distance and
# is re-drawn every TARGET_REDRAW_INTERVAL_S (uniform range; None = never)
# within +-TARGET_MAX_SHIFT_M, inside [SPAWN_MIN, SPAWN_MAX], so vehicles
# wander smoothly between bands instead of freezing in place. GAIN 0
# disables the hold (pure ratio speed).
cfg.DETECTION_FAR_MOTION.DISTANCE_HOLD_GAIN = 0.15
cfg.DETECTION_FAR_MOTION.MAX_CORRECTION_MPS = 1.5
cfg.DETECTION_FAR_MOTION.TARGET_REDRAW_INTERVAL_S = (8.0, 16.0)
cfg.DETECTION_FAR_MOTION.TARGET_MAX_SHIFT_M = 15.0

# Hard per-vehicle limits: never below MIN_SPEED_KMH (never stops), never
# above MAX_SPEED_KMH, |dv| <= MAX_ACCEL_MPS2 * dt per tick (the
# same-lane follow constraint below may brake harder -- safety first).
cfg.DETECTION_FAR_MOTION.MIN_SPEED_KMH = 5.0
cfg.DETECTION_FAR_MOTION.MAX_SPEED_KMH = 60.0
cfg.DETECTION_FAR_MOTION.MAX_ACCEL_MPS2 = 1.0

# Same-lane follow constraint (same direction, |signed lateral diff| <
# DETECTION_FAR.SAME_LANE_LATERAL_TOL_M): the rear vehicle may close on
# its leader only at (bumper gap - MIN_FOLLOW_GAP_M) / FOLLOW_TIME_S.
cfg.DETECTION_FAR_MOTION.MIN_FOLLOW_GAP_M = 12.0
cfg.DETECTION_FAR_MOTION.FOLLOW_TIME_S = 2.0

# --- Lane following -------------------------------------------
# Max waypoint.next() step; a candidate lane must continue this far ahead
# (spawn filter), and a vehicle whose lane ends within LANE_END_LOOKAHEAD_M
# is removed ("lane_end").
cfg.DETECTION_FAR_MOTION.WAYPOINT_STEP_M = 2.0
cfg.DETECTION_FAR_MOTION.LANE_CONTINUITY_CHECK_M = 60.0
cfg.DETECTION_FAR_MOTION.LANE_END_LOOKAHEAD_M = 20.0
# Jump / rotation guards per tick: a new pose farther than
# max(2 x expected step, expected + MAX_EXTRA_STEP_M) or turning more than
# MAX_YAW_STEP_DEG is not applied (straight extrapolation instead) and the
# vehicle is removed at the next update ("motion_anomaly").
cfg.DETECTION_FAR_MOTION.MAX_YAW_STEP_DEG = 10.0
cfg.DETECTION_FAR_MOTION.MAX_EXTRA_STEP_M = 0.5

# Ground: root z = waypoint z + per-vehicle offset (measured by the spawn
# ground probe). Re-probed every GROUND_REPROBE_INTERVAL_TICKS (0 = never);
# the offset moves towards a new probe at <= Z_OFFSET_RATE_MPS, probes
# that differ by more than Z_PROBE_MAX_JUMP_M (overpass hit) are ignored.
cfg.DETECTION_FAR_MOTION.GROUND_REPROBE_INTERVAL_TICKS = 4
cfg.DETECTION_FAR_MOTION.Z_OFFSET_RATE_MPS = 0.5
cfg.DETECTION_FAR_MOTION.Z_PROBE_MAX_JUMP_M = 1.0

# --- Maintain / despawn ---------------------------------------
# Spawn stays [SPAWN_MIN, SPAWN_MAX] (40-90 m). A vehicle is kept while
# MAINTAIN_MIN_M <= distance <= MAINTAIN_MAX_M and it is in the left-RGB
# view; otherwise removed. Ego collision / BasicAgent hazard always remove
# it regardless of distance (EGO_PATH_CLEARANCE "collision").
cfg.DETECTION_FAR_MOTION.MAINTAIN_MIN_M = 30.0
cfg.DETECTION_FAR_MOTION.MAINTAIN_MAX_M = 110.0
# Managed-vehicle OBB overlap (lane merges): the rear one is removed.
cfg.DETECTION_FAR_MOTION.OBB_CONFLICT_MARGIN_M = 0.3
# Route projection window around the ego (route arc length).
cfg.DETECTION_FAR_MOTION.ROUTE_WINDOW_BEHIND_M = 60.0
cfg.DETECTION_FAR_MOTION.ROUTE_WINDOW_AHEAD_M = 300.0

#################################################################
### detection_far motion: Object Refresh (opt-in,
### --detection-far-refresh; requires --background-policy detection_far
### --detection-far-motion). src/simulation/detection_far_refresh.py.
### Saved frames are split into segments of MIN_FRAMES..MAX_FRAMES
### (seeded draw per segment); between two segments the whole managed
### far-vehicle configuration is replaced and SETTLE_TICKS hidden
### simulation ticks run (rounded up to a multiple of the record stride)
### before the next saved frame. Separate group so the motion summary
### (DETECTION_FAR_MOTION config dump) is unchanged without the flag.
#################################################################

cfg.DETECTION_FAR_REFRESH = EasyDict()
cfg.DETECTION_FAR_REFRESH.ENABLED = False
cfg.DETECTION_FAR_REFRESH.MIN_FRAMES = 30
cfg.DETECTION_FAR_REFRESH.MAX_FRAMES = 50
cfg.DETECTION_FAR_REFRESH.SETTLE_TICKS = 30
cfg.DETECTION_FAR_REFRESH.SEED_STREAM = 7203
# Soft "do not repeat the previous configuration" rules for the refill:
# a blueprint of the previous configuration is re-drawn up to
# BLUEPRINT_REDRAWS times; a candidate in the same lane slot within
# POSITION_AVOID_M (ego distance) of a previous vehicle is skipped unless
# no other candidate exists. Spawn safety checks are never relaxed.
cfg.DETECTION_FAR_REFRESH.BLUEPRINT_REDRAWS = 8
cfg.DETECTION_FAR_REFRESH.POSITION_AVOID_M = 6.0
# Transactional refresh (DetectionFarMotionManager.refresh_configuration):
# the new configuration is staged and validated while the previous
# vehicles still exist; they are only destroyed once it is committed.
# MIN_CAMERA_VALID: the committed scene must keep at least
#   min(MIN_CAMERA_VALID, previous camera-valid) geometric camera-valid
#   vehicles, else the previous configuration is kept ("failed").
# PRESERVE_COUNT: try to keep the previous managed count (capped by the
#   band targets): relax the avoidance rules, keep coexisting previous
#   vehicles, or replace them one by one (partial refresh).
# MIN_KEEP_RATIO: smallest accepted count = ceil(ratio x previous count);
#   1.0 = the count never drops (capacity-bound roads then often keep
#   their vehicles), 0.75 lets a full replacement go e.g. 5 -> 4.
# RELAX_AVOIDANCE: drop the blueprint / position avoidance in a second
#   pass when the strict pass is short. Spawn checks are never relaxed.
cfg.DETECTION_FAR_REFRESH.MIN_CAMERA_VALID = 1
cfg.DETECTION_FAR_REFRESH.PRESERVE_COUNT = True
cfg.DETECTION_FAR_REFRESH.MIN_KEEP_RATIO = 0.75
cfg.DETECTION_FAR_REFRESH.RELAX_AVOIDANCE = True
# Weather replay: hold the first frame of every later segment for
# SETTLE_TICKS hidden ticks before its capture (replay-side settle).
cfg.DETECTION_FAR_REFRESH.REPLAY_HOLD = True

#################################################################
### detection_far SIMPLE variant (opt-in: --background-policy
### detection_far --detection-far-simple; src/simulation/
### detection_far_simple.py). Implies the motion + Object Refresh
### machinery above (DETECTION_FAR_MOTION / DETECTION_FAR_REFRESH), but
### runs on its own cfg copy: candidates come from the detection grid
### (DetectionSpawnManager.build_candidate_index, cfg.DETECTION
### INCLUDE_JUNCTIONS / MAX_LATERAL_OFFSET / GRID_CELL_SIZE_M), snapped to
### the lane center, drawn row-uniformly like detection; no per-band
### targets. Nothing here is read without the flag.
#################################################################

cfg.DETECTION_FAR_SIMPLE = EasyDict()
cfg.DETECTION_FAR_SIMPLE.ENABLED = False
cfg.DETECTION_FAR_SIMPLE.SEED_STREAM = 7301
cfg.DETECTION_FAR_SIMPLE.MOTION_SEED_STREAM = 7302
# Vehicles exist only in [RANGE_MIN_M, RANGE_MAX_M] (annotation distance_m:
# ego origin -> bbox center): removed once closer / farther. New vehicles
# are placed SPAWN_INSET_M inside that range (42-88 m) so a vehicle is
# never removed by the update right after its spawn.
cfg.DETECTION_FAR_SIMPLE.RANGE_MIN_M = 40.0
cfg.DETECTION_FAR_SIMPLE.RANGE_MAX_M = 90.0
cfg.DETECTION_FAR_SIMPLE.SPAWN_INSET_M = 2.0
# Managed vehicle cap (= the single fill target; no per-band targets).
cfg.DETECTION_FAR_SIMPLE.MAX_MANAGED_VEHICLES = 10
# Camera-valid counts per range, statistics only.
cfg.DETECTION_FAR_SIMPLE.STAT_BANDS = ((40.0, 55.0), (55.0, 70.0), (70.0, 90.0))
# A refresh does not keep a vehicle that would then be in more than this
# many saved frames by the end of the next segment (refresh MAX_FRAMES).
# A failed / skipped refresh still keeps everything (never an empty scene).
cfg.DETECTION_FAR_SIMPLE.MAX_LIFETIME_FRAMES = 100
# Opposite-direction lanes: vehicles there close in at ~2x ego speed and
# cross 40-90 m within ~3 s, so they are off by default.
cfg.DETECTION_FAR_SIMPLE.INCLUDE_OPPOSITE_DIRECTION = False
# Same-direction junction lanes turning away from the route (cross
# traffic) are dropped.
cfg.DETECTION_FAR_SIMPLE.MAX_ROUTE_YAW_DIFF_DEG = 45.0
# Applied after the simple defaults (detection_far_simple.simple_cfg()).
cfg.DETECTION_FAR_SIMPLE.FAR_OVERRIDES = EasyDict()
# Same-lane route-s gap (center to center); 25 m (static default) caps a
# 46 m spawn range at 2 vehicles per lane. 18 m keeps a > 12 m follow gap.
cfg.DETECTION_FAR_SIMPLE.FAR_OVERRIDES.MIN_SAME_LANE_GAP_M = 18.0
cfg.DETECTION_FAR_SIMPLE.DETECTION_OVERRIDES = EasyDict()

#################################################################
### Traffic Light Cycle (production town initialization, applied once
### per town load -- see scripts/collect_dataset.py
### configure_traffic_lights(). CARLA-managed group/state transition
### logic itself is untouched; only each state's duration is shortened
### to reduce how long a route sits stopped at red.)
#################################################################

cfg.TRAFFIC_LIGHT = EasyDict()
cfg.TRAFFIC_LIGHT.GREEN_TIME_S = 8.0
cfg.TRAFFIC_LIGHT.YELLOW_TIME_S = 2.0
cfg.TRAFFIC_LIGHT.RED_TIME_S = 1.0

#################################################################
### Route no-progress watchdog (canonical geometry only)
### Route-level production safety guard, separate from the controller's
### vehicle stuck detector. Fails the canonical route when ego_s (dense
### route arc length) has not advanced MIN_PROGRESS_M for
### NO_PROGRESS_TIMEOUT_S simulation seconds.
#################################################################

cfg.ROUTE_WATCHDOG = EasyDict()
cfg.ROUTE_WATCHDOG.ENABLED = True
cfg.ROUTE_WATCHDOG.NO_PROGRESS_TIMEOUT_S = 120.0
cfg.ROUTE_WATCHDOG.MIN_PROGRESS_M = 2.0

#################################################################
### Annotation
#################################################################

cfg.ANNOTATION = EasyDict()
cfg.ANNOTATION.MAX_DISTANCE = 100.0

cfg.ANNOTATION.CLASSES = ["pedestrian", "vehicle", "cyclist", "motorcyclist"]

cfg.ANNOTATION.VEHICLE_SUBTYPES = ["car", "van", "truck", "bus"]

#################################################################
### Camera-valid annotation filtering (left RGB camera only -- see
### src/data/annotation.py AnnotationWriter / src/data/projection.py)
#################################################################

# visible_fraction = (pixels within the clipped 2D bbox whose depth-
# image value is not nearer than the object's own closest projected
# vertex) / (total pixels within the clipped 2D bbox). Filters actors
# mostly hidden behind something closer to the camera.
cfg.ANNOTATION.MIN_VISIBLE_FRACTION = 0.20

# Minimum width AND height (px) of the final CLIPPED 2D bbox (pixel-snapped
# bbox_width_px / bbox_height_px). Rejects sliver boxes left at the image
# edge (e.g. 4x128) as bbox_too_small (Rule A); exactly MIN_BBOX_DIM_PX is kept.
cfg.ANNOTATION.MIN_BBOX_DIM_PX = 8

# Rule B (bbox_truncated_small): a truncated box (image_fraction < 0.20) is
# also rejected when its clipped min(width, height) < 32 px, e.g. a 24x237
# pedestrian edge strip with image_fraction 0.149. Both strict less-than.
# image_fraction alone (e.g. 80x300 at 0.12) is still not a reject reason.
cfg.ANNOTATION.TRUNCATED_MIN_IMAGE_FRACTION = 0.20
cfg.ANNOTATION.TRUNCATED_MIN_BBOX_DIM_PX = 32

# Minimum depth-visible pixel count inside the clipped 2D bbox, or the
# actor is filtered as too_small.
cfg.ANNOTATION.MIN_VISIBLE_AREA_PX = 50

#################################################################
### weather conditions
#################################################################

cfg.WEATHER = EasyDict()
cfg.WEATHER.DEFAULT = "day_clear"
cfg.WEATHER.CONDITIONS = ["day_clear", "day_rain", "day_fog", "night_clear", "night_rain", "night_fog"]
#################################################################
### Center-median props (Town13 only; logic validated in
### scripts/tools/preview_town13_routes_with_medians.py -- see
### src/simulation/median_streaming.py). Other towns are unaffected.
#################################################################

cfg.MEDIAN = EasyDict()
cfg.MEDIAN.ENABLED = True
cfg.MEDIAN.TOWNS = ["Town13"]
cfg.MEDIAN.STREAM_BEHIND_M = 30.0
cfg.MEDIAN.STREAM_AHEAD_M = 150.0
cfg.MEDIAN.UPDATE_INTERVAL_TICKS = 5
cfg.MEDIAN.CURVE_LOOKAHEAD_M = 30.0
cfg.MEDIAN.CURVE_YAW_THRESHOLD_DEG = 5.0
cfg.MEDIAN.CURVE_MIN_RUN_M = 20.0
cfg.MEDIAN.STRAIGHT_MIN_GAP_M = 6.0
# Directory holding the existing median geometry helper test_center_median_auto.py
cfg.MEDIAN.HELPER_DIR = r"D:\CARLA_Source_0915\PythonAPI\examples"
# Town13: first RGB render tick(s) can take minutes -> long timeout around
# sensor warmup only, then cfg.CARLA.TIMEOUT is restored.
cfg.MEDIAN.WARMUP_TIMEOUT_S = 300.0
cfg.MEDIAN.LOAD_WORLD_TIMEOUT_S = 600.0
# Once per town load, before any actor of this run exists: async best-effort
# destroy of leftover hero vehicles / RGB cameras / flexposts from killed runs.
cfg.MEDIAN.CLEANUP_STALE = True
