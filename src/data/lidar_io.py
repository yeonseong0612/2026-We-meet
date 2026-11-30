"""
lidar_io.py

Per-point LiDAR channel ids and the LiDAR on-disk format (pure NumPy, no
CARLA import, so everything here is unit tested offline).

On-disk format, one pair of files per frame (row i of both files is the
same LiDAR return):

    geometry/lidar/NNNNNN.npy          float32 (N, 4)  [x, y, z, intensity]
                                       CARLA LiDAR sensor local frame
                                       (x forward, y right, z up), metres
    geometry/lidar_channel/NNNNNN.npy  uint8   (N,)    CARLA-native channel id
                                                       of that row

Channel convention (CARLA-native, NOT flipped to the Velodyne/KITTI ring
order): channel 0 is the upper_fov beam, channel C-1 the lower_fov beam,
beam c points at elevation upper_fov - c * (upper_fov - lower_fov) / (C - 1)
in the sensor frame.

Production channel ids come only from the measurement's per-channel point
counts: CARLA serialises LidarMeasurement points channel-major (all channel 0
points, then channel 1, ...) and get_point_count(c) gives each run length,
see lidar_channel_ids(). The elevation-based reconstruction
(geometry_channel_ids) is a diagnostic cross-check only.
"""

import os

import numpy as np


LIDAR_POINT_DTYPE = np.float32
LIDAR_POINT_COLUMNS = ("x", "y", "z", "intensity")
LIDAR_CHANNEL_DTYPE = np.uint8

# uint8 channel ids.
MAX_LIDAR_CHANNELS = 256


# ============================================================
# Channel ids from the measurement (production)
# ============================================================

def lidar_channel_ids(point_counts, num_points):
    """
    Channel id of every point of a channel-major point buffer.

    point_counts[c] is the number of points of channel c (in buffer order);
    num_points is the raw buffer's point count. Returns uint8 (num_points,):

        counts [2, 0, 1, 3] -> [0, 0, 2, 3, 3, 3]

    Raises ValueError when sum(point_counts) != num_points -- the buffer and
    the counts disagree, so no channel assignment would be trustworthy.
    """

    counts = np.asarray(point_counts, dtype=np.int64).reshape(-1)

    if counts.size > MAX_LIDAR_CHANNELS:
        raise ValueError(
            f"LiDAR has {counts.size} channels; uint8 channel ids support "
            f"at most {MAX_LIDAR_CHANNELS}."
        )

    if np.any(counts < 0):
        raise ValueError(f"LiDAR channel point counts must be >= 0: {counts.tolist()}")

    total = int(counts.sum())

    if total != int(num_points):
        raise ValueError(
            f"LiDAR channel count mismatch: sum(get_point_count) = {total} "
            f"over {counts.size} channels, but the raw buffer has "
            f"{int(num_points)} points."
        )

    return np.repeat(
        np.arange(counts.size, dtype=LIDAR_CHANNEL_DTYPE),
        counts,
    )


def measurement_point_counts(measurement):
    """[measurement.get_point_count(c) for every channel] of a carla.LidarMeasurement."""

    return [
        int(measurement.get_point_count(channel))
        for channel in range(int(measurement.channels))
    ]


def lidar_measurement_channel_ids(measurement, num_points, expected_channels=None):
    """
    uint8 (num_points,) channel ids of a carla.LidarMeasurement whose
    raw_data parsed to num_points points. expected_channels (the configured
    channel count) must equal measurement.channels when given.
    """

    channels = int(measurement.channels)

    if expected_channels is not None and channels != int(expected_channels):
        raise ValueError(
            f"LiDAR measurement has {channels} channels, expected "
            f"{int(expected_channels)} (cfg.SENSOR.LIDAR.CHANNELS)."
        )

    return lidar_channel_ids(measurement_point_counts(measurement), num_points)


# ============================================================
# Validation / masking / save / load
# ============================================================

def validate_lidar_channels(points, channels, num_channels=None):
    """
    Raise ValueError unless points is float32 (N, 4), channels is uint8 (N,)
    with the same N, and (when num_channels is given) every id < num_channels.
    Empty frames ((0, 4) / (0,)) are valid.
    """

    points = np.asarray(points)
    channels = np.asarray(channels)

    if points.dtype != LIDAR_POINT_DTYPE or points.ndim != 2 or points.shape[1] != len(LIDAR_POINT_COLUMNS):
        raise ValueError(
            f"LiDAR points must be float32 (N, 4), got {points.dtype} {points.shape}."
        )

    if channels.dtype != LIDAR_CHANNEL_DTYPE or channels.ndim != 1:
        raise ValueError(
            f"LiDAR channel ids must be uint8 (N,), got {channels.dtype} {channels.shape}."
        )

    if channels.shape[0] != points.shape[0]:
        raise ValueError(
            f"LiDAR point/channel row mismatch: {points.shape[0]} points, "
            f"{channels.shape[0]} channel ids."
        )

    if num_channels is not None and channels.size:
        highest = int(channels.max())

        if highest >= int(num_channels):
            raise ValueError(
                f"LiDAR channel id {highest} out of range [0, {int(num_channels) - 1}]."
            )


def apply_lidar_mask(points, channels, mask):
    """points[mask], channels[mask] -- the same row selection on both."""

    mask = np.asarray(mask)

    if mask.dtype != bool or mask.shape != (len(points),) or len(channels) != len(points):
        raise ValueError(
            f"LiDAR mask {mask.dtype} {mask.shape} does not fit "
            f"{len(points)} points / {len(channels)} channel ids."
        )

    points_kept = points[mask]
    channels_kept = channels[mask]

    if len(points_kept) != len(channels_kept):
        raise ValueError(
            f"LiDAR point/channel row mismatch after masking: "
            f"{len(points_kept)} vs {len(channels_kept)}."
        )

    return points_kept, channels_kept


def save_lidar_frame(points_path, channels_path, points, channels, num_channels=None):
    """Validate, then np.save the (N, 4) points and the row-aligned (N,) channel ids."""

    validate_lidar_channels(points, channels, num_channels)

    np.save(points_path, points)
    np.save(channels_path, channels)


def load_lidar_channel(path, num_points=None, num_channels=None):
    """
    Load one lidar_channel/NNNNNN.npy, checking uint8 (N,), N == num_points
    and ids < num_channels when those are given.
    """

    channels = np.load(path)

    if channels.dtype != LIDAR_CHANNEL_DTYPE or channels.ndim != 1:
        raise ValueError(f"{path}: expected uint8 (N,), got {channels.dtype} {channels.shape}.")

    if num_points is not None and channels.shape[0] != int(num_points):
        raise ValueError(f"{path}: {channels.shape[0]} channel ids for {int(num_points)} points.")

    if num_channels is not None and channels.size and int(channels.max()) >= int(num_channels):
        raise ValueError(f"{path}: channel id {int(channels.max())} >= {int(num_channels)}.")

    return channels


def load_lidar_frame(points_path, channels_path, num_channels=None):
    """(points float32 (N, 4), channels uint8 (N,)) of one frame, validated."""

    points = np.load(points_path)
    channels = np.load(channels_path)

    validate_lidar_channels(points, channels, num_channels)

    return points, channels


def _frame_stems(directory):
    if not os.path.isdir(directory):
        return None

    return sorted(
        name[:-len(".npy")]
        for name in os.listdir(directory)
        if name.endswith(".npy") and name[:-len(".npy")].isdigit()
    )


def check_lidar_channel_dirs(lidar_dir, channel_dir, num_channels=None):
    """
    Structural check of a lidar/ + lidar_channel/ directory pair. Returns a
    list of error strings (empty = OK): identical frame stems, and per frame
    float32 (N, 4) / uint8 (N,) with the same N and ids < num_channels.
    Point files are only memory-mapped (header read), channel files are read.
    """

    lidar_stems = _frame_stems(lidar_dir)
    channel_stems = _frame_stems(channel_dir)

    if lidar_stems is None:
        return [f"missing {lidar_dir}"]

    if channel_stems is None:
        return [f"missing {channel_dir}"]

    errors = []

    if lidar_stems != channel_stems:
        only_lidar = sorted(set(lidar_stems) - set(channel_stems))
        only_channel = sorted(set(channel_stems) - set(lidar_stems))
        errors.append(
            f"{channel_dir}: frame stems differ from {lidar_dir} "
            f"(lidar only: {only_lidar[:10]}, lidar_channel only: {only_channel[:10]})"
        )

    for stem in sorted(set(lidar_stems) & set(channel_stems)):
        try:
            points = np.load(os.path.join(lidar_dir, f"{stem}.npy"), mmap_mode="r")
            channels = np.load(os.path.join(channel_dir, f"{stem}.npy"))
            validate_lidar_channels(points, channels, num_channels)
        except (ValueError, OSError) as exc:
            errors.append(f"frame {stem}: {exc}")

    return errors


# ============================================================
# Geometry-based reconstruction (diagnostic only)
# ============================================================

def beam_elevations_deg(upper_fov, lower_fov, num_channels):
    """CARLA beam elevations, channel 0 = upper_fov ... channel C-1 = lower_fov."""

    num_channels = int(num_channels)

    if num_channels == 1:
        return np.array([float(upper_fov)])

    step = (float(upper_fov) - float(lower_fov)) / (num_channels - 1)

    return float(upper_fov) - np.arange(num_channels) * step


def point_elevations_deg(points):
    """Sensor-frame elevation atan2(z, hypot(x, y)) of every point, in degrees."""

    points = np.asarray(points, dtype=np.float64)

    return np.degrees(np.arctan2(points[:, 2], np.hypot(points[:, 0], points[:, 1])))


def geometry_channel_ids(points, upper_fov, lower_fov, num_channels):
    """
    DIAGNOSTIC ONLY (never a production channel source): nearest CARLA beam
    index of every sensor-frame point from its elevation, int64 (N,),
    not clipped (an id outside [0, C-1] means the point fits no beam).
    """

    num_channels = int(num_channels)

    if num_channels == 1:
        return np.zeros(len(points), dtype=np.int64)

    step = (float(upper_fov) - float(lower_fov)) / (num_channels - 1)

    return np.rint((float(upper_fov) - point_elevations_deg(points)) / step).astype(np.int64)


def channel_agreement(packet_channels, geometry_channels):
    """Fraction of points where both channel sources agree (nan when empty)."""

    packet_channels = np.asarray(packet_channels).astype(np.int64)
    geometry_channels = np.asarray(geometry_channels).astype(np.int64)

    if packet_channels.shape != geometry_channels.shape:
        raise ValueError(f"shape mismatch {packet_channels.shape} vs {geometry_channels.shape}")

    if packet_channels.size == 0:
        return float("nan")

    return float(np.mean(packet_channels == geometry_channels))


def per_channel_mean_elevation_deg(points, channels, num_channels):
    """float64 (num_channels,) mean point elevation per channel (nan = no points)."""

    channels = np.asarray(channels).astype(np.int64)
    elevations = point_elevations_deg(points)

    sums = np.bincount(channels, weights=elevations, minlength=int(num_channels))
    counts = np.bincount(channels, minlength=int(num_channels))

    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


# ============================================================
# Theoretical density (CARLA RayCastSemanticLidar::SimulateLidar)
# ============================================================

def lidar_scan_geometry(channels, points_per_second, rotation_frequency, horizontal_fov,
                        upper_fov, lower_fov, world_delta_seconds):
    """
    Rays CARLA casts per capture (before dropoff) and the resulting angular
    spacing. dt is the world tick (cfg.SIMULATION.FIXED_DELTA_SECONDS):

        rays/channel/capture = round(PPS * dt / C)
        sweep/capture        = rotation_frequency * HFOV * dt     [deg]
        horizontal step      = sweep / (rays/channel/capture)     [deg]
        vertical step        = (upper_fov - lower_fov) / (C - 1)  [deg]
    """

    channels = int(channels)
    rays_per_channel = int(round(float(points_per_second) * float(world_delta_seconds) / channels))
    sweep_deg = float(rotation_frequency) * float(horizontal_fov) * float(world_delta_seconds)

    return {
        "channels": channels,
        "points_per_second": int(points_per_second),
        "rays_per_channel_per_capture": rays_per_channel,
        "rays_per_capture": rays_per_channel * channels,
        "sweep_per_capture_deg": sweep_deg,
        "horizontal_step_deg": sweep_deg / rays_per_channel if rays_per_channel else float("nan"),
        "vertical_step_deg": (
            (float(upper_fov) - float(lower_fov)) / (channels - 1) if channels > 1 else 0.0
        ),
    }


# ============================================================
# calibration.json metadata
# ============================================================

LIDAR_CALIBRATION_ATTRIBUTES = (
    ("channels", int),
    ("points_per_second", int),
    ("rotation_frequency", float),
    ("horizontal_fov", float),
    ("upper_fov", float),
    ("lower_fov", float),
    ("range", float),
    ("sensor_tick", float),
    ("atmosphere_attenuation_rate", float),
    ("dropoff_general_rate", float),
    ("dropoff_intensity_limit", float),
    ("dropoff_zero_intensity", float),
    ("noise_stddev", float),
)


def lidar_calibration(attributes):
    """
    calibration.json "lidars" entry from a spawned LiDAR actor's attributes
    ({name: str}; a missing attribute is recorded as None) plus the storage
    format and the channel convention.
    """

    info = {}

    for name, cast in LIDAR_CALIBRATION_ATTRIBUTES:
        value = attributes.get(name)

        if value is None:
            info[name] = None
        elif cast is int:
            info[name] = int(float(value))
        else:
            info[name] = float(value)

    if None not in (info["channels"], info["upper_fov"], info["lower_fov"]):
        info["beam_elevations_deg"] = beam_elevations_deg(
            info["upper_fov"], info["lower_fov"], info["channels"],
        ).tolist()

    info.update({
        "point_file": "geometry/lidar/NNNNNN.npy",
        "point_format": list(LIDAR_POINT_COLUMNS),
        "point_dtype": "float32",
        "point_shape": "(N, 4)",
        "channel_file": "geometry/lidar_channel/NNNNNN.npy",
        "channel_dtype": "uint8",
        "channel_shape": "(N,)",
        "row_aligned": True,
        "channel_convention": {
            "name": "CARLA-native",
            "channel_0": "upper_fov",
            "channel_last": "lower_fov",
            "order": "top_to_bottom",
            "beam_elevation_deg": "upper_fov - c * (upper_fov - lower_fov) / (channels - 1)",
            "source": "LidarMeasurement.get_point_count(c) packet order",
        },
        "coordinate_frame": {
            "name": "CARLA LiDAR sensor local",
            "x": "forward",
            "y": "right",
            "z": "up",
            "units": "m",
        },
        "roi_filter": (
            "points kept only inside the ego-frame rectangle "
            "cfg.SENSOR.LIDAR.ROI_FRONT_MIN/ROI_FRONT_MAX/ROI_SIDE; "
            "saved coordinates stay sensor-local"
        ),
    })

    return info
