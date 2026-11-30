"""
radar_io.py

Unified radar on-disk format (pure NumPy, no CARLA import, so everything
here is unit tested offline).

The rig keeps three physical radars (src/sensors/sensor_rig.py
RADAR_RIG_SPECS), each measured on the same CARLA frame. Their detections
are stored as ONE ego-frame point set, one pair of files per frame (row i of
both files is the same detection):

    geometry/radar/NNNNNN.npy            float32 (N, 4)
                                         [x_ego, y_ego, z_ego, radial_velocity]
                                         ego frame (x forward, y right, z up), m
    geometry/radar_sensor_id/NNNNNN.npy  uint8   (N,)  RADAR_SENSOR_IDS of the
                                                       radar that measured the row

Rows are concatenated in RADAR_SENSOR_ORDER (front, front-left,
front-right); within one radar they keep CARLA's detection order. No
deduplication / clustering: a target seen by two overlapping radars stays
two rows (sensor_id tells them apart).

radial_velocity is CARLA's raw RadarDetection.velocity, copied unchanged:
the scalar (v_target - v_radar) . LOS of the measuring radar (LOS from that
radar's own origin), m/s, positive = receding, NOT ego-motion compensated.
It is a scalar, so the ego transform is applied to x/y/z only.

Earlier datasets ("legacy" per-sensor format) stored one directory per
radar (radar/, radar_front_left/, radar_front_right/), each float32 (N, 4)
[x, y, z, radial_velocity] in that radar's own sensor frame; they are
recognised (radar_format) but never written or converted.
"""

import os

import numpy as np

from src.data.lidar_io import _frame_stems


# Single source of the radar sensor order / id mapping for the unified
# format (sensor names = src/sensors/sensor_rig.py RADAR_RIG_SPECS).
RADAR_SENSOR_ORDER = (
    "radar",
    "radar_front_left",
    "radar_front_right",
)

RADAR_SENSOR_IDS = {
    name: sensor_id for sensor_id, name in enumerate(RADAR_SENSOR_ORDER)
}

RADAR_POINT_DTYPE = np.float32
RADAR_POINT_COLUMNS = ("x_ego", "y_ego", "z_ego", "radial_velocity")
RADAR_SENSOR_ID_DTYPE = np.uint8

# Disk modalities of the unified format (written for the three radar
# sensors together) and of the legacy per-sensor format.
RADAR_MODALITIES = ("radar", "radar_sensor_id")
LEGACY_RADAR_MODALITIES = RADAR_SENSOR_ORDER

RADAR_FORMAT_UNIFIED = "unified_ego"
RADAR_FORMAT_LEGACY = "legacy_per_sensor"


def radar_format(modality_names):
    """
    Radar storage format of a recorded geometry modality list
    (sequence.json "geometry_sensors"): RADAR_FORMAT_UNIFIED when it has
    radar_sensor_id, RADAR_FORMAT_LEGACY when it has radar without it (or
    any per-sensor radar_front_* directory), None when no radar at all.
    """

    names = set(modality_names)

    if "radar_sensor_id" in names:
        return RADAR_FORMAT_UNIFIED

    if names & set(LEGACY_RADAR_MODALITIES):
        return RADAR_FORMAT_LEGACY

    return None


# ============================================================
# Sensor frame -> ego frame -> unified frame
# ============================================================

def radar_points_to_ego(points_sensor, T_ego_from_sensor):
    """
    float32 (N, 4) [x, y, z, radial_velocity] of one radar in its sensor
    frame -> float32 (N, 4) with x/y/z in the ego frame
    (p_ego = T_ego_from_sensor @ [x, y, z, 1]). The velocity column is
    copied unchanged (a scalar along that radar's LOS, never rotated).
    """

    points_sensor = np.asarray(points_sensor)
    T = np.asarray(T_ego_from_sensor, dtype=np.float64)

    if points_sensor.ndim != 2 or points_sensor.shape[1] != 4:
        raise ValueError(f"Radar points must be (N, 4), got {points_sensor.shape}.")

    if T.shape != (4, 4):
        raise ValueError(f"T_ego_from_sensor must be 4x4, got {T.shape}.")

    xyz = points_sensor[:, :3].astype(np.float64)

    points_ego = np.empty((len(points_sensor), 4), dtype=RADAR_POINT_DTYPE)
    points_ego[:, :3] = xyz @ T[:3, :3].T + T[:3, 3]
    points_ego[:, 3] = points_sensor[:, 3].astype(RADAR_POINT_DTYPE)

    return points_ego


def merge_radar_points(points_ego_by_sensor):
    """
    {sensor name: float32 (N_s, 4) ego-frame points} for exactly the
    RADAR_SENSOR_ORDER sensors -> (float32 (N, 4), uint8 (N,) sensor ids),
    concatenated in RADAR_SENSOR_ORDER. Empty sensors ((0, 4)) are fine.
    """

    names = set(points_ego_by_sensor)

    if names != set(RADAR_SENSOR_ORDER):
        raise ValueError(
            f"Radar merge expects exactly {list(RADAR_SENSOR_ORDER)}, "
            f"got {sorted(names)}."
        )

    points = []
    sensor_ids = []

    for name in RADAR_SENSOR_ORDER:
        sensor_points = np.asarray(points_ego_by_sensor[name], dtype=RADAR_POINT_DTYPE).reshape(-1, 4)

        points.append(sensor_points)
        sensor_ids.append(
            np.full(len(sensor_points), RADAR_SENSOR_IDS[name], dtype=RADAR_SENSOR_ID_DTYPE)
        )

    return np.concatenate(points, axis=0), np.concatenate(sensor_ids, axis=0)


def unify_radar_frame(points_sensor_by_sensor, T_ego_from_sensor_by_sensor):
    """
    One frame of the three radars, each float32 (N_s, 4) in its own sensor
    frame -> unified (float32 (N, 4) ego points, uint8 (N,) sensor ids).
    """

    return merge_radar_points({
        name: radar_points_to_ego(
            points_sensor_by_sensor[name],
            T_ego_from_sensor_by_sensor[name],
        )
        for name in RADAR_SENSOR_ORDER
    })


def split_radar_points(points, sensor_ids):
    """Unified frame -> {sensor name: rows of that radar} (inverse of merge_radar_points)."""

    validate_radar_frame(points, sensor_ids)

    return {
        name: points[sensor_ids == RADAR_SENSOR_IDS[name]]
        for name in RADAR_SENSOR_ORDER
    }


# ============================================================
# Validation / save / load
# ============================================================

def validate_radar_frame(points, sensor_ids):
    """
    Raise ValueError unless points is float32 (N, 4), sensor_ids is uint8
    (N,) with the same N and every id a RADAR_SENSOR_IDS value. Empty
    frames ((0, 4) / (0,)) are valid.
    """

    points = np.asarray(points)
    sensor_ids = np.asarray(sensor_ids)

    if points.dtype != RADAR_POINT_DTYPE or points.ndim != 2 or points.shape[1] != len(RADAR_POINT_COLUMNS):
        raise ValueError(
            f"Radar points must be float32 (N, 4), got {points.dtype} {points.shape}."
        )

    if sensor_ids.dtype != RADAR_SENSOR_ID_DTYPE or sensor_ids.ndim != 1:
        raise ValueError(
            f"Radar sensor ids must be uint8 (N,), got {sensor_ids.dtype} {sensor_ids.shape}."
        )

    if sensor_ids.shape[0] != points.shape[0]:
        raise ValueError(
            f"Radar point/sensor-id row mismatch: {points.shape[0]} points, "
            f"{sensor_ids.shape[0]} sensor ids."
        )

    if sensor_ids.size:
        highest = int(sensor_ids.max())

        if highest >= len(RADAR_SENSOR_ORDER):
            raise ValueError(
                f"Radar sensor id {highest} out of range [0, {len(RADAR_SENSOR_ORDER) - 1}]."
            )


def save_radar_frame(points_path, sensor_ids_path, points, sensor_ids):
    """Validate, then np.save the (N, 4) ego points and the row-aligned (N,) sensor ids."""

    validate_radar_frame(points, sensor_ids)

    np.save(points_path, points)
    np.save(sensor_ids_path, sensor_ids)


def load_radar_frame(points_path, sensor_ids_path):
    """(points float32 (N, 4), sensor_ids uint8 (N,)) of one frame, validated."""

    points = np.load(points_path)
    sensor_ids = np.load(sensor_ids_path)

    validate_radar_frame(points, sensor_ids)

    return points, sensor_ids


def check_radar_dirs(radar_dir, sensor_id_dir):
    """
    Structural check of a radar/ + radar_sensor_id/ directory pair. Returns
    a list of error strings (empty = OK): identical frame stems, and per
    frame float32 (N, 4) / uint8 (N,) with the same N and valid ids.
    Point files are only memory-mapped (header read), id files are read.
    """

    radar_stems = _frame_stems(radar_dir)
    sensor_id_stems = _frame_stems(sensor_id_dir)

    if radar_stems is None:
        return [f"missing {radar_dir}"]

    if sensor_id_stems is None:
        return [f"missing {sensor_id_dir}"]

    errors = []

    if radar_stems != sensor_id_stems:
        only_radar = sorted(set(radar_stems) - set(sensor_id_stems))
        only_sensor_id = sorted(set(sensor_id_stems) - set(radar_stems))
        errors.append(
            f"{sensor_id_dir}: frame stems differ from {radar_dir} "
            f"(radar only: {only_radar[:10]}, radar_sensor_id only: {only_sensor_id[:10]})"
        )

    for stem in sorted(set(radar_stems) & set(sensor_id_stems)):
        try:
            points = np.load(os.path.join(radar_dir, f"{stem}.npy"), mmap_mode="r")
            sensor_ids = np.load(os.path.join(sensor_id_dir, f"{stem}.npy"))
            validate_radar_frame(points, sensor_ids)
        except (ValueError, OSError) as exc:
            errors.append(f"frame {stem}: {exc}")

    return errors


# ============================================================
# calibration.json metadata
# ============================================================

RADAR_CALIBRATION_ATTRIBUTES = (
    ("horizontal_fov", float),
    ("vertical_fov", float),
    ("range", float),
    ("points_per_second", int),
    ("sensor_tick", float),
    ("noise_seed", int),
)


def radar_sensor_calibration(attributes):
    """
    Per-radar entry from a spawned radar actor's attributes ({name: str}; a
    missing attribute is recorded as None).
    """

    info = {}

    for name, cast in RADAR_CALIBRATION_ATTRIBUTES:
        value = attributes.get(name)

        if value is None:
            info[name] = None
        elif cast is int:
            info[name] = int(float(value))
        else:
            info[name] = float(value)

    return info


def radar_calibration(attributes_by_sensor, T_ego_from_sensor_by_sensor):
    """
    calibration.json "radars" block: the unified storage format, the
    sensor-id map, the velocity convention and, per radar, its actual actor
    attributes + T_ego_from_sensor (the extrinsic the ego transform used).
    """

    return {
        "representation": "unified_ego_cartesian",
        "point_file": "geometry/radar/NNNNNN.npy",
        "point_format": list(RADAR_POINT_COLUMNS),
        "point_units": ["m", "m", "m", "m/s"],
        "point_dtype": "float32",
        "point_shape": "(N, 4)",
        "sensor_id_file": "geometry/radar_sensor_id/NNNNNN.npy",
        "sensor_id_dtype": "uint8",
        "sensor_id_shape": "(N,)",
        "row_aligned": True,
        "sensor_id_map": {
            str(RADAR_SENSOR_IDS[name]): name for name in RADAR_SENSOR_ORDER
        },
        "row_order": "concatenated by sensor id (0, 1, 2); CARLA detection order within a radar",
        "deduplicated": False,
        "coordinate_frame": {
            "name": "ego",
            "x": "forward",
            "y": "right",
            "z": "up",
            "units": "m",
            "transform": "p_ego = sensors[name].T_ego_from_sensor @ p_sensor (x/y/z only)",
        },
        "velocity": {
            "type": "radial_relative_velocity",
            "source": "raw CARLA RadarDetection.velocity, stored unchanged",
            "definition": "(v_target - v_radar) . LOS, LOS from the measuring radar's own origin",
            "unit": "m/s",
            "positive": "receding",
            "negative": "approaching",
            "ego_motion_compensated": False,
            "transformed": False,
        },
        "sensors": {
            name: {
                "sensor_id": RADAR_SENSOR_IDS[name],
                **radar_sensor_calibration(attributes_by_sensor[name]),
                "T_ego_from_sensor": np.asarray(
                    T_ego_from_sensor_by_sensor[name], dtype=np.float64
                ).tolist(),
            }
            for name in RADAR_SENSOR_ORDER
            if name in attributes_by_sensor
        },
    }
