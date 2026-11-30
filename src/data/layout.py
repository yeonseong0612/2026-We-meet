"""
layout.py

Route-centric paired dataset layout (pure path/marker helpers, no CARLA).

    dataset/{town}/route_{id}/
        geometry/                 canonical geometry, stored once
        conditions/{condition}/   weather-specific data (rgb_left / rgb_right)

Geometry is generated once per (town, route); every weather condition is
rendered from that exact recorded geometry (see CLAUDE.md).
"""

import json
import os
import time

from src.data.radar_io import LEGACY_RADAR_MODALITIES, RADAR_MODALITIES, RADAR_SENSOR_ORDER


GEOMETRY_DIRNAME = "geometry"
CONDITIONS_DIRNAME = "conditions"
COMPLETE_MARKER = "COMPLETE"

# Modalities stored once under geometry/ (shared by every condition).
GEOMETRY_SENSOR_EXTENSIONS = {
    "disparity": ".png",  # uint16 disparity px * 256 from the depth sensor, see src/data/disparity_io.py
    "optical_flow": ".npy",
    "semantic": ".npy",
    "lidar": ".npy",
    "lidar_channel": ".npy",  # uint8 (N,), row-aligned with lidar/, see src/data/lidar_io.py
    "radar": ".npy",  # float32 (N,4) ego frame, all 3 radars, see src/data/radar_io.py
    "radar_sensor_id": ".npy",  # uint8 (N,), row-aligned with radar/
}

# Sensors whose frames are stored under other modality names (sensor name ->
# modalities written by the collector; any other sensor writes itself). A
# frame of that sensor is complete only when all of them exist. The depth
# sensor's metric depth stays in memory (annotation) and is stored only as
# disparity. The three radars share one unified radar/ + radar_sensor_id/
# pair.
SENSOR_GEOMETRY_MODALITIES = {
    "depth": ("disparity",),
    "lidar": ("lidar", "lidar_channel"),
    **{name: RADAR_MODALITIES for name in RADAR_SENSOR_ORDER},
}

# Modalities of earlier dataset formats, still recognised in a recorded
# "geometry_sensors" list: metric depth (uint16 m * 256 PNG, superseded by
# disparity; read via src/data/depth_io.py) and the per-sensor radar
# directories (sensor-local float32 (N,4), superseded by the unified
# radar/ + radar_sensor_id/ pair; legacy radar/ is the front radar only).
LEGACY_GEOMETRY_MODALITY_EXTENSIONS = {
    "depth": ".png",
    **{name: ".npy" for name in LEGACY_RADAR_MODALITIES},
}

# What a route recorded before geometry/sequence.json had "geometry_sensors"
# (every canonical run up to then): metric depth instead of disparity, no
# lidar_channel and per-sensor radar -- all superseded later, always with
# "geometry_sensors".
LEGACY_GEOMETRY_SENSOR_EXTENSIONS = {
    "depth": ".png",
    **{
        name: extension
        for name, extension in GEOMETRY_SENSOR_EXTENSIONS.items()
        if name not in ("disparity", "lidar_channel", "radar_sensor_id")
    },
    **{name: ".npy" for name in LEGACY_RADAR_MODALITIES},
}


def geometry_modalities_for_sensors(sensor_names):
    """
    Geometry modalities written for these sensors, in order, each once
    (depth -> disparity, lidar -> lidar, lidar_channel, any radar ->
    radar, radar_sensor_id, others -> themselves).
    """

    modalities = []

    for name in sensor_names:
        for modality in SENSOR_GEOMETRY_MODALITIES.get(name, (name,)):
            if modality not in modalities:
                modalities.append(modality)

    return modalities

def geometry_sensor_extensions(sensor_names=None):
    """
    GEOMETRY_SENSOR_EXTENSIONS restricted to sensor_names (None -> all).
    The detection collection mode records no optical_flow.
    """

    if sensor_names is None:
        return dict(GEOMETRY_SENSOR_EXTENSIONS)

    wanted = set(sensor_names)

    return {
        name: extension
        for name, extension in {**LEGACY_GEOMETRY_MODALITY_EXTENSIONS, **GEOMETRY_SENSOR_EXTENSIONS}.items()
        if name in wanted
    }


def recorded_geometry_sensor_extensions(geometry_root):
    """
    Geometry modalities a route actually recorded, from geometry/
    sequence.json "geometry_sensors". Datasets written before that key
    existed (every canonical run) recorded LEGACY_GEOMETRY_SENSOR_EXTENSIONS.
    """

    path = os.path.join(geometry_root, "sequence.json")

    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            names = json.load(f).get("geometry_sensors")

        if names is not None:
            return geometry_sensor_extensions(names)

    return dict(LEGACY_GEOMETRY_SENSOR_EXTENSIONS)


# Modalities stored per weather condition.
CONDITION_SENSOR_EXTENSIONS = {
    "rgb_left": ".png",
    "rgb_right": ".png",
}


def route_root(output_root, town, route_id):
    return os.path.join(output_root, town, f"route_{route_id}")


def geometry_dir(route_root_path):
    return os.path.join(route_root_path, GEOMETRY_DIRNAME)


def condition_dir(route_root_path, condition):
    return os.path.join(route_root_path, CONDITIONS_DIRNAME, condition)


def resolve_geometry_root(sequence_path):
    """
    Map any path a tool may be given to the directory holding the shared
    geometry (calibration.json, labels/, disparity/, lidar/, pose/, ...):

        .../route_x/conditions/<cond>  -> .../route_x/geometry
        .../route_x/geometry           -> itself
        .../route_x                    -> .../route_x/geometry
        anything else (flat layout)    -> itself
    """

    path = os.path.abspath(sequence_path)
    parent = os.path.dirname(path)

    if os.path.basename(parent) == CONDITIONS_DIRNAME:
        return os.path.join(os.path.dirname(parent), GEOMETRY_DIRNAME)

    if os.path.basename(path) == GEOMETRY_DIRNAME:
        return path

    candidate = os.path.join(path, GEOMETRY_DIRNAME)

    if os.path.isdir(candidate):
        return candidate

    return path


def route_root_of(sequence_path):
    """
    The route directory that owns a condition/geometry directory (used by
    tools that delete a collected run); a flat legacy directory is its own
    root.
    """

    path = os.path.abspath(sequence_path)
    parent = os.path.dirname(path)

    if os.path.basename(parent) == CONDITIONS_DIRNAME:
        return os.path.dirname(parent)

    if os.path.basename(path) == GEOMETRY_DIRNAME:
        return parent

    return path


def resolve_condition_root(sequence_path, default_condition="day_clear"):
    """
    Map a tool-supplied path to the directory holding RGB images.

        .../route_x/conditions/<cond> -> itself
        .../route_x/geometry          -> .../route_x/conditions/<default>
        .../route_x                   -> .../route_x/conditions/<default>
        anything else (flat layout)   -> itself
    """

    path = os.path.abspath(sequence_path)
    parent = os.path.dirname(path)

    if os.path.basename(parent) == CONDITIONS_DIRNAME:
        return path

    if os.path.basename(path) == GEOMETRY_DIRNAME:
        return os.path.join(os.path.dirname(path), CONDITIONS_DIRNAME, default_condition)

    candidate = os.path.join(path, CONDITIONS_DIRNAME, default_condition)

    if os.path.isdir(candidate):
        return candidate

    return path


# ------------------------------------------------------------------
# Completion markers (condition-level resume)
# ------------------------------------------------------------------

def is_complete(directory):
    return os.path.isfile(os.path.join(directory, COMPLETE_MARKER))


def mark_complete(directory, info=None):
    os.makedirs(directory, exist_ok=True)

    payload = {"completed_at_unix": time.time()}

    if info:
        payload.update(info)

    with open(os.path.join(directory, COMPLETE_MARKER), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def clear_complete(directory):
    path = os.path.join(directory, COMPLETE_MARKER)

    if os.path.isfile(path):
        os.remove(path)
