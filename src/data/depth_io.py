"""
depth_io.py

LEGACY reader only. Final datasets store no metric depth on disk: the depth
sensor's metric depth is kept in memory for annotation and stored as stereo
disparity under geometry/disparity/ (src/data/disparity_io.py). This module
only reads routes written by the two earlier, intermediate formats:

    geometry/depth/NNNNNN.png   uint16, single channel, lossless PNG
    stored  = round(depth_m * 256)      for 0 < depth_m < 256 m
    stored  = 0                         invalid (<= 0, >= 256 m, NaN, Inf)
    depth_m = stored / 256.0            resolution 1/256 m, max 255.996 m

CARLA sky / no-hit (~1000 m) is >= 256 m and therefore stored as 0.

Datasets written before that stored float32 meters as .npy;
find_depth_file / load_depth fall back to those. Nothing here writes files.
"""

import os

import cv2
import numpy as np


DEPTH_SCALE = 256.0
DEPTH_MAX_M = 256.0
DEPTH_EXTENSION = ".png"
LEGACY_DEPTH_EXTENSION = ".npy"


def encode_depth_uint16(depth_m):
    """float metric depth [m] -> uint16 fixed point (0 = invalid)."""

    depth_m = np.asarray(depth_m, dtype=np.float64)

    valid = (
        np.isfinite(depth_m)
        & (depth_m > 0.0)
        & (depth_m < DEPTH_MAX_M)
    )

    depth_u16 = np.zeros(depth_m.shape, dtype=np.uint16)
    # [255.998, 256) m rounds to 65536; clamp so it cannot wrap to 0.
    depth_u16[valid] = np.minimum(
        np.round(depth_m[valid] * DEPTH_SCALE), 65535.0
    ).astype(np.uint16)

    return depth_u16


def decode_depth_uint16(depth_u16, invalid_value=0.0):
    """uint16 fixed point -> float32 metric depth; invalid pixels -> invalid_value."""

    depth_u16 = np.asarray(depth_u16)

    if depth_u16.dtype != np.uint16:
        raise ValueError(f"depth must be uint16, got {depth_u16.dtype}")

    depth_m = depth_u16.astype(np.float32) / np.float32(DEPTH_SCALE)

    if invalid_value != 0.0:
        depth_m[depth_u16 == 0] = invalid_value

    return depth_m


def load_depth_png(path, invalid_value=0.0):
    depth_u16 = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if depth_u16 is None:
        raise FileNotFoundError(path)

    if depth_u16.dtype != np.uint16 or depth_u16.ndim != 2:
        raise ValueError(
            f"{path}: expected single-channel uint16 depth PNG, "
            f"got {depth_u16.dtype} shape {depth_u16.shape}"
        )

    return decode_depth_uint16(depth_u16, invalid_value=invalid_value)


def find_depth_file(depth_dir, frame_id):
    """Path of frame_id's depth file: .png, else a legacy .npy, else the .png path."""

    stem = frame_id if isinstance(frame_id, str) else f"{int(frame_id):06d}"
    path = os.path.join(depth_dir, stem + DEPTH_EXTENSION)

    if not os.path.isfile(path):
        legacy = os.path.join(depth_dir, stem + LEGACY_DEPTH_EXTENSION)

        if os.path.isfile(legacy):
            return legacy

    return path


def load_depth(path, invalid_value=0.0):
    """
    float32 metric depth from a depth .png, or a legacy float32 .npy (whose
    sky / far pixels keep their stored ~1000 m; invalid_value does not apply).
    """

    if str(path).endswith(LEGACY_DEPTH_EXTENSION):
        return np.load(path).astype(np.float32)

    return load_depth_png(path, invalid_value=invalid_value)
