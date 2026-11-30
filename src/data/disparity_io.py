"""
disparity_io.py

On-disk stereo disparity ground truth (KITTI-style fixed point), shared by
the collector, calibration metadata and every offline reader:

    geometry/disparity/NNNNNN.png   uint16, single channel, lossless PNG
    stored       = round(disparity_px * 256)   for 0 < disparity_px <= 192
    stored       = 0                           invalid
    disparity_px = stored / 256.0              resolution 1/256 px

disparity_px = fx * baseline / Z for the rectified rgb_left / rgb_right
pair: Z is the left camera's planar (optical-axis) metric depth from the
CARLA depth camera, which is mounted at the rgb_left pose with the same
intrinsics. Invalid: Z not finite or <= 0, CARLA sky / no-hit (Z at the
1000 m far plane), and disparity > 192 px (Z < fx * baseline / 192) --
never clipped to 192.

Only the disk representation changes: annotation / occlusion keep using
the live float32 metric depth from src.data.collector.depth_to_numpy.
Datasets written before this format stored metric depth under
geometry/depth/ (see src/data/depth_io.py, now a legacy reader only).
"""

import os

import cv2
import numpy as np


DISPARITY_MODALITY = "disparity"
DISPARITY_EXTENSION = ".png"
DISPARITY_SCALE = 256.0
MAX_DISPARITY_PX = 192.0
DISPARITY_INVALID = 0

# depth_to_numpy's full-scale value: CARLA encodes sky / no-hit as the
# all-ones 24-bit code, which decodes to exactly this far-plane depth.
CARLA_DEPTH_FAR_M = 1000.0

# Rectification checks on the live calibration. Calibration extrinsics come
# from float32 world transforms (~1e-3 m spacing at 1e4 m coordinates), so
# these only reject a real misalignment, not float noise.
RECTIFICATION_TRANSLATION_TOL_M = 5e-3
RECTIFICATION_ROTATION_TOL = 1e-3


# ============================================================
# Depth -> disparity, encode / decode
# ============================================================

def depth_to_disparity(depth_m, fx, baseline_m):
    """
    float64 disparity [px] of a metric z-depth map; invalid pixels -> 0.0.
    Invalid: non-finite or <= 0 depth, sky / no-hit (>= CARLA_DEPTH_FAR_M),
    disparity outside (0, MAX_DISPARITY_PX].
    """

    depth_m = np.asarray(depth_m, dtype=np.float64)

    valid = (
        np.isfinite(depth_m)
        & (depth_m > 0.0)
        & (depth_m < CARLA_DEPTH_FAR_M)
    )

    disparity = np.zeros(depth_m.shape, dtype=np.float64)
    disparity[valid] = float(fx) * float(baseline_m) / depth_m[valid]

    disparity[~valid_disparity_mask(disparity)] = 0.0

    return disparity


def valid_disparity_mask(disparity_px):
    disparity_px = np.asarray(disparity_px, dtype=np.float64)

    return (
        np.isfinite(disparity_px)
        & (disparity_px > 0.0)
        & (disparity_px <= MAX_DISPARITY_PX)
    )


def encode_disparity_uint16(disparity_px):
    """float disparity [px] -> uint16 fixed point (0 = invalid, > 192 px invalid, not clipped)."""

    disparity_px = np.asarray(disparity_px, dtype=np.float64)
    valid = valid_disparity_mask(disparity_px)

    # max: round(192 * 256) = 49152, always fits uint16.
    disparity_u16 = np.zeros(disparity_px.shape, dtype=np.uint16)
    disparity_u16[valid] = np.round(disparity_px[valid] * DISPARITY_SCALE).astype(np.uint16)

    return disparity_u16


def decode_disparity_uint16(disparity_u16, invalid_value=0.0):
    """uint16 fixed point -> float32 disparity [px]; invalid pixels -> invalid_value."""

    disparity_u16 = np.asarray(disparity_u16)

    if disparity_u16.dtype != np.uint16:
        raise ValueError(f"disparity must be uint16, got {disparity_u16.dtype}")

    disparity_px = disparity_u16.astype(np.float32) / np.float32(DISPARITY_SCALE)

    if invalid_value != 0.0:
        disparity_px[disparity_u16 == 0] = invalid_value

    return disparity_px


def save_disparity_png(path, disparity_px):
    disparity_u16 = encode_disparity_uint16(disparity_px)

    if disparity_u16.ndim != 2:
        raise ValueError(f"disparity must be HxW, got shape {disparity_u16.shape}")

    if not cv2.imwrite(str(path), disparity_u16):
        raise IOError(f"failed to write disparity PNG: {path}")

    return disparity_u16


def load_disparity_png(path, invalid_value=0.0):
    disparity_u16 = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if disparity_u16 is None:
        raise FileNotFoundError(path)

    if disparity_u16.dtype != np.uint16 or disparity_u16.ndim != 2:
        raise ValueError(
            f"{path}: expected single-channel uint16 disparity PNG, "
            f"got {disparity_u16.dtype} shape {disparity_u16.shape}"
        )

    return decode_disparity_uint16(disparity_u16, invalid_value=invalid_value)


def disparity_path(geometry_root, frame_id):
    stem = frame_id if isinstance(frame_id, str) else f"{int(frame_id):06d}"

    return os.path.join(geometry_root, DISPARITY_MODALITY, stem + DISPARITY_EXTENSION)


def disparity_to_depth(disparity_px, fx, baseline_m, invalid_value=np.inf):
    """Metric z-depth Z = fx * baseline / d of a decoded disparity map (d == 0 -> invalid_value)."""

    disparity_px = np.asarray(disparity_px, dtype=np.float64)
    valid = disparity_px > 0.0

    depth_m = np.full(disparity_px.shape, invalid_value, dtype=np.float64)
    depth_m[valid] = float(fx) * float(baseline_m) / disparity_px[valid]

    return depth_m


def quantize_depth_via_disparity(depth_m, fx, baseline_m, invalid_value=0.0):
    """Metric depth as it reads back from geometry/disparity (encode -> decode -> Z)."""

    disparity = decode_disparity_uint16(encode_disparity_uint16(depth_to_disparity(depth_m, fx, baseline_m)))

    return disparity_to_depth(disparity, fx, baseline_m, invalid_value=invalid_value)


def disparity_to_color(disparity_px, max_disparity_px):
    """BGR TURBO visualization, fixed 0..max_disparity_px scale (near = high), invalid (0) black."""

    disparity_px = np.nan_to_num(np.asarray(disparity_px, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    u8 = (np.clip(disparity_px, 0.0, max_disparity_px) / max_disparity_px * 255.0).astype(np.uint8)
    color = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    color[disparity_px <= 0.0] = 0

    return color


# ============================================================
# Stereo parameters + calibration.json metadata
# ============================================================

def stereo_parameters_from_cfg(cfg):
    """
    (fx [px], baseline [m]) of the rig as spawned (src/sensors/camera.py):
    fx from the shared camera WIDTH / FOV, baseline = RIGHT_Y - LEFT_Y of the
    two spawn transforms.
    """

    from src.data.calibration import camera_intrinsic_matrix

    camera = cfg.SENSOR.CAMERA
    K = camera_intrinsic_matrix(camera.WIDTH, camera.HEIGHT, camera.FOV)

    return float(K[0, 0]), float(cfg.SENSOR.STEREO.RIGHT_Y - cfg.SENSOR.STEREO.LEFT_Y)


def _same_intrinsics(a, b):
    keys = ("width", "height", "fx", "fy", "cx", "cy")

    return all(abs(float(a[k]) - float(b[k])) <= 1e-9 * max(1.0, abs(float(a[k]))) for k in keys)


def rectification_errors(calibration, baseline_m=None, depth_camera="depth"):
    """
    List of reasons the calibration is NOT a rectified horizontal stereo pair
    usable with d = fx * B / Z (empty = OK): identical left/right (and depth)
    intrinsics, fx == fy, T_left_from_right_cv with identity rotation and a
    pure +x translation (== baseline_m when given), depth camera at the
    rgb_left pose.
    """

    errors = []
    cameras = calibration.get("cameras", {})
    stereo = calibration.get("stereo", {})
    left_name = stereo.get("left_camera", "rgb_left")
    right_name = stereo.get("right_camera", "rgb_right")

    if left_name not in cameras or right_name not in cameras or "T_left_from_right_cv" not in stereo:
        return [f"calibration has no {left_name}/{right_name} stereo pair"]

    left, right = cameras[left_name], cameras[right_name]

    if not _same_intrinsics(left, right):
        errors.append(f"{left_name} / {right_name} intrinsics differ")

    if abs(float(left["fx"]) - float(left["fy"])) > 1e-9 * float(left["fx"]):
        errors.append(f"{left_name} fx != fy")

    T = np.asarray(stereo["T_left_from_right_cv"], dtype=np.float64)
    rotation_error = float(np.max(np.abs(T[:3, :3] - np.eye(3))))

    if rotation_error > RECTIFICATION_ROTATION_TOL:
        errors.append(f"left/right relative rotation {rotation_error:.2e} > {RECTIFICATION_ROTATION_TOL}")

    tx, ty, tz = (float(v) for v in T[:3, 3])

    if tx <= 0.0 or max(abs(ty), abs(tz)) > RECTIFICATION_TRANSLATION_TOL_M:
        errors.append(f"right camera not on the left camera's +x axis (t_cv = {tx:.6f}, {ty:.6f}, {tz:.6f})")

    if baseline_m is not None and abs(tx - float(baseline_m)) > RECTIFICATION_TRANSLATION_TOL_M:
        errors.append(f"measured baseline {tx:.6f} m != rig baseline {float(baseline_m):.6f} m")

    if depth_camera in cameras:
        depth = cameras[depth_camera]

        if not _same_intrinsics(left, depth):
            errors.append(f"{depth_camera} intrinsics differ from {left_name}")

        T_left = np.asarray(left["T_ego_from_camera"], dtype=np.float64)
        T_depth = np.asarray(depth["T_ego_from_camera"], dtype=np.float64)

        if (
            float(np.max(np.abs(T_left[:3, 3] - T_depth[:3, 3]))) > RECTIFICATION_TRANSLATION_TOL_M
            or float(np.max(np.abs(T_left[:3, :3] - T_depth[:3, :3]))) > RECTIFICATION_ROTATION_TOL
        ):
            errors.append(f"{depth_camera} camera is not at the {left_name} pose")

    return errors


def disparity_calibration(calibration, cfg):
    """
    calibration.json "disparity" entry: the encoding plus the fx / baseline
    every geometry/disparity PNG was generated with. fx is the live
    rgb_left intrinsic, baseline the rig's spawn baseline (cfg.SENSOR.STEREO),
    cross-checked against the live calibration by rectification_errors().
    """

    cfg_fx, baseline_m = stereo_parameters_from_cfg(cfg)
    left_name = calibration.get("stereo", {}).get("left_camera", "rgb_left")
    fx = float(calibration["cameras"][left_name]["fx"]) if left_name in calibration.get("cameras", {}) else cfg_fx

    errors = rectification_errors(calibration, baseline_m=baseline_m)

    if abs(fx - cfg_fx) > 1e-6 * cfg_fx:
        errors.append(f"live {left_name} fx {fx} != configured fx {cfg_fx}")

    return {
        "representation": "disparity",
        "unit": "pixel",
        "file": "geometry/disparity/NNNNNN.png",
        "format": "png",
        "dtype": "uint16",
        "scale": DISPARITY_SCALE,
        "encoding": "stored = round(disparity_px * 256); disparity_px = stored / 256",
        "max_disparity_px": MAX_DISPARITY_PX,
        "invalid_value": DISPARITY_INVALID,
        "formula": "d = fx * baseline / Z",
        "reference_camera": left_name,
        "depth_source": "sensor.camera.depth planar z-depth at the rgb_left pose",
        "fx_px": fx,
        "fx_source": f"calibration.json cameras.{left_name}.fx",
        "baseline_m": baseline_m,
        "baseline_source": "cfg.SENSOR.STEREO.RIGHT_Y - LEFT_Y (camera spawn transforms)",
        "baseline_measured_m": float(calibration.get("stereo", {}).get("baseline_x_cv_m", float("nan"))),
        "fx_baseline_px_m": fx * baseline_m,
        "min_valid_depth_m": fx * baseline_m / MAX_DISPARITY_PX,
        "invalid_rules": [
            "depth not finite or <= 0",
            f"CARLA sky / no-hit (depth >= {CARLA_DEPTH_FAR_M:g} m far plane)",
            f"disparity > {MAX_DISPARITY_PX:g} px (depth < min_valid_depth_m), not clipped",
            "disparity that rounds to 0 (< 1/512 px)",
        ],
        "rectified": not errors,
        "rectification_errors": errors,
    }
