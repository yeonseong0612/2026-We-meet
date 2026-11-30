#!/usr/bin/env python3

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


# ------------------------------------------------------------
# Nominal sensor rig
# CARLA ego coordinate:
#   x = forward
#   y = right
#   z = up
# ------------------------------------------------------------

CAMERA_WIDTH = 1024
CAMERA_HEIGHT = 768
CAMERA_FOV_DEG = 60.0

FX = 886.8100134752652
FY = 886.8100134752652
CX = 512.0
CY = 384.0

STEREO_BASELINE_M = 0.24


def T_xyz_yaw(x: float, y: float, z: float, yaw_deg: float = 0.0):
    """Rigid transform T_ego_from_sensor for CARLA coordinates."""
    yaw = math.radians(yaw_deg)
    c = math.cos(yaw)
    s = math.sin(yaw)

    return [
        [c, -s, 0.0, x],
        [s,  c, 0.0, y],
        [0.0, 0.0, 1.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ]


# Nominal transforms used by the dataset generator.
NOMINAL_TRANSFORMS = {
    "rgb_left": T_xyz_yaw(2.0, -0.12, 1.35),
    "rgb_right": T_xyz_yaw(2.0, +0.12, 1.35),

    # depth / semantic are colocated with rgb_left
    "depth": T_xyz_yaw(2.0, -0.12, 1.35),
    "semantic": T_xyz_yaw(2.0, -0.12, 1.35),

    "lidar": T_xyz_yaw(1.5, 0.0, 1.60),

    "radar": T_xyz_yaw(2.3, 0.0, 0.70),

    # Matches the orientation convention observed in the original
    # calibration files.
    "radar_front_left": T_xyz_yaw(2.0, -0.9, 0.50, -45.0),
    "radar_front_right": T_xyz_yaw(2.0, +0.9, 0.50, +45.0),
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_source_transform(calib: dict, sensor_name: str):
    """Prefer the common sensors section in the original full calibration."""
    return np.asarray(
        calib["sensors"][sensor_name]["T_ego_from_sensor"],
        dtype=np.float64,
    )


def rotation_error_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    R = R_a @ R_b.T
    value = (np.trace(R) - 1.0) / 2.0
    value = np.clip(value, -1.0, 1.0)
    return float(np.degrees(np.arccos(value)))


def validate_source_calibrations(
    files: list[Path],
    translation_tol_m: float,
    rotation_tol_deg: float,
):
    """
    Check every original route calibration against the nominal rig.

    This does NOT modify source calibration files.
    """
    print(f"[INFO] Found {len(files)} original calibration files")

    if not files:
        raise RuntimeError("No route-level calibration.json files found")

    failures = []
    max_translation = {}
    max_rotation = {}

    for sensor, T_nominal_list in NOMINAL_TRANSFORMS.items():
        T_nominal = np.asarray(T_nominal_list, dtype=np.float64)

        max_t = 0.0
        max_r = 0.0
        max_t_path = None
        max_r_path = None

        for path in files:
            calib = load_json(path)

            try:
                T_actual = get_source_transform(calib, sensor)
            except KeyError as e:
                failures.append(
                    f"{path}: missing transform for sensor {sensor}: {e}"
                )
                continue

            if T_actual.shape != (4, 4):
                failures.append(
                    f"{path}: {sensor} transform shape={T_actual.shape}, expected (4,4)"
                )
                continue

            t_error = float(
                np.linalg.norm(T_actual[:3, 3] - T_nominal[:3, 3])
            )

            r_error = rotation_error_deg(
                T_actual[:3, :3],
                T_nominal[:3, :3],
            )

            if t_error > max_t:
                max_t = t_error
                max_t_path = path

            if r_error > max_r:
                max_r = r_error
                max_r_path = path

            if t_error > translation_tol_m:
                failures.append(
                    f"{path}: {sensor} translation error "
                    f"{t_error * 1000:.6f} mm"
                )

            if r_error > rotation_tol_deg:
                failures.append(
                    f"{path}: {sensor} rotation error "
                    f"{r_error:.9f} deg"
                )

        max_translation[sensor] = (max_t, max_t_path)
        max_rotation[sensor] = (max_r, max_r_path)

    print()
    print("========== MAX DEVIATION FROM NOMINAL RIG ==========")

    for sensor in NOMINAL_TRANSFORMS:
        t, t_path = max_translation[sensor]
        r, r_path = max_rotation[sensor]

        print(
            f"{sensor:20s} "
            f"translation={t * 1000:9.6f} mm   "
            f"rotation={r:11.8f} deg"
        )

    # Check camera model consistency too.
    ref = load_json(files[0])

    ref_camera = ref["cameras"]["rgb_left"]

    scalar_checks = {
        "width": ref_camera["width"],
        "height": ref_camera["height"],
        "fov_deg": ref_camera["fov_deg"],
        "fx": ref_camera["fx"],
        "fy": ref_camera["fy"],
        "cx": ref_camera["cx"],
        "cy": ref_camera["cy"],
    }

    for path in files:
        calib = load_json(path)

        for cam_name in ["rgb_left", "rgb_right", "depth", "semantic"]:
            cam = calib["cameras"][cam_name]

            for key, reference_value in scalar_checks.items():
                actual = cam[key]

                if isinstance(reference_value, (int, float)):
                    if not math.isclose(
                        float(actual),
                        float(reference_value),
                        rel_tol=1e-9,
                        abs_tol=1e-9,
                    ):
                        failures.append(
                            f"{path}: {cam_name}.{key}: "
                            f"{actual} != {reference_value}"
                        )
                elif actual != reference_value:
                    failures.append(
                        f"{path}: {cam_name}.{key}: "
                        f"{actual} != {reference_value}"
                    )

    # Check measured stereo baseline stays close to 0.24 m.
    baseline_values = []

    for path in files:
        calib = load_json(path)

        if "stereo" in calib and "baseline_m" in calib["stereo"]:
            baseline = float(calib["stereo"]["baseline_m"])
            baseline_values.append((path, baseline))

            if abs(baseline - STEREO_BASELINE_M) > translation_tol_m:
                failures.append(
                    f"{path}: stereo baseline={baseline:.9f} m, "
                    f"nominal={STEREO_BASELINE_M:.9f} m"
                )

    if baseline_values:
        values = [x[1] for x in baseline_values]

        print()
        print("========== STEREO BASELINE ==========")
        print(f"nominal : {STEREO_BASELINE_M:.9f} m")
        print(f"minimum : {min(values):.9f} m")
        print(f"maximum : {max(values):.9f} m")
        print(
            f"span    : {(max(values) - min(values)) * 1000:.6f} mm"
        )

    if failures:
        print()
        print("========== VALIDATION FAILED ==========")

        for item in failures[:50]:
            print("[FAIL]", item)

        if len(failures) > 50:
            print(f"... {len(failures) - 50} additional failures")

        raise RuntimeError(
            f"{len(failures)} calibration validation error(s)"
        )

    print()
    print("[PASS] All route calibrations are consistent with the nominal rig.")


def make_compact_calibration(reference: dict) -> dict:
    """
    Create the compact global calibration.

    Original route-level calibration files are preserved separately.
    """

    # Preserve detailed sensor acquisition parameters from the original
    # calibration where they are useful.
    lidar_src = reference["lidars"]["lidar"]
    radar_src = reference["radars"]

    return {
        "schema": "carla_multisensor_calibration_v1",

        "scope": "global_sensor_rig",

        "coordinate_systems": {
            "ego": {
                "convention": "CARLA",
                "x": "forward",
                "y": "right",
                "z": "up",
                "units": "m",
            },
            "camera_cv": {
                "x": "right",
                "y": "down",
                "z": "forward",
            },
            "transform_convention": (
                "p_A = T_A_from_B @ p_B"
            ),
            "T_camera_cv_from_carla": [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        },

        "camera_model": {
            "model": "pinhole",
            "width": CAMERA_WIDTH,
            "height": CAMERA_HEIGHT,
            "fov_deg": CAMERA_FOV_DEG,
            "fx": FX,
            "fy": FY,
            "cx": CX,
            "cy": CY,
            "K": [
                [FX, 0.0, CX],
                [0.0, FY, CY],
                [0.0, 0.0, 1.0],
            ],
            "distortion": "none",
        },

        "sensors": {
            "rgb_left": {
                "type": "camera_rgb",
                "camera_model": "camera_model",
                "T_ego_from_sensor": NOMINAL_TRANSFORMS["rgb_left"],
            },

            "rgb_right": {
                "type": "camera_rgb",
                "camera_model": "camera_model",
                "T_ego_from_sensor": NOMINAL_TRANSFORMS["rgb_right"],
            },

            "depth": {
                "type": "camera_depth",
                "camera_model": "camera_model",
                "aligned_to": "rgb_left",
            },

            "semantic": {
                "type": "camera_semantic",
                "camera_model": "camera_model",
                "aligned_to": "rgb_left",
            },

            "lidar": {
                "type": "lidar",
                "T_ego_from_sensor": NOMINAL_TRANSFORMS["lidar"],
                "channels": int(lidar_src["channels"]),
                "points_per_second": int(
                    lidar_src["points_per_second"]
                ),
                "rotation_frequency_hz": float(
                    lidar_src["rotation_frequency"]
                ),
                "horizontal_fov_deg": float(
                    lidar_src["horizontal_fov"]
                ),
                "upper_fov_deg": float(lidar_src["upper_fov"]),
                "lower_fov_deg": float(lidar_src["lower_fov"]),
                "range_m": float(lidar_src["range"]),
                "sensor_tick_s": float(lidar_src["sensor_tick"]),
            },

            "radar": {
                "type": "radar",
                "sensor_id": 0,
                "T_ego_from_sensor": NOMINAL_TRANSFORMS["radar"],
                "horizontal_fov_deg": 60.0,
                "vertical_fov_deg": 20.0,
                "range_m": 120.0,
                "points_per_second": 100000,
                "sensor_tick_s": 0.1,
            },

            "radar_front_left": {
                "type": "radar",
                "sensor_id": 1,
                "T_ego_from_sensor": (
                    NOMINAL_TRANSFORMS["radar_front_left"]
                ),
                "horizontal_fov_deg": 90.0,
                "vertical_fov_deg": 20.0,
                "range_m": 60.0,
                "points_per_second": 60000,
                "sensor_tick_s": 0.1,
            },

            "radar_front_right": {
                "type": "radar",
                "sensor_id": 2,
                "T_ego_from_sensor": (
                    NOMINAL_TRANSFORMS["radar_front_right"]
                ),
                "horizontal_fov_deg": 90.0,
                "vertical_fov_deg": 20.0,
                "range_m": 60.0,
                "points_per_second": 60000,
                "sensor_tick_s": 0.1,
            },
        },

        "stereo": {
            "left_camera": "rgb_left",
            "right_camera": "rgb_right",
            "rectified": True,
            "baseline_m": STEREO_BASELINE_M,
            "disparity_convention": "d = fx * baseline / Z",
        },

        "data_format": {
            "lidar": {
                "file": "geometry/lidar/NNNNNN.npy",
                "dtype": "float32",
                "shape": "(N, 4)",
                "columns": [
                    "x_sensor",
                    "y_sensor",
                    "z_sensor",
                    "intensity",
                ],
                "coordinate_frame": "lidar sensor local",
                "channel_file": (
                    "geometry/lidar_channel/NNNNNN.npy"
                ),
                "channel_dtype": "uint8",
            },

            "radar": {
                "file": "geometry/radar/NNNNNN.npy",
                "dtype": "float32",
                "shape": "(N, 4)",
                "columns": [
                    "x_ego",
                    "y_ego",
                    "z_ego",
                    "radial_velocity",
                ],
                "coordinate_frame": "ego",
                "radial_velocity_unit": "m/s",
                "radial_velocity_sign": {
                    "positive": "receding",
                    "negative": "approaching",
                },
                "radial_velocity_ego_motion_compensated": False,
                "sensor_id_file": (
                    "geometry/radar_sensor_id/NNNNNN.npy"
                ),
                "sensor_id_dtype": "uint8",
                "sensor_id_map": {
                    "0": "radar",
                    "1": "radar_front_left",
                    "2": "radar_front_right",
                },
            },

            "disparity": {
                "file": "geometry/disparity/NNNNNN.png",
                "format": "png",
                "dtype": "uint16",
                "scale": 256.0,
                "invalid_value": 0,
                "reference_camera": "rgb_left",
                "baseline_m": STEREO_BASELINE_M,
                "fx_px": FX,
            },
        },

        "notes": {
            "calibration_scope": (
                "The same nominal sensor rig is used for all "
                "Towns and routes."
            ),
            "route_calibrations": (
                "Original per-route geometry/calibration.json "
                "files are preserved for audit and validation."
            ),
            "nominal_extrinsics": (
                "Global transforms use configured nominal sensor "
                "mounting values instead of CARLA spawn-time "
                "floating-point perturbations."
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(
            "/home/gpuadmin/Dataset/carla/detection_final"
        ),
    )

    parser.add_argument(
        "--translation-tol-mm",
        type=float,
        default=1.0,
        help="Allowed deviation from nominal sensor translation.",
    )

    parser.add_argument(
        "--rotation-tol-deg",
        type=float,
        default=0.01,
        help="Allowed deviation from nominal sensor rotation.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing global calibration.json.",
    )

    args = parser.parse_args()

    root = args.dataset_root.resolve()

    source_files = sorted(
        p for p in root.glob(
            "Town*/route_*/geometry/calibration.json"
        )
        if p.is_file()
    )

    if not source_files:
        raise SystemExit(
            f"No route calibration files found under {root}"
        )

    output = root / "calibration.json"

    if output.exists() and not args.force:
        raise SystemExit(
            f"{output} already exists. "
            f"Use --force to overwrite."
        )

    validate_source_calibrations(
        source_files,
        translation_tol_m=args.translation_tol_mm / 1000.0,
        rotation_tol_deg=args.rotation_tol_deg,
    )

    reference = load_json(source_files[0])

    compact = make_compact_calibration(reference)

    with output.open("w", encoding="utf-8") as f:
        json.dump(
            compact,
            f,
            indent=2,
            ensure_ascii=False,
        )
        f.write("\n")

    print()
    print("==============================================")
    print("GLOBAL CALIBRATION CREATED")
    print("==============================================")
    print(f"Output : {output}")
    print(f"Sources: {len(source_files)} route calibrations")
    print()
    print("Original route calibration files were NOT modified.")


if __name__ == "__main__":
    main()
