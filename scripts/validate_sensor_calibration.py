#!/usr/bin/env python3

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# Helpers
# ============================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def as_T(x):
    T = np.asarray(x, dtype=np.float64)

    if T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transform, got {T.shape}")

    return T


def transform_points(T, xyz):
    """
    xyz: (N,3)
    T  : 4x4

    return: (N,3)
    """
    if len(xyz) == 0:
        return np.empty((0, 3), dtype=np.float64)

    xyz = np.asarray(xyz, dtype=np.float64)

    ones = np.ones(
        (xyz.shape[0], 1),
        dtype=np.float64,
    )

    p = np.concatenate(
        [xyz, ones],
        axis=1,
    )

    out = (T @ p.T).T

    return out[:, :3]


def rotation_error_metrics(T):
    R = T[:3, :3]

    orth_error = float(
        np.linalg.norm(
            R.T @ R - np.eye(3),
            ord="fro",
        )
    )

    det = float(np.linalg.det(R))

    return orth_error, det


def inverse_consistency(T_ab, T_ba):
    I = T_ab @ T_ba

    return float(
        np.max(
            np.abs(I - np.eye(4))
        )
    )


# ============================================================
# Projection
# ============================================================

def project_ego_to_camera(
    xyz_ego,
    T_camera_from_ego,
    T_cv_from_carla,
    K,
    width,
    height,
):
    """
    Ego CARLA coordinates:
        x forward
        y right
        z up

    Camera local CARLA:
        x forward
        y right
        z up

    Camera CV:
        x right
        y down
        z forward
    """

    if len(xyz_ego) == 0:
        return (
            np.empty((0, 2)),
            np.empty((0,), dtype=bool),
            np.empty((0,)),
        )

    p_cam_carla = transform_points(
        T_camera_from_ego,
        xyz_ego,
    )

    p_cam_cv = transform_points(
        T_cv_from_carla,
        p_cam_carla,
    )

    z = p_cam_cv[:, 2]

    valid_z = (
        np.isfinite(z)
        & (z > 1e-6)
    )

    uv = np.full(
        (len(xyz_ego), 2),
        np.nan,
        dtype=np.float64,
    )

    valid_idx = np.where(valid_z)[0]

    if len(valid_idx):
        p = p_cam_cv[valid_idx]

        uv_h = (
            K @ p.T
        ).T

        uv[valid_idx, 0] = (
            uv_h[:, 0]
            / uv_h[:, 2]
        )

        uv[valid_idx, 1] = (
            uv_h[:, 1]
            / uv_h[:, 2]
        )

    in_image = (
        valid_z
        & np.isfinite(uv[:, 0])
        & np.isfinite(uv[:, 1])
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < height)
    )

    return uv, in_image, z


# ============================================================
# Radar geometry check
# ============================================================

def radar_local_geometry_check(
    xyz_ego,
    T_sensor_from_ego,
    horizontal_fov_deg,
    vertical_fov_deg,
    range_m,
    angle_tol_deg=0.25,
    range_tol_m=0.25,
):
    """
    Convert unified ego radar points back into their original
    radar-local coordinate system.

    CARLA radar local:
        x forward
        y right
        z up
    """

    if len(xyz_ego) == 0:
        return {
            "count": 0,
            "finite_ratio": 1.0,
            "range_valid_ratio": 1.0,
            "horizontal_valid_ratio": 1.0,
            "vertical_valid_ratio": 1.0,
            "all_valid_ratio": 1.0,
            "max_range_m": 0.0,
            "max_abs_azimuth_deg": 0.0,
            "max_abs_elevation_deg": 0.0,
        }

    p = transform_points(
        T_sensor_from_ego,
        xyz_ego,
    )

    x = p[:, 0]
    y = p[:, 1]
    z = p[:, 2]

    finite = np.isfinite(p).all(axis=1)

    rng = np.linalg.norm(
        p,
        axis=1,
    )

    azimuth = np.degrees(
        np.arctan2(y, x)
    )

    horizontal_dist = np.sqrt(
        x * x + y * y
    )

    elevation = np.degrees(
        np.arctan2(
            z,
            horizontal_dist,
        )
    )

    range_valid = (
        rng <= range_m + range_tol_m
    )

    h_valid = (
        np.abs(azimuth)
        <= horizontal_fov_deg / 2.0
        + angle_tol_deg
    )

    v_valid = (
        np.abs(elevation)
        <= vertical_fov_deg / 2.0
        + angle_tol_deg
    )

    # Radar detections should be in front of the sensor.
    forward_valid = x > 0

    all_valid = (
        finite
        & range_valid
        & h_valid
        & v_valid
        & forward_valid
    )

    return {
        "count": int(len(p)),

        "finite_ratio": float(
            finite.mean()
        ),

        "range_valid_ratio": float(
            range_valid.mean()
        ),

        "horizontal_valid_ratio": float(
            h_valid.mean()
        ),

        "vertical_valid_ratio": float(
            v_valid.mean()
        ),

        "all_valid_ratio": float(
            all_valid.mean()
        ),

        "max_range_m": float(
            np.nanmax(rng)
        ),

        "max_abs_azimuth_deg": float(
            np.nanmax(
                np.abs(azimuth)
            )
        ),

        "max_abs_elevation_deg": float(
            np.nanmax(
                np.abs(elevation)
            )
        ),
    }


# ============================================================
# Visualization
# ============================================================

RADAR_COLORS = {
    0: (0, 0, 255),
    1: (255, 0, 255),
    2: (255, 255, 0),
}


def draw_projection(
    image,
    lidar_uv,
    lidar_mask,
    radar_uv,
    radar_mask,
    radar_ids,
):
    out = image.copy()

    # LiDAR
    lidar_points = lidar_uv[lidar_mask]

    # Keep visualization readable.
    if len(lidar_points) > 8000:
        step = int(
            math.ceil(
                len(lidar_points) / 8000
            )
        )
        lidar_points = lidar_points[::step]

    for u, v in lidar_points:
        cv2.circle(
            out,
            (int(round(u)), int(round(v))),
            1,
            (0, 255, 0),
            -1,
            lineType=cv2.LINE_AA,
        )

    # Radar
    valid_indices = np.where(
        radar_mask
    )[0]

    for idx in valid_indices:
        u, v = radar_uv[idx]

        sid = int(radar_ids[idx])

        color = RADAR_COLORS.get(
            sid,
            (255, 255, 255),
        )

        cv2.circle(
            out,
            (int(round(u)), int(round(v))),
            4,
            color,
            -1,
            lineType=cv2.LINE_AA,
        )

    cv2.putText(
        out,
        "LiDAR",
        (15, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        out,
        "Radar center / left / right",
        (15, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return out


# ============================================================
# Calibration validation
# ============================================================

def validate_calibration(calib):
    issues = []

    sensors = calib["sensors"]

    sensor_names = [
        "rgb_left",
        "rgb_right",
        "lidar",
        "radar",
        "radar_front_left",
        "radar_front_right",
    ]

    for name in sensor_names:
        if name not in sensors:
            issues.append(
                f"missing sensor: {name}"
            )
            continue

        s = sensors[name]

        T_ego = as_T(
            s["T_ego_from_sensor"]
        )

        orth, det = rotation_error_metrics(
            T_ego
        )

        if orth > 1e-3:
            issues.append(
                f"{name}: rotation orthogonality "
                f"error={orth:.3e}"
            )

        if abs(det - 1.0) > 1e-3:
            issues.append(
                f"{name}: det(R)={det:.8f}"
            )

        if "T_sensor_from_ego" in s:
            T_inv = as_T(
                s["T_sensor_from_ego"]
            )

            inv_err = inverse_consistency(
                T_ego,
                T_inv,
            )

            if inv_err > 1e-3:
                issues.append(
                    f"{name}: inverse error="
                    f"{inv_err:.3e}"
                )

    # Stereo sanity
    if "stereo" in calib:
        baseline = float(
            calib["stereo"]["baseline_m"]
        )

        if not (
            0.23 <= baseline <= 0.25
        ):
            issues.append(
                f"unexpected stereo baseline: "
                f"{baseline}"
            )

    return issues


# ============================================================
# Frame processing
# ============================================================

def find_common_frames(route, condition):
    rgb = (
        route
        / "conditions"
        / condition
        / "rgb_left"
    )

    lidar = (
        route
        / "geometry"
        / "lidar"
    )

    radar = (
        route
        / "geometry"
        / "radar"
    )

    radar_id = (
        route
        / "geometry"
        / "radar_sensor_id"
    )

    rgb_ids = {
        p.stem
        for p in rgb.glob("*.png")
    }

    lidar_ids = {
        p.stem
        for p in lidar.glob("*.npy")
    }

    radar_ids = {
        p.stem
        for p in radar.glob("*.npy")
    }

    sid_ids = {
        p.stem
        for p in radar_id.glob("*.npy")
    }

    common = sorted(
        rgb_ids
        & lidar_ids
        & radar_ids
        & sid_ids
    )

    return common


def choose_evenly_spaced(items, n):
    if len(items) <= n:
        return items

    idx = np.linspace(
        0,
        len(items) - 1,
        n,
        dtype=int,
    )

    return [
        items[i]
        for i in idx
    ]


def process_frame(
    route,
    town_name,
    route_name,
    frame,
    condition,
    calib,
    output_dir,
    visualize,
):
    rgb_path = (
        route
        / "conditions"
        / condition
        / "rgb_left"
        / f"{frame}.png"
    )

    lidar_path = (
        route
        / "geometry"
        / "lidar"
        / f"{frame}.npy"
    )

    radar_path = (
        route
        / "geometry"
        / "radar"
        / f"{frame}.npy"
    )

    radar_id_path = (
        route
        / "geometry"
        / "radar_sensor_id"
        / f"{frame}.npy"
    )

    image = cv2.imread(
        str(rgb_path),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise RuntimeError(
            f"Cannot read {rgb_path}"
        )

    height, width = image.shape[:2]

    # --------------------------------------------------------
    # Camera calibration
    # --------------------------------------------------------

    cam = calib["cameras"]["rgb_left"]

    K = np.asarray(
        cam["K"],
        dtype=np.float64,
    )

    T_camera_from_ego = as_T(
        cam["T_camera_from_ego"]
    )

    T_cv_from_carla = as_T(
        calib["coordinate_systems"][
            "T_cv_from_carla"
        ]
    )

    # --------------------------------------------------------
    # LiDAR
    # --------------------------------------------------------

    lidar = np.load(lidar_path)

    if (
        lidar.ndim != 2
        or lidar.shape[1] < 3
    ):
        raise RuntimeError(
            f"Invalid LiDAR: {lidar_path}, "
            f"shape={lidar.shape}"
        )

    lidar_xyz_sensor = (
        lidar[:, :3]
        .astype(np.float64)
    )

    finite_lidar = np.isfinite(
        lidar_xyz_sensor
    ).all(axis=1)

    lidar_xyz_sensor = (
        lidar_xyz_sensor[finite_lidar]
    )

    T_ego_from_lidar = as_T(
        calib["sensors"]["lidar"][
            "T_ego_from_sensor"
        ]
    )

    lidar_xyz_ego = transform_points(
        T_ego_from_lidar,
        lidar_xyz_sensor,
    )

    (
        lidar_uv,
        lidar_in_image,
        lidar_cam_depth,
    ) = project_ego_to_camera(
        lidar_xyz_ego,
        T_camera_from_ego,
        T_cv_from_carla,
        K,
        width,
        height,
    )

    # --------------------------------------------------------
    # Radar
    # --------------------------------------------------------

    radar = np.load(radar_path)

    radar_ids = np.load(
        radar_id_path
    )

    if (
        radar.ndim != 2
        or radar.shape[1] < 4
    ):
        raise RuntimeError(
            f"Invalid radar: {radar_path}, "
            f"shape={radar.shape}"
        )

    if len(radar) != len(radar_ids):
        raise RuntimeError(
            f"Radar row mismatch: "
            f"{len(radar)} vs {len(radar_ids)}"
        )

    radar_xyz_ego = (
        radar[:, :3]
        .astype(np.float64)
    )

    radar_ids = (
        radar_ids
        .astype(np.int64)
        .reshape(-1)
    )

    finite_radar = np.isfinite(
        radar_xyz_ego
    ).all(axis=1)

    (
        radar_uv,
        radar_in_image,
        radar_cam_depth,
    ) = project_ego_to_camera(
        radar_xyz_ego,
        T_camera_from_ego,
        T_cv_from_carla,
        K,
        width,
        height,
    )

    # --------------------------------------------------------
    # Per-radar geometry consistency
    # --------------------------------------------------------

    radar_names = {
        0: "radar",
        1: "radar_front_left",
        2: "radar_front_right",
    }

    radar_stats = {}

    for sid, name in radar_names.items():
        mask = (
            radar_ids == sid
        )

        xyz = radar_xyz_ego[mask]

        config = (
            calib["radars"]["sensors"][name]
        )

        T_ego_from_sensor = as_T(
            config["T_ego_from_sensor"]
        )

        T_sensor_from_ego = (
            np.linalg.inv(
                T_ego_from_sensor
            )
        )

        stats = radar_local_geometry_check(
            xyz,
            T_sensor_from_ego,
            float(
                config["horizontal_fov"]
            ),
            float(
                config["vertical_fov"]
            ),
            float(
                config["range"]
            ),
        )

        radar_stats[sid] = stats

    # --------------------------------------------------------
    # Visualization
    # --------------------------------------------------------

    if visualize:
        vis = draw_projection(
            image,
            lidar_uv,
            lidar_in_image,
            radar_uv,
            radar_in_image,
            radar_ids,
        )

        vis_dir = (
            output_dir
            / "overlays"
            / town_name
            / route_name
        )

        vis_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        cv2.imwrite(
            str(
                vis_dir
                / f"{frame}_{condition}.png"
            ),
            vis,
        )

    # --------------------------------------------------------
    # Result row
    # --------------------------------------------------------

    result = {
        "town": town_name,
        "route": route_name,
        "frame": frame,

        "image_width": width,
        "image_height": height,

        "lidar_count": int(
            len(lidar_xyz_sensor)
        ),

        "lidar_in_image": int(
            lidar_in_image.sum()
        ),

        "lidar_in_image_ratio": float(
            lidar_in_image.mean()
            if len(lidar_in_image)
            else 1.0
        ),

        "radar_count": int(
            len(radar_xyz_ego)
        ),

        "radar_finite_ratio": float(
            finite_radar.mean()
            if len(finite_radar)
            else 1.0
        ),

        "radar_in_image": int(
            radar_in_image.sum()
        ),

        "radar_in_image_ratio": float(
            radar_in_image.mean()
            if len(radar_in_image)
            else 1.0
        ),
    }

    for sid, name in radar_names.items():
        stats = radar_stats[sid]

        prefix = name

        result[
            f"{prefix}_count"
        ] = stats["count"]

        result[
            f"{prefix}_fov_range_valid_ratio"
        ] = stats["all_valid_ratio"]

        result[
            f"{prefix}_max_range_m"
        ] = stats["max_range_m"]

        result[
            f"{prefix}_max_abs_azimuth_deg"
        ] = stats[
            "max_abs_azimuth_deg"
        ]

        result[
            f"{prefix}_max_abs_elevation_deg"
        ] = stats[
            "max_abs_elevation_deg"
        ]

    return result


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(
            "/home/gpuadmin/Dataset/carla/"
            "detection_final"
        ),
    )

    parser.add_argument(
        "--condition",
        default="day_clear",
    )

    parser.add_argument(
        "--samples-per-route",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/home/gpuadmin/Dataset/carla/"
            "sensor_validation"
        ),
    )

    parser.add_argument(
        "--no-visualize",
        action="store_true",
    )

    args = parser.parse_args()

    root = args.dataset_root.resolve()
    output = args.output_dir.resolve()

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    routes = sorted(
        p
        for p in root.glob(
            "Town*/route_*"
        )
        if p.is_dir()
    )

    print("=" * 72)
    print("CARLA SENSOR CALIBRATION / PROJECTION VALIDATION")
    print("=" * 72)
    print(f"Dataset          : {root}")
    print(f"Routes           : {len(routes)}")
    print(f"Condition        : {args.condition}")
    print(
        f"Samples / route  : "
        f"{args.samples_per_route}"
    )
    print(f"Output           : {output}")
    print()

    rows = []

    calibration_errors = []

    for route_idx, route in enumerate(
        routes,
        1,
    ):
        town_name = route.parent.name
        route_name = route.name

        print()
        print(
            f"[{route_idx}/{len(routes)}] "
            f"{town_name}/{route_name}"
        )

        calib_path = (
            route
            / "geometry"
            / "calibration.json"
        )

        if not calib_path.exists():
            calibration_errors.append(
                f"{town_name}/{route_name}: "
                f"missing calibration.json"
            )
            continue

        calib = load_json(
            calib_path
        )

        issues = validate_calibration(
            calib
        )

        if issues:
            for issue in issues:
                calibration_errors.append(
                    f"{town_name}/{route_name}: "
                    f"{issue}"
                )

            print(
                f"  calibration: "
                f"{len(issues)} issue(s)"
            )
        else:
            print(
                "  calibration: PASS"
            )

        frames = find_common_frames(
            route,
            args.condition,
        )

        if not frames:
            print(
                "  no common RGB/LiDAR/Radar frames"
            )
            continue

        selected = choose_evenly_spaced(
            frames,
            args.samples_per_route,
        )

        print(
            f"  common frames: {len(frames):,}"
        )
        print(
            f"  validating   : {len(selected)}"
        )

        for i, frame in enumerate(
            selected,
            1,
        ):
            row = process_frame(
                route=route,
                town_name=town_name,
                route_name=route_name,
                frame=frame,
                condition=args.condition,
                calib=calib,
                output_dir=output,
                visualize=not args.no_visualize,
            )

            rows.append(row)

            print(
                f"    [{i:02d}/{len(selected):02d}] "
                f"{frame}  "
                f"LidarInImg="
                f"{row['lidar_in_image_ratio']:.3f}  "
                f"RadarInImg="
                f"{row['radar_in_image_ratio']:.3f}  "
                f"RadarFOV="
                f"{row['radar_fov_range_valid_ratio']:.3f}/"
                f"{row['radar_front_left_fov_range_valid_ratio']:.3f}/"
                f"{row['radar_front_right_fov_range_valid_ratio']:.3f}"
            )

    # ========================================================
    # CSV
    # ========================================================

    csv_path = (
        output
        / "frame_metrics.csv"
    )

    if rows:
        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(
                    rows[0].keys()
                ),
            )

            writer.writeheader()
            writer.writerows(rows)

    # ========================================================
    # Summary
    # ========================================================

    def mean_field(name):
        values = [
            float(r[name])
            for r in rows
            if name in r
        ]

        return (
            float(np.mean(values))
            if values
            else None
        )

    def min_field(name):
        values = [
            float(r[name])
            for r in rows
            if name in r
        ]

        return (
            float(np.min(values))
            if values
            else None
        )

    summary = {
        "routes": len(routes),
        "validated_frames": len(rows),

        "calibration_issue_count": len(
            calibration_errors
        ),

        "mean_lidar_in_image_ratio":
            mean_field(
                "lidar_in_image_ratio"
            ),

        "mean_radar_in_image_ratio":
            mean_field(
                "radar_in_image_ratio"
            ),

        "radar_center_min_fov_range_valid_ratio":
            min_field(
                "radar_fov_range_valid_ratio"
            ),

        "radar_front_left_min_fov_range_valid_ratio":
            min_field(
                "radar_front_left_fov_range_valid_ratio"
            ),

        "radar_front_right_min_fov_range_valid_ratio":
            min_field(
                "radar_front_right_fov_range_valid_ratio"
            ),

        "calibration_issues":
            calibration_errors,
    }

    summary_path = (
        output
        / "summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # ========================================================
    # Print
    # ========================================================

    print()
    print("=" * 72)
    print("SUMMARY")
    print("=" * 72)

    print(
        f"Validated frames : "
        f"{len(rows)}"
    )

    print(
        f"Calibration issues: "
        f"{len(calibration_errors)}"
    )

    if rows:
        print(
            "Mean LiDAR in-image ratio : "
            f"{summary['mean_lidar_in_image_ratio']:.4f}"
        )

        print(
            "Mean Radar in-image ratio : "
            f"{summary['mean_radar_in_image_ratio']:.4f}"
        )

        print(
            "Min radar FOV/range valid : "
            f"center="
            f"{summary['radar_center_min_fov_range_valid_ratio']:.4f}, "
            f"left="
            f"{summary['radar_front_left_min_fov_range_valid_ratio']:.4f}, "
            f"right="
            f"{summary['radar_front_right_min_fov_range_valid_ratio']:.4f}"
        )

    print()
    print(f"CSV     : {csv_path}")
    print(f"Summary : {summary_path}")

    if not args.no_visualize:
        print(
            f"Overlays: {output / 'overlays'}"
        )

    if calibration_errors:
        print()
        print("[WARN] Calibration issues found.")

        for issue in calibration_errors[:20]:
            print(" ", issue)

        if len(calibration_errors) > 20:
            print(
                f"  ... "
                f"{len(calibration_errors)-20} more"
            )
    else:
        print()
        print(
            "[PASS] Calibration matrix checks passed."
        )


if __name__ == "__main__":
    main()
