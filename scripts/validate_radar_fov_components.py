#!/usr/bin/env python3

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def as_T(x):
    T = np.asarray(x, dtype=np.float64)

    if T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transform, got {T.shape}")

    return T


def transform_points(T, xyz):
    if len(xyz) == 0:
        return np.empty((0, 3), dtype=np.float64)

    xyz = np.asarray(xyz, dtype=np.float64)

    p = np.concatenate(
        [
            xyz,
            np.ones((len(xyz), 1), dtype=np.float64)
        ],
        axis=1,
    )

    return (T @ p.T).T[:, :3]


def choose_evenly_spaced(items, n):
    if len(items) <= n:
        return items

    idx = np.linspace(
        0,
        len(items) - 1,
        n,
        dtype=int,
    )

    return [items[i] for i in idx]


def get_common_radar_frames(route):
    radar_dir = route / "geometry" / "radar"
    sid_dir = route / "geometry" / "radar_sensor_id"

    radar_frames = {
        p.stem for p in radar_dir.glob("*.npy")
    }

    sid_frames = {
        p.stem for p in sid_dir.glob("*.npy")
    }

    return sorted(radar_frames & sid_frames)


def evaluate_radar(
    xyz_ego,
    T_ego_from_sensor,
    horizontal_fov_deg,
    vertical_fov_deg,
    range_m,
    angle_tol_deg,
    range_tol_m,
):
    if len(xyz_ego) == 0:
        return {
            "count": 0,

            "finite_ratio": 1.0,
            "forward_ratio": 1.0,
            "range_valid_ratio": 1.0,
            "horizontal_valid_ratio": 1.0,
            "vertical_valid_ratio": 1.0,
            "all_valid_ratio": 1.0,

            "range_invalid_count": 0,
            "horizontal_invalid_count": 0,
            "vertical_invalid_count": 0,
            "behind_count": 0,

            "range_only_invalid_count": 0,
            "horizontal_only_invalid_count": 0,
            "vertical_only_invalid_count": 0,

            "max_range_m": 0.0,
            "max_abs_azimuth_deg": 0.0,
            "max_abs_elevation_deg": 0.0,
        }

    # Unified radar points are stored in ego coordinates.
    # Convert them back to the original radar-local coordinates.
    T_sensor_from_ego = np.linalg.inv(T_ego_from_sensor)

    p = transform_points(
        T_sensor_from_ego,
        xyz_ego,
    )

    x = p[:, 0]
    y = p[:, 1]
    z = p[:, 2]

    finite = np.isfinite(p).all(axis=1)

    distance = np.linalg.norm(
        p,
        axis=1,
    )

    azimuth_deg = np.degrees(
        np.arctan2(y, x)
    )

    horizontal_distance = np.sqrt(
        x * x + y * y
    )

    elevation_deg = np.degrees(
        np.arctan2(
            z,
            horizontal_distance,
        )
    )

    forward = x > 0.0

    range_valid = (
        distance
        <= range_m + range_tol_m
    )

    horizontal_valid = (
        np.abs(azimuth_deg)
        <= horizontal_fov_deg / 2.0
        + angle_tol_deg
    )

    vertical_valid = (
        np.abs(elevation_deg)
        <= vertical_fov_deg / 2.0
        + angle_tol_deg
    )

    all_valid = (
        finite
        & forward
        & range_valid
        & horizontal_valid
        & vertical_valid
    )

    # ------------------------------------------------------
    # Isolate invalid causes
    # ------------------------------------------------------

    range_invalid = finite & (~range_valid)

    horizontal_invalid = (
        finite & (~horizontal_valid)
    )

    vertical_invalid = (
        finite & (~vertical_valid)
    )

    behind = (
        finite & (~forward)
    )

    # Invalid only because of one criterion.
    range_only_invalid = (
        finite
        & forward
        & (~range_valid)
        & horizontal_valid
        & vertical_valid
    )

    horizontal_only_invalid = (
        finite
        & forward
        & range_valid
        & (~horizontal_valid)
        & vertical_valid
    )

    vertical_only_invalid = (
        finite
        & forward
        & range_valid
        & horizontal_valid
        & (~vertical_valid)
    )

    def ratio(mask):
        return float(
            np.mean(mask)
        ) if len(mask) else 1.0

    return {
        "count":
            int(len(p)),

        "finite_ratio":
            ratio(finite),

        "forward_ratio":
            ratio(forward),

        "range_valid_ratio":
            ratio(range_valid),

        "horizontal_valid_ratio":
            ratio(horizontal_valid),

        "vertical_valid_ratio":
            ratio(vertical_valid),

        "all_valid_ratio":
            ratio(all_valid),

        "range_invalid_count":
            int(range_invalid.sum()),

        "horizontal_invalid_count":
            int(horizontal_invalid.sum()),

        "vertical_invalid_count":
            int(vertical_invalid.sum()),

        "behind_count":
            int(behind.sum()),

        "range_only_invalid_count":
            int(range_only_invalid.sum()),

        "horizontal_only_invalid_count":
            int(horizontal_only_invalid.sum()),

        "vertical_only_invalid_count":
            int(vertical_only_invalid.sum()),

        "max_range_m":
            float(np.nanmax(distance)),

        "max_abs_azimuth_deg":
            float(
                np.nanmax(
                    np.abs(azimuth_deg)
                )
            ),

        "max_abs_elevation_deg":
            float(
                np.nanmax(
                    np.abs(elevation_deg)
                )
            ),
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
        "--samples-per-route",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--angle-tol-deg",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--range-tol-m",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/home/gpuadmin/Dataset/carla/radar_validation"
        ),
    )

    args = parser.parse_args()

    root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    routes = sorted(
        p
        for p in root.glob("Town*/route_*")
        if p.is_dir()
    )

    radar_names = {
        0: "radar",
        1: "radar_front_left",
        2: "radar_front_right",
    }

    rows = []

    print("=" * 80)
    print("RADAR FOV / RANGE COMPONENT VALIDATION")
    print("=" * 80)
    print(f"Dataset         : {root}")
    print(f"Routes          : {len(routes)}")
    print(f"Samples/route   : {args.samples_per_route}")
    print(f"Angle tolerance : {args.angle_tol_deg} deg")
    print(f"Range tolerance : {args.range_tol_m} m")
    print()

    for route_index, route in enumerate(routes, 1):
        town = route.parent.name
        route_name = route.name

        calib_path = (
            route
            / "geometry"
            / "calibration.json"
        )

        if not calib_path.exists():
            print(
                f"[WARN] missing calibration: "
                f"{town}/{route_name}"
            )
            continue

        calib = load_json(calib_path)

        frames = get_common_radar_frames(route)

        selected = choose_evenly_spaced(
            frames,
            args.samples_per_route,
        )

        print(
            f"[{route_index:02d}/{len(routes):02d}] "
            f"{town}/{route_name} "
            f"frames={len(frames):,}, "
            f"selected={len(selected)}"
        )

        for frame in selected:
            radar_path = (
                route
                / "geometry"
                / "radar"
                / f"{frame}.npy"
            )

            sid_path = (
                route
                / "geometry"
                / "radar_sensor_id"
                / f"{frame}.npy"
            )

            radar = np.load(radar_path)
            sensor_ids = np.load(sid_path).reshape(-1)

            if (
                radar.ndim != 2
                or radar.shape[1] < 3
            ):
                raise RuntimeError(
                    f"Invalid radar array: "
                    f"{radar_path} "
                    f"{radar.shape}"
                )

            if len(radar) != len(sensor_ids):
                raise RuntimeError(
                    f"Row mismatch: {radar_path}: "
                    f"{len(radar)} radar vs "
                    f"{len(sensor_ids)} sensor IDs"
                )

            xyz_ego = radar[:, :3].astype(
                np.float64
            )

            for sid, radar_name in radar_names.items():
                mask = sensor_ids == sid

                xyz = xyz_ego[mask]

                radar_cfg = (
                    calib["radars"]
                    ["sensors"]
                    [radar_name]
                )

                T_ego_from_sensor = as_T(
                    radar_cfg[
                        "T_ego_from_sensor"
                    ]
                )

                horizontal_fov = float(
                    radar_cfg["horizontal_fov"]
                )

                vertical_fov = float(
                    radar_cfg["vertical_fov"]
                )

                range_m = float(
                    radar_cfg["range"]
                )

                stats = evaluate_radar(
                    xyz_ego=xyz,
                    T_ego_from_sensor=T_ego_from_sensor,
                    horizontal_fov_deg=horizontal_fov,
                    vertical_fov_deg=vertical_fov,
                    range_m=range_m,
                    angle_tol_deg=args.angle_tol_deg,
                    range_tol_m=args.range_tol_m,
                )

                row = {
                    "town": town,
                    "route": route_name,
                    "frame": frame,
                    "sensor_id": sid,
                    "radar_name": radar_name,

                    "configured_range_m":
                        range_m,

                    "configured_horizontal_fov_deg":
                        horizontal_fov,

                    "configured_vertical_fov_deg":
                        vertical_fov,

                    **stats,
                }

                rows.append(row)

                print(
                    f"    {frame} "
                    f"{radar_name:18s} "
                    f"N={stats['count']:4d} | "
                    f"Range={stats['range_valid_ratio']:.4f} "
                    f"H={stats['horizontal_valid_ratio']:.4f} "
                    f"V={stats['vertical_valid_ratio']:.4f} "
                    f"Forward={stats['forward_ratio']:.4f} "
                    f"ALL={stats['all_valid_ratio']:.4f}"
                )

    # ======================================================
    # Save per-frame CSV
    # ======================================================

    csv_path = (
        output_dir
        / "radar_component_metrics.csv"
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

    # ======================================================
    # Aggregate per radar
    # ======================================================

    summary = {}

    for sid, radar_name in radar_names.items():
        sensor_rows = [
            r
            for r in rows
            if r["sensor_id"] == sid
        ]

        if not sensor_rows:
            continue

        fields = [
            "finite_ratio",
            "forward_ratio",
            "range_valid_ratio",
            "horizontal_valid_ratio",
            "vertical_valid_ratio",
            "all_valid_ratio",
        ]

        sensor_summary = {
            "frames":
                len(sensor_rows),
        }

        for field in fields:
            values = np.array(
                [
                    r[field]
                    for r in sensor_rows
                ],
                dtype=np.float64,
            )

            sensor_summary[
                f"mean_{field}"
            ] = float(np.mean(values))

            sensor_summary[
                f"min_{field}"
            ] = float(np.min(values))

        # Counts across sampled frames
        count_fields = [
            "count",
            "range_invalid_count",
            "horizontal_invalid_count",
            "vertical_invalid_count",
            "behind_count",
            "range_only_invalid_count",
            "horizontal_only_invalid_count",
            "vertical_only_invalid_count",
        ]

        for field in count_fields:
            sensor_summary[
                f"total_{field}"
            ] = int(
                sum(
                    r[field]
                    for r in sensor_rows
                )
            )

        summary[radar_name] = (
            sensor_summary
        )

    summary_path = (
        output_dir
        / "radar_component_summary.json"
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

    # ======================================================
    # Final report
    # ======================================================

    print()
    print("=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)

    for radar_name in radar_names.values():
        if radar_name not in summary:
            continue

        s = summary[radar_name]

        print()
        print(f"[{radar_name}]")

        print(
            f"  Range      : "
            f"mean={s['mean_range_valid_ratio']:.6f}, "
            f"min={s['min_range_valid_ratio']:.6f}"
        )

        print(
            f"  Horizontal : "
            f"mean={s['mean_horizontal_valid_ratio']:.6f}, "
            f"min={s['min_horizontal_valid_ratio']:.6f}"
        )

        print(
            f"  Vertical   : "
            f"mean={s['mean_vertical_valid_ratio']:.6f}, "
            f"min={s['min_vertical_valid_ratio']:.6f}"
        )

        print(
            f"  Forward    : "
            f"mean={s['mean_forward_ratio']:.6f}, "
            f"min={s['min_forward_ratio']:.6f}"
        )

        print(
            f"  ALL        : "
            f"mean={s['mean_all_valid_ratio']:.6f}, "
            f"min={s['min_all_valid_ratio']:.6f}"
        )

        print(
            "  Invalid counts:"
        )

        print(
            f"    range      = "
            f"{s['total_range_invalid_count']:,}"
        )

        print(
            f"    horizontal = "
            f"{s['total_horizontal_invalid_count']:,}"
        )

        print(
            f"    vertical   = "
            f"{s['total_vertical_invalid_count']:,}"
        )

        print(
            f"    behind     = "
            f"{s['total_behind_count']:,}"
        )

        print(
            "  Single-cause invalid:"
        )

        print(
            f"    range only      = "
            f"{s['total_range_only_invalid_count']:,}"
        )

        print(
            f"    horizontal only = "
            f"{s['total_horizontal_only_invalid_count']:,}"
        )

        print(
            f"    vertical only   = "
            f"{s['total_vertical_only_invalid_count']:,}"
        )

    print()
    print(f"CSV     : {csv_path}")
    print(f"Summary : {summary_path}")


if __name__ == "__main__":
    main()
