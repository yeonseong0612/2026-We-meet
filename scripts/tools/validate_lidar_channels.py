"""
scripts/tools/validate_lidar_channels.py

Live CARLA check of the per-point LiDAR channel ids (64-channel task, see
docs/lidar_64ch_implementation.md). Spawns one ego vehicle with only the
production LiDAR (src/sensors/lidar.py create_lidar_blueprint/transform),
captures --frames measurements and runs, per measurement, the exact
production path of src/data/collector.py:

    lidar_to_numpy -> lidar_channel_to_numpy (get_point_count) ->
    lidar_roi_mask -> apply_lidar_mask

Checks (PASS requires all):
    measurement.channels == cfg.SENSOR.LIDAR.CHANNELS
    sum(get_point_count(c)) == raw point count       (every frame)
    channel ids uint8, max <= CHANNELS - 1
    len(points after ROI) == len(channels after ROI)
    packet-order channel vs elevation-derived channel agreement
        >= --min-agreement (default 0.999)
    channel ordering direction: mean elevation decreases with channel id
        (channel 0 ~ upper_fov, channel C-1 ~ lower_fov)

Not required: all 64 channels hit (sky / short range beams can be empty).

Also prints the raw ray counts vs the lidar_scan_geometry() theory and,
with --save-dir, writes one frame pair through save_lidar_frame() and
reads it back with load_lidar_frame().

Needs a live CARLA server; never writes into a dataset directory.

Usage:
    python scripts/tools/validate_lidar_channels.py --frames 40
    python scripts/tools/validate_lidar_channels.py --town Town10HD_Opt --autopilot \\
        --json outputs/lidar_channel_validation/report.json
"""

import argparse
import json
import os
import queue
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import carla  # noqa: E402

from CFG.config import cfg  # noqa: E402

from src.data.collector import (  # noqa: E402
    lidar_channel_to_numpy,
    lidar_roi_mask,
    lidar_to_numpy,
)
from src.data.lidar_io import (  # noqa: E402
    LIDAR_CHANNEL_DTYPE,
    apply_lidar_mask,
    beam_elevations_deg,
    channel_agreement,
    geometry_channel_ids,
    lidar_scan_geometry,
    load_lidar_frame,
    measurement_point_counts,
    point_elevations_deg,
    save_lidar_frame,
)
from src.sensors.lidar import create_lidar_blueprint, create_lidar_transform  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default=cfg.CARLA.HOST)
    parser.add_argument("--port", type=int, default=cfg.CARLA.PORT)
    parser.add_argument("--town", default=None, help="load this map first (default: keep the loaded world)")
    parser.add_argument("--frames", type=int, default=40, help="LiDAR measurements to capture")
    parser.add_argument("--spawn-index", type=int, default=0)
    parser.add_argument("--autopilot", action="store_true", help="drive the ego with Traffic Manager autopilot")
    parser.add_argument("--min-agreement", type=float, default=0.999)
    parser.add_argument("--save-dir", default=None, help="write + reload one frame pair here (scratch dir, not a dataset)")
    parser.add_argument("--json", default=None, help="write the report to this path")
    return parser.parse_args()


def spawn_ego(world, spawn_index):
    library = world.get_blueprint_library()
    candidates = library.filter("vehicle.lincoln.mkz_2020") or library.filter("vehicle.*")
    blueprint = candidates[0]
    blueprint.set_attribute("role_name", "lidar_channel_validation")

    spawn_points = world.get_map().get_spawn_points()

    for offset in range(len(spawn_points)):
        ego = world.try_spawn_actor(blueprint, spawn_points[(spawn_index + offset) % len(spawn_points)])

        if ego is not None:
            return ego

    raise RuntimeError("Could not spawn the ego vehicle at any map spawn point.")


def capture(world, lidar_queue, n_frames, max_ticks):
    measurements = []

    for _ in range(max_ticks):
        world.tick()

        try:
            measurements.append(lidar_queue.get(timeout=0.5))
        except queue.Empty:
            continue

        if len(measurements) >= n_frames:
            break

    return measurements


def analyze(measurements, T_ego_from_lidar, min_agreement, save_dir=None):
    lidar = cfg.SENSOR.LIDAR
    num_channels = int(lidar.CHANNELS)

    frames = []
    errors = []
    elevation_sum = np.zeros(num_channels)
    elevation_count = np.zeros(num_channels, dtype=np.int64)
    agree_raw = agree_total = 0
    saved = None

    for measurement in measurements:
        row = {"frame": int(measurement.frame), "channels_reported": int(measurement.channels)}

        if int(measurement.channels) != num_channels:
            errors.append(f"frame {measurement.frame}: measurement.channels={measurement.channels} != {num_channels}")

        points = lidar_to_numpy(measurement)
        counts = measurement_point_counts(measurement)
        row.update({"raw_points": int(len(points)), "sum_point_count": int(sum(counts))})

        try:
            channels = lidar_channel_to_numpy(measurement, len(points), expected_channels=num_channels)
        except ValueError as exc:
            errors.append(f"frame {measurement.frame}: {exc}")
            frames.append(row)
            continue

        if channels.dtype != LIDAR_CHANNEL_DTYPE or channels.shape != (len(points),):
            errors.append(f"frame {measurement.frame}: channel ids {channels.dtype} {channels.shape}")

        if channels.size and int(channels.max()) > num_channels - 1:
            errors.append(f"frame {measurement.frame}: channel id {int(channels.max())} > {num_channels - 1}")

        points_roi, channels_roi = apply_lidar_mask(points, channels, lidar_roi_mask(points, T_ego_from_lidar, cfg))

        if len(points_roi) != len(channels_roi):
            errors.append(f"frame {measurement.frame}: ROI rows {len(points_roi)} != {len(channels_roi)}")

        geometry = geometry_channel_ids(points, lidar.UPPER_FOV, lidar.LOWER_FOV, num_channels)
        agree_raw += int(np.sum(geometry == channels.astype(np.int64)))
        agree_total += int(len(points))

        elevations = point_elevations_deg(points)
        elevation_sum += np.bincount(channels, weights=elevations, minlength=num_channels)
        elevation_count += np.bincount(channels, minlength=num_channels)

        row.update({
            "roi_points": int(len(points_roi)),
            "roi_channels": int(len(channels_roi)),
            "channel_min": int(channels.min()) if channels.size else None,
            "channel_max": int(channels.max()) if channels.size else None,
            "unique_channels": int(np.unique(channels).size),
            "agreement": channel_agreement(channels, geometry),
            "horizontal_angle_deg": float(np.degrees(measurement.horizontal_angle)),
        })
        frames.append(row)

        if save_dir is not None and saved is None and len(points_roi):
            os.makedirs(os.path.join(save_dir, "lidar"), exist_ok=True)
            os.makedirs(os.path.join(save_dir, "lidar_channel"), exist_ok=True)
            paths = (os.path.join(save_dir, "lidar", "000000.npy"), os.path.join(save_dir, "lidar_channel", "000000.npy"))
            save_lidar_frame(*paths, points_roi, channels_roi, num_channels=num_channels)
            loaded_points, loaded_channels = load_lidar_frame(*paths, num_channels=num_channels)
            saved = {
                "paths": list(paths),
                "round_trip_equal": bool(
                    np.array_equal(loaded_points, points_roi) and np.array_equal(loaded_channels, channels_roi)
                ),
            }

            if not saved["round_trip_equal"]:
                errors.append("save/load round trip changed the arrays")

    with np.errstate(invalid="ignore", divide="ignore"):
        mean_elevation = np.where(elevation_count > 0, elevation_sum / np.maximum(elevation_count, 1), np.nan)

    hit = np.flatnonzero(elevation_count > 0)
    expected = beam_elevations_deg(lidar.UPPER_FOV, lidar.LOWER_FOV, num_channels)
    agreement = agree_raw / agree_total if agree_total else float("nan")

    ordering_ok = bool(hit.size >= 2 and np.all(np.diff(mean_elevation[hit]) < 0))

    if not frames:
        errors.append("no LiDAR measurement captured")

    if hit.size >= 2 and not ordering_ok:
        errors.append("mean elevation does not decrease with channel id (channel 0 must be the top beam)")

    if not np.isnan(agreement) and agreement < min_agreement:
        errors.append(f"packet/geometry channel agreement {agreement:.6f} < {min_agreement}")

    return {
        "frames": frames,
        "errors": errors,
        "agreement_packet_vs_geometry": agreement,
        "channels_hit": int(hit.size),
        "channel_ordering_top_to_bottom": ordering_ok,
        "channel_0_mean_elevation_deg": None if np.isnan(mean_elevation[0]) else float(mean_elevation[0]),
        "channel_last_mean_elevation_deg": None if np.isnan(mean_elevation[-1]) else float(mean_elevation[-1]),
        "per_channel": [
            {
                "channel": c,
                "points": int(elevation_count[c]),
                "mean_elevation_deg": None if np.isnan(mean_elevation[c]) else float(mean_elevation[c]),
                "expected_elevation_deg": float(expected[c]),
            }
            for c in range(num_channels)
        ],
        "save_load": saved,
    }


def main():
    lidar = cfg.SENSOR.LIDAR

    client = carla.Client(ARGS.host, ARGS.port)
    client.set_timeout(cfg.CARLA.TIMEOUT)
    world = client.load_world(ARGS.town) if ARGS.town else client.get_world()

    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = cfg.SIMULATION.FIXED_DELTA_SECONDS
    world.apply_settings(settings)

    ego = sensor = None

    try:
        ego = spawn_ego(world, ARGS.spawn_index)

        if ARGS.autopilot:
            traffic_manager = client.get_trafficmanager(cfg.TRAFFIC_MANAGER.PORT)
            traffic_manager.set_synchronous_mode(True)
            ego.set_autopilot(True, cfg.TRAFFIC_MANAGER.PORT)

        lidar_transform = create_lidar_transform(cfg)
        sensor = world.spawn_actor(create_lidar_blueprint(world, cfg), lidar_transform, attach_to=ego)
        print(f"[Sensor] {sensor.type_id} attributes: { {k: sensor.attributes[k] for k in sorted(sensor.attributes)} }")

        lidar_queue = queue.Queue()
        sensor.listen(lidar_queue.put)

        world.tick()
        measurements = capture(world, lidar_queue, ARGS.frames, max_ticks=ARGS.frames * cfg.RECORDING.STRIDE_TICKS * 3 + 10)

        report = analyze(
            measurements,
            np.array(lidar_transform.get_matrix(), dtype=np.float64),
            ARGS.min_agreement,
            save_dir=ARGS.save_dir,
        )

    finally:
        if sensor is not None and sensor.is_alive:
            sensor.stop()
            sensor.destroy()

        if ego is not None and ego.is_alive:
            ego.destroy()

        world.apply_settings(original_settings)

    theory = lidar_scan_geometry(
        lidar.CHANNELS, lidar.POINTS_PER_SECOND, lidar.ROTATION_FREQUENCY, lidar.HORIZONTAL_FOV,
        lidar.UPPER_FOV, lidar.LOWER_FOV, cfg.SIMULATION.FIXED_DELTA_SECONDS,
    )
    raw = [row["raw_points"] for row in report["frames"] if "raw_points" in row]
    report["theory"] = theory
    report["raw_points_mean"] = float(np.mean(raw)) if raw else None
    report["passed"] = not report["errors"]

    print(f"\nframes captured            : {len(report['frames'])}")
    print(f"theory rays/capture        : {theory['rays_per_capture']} ({theory['rays_per_channel_per_capture']}/channel, "
          f"horizontal step {theory['horizontal_step_deg']:.3f} deg, vertical {theory['vertical_step_deg']:.3f} deg)")
    print(f"raw points/capture (mean)  : {report['raw_points_mean']}")
    print(f"packet vs geometry channel : {report['agreement_packet_vs_geometry']:.6f}")
    print(f"channels hit               : {report['channels_hit']} / {lidar.CHANNELS}")
    print(f"channel 0 mean elevation   : {report['channel_0_mean_elevation_deg']} (expected {lidar.UPPER_FOV})")
    print(f"channel {lidar.CHANNELS - 1} mean elevation  : {report['channel_last_mean_elevation_deg']} (expected {lidar.LOWER_FOV})")
    print(f"top->bottom ordering       : {report['channel_ordering_top_to_bottom']}")

    if report["save_load"]:
        print(f"save/load round trip       : {report['save_load']['round_trip_equal']}")

    for error in report["errors"]:
        print(f"[ERROR] {error}")

    print("\n[LiDAR channel validation] " + ("PASS" if report["passed"] else "FAIL"))

    if ARGS.json:
        os.makedirs(os.path.dirname(os.path.abspath(ARGS.json)), exist_ok=True)
        with open(ARGS.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[Output] {ARGS.json}")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    ARGS = parse_args()
    sys.exit(main())
