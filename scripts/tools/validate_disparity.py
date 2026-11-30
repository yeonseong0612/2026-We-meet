"""
scripts/tools/validate_disparity.py

Live CARLA check of the disparity ground truth (docs/disparity_storage_
implementation.md). Spawns one ego vehicle with only the production
rgb_left / rgb_right / depth cameras (src/sensors/camera.py blueprints and
transforms), builds the production calibration (src/data/calibration.py,
with its "disparity" block), and runs the production conversion on
--frames live depth images:

    depth_to_numpy -> depth_to_disparity -> encode_disparity_uint16

Reports (PASS requires all):
    calibration "disparity" block rectified, fx / baseline / fx*B / Z_min
    sky / no-hit pixels (depth == 1000 m) stored as 0 -- and none valid
    near-cutoff pixels (0 < Z < Z_min, d > 192 px) ratio <= --max-near-ratio
    disparity max <= 192, encode/decode error <= 1/512 px
    and informational: valid ratio, disparity percentiles, depth range.

Needs a live CARLA server; writes nothing unless --json is given.

Usage:
    python scripts/tools/validate_disparity.py --frames 40 --autopilot \\
        --json outputs/disparity_validation/report.json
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

from src.data.calibration import build_calibration  # noqa: E402
from src.data.collector import depth_to_numpy  # noqa: E402
from src.data.disparity_io import (  # noqa: E402
    CARLA_DEPTH_FAR_M,
    MAX_DISPARITY_PX,
    decode_disparity_uint16,
    depth_to_disparity,
    encode_disparity_uint16,
)
from src.sensors.camera import create_camera_rig_blueprints, create_camera_rig_transforms  # noqa: E402

CAMERAS = ("rgb_left", "rgb_right", "depth")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default=cfg.CARLA.HOST)
    parser.add_argument("--port", type=int, default=cfg.CARLA.PORT)
    parser.add_argument("--town", default=None, help="load this map first (default: keep the loaded world)")
    parser.add_argument("--frames", type=int, default=40)
    parser.add_argument("--spawn-index", type=int, default=0)
    parser.add_argument("--autopilot", action="store_true")
    parser.add_argument("--max-near-ratio", type=float, default=0.01,
                        help="fail if more than this fraction of pixels is nearer than Z_min")
    parser.add_argument("--json", default=None)
    return parser.parse_args()


def spawn_ego(world, spawn_index):
    library = world.get_blueprint_library()
    blueprint = (library.filter("vehicle.lincoln.mkz_2020") or library.filter("vehicle.*"))[0]
    blueprint.set_attribute("role_name", "disparity_validation")
    spawn_points = world.get_map().get_spawn_points()

    for offset in range(len(spawn_points)):
        ego = world.try_spawn_actor(blueprint, spawn_points[(spawn_index + offset) % len(spawn_points)])

        if ego is not None:
            return ego

    raise RuntimeError("Could not spawn the ego vehicle at any map spawn point.")


def analyze(depth_images, info):
    fx, baseline = info["fx_px"], info["baseline_m"]
    z_min = info["min_valid_depth_m"]
    rows, errors, pooled = [], [], []

    for image in depth_images:
        depth = depth_to_numpy(image)
        disparity = depth_to_disparity(depth, fx, baseline)
        stored = encode_disparity_uint16(disparity)
        decoded = decode_disparity_uint16(stored)

        sky = depth >= CARLA_DEPTH_FAR_M
        near = (depth > 0.0) & (depth < z_min)
        valid = stored > 0
        round_trip = float(np.max(np.abs(decoded[valid] - disparity[valid]))) if valid.any() else 0.0

        if np.any(valid & sky):
            errors.append(f"frame {image.frame}: sky pixels stored as valid disparity")

        if valid.any() and float(decoded[valid].max()) > MAX_DISPARITY_PX:
            errors.append(f"frame {image.frame}: disparity above {MAX_DISPARITY_PX}")

        if round_trip > 0.5 / 256.0 + 1e-6:
            errors.append(f"frame {image.frame}: encode/decode error {round_trip}")

        pooled.append(decoded[valid][:: max(1, int(valid.sum()) // 2000)])
        rows.append({
            "frame": int(image.frame),
            "valid_ratio": float(valid.mean()),
            "sky_ratio": float(sky.mean()),
            "near_cutoff_ratio": float(near.mean()),
            "other_invalid_ratio": float((~valid & ~sky & ~near).mean()),
            "depth_min_m": float(depth.min()),
            "disparity_max_px": float(decoded.max()),
            "round_trip_max_px": round_trip,
        })

    near_ratio = max((row["near_cutoff_ratio"] for row in rows), default=0.0)
    pooled = np.concatenate(pooled) if pooled else np.zeros(0)

    return {
        "frames": rows,
        "errors": errors,
        "near_cutoff_ratio_max": near_ratio,
        "valid_ratio_mean": float(np.mean([row["valid_ratio"] for row in rows])) if rows else None,
        "sky_ratio_mean": float(np.mean([row["sky_ratio"] for row in rows])) if rows else None,
        "disparity_percentiles_px": (
            dict(zip(("p1", "p50", "p99", "max"), np.percentile(pooled, [1, 50, 99, 100]).tolist()))
            if pooled.size else None
        ),
    }


def main():
    client = carla.Client(ARGS.host, ARGS.port)
    client.set_timeout(cfg.CARLA.TIMEOUT)
    world = client.load_world(ARGS.town) if ARGS.town else client.get_world()

    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = cfg.SIMULATION.FIXED_DELTA_SECONDS
    world.apply_settings(settings)

    ego, sensors = None, {}

    try:
        ego = spawn_ego(world, ARGS.spawn_index)

        if ARGS.autopilot:
            client.get_trafficmanager(cfg.TRAFFIC_MANAGER.PORT).set_synchronous_mode(True)
            ego.set_autopilot(True, cfg.TRAFFIC_MANAGER.PORT)

        blueprints = create_camera_rig_blueprints(world, cfg)
        transforms = create_camera_rig_transforms(cfg)

        for name in CAMERAS:
            sensors[name] = world.spawn_actor(blueprints[name], transforms[name], attach_to=ego)

        depth_queue = queue.Queue()
        sensors["depth"].listen(depth_queue.put)
        world.tick()

        calibration = build_calibration(ego, sensors, cfg=cfg)
        info = calibration["disparity"]

        images = []

        for _ in range(ARGS.frames * cfg.RECORDING.STRIDE_TICKS * 3 + 10):
            world.tick()

            try:
                images.append(depth_queue.get(timeout=1.0))
            except queue.Empty:
                continue

            if len(images) >= ARGS.frames:
                break

        report = analyze(images, info)

    finally:
        for sensor in sensors.values():
            if sensor.is_alive:
                sensor.stop()
                sensor.destroy()

        if ego is not None and ego.is_alive:
            ego.destroy()

        world.apply_settings(original_settings)

    if not info["rectified"]:
        report["errors"].append(f"calibration not rectified: {info['rectification_errors']}")

    if report["near_cutoff_ratio_max"] > ARGS.max_near_ratio:
        report["errors"].append(
            f"up to {100 * report['near_cutoff_ratio_max']:.2f}% of pixels nearer than "
            f"Z_min = {info['min_valid_depth_m']:.3f} m (> {100 * ARGS.max_near_ratio:.2f}%)"
        )

    if not images:
        report["errors"].append("no depth image captured")

    report["disparity_calibration"] = info
    report["passed"] = not report["errors"]

    print(f"fx = {info['fx_px']:.4f} px, baseline = {info['baseline_m']:.4f} m "
          f"(measured {info['baseline_measured_m']:.6f}), fx*B = {info['fx_baseline_px_m']:.4f}, "
          f"Z_min = {info['min_valid_depth_m']:.4f} m, rectified = {info['rectified']}")
    print(f"frames {len(report['frames'])}: valid {report['valid_ratio_mean']}, sky {report['sky_ratio_mean']}, "
          f"near-cutoff max {report['near_cutoff_ratio_max']}")
    print(f"disparity percentiles [px]: {report['disparity_percentiles_px']}")

    for error in report["errors"]:
        print(f"[ERROR] {error}")

    print("\n[Disparity validation] " + ("PASS" if report["passed"] else "FAIL"))

    if ARGS.json:
        os.makedirs(os.path.dirname(os.path.abspath(ARGS.json)), exist_ok=True)
        with open(ARGS.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    ARGS = parse_args()
    sys.exit(main())
