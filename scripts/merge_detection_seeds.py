#!/usr/bin/env python3

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.lidar_io import check_lidar_channel_dirs  # noqa: E402
from src.data.radar_io import check_radar_dirs  # noqa: E402


CONDITIONS = [
    "day_clear",
    "day_rain",
    "day_fog",
    "night_clear",
    "night_rain",
    "night_fog",
]

GEOMETRY_MODALITIES = {
    # uint16 disparity PNG (px * 256), replaces the earlier metric depth/.
    "disparity": Path("geometry/disparity"),
    "semantic": Path("geometry/semantic"),
    "lidar": Path("geometry/lidar"),
    # uint8 (N,) row-aligned with lidar/: always copied from the same
    # seed/frame as lidar/ (copy_selected_frame copies every modality of a
    # frame from one source_route).
    "lidar_channel": Path("geometry/lidar_channel"),

    # Unified ego-frame radar (all 3 radars, float32 (N,4)) + its uint8
    # (N,) row-aligned sensor ids: copied together like lidar/lidar_channel.
    # Legacy per-sensor radar seeds (radar_front_left/ ...) are refused,
    # see check_radar_format.
    "radar": Path("geometry/radar"),
    "radar_sensor_id": Path("geometry/radar_sensor_id"),

    "object_3d": Path("geometry/labels/object_3d"),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge multiple CARLA detection seeds by round-robin frame ownership."
    )

    parser.add_argument(
        "--base-root",
        type=Path,
        required=True,
        help="Parent directory containing tmp_detection_final_seedN directories.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Final merged dataset root.",
    )
    parser.add_argument(
        "--town",
        required=True,
        help="Example: Town10",
    )
    parser.add_argument(
        "--route",
        required=True,
        help="Example: route_0",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--delete-sources",
        action="store_true",
        help="Delete raw seed route directories only after successful validation.",
    )

    return parser.parse_args()


def get_seed_root(base_root, town, seed):
    return base_root / f"final_v3_seed{seed}" / town


def get_route_root(base_root, town, route, seed):
    return get_seed_root(base_root, town, seed) / route


def frame_ids(directory):
    ids = []

    if not directory.exists():
        return ids

    for path in directory.iterdir():
        if path.is_file() and path.stem.isdigit():
            ids.append(int(path.stem))

    return sorted(ids)


def find_frame_file(directory, frame_id):
    stem = f"{frame_id:06d}"

    matches = [
        p for p in directory.glob(stem + ".*")
        if p.is_file()
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one file for frame {stem} in {directory}, "
            f"found {len(matches)}: {matches}"
        )

    return matches[0]


def copy_frame_file(src_dir, dst_dir, frame_id):
    src = find_frame_file(src_dir, frame_id)

    dst_dir.mkdir(parents=True, exist_ok=True)

    dst = dst_dir / src.name

    shutil.copy2(src, dst)

    return src, dst


def check_complete(seed_route):
    expected = [
        seed_route / "geometry" / "COMPLETE",
    ]

    for condition in CONDITIONS:
        expected.append(
            seed_route / "conditions" / condition / "COMPLETE"
        )

    missing = [str(p) for p in expected if not p.exists()]

    if missing:
        raise RuntimeError(
            "Incomplete seed route:\n" + "\n".join(missing)
        )


def check_radar_format(seed_route):
    """
    Refuse a seed route in the legacy per-sensor radar format (radar/ is
    then the front radar alone, sensor-local) -- merging it with unified
    seeds would silently mix two meanings of geometry/radar.
    """

    geometry = seed_route / "geometry"

    if not (geometry / "radar_sensor_id").is_dir():
        raise RuntimeError(
            f"Seed route {seed_route} has no geometry/radar_sensor_id: it uses the "
            "legacy per-sensor radar format (radar/ radar_front_left/ "
            "radar_front_right/). Regenerate it with --overwrite or into a new "
            "output root before merging."
        )


def get_common_frame_count(seed_routes):
    counts = []

    for seed, route_root in seed_routes.items():
        ws_dir = route_root / "geometry" / "world_state"
        ids = frame_ids(ws_dir)

        if not ids:
            raise RuntimeError(
                f"seed{seed}: no world_state frames found"
            )

        expected = list(range(ids[-1] + 1))

        if ids != expected:
            raise RuntimeError(
                f"seed{seed}: world_state is not contiguous "
                f"0..{ids[-1]}"
            )

        counts.append(len(ids))

    return min(counts), counts


def validate_source_frame(route_root, frame_id):
    # Geometry modalities
    for name, rel_path in GEOMETRY_MODALITIES.items():
        directory = route_root / rel_path
        find_frame_file(directory, frame_id)

    # All weather RGB
    for condition in CONDITIONS:
        for camera in ("rgb_left", "rgb_right"):
            directory = (
                route_root
                / "conditions"
                / condition
                / camera
            )
            find_frame_file(directory, frame_id)


def copy_calibration(seed1_route, output_route):
    candidates = [
        seed1_route / "geometry" / "calibration.json",
        seed1_route / "calibration.json",
    ]

    for src in candidates:
        if src.exists():
            relative = src.relative_to(seed1_route)
            dst = output_route / relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            print(f"[metadata] copied {relative}")
            return

    print("[metadata] calibration.json not found; skipped")


def copy_selected_frame(
    source_route,
    output_route,
    frame_id,
):
    copied = []

    # Geometry modalities
    for _, rel_path in GEOMETRY_MODALITIES.items():
        src_dir = source_route / rel_path
        dst_dir = output_route / rel_path

        src, dst = copy_frame_file(
            src_dir,
            dst_dir,
            frame_id,
        )
        copied.append((src, dst))

    # RGB for all 6 conditions
    for condition in CONDITIONS:
        for camera in ("rgb_left", "rgb_right"):
            rel_path = (
                Path("conditions")
                / condition
                / camera
            )

            src_dir = source_route / rel_path
            dst_dir = output_route / rel_path

            src, dst = copy_frame_file(
                src_dir,
                dst_dir,
                frame_id,
            )
            copied.append((src, dst))

    return copied


def recorded_lidar_channels(route_root):
    """calibration.json lidars.lidar.channels, or None when not recorded."""

    path = route_root / "geometry" / "calibration.json"

    if not path.exists():
        return None

    with path.open("r", encoding="utf-8") as f:
        lidar = json.load(f).get("lidars", {}).get("lidar", {})

    return lidar.get("channels")


def validate_output(output_route, expected_frames):
    expected_ids = list(range(expected_frames))

    targets = {}

    for name, rel_path in GEOMETRY_MODALITIES.items():
        targets[name] = output_route / rel_path

    for condition in CONDITIONS:
        targets[f"{condition}/left"] = (
            output_route
            / "conditions"
            / condition
            / "rgb_left"
        )
        targets[f"{condition}/right"] = (
            output_route
            / "conditions"
            / condition
            / "rgb_right"
        )

    failures = []

    for name, directory in targets.items():
        ids = frame_ids(directory)

        if ids != expected_ids:
            missing = sorted(set(expected_ids) - set(ids))
            extra = sorted(set(ids) - set(expected_ids))

            failures.append(
                {
                    "target": name,
                    "count": len(ids),
                    "missing": missing[:20],
                    "extra": extra[:20],
                }
            )

    # lidar/ and lidar_channel/ must hold the same frame stems and, per
    # frame, the same number of rows (ids < calibration.json channels).
    lidar_errors = check_lidar_channel_dirs(
        output_route / GEOMETRY_MODALITIES["lidar"],
        output_route / GEOMETRY_MODALITIES["lidar_channel"],
        num_channels=recorded_lidar_channels(output_route),
    )

    # radar/ and radar_sensor_id/: same frame stems, same rows per frame.
    radar_errors = check_radar_dirs(
        output_route / GEOMETRY_MODALITIES["radar"],
        output_route / GEOMETRY_MODALITIES["radar_sensor_id"],
    )

    if failures or lidar_errors or radar_errors:
        print("\n[VALIDATION] FAIL")

        for item in failures:
            print(
                f"  {item['target']}: "
                f"count={item['count']} "
                f"missing={item['missing']} "
                f"extra={item['extra']}"
            )

        for error in lidar_errors[:20]:
            print(f"  lidar/lidar_channel: {error}")

        for error in radar_errors[:20]:
            print(f"  radar/radar_sensor_id: {error}")

        return False

    print("\n[VALIDATION] PASS")
    print(f"  frames: 0..{expected_frames - 1}")
    print(f"  lidar / lidar_channel frames: {len(frame_ids(targets['lidar']))} / {len(frame_ids(targets['lidar_channel']))} (row-aligned)")
    print(f"  radar / radar_sensor_id frames: {len(frame_ids(targets['radar']))} / {len(frame_ids(targets['radar_sensor_id']))} (row-aligned)")
    print(f"  total canonical frames: {expected_frames}")
    print(f"  weather conditions: {len(CONDITIONS)}")
    print(f"  RGB images: {expected_frames * len(CONDITIONS) * 2}")

    return True


def main():
    args = parse_args()

    seed_routes = {}

    print("========================================")
    print("Detection seed merge")
    print("========================================")
    print(f"Town       : {args.town}")
    print(f"Route      : {args.route}")
    print(f"Seeds      : {args.num_seeds}")
    print(f"Base root  : {args.base_root}")
    print(f"Output root: {args.output_root}")
    print()

    # ---------------------------------------------------------
    # 1. Discover and validate seed routes
    # ---------------------------------------------------------

    for seed in range(1, args.num_seeds + 1):
        route_root = get_route_root(
            args.base_root,
            args.town,
            args.route,
            seed,
        )

        if not route_root.exists():
            raise RuntimeError(
                f"seed{seed} route not found: {route_root}"
            )

        check_complete(route_root)
        check_radar_format(route_root)

        seed_routes[seed] = route_root

    common_frames, counts = get_common_frame_count(
        seed_routes
    )

    print("[source]")
    for seed, count in enumerate(counts, start=1):
        print(f"  seed{seed}: {count} frames")

    print(f"  common range: 0..{common_frames - 1}")
    print()

    # ---------------------------------------------------------
    # 2. Final destination
    # ---------------------------------------------------------

    output_route = (
        args.output_root
        / args.town
        / args.route
    )

    if output_route.exists():
        raise RuntimeError(
            f"Output route already exists:\n{output_route}\n"
            "Refusing to overwrite existing dataset."
        )

    output_route.mkdir(
        parents=True,
        exist_ok=False,
    )

    # ---------------------------------------------------------
    # 3. Copy calibration
    # ---------------------------------------------------------

    copy_calibration(
        seed_routes[1],
        output_route,
    )

    # ---------------------------------------------------------
    # 4. Round-robin selection and copy
    # ---------------------------------------------------------

    manifest = {
        "town": args.town,
        "route": args.route,
        "num_seeds": args.num_seeds,
        "frame_count": common_frames,
        "ownership_rule": (
            "seed = (frame_id % num_seeds) + 1"
        ),
        "frames": {},
    }

    print("\n[copy]")

    for frame_id in range(common_frames):

        seed = (frame_id % args.num_seeds) + 1

        source_route = seed_routes[seed]

        # Validate source frame before copying anything.
        validate_source_frame(
            source_route,
            frame_id,
        )

        copy_selected_frame(
            source_route,
            output_route,
            frame_id,
        )

        manifest["frames"][f"{frame_id:06d}"] = {
            "seed": seed,
            "source_frame": frame_id,
            "source_route": str(source_route),
        }

        if (
            frame_id == 0
            or (frame_id + 1) % 100 == 0
            or frame_id + 1 == common_frames
        ):
            print(
                f"  {frame_id + 1}/{common_frames} "
                f"(frame={frame_id:06d}, seed={seed})"
            )

    # ---------------------------------------------------------
    # 5. Write provenance manifest
    # ---------------------------------------------------------

    manifest_path = (
        output_route / "merge_manifest.json"
    )

    with manifest_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            manifest,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # ---------------------------------------------------------
    # 6. Validate final output
    # ---------------------------------------------------------

    passed = validate_output(
        output_route,
        common_frames,
    )

    if not passed:
        raise RuntimeError(
            "Final merged dataset validation failed. "
            "Raw seed data was NOT deleted."
        )

    # Mark final merged route complete.
    complete_path = (
        output_route / "MERGE_COMPLETE"
    )
    complete_path.write_text(
        "PASS\n",
        encoding="utf-8",
    )

    # ---------------------------------------------------------
    # 7. Delete raw seed routes only AFTER validation
    # ---------------------------------------------------------

    if args.delete_sources:
        print("\n[cleanup]")

        for seed, route_root in seed_routes.items():
            print(
                f"  deleting seed{seed}: {route_root}"
            )
            shutil.rmtree(route_root)

        print("  raw seed routes deleted.")
    else:
        print(
            "\n[cleanup] Raw seed data preserved. "
            "Use --delete-sources after validation "
            "if you want automatic cleanup."
        )

    print("\n========================================")
    print("MERGE SUCCESS")
    print("========================================")
    print(f"Output: {output_route}")
    print(f"Frames: {common_frames}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()