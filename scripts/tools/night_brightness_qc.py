import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


DEFAULT_ROOTS = [
    Path(r"D:\detection_WorkerA"),
    Path(r"D:\detection_WorkerB"),
    Path(r"D:\detection_WorkerC"),
    Path(r"D:\detection_Town13_temp_A"),
    Path(r"D:\detection_Town13_temp_B"),
]

NIGHT_CONDITIONS = [
    "night_clear"
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Night brightness QC for CARLA detection dataset."
    )

    parser.add_argument(
        "--roots",
        nargs="*",
        default=None,
        help="Dataset roots. If omitted, default detection roots are used.",
    )

    parser.add_argument(
        "--median-threshold",
        type=float,
        default=15.0,
        help="Frame median luminance threshold for dark-frame detection.",
    )

    parser.add_argument(
        "--dark-pixel-threshold",
        type=int,
        default=20,
        help="Pixel intensity below this value is considered dark.",
    )

    parser.add_argument(
        "--dark-pixel-ratio",
        type=float,
        default=0.85,
        help="Minimum ratio of dark pixels required for a camera image to be dark.",
    )

    parser.add_argument(
        "--review-ratio",
        type=float,
        default=0.05,
        help="Route dark-frame ratio >= this becomes REVIEW.",
    )

    parser.add_argument(
        "--fail-ratio",
        type=float,
        default=0.20,
        help="Route dark-frame ratio >= this becomes FAIL.",
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Analyze every Nth frame. Default 1 = all frames.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=r"D:\carla_dataset_generator\night_brightness_qc.csv",
        help="Output CSV path.",
    )

    return parser.parse_args()


def read_brightness_stats(
    image_path,
    median_threshold,
    dark_pixel_threshold,
    dark_pixel_ratio_threshold,
):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        return None

    mean_lum = float(np.mean(image))
    median_lum = float(np.median(image))

    dark_ratio = float(
        np.mean(image < dark_pixel_threshold)
    )

    is_dark = (
        median_lum < median_threshold
        and dark_ratio > dark_pixel_ratio_threshold
    )

    return {
        "mean": mean_lum,
        "median": median_lum,
        "dark_pixel_ratio": dark_ratio,
        "is_dark": is_dark,
    }


def find_camera_dirs(condition_dir):
    """
    Supports the expected layout:

    conditions/night_clear/rgb_left
    conditions/night_clear/rgb_right
    """

    left = condition_dir / "rgb_left"
    right = condition_dir / "rgb_right"

    if left.is_dir() and right.is_dir():
        return left, right

    return None, None


def image_map(directory):
    valid_ext = {".png", ".jpg", ".jpeg", ".bmp"}

    result = {}

    for path in directory.iterdir():
        if path.is_file() and path.suffix.lower() in valid_ext:
            result[path.stem] = path

    return result


def max_consecutive_true(values):
    max_run = 0
    current = 0

    for value in values:
        if value:
            current += 1
            max_run = max(max_run, current)
        else:
            current = 0

    return max_run


def classify_route(dark_ratio, review_ratio, fail_ratio):
    if dark_ratio >= fail_ratio:
        return "FAIL"

    if dark_ratio >= review_ratio:
        return "REVIEW"

    return "PASS"


def analyze_condition(
    dataset_root,
    town_dir,
    route_dir,
    condition,
    args,
):
    condition_dir = route_dir / "conditions" / condition

    if not condition_dir.is_dir():
        return None

    left_dir, right_dir = find_camera_dirs(condition_dir)

    if left_dir is None:
        print(
            f"[SKIP] Missing RGB dirs: "
            f"{town_dir.name}/{route_dir.name}/{condition}"
        )
        return None

    left_images = image_map(left_dir)
    right_images = image_map(right_dir)

    common_frames = sorted(
        set(left_images.keys()) & set(right_images.keys())
    )

    if args.stride > 1:
        common_frames = common_frames[::args.stride]

    if not common_frames:
        return None

    frame_dark_flags = []

    pair_mean_values = []
    pair_median_values = []
    pair_dark_pixel_values = []

    unreadable = 0

    for index, frame_id in enumerate(common_frames, start=1):
        left_stats = read_brightness_stats(
            left_images[frame_id],
            args.median_threshold,
            args.dark_pixel_threshold,
            args.dark_pixel_ratio,
        )

        right_stats = read_brightness_stats(
            right_images[frame_id],
            args.median_threshold,
            args.dark_pixel_threshold,
            args.dark_pixel_ratio,
        )

        if left_stats is None or right_stats is None:
            unreadable += 1
            continue

        # IMPORTANT:
        # A frame is considered dark only when BOTH stereo cameras are dark.
        frame_is_dark = (
            left_stats["is_dark"]
            and right_stats["is_dark"]
        )

        frame_dark_flags.append(frame_is_dark)

        pair_mean_values.append(
            (left_stats["mean"] + right_stats["mean"]) / 2.0
        )

        pair_median_values.append(
            (left_stats["median"] + right_stats["median"]) / 2.0
        )

        pair_dark_pixel_values.append(
            (
                left_stats["dark_pixel_ratio"]
                + right_stats["dark_pixel_ratio"]
            )
            / 2.0
        )

        if index % 500 == 0:
            print(
                f"    {town_dir.name}/{route_dir.name}/{condition}: "
                f"{index}/{len(common_frames)}"
            )

    total = len(frame_dark_flags)

    if total == 0:
        return None

    dark_frames = int(sum(frame_dark_flags))
    dark_frame_ratio = dark_frames / total

    status = classify_route(
        dark_frame_ratio,
        args.review_ratio,
        args.fail_ratio,
    )

    return {
        "dataset_root": str(dataset_root),
        "town": town_dir.name,
        "route": route_dir.name,
        "condition": condition,

        "left_files": len(left_images),
        "right_files": len(right_images),
        "matched_frames": len(common_frames),
        "analyzed_frames": total,
        "unreadable_frames": unreadable,

        "dark_frames": dark_frames,
        "dark_frame_ratio": dark_frame_ratio,

        "max_consecutive_dark_frames":
            max_consecutive_true(frame_dark_flags) * args.stride,

        "mean_luminance":
            float(np.mean(pair_mean_values)),

        "median_luminance":
            float(np.median(pair_median_values)),

        "mean_dark_pixel_ratio":
            float(np.mean(pair_dark_pixel_values)),

        "status": status,
    }


def discover_routes(root):
    if not root.exists():
        return

    for town_dir in sorted(root.iterdir()):
        if not town_dir.is_dir():
            continue

        if not town_dir.name.startswith("Town"):
            continue

        for route_dir in sorted(town_dir.iterdir()):
            if (
                route_dir.is_dir()
                and route_dir.name.startswith("route_")
            ):
                yield town_dir, route_dir


def print_summary(results):
    print()
    print("=" * 110)
    print("NIGHT BRIGHTNESS QC SUMMARY")
    print("=" * 110)

    header = (
        f"{'Town':<8}"
        f"{'Route':<10}"
        f"{'Condition':<14}"
        f"{'Frames':>9}"
        f"{'Dark':>9}"
        f"{'Dark %':>10}"
        f"{'MaxRun':>10}"
        f"{'Mean':>10}"
        f"{'Median':>10}"
        f"{'Status':>10}"
    )

    print(header)
    print("-" * len(header))

    status_order = {
        "FAIL": 0,
        "REVIEW": 1,
        "PASS": 2,
    }

    sorted_results = sorted(
        results,
        key=lambda x: (
            status_order[x["status"]],
            -x["dark_frame_ratio"],
            x["town"],
            x["route"],
            x["condition"],
        ),
    )

    for row in sorted_results:
        print(
            f"{row['town']:<8}"
            f"{row['route']:<10}"
            f"{row['condition']:<14}"
            f"{row['analyzed_frames']:>9}"
            f"{row['dark_frames']:>9}"
            f"{row['dark_frame_ratio'] * 100:>9.2f}%"
            f"{row['max_consecutive_dark_frames']:>10}"
            f"{row['mean_luminance']:>10.2f}"
            f"{row['median_luminance']:>10.2f}"
            f"{row['status']:>10}"
        )

    print()
    print("=" * 110)

    for status in ("FAIL", "REVIEW", "PASS"):
        count = sum(
            1 for result in results
            if result["status"] == status
        )

        print(f"{status:<8}: {count}")

    print("=" * 110)


def save_csv(results, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not results:
        return

    fieldnames = list(results[0].keys())

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(results)


def main():
    args = parse_args()

    if args.stride < 1:
        raise ValueError("--stride must be >= 1")

    if args.roots:
        roots = [Path(root) for root in args.roots]
    else:
        roots = DEFAULT_ROOTS

    existing_roots = [
        root for root in roots
        if root.exists()
    ]

    missing_roots = [
        root for root in roots
        if not root.exists()
    ]

    print("=" * 70)
    print("CARLA Night Brightness QC")
    print("=" * 70)

    print()
    print("Existing roots:")

    for root in existing_roots:
        print(f"  [OK] {root}")

    if missing_roots:
        print()
        print("Missing roots:")

        for root in missing_roots:
            print(f"  [SKIP] {root}")

    print()
    print(
        f"Frame dark rule : median < {args.median_threshold} "
        f"AND dark pixels > {args.dark_pixel_ratio * 100:.1f}% "
        f"(pixel < {args.dark_pixel_threshold})"
    )

    print(
        f"Route thresholds: "
        f"PASS < {args.review_ratio * 100:.1f}%, "
        f"REVIEW < {args.fail_ratio * 100:.1f}%, "
        f"FAIL >= {args.fail_ratio * 100:.1f}%"
    )

    print(f"Stride          : {args.stride}")

    results = []

    for root in existing_roots:
        for town_dir, route_dir in discover_routes(root):

            for condition in NIGHT_CONDITIONS:

                print()
                print(
                    f"[QC] {town_dir.name} / "
                    f"{route_dir.name} / "
                    f"{condition}"
                )

                result = analyze_condition(
                    root,
                    town_dir,
                    route_dir,
                    condition,
                    args,
                )

                if result is not None:
                    results.append(result)

                    print(
                        f"  -> dark "
                        f"{result['dark_frames']}/"
                        f"{result['analyzed_frames']} "
                        f"({result['dark_frame_ratio'] * 100:.2f}%) "
                        f"[{result['status']}]"
                    )

    print_summary(results)

    save_csv(
        results,
        args.output,
    )

    print()
    print(f"CSV saved: {args.output}")


if __name__ == "__main__":
    main()