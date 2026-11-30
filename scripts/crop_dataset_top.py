#!/usr/bin/env python3

import argparse
import copy
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2


cv2.setNumThreads(0)

ORIGINAL_H = 768
CROP_TOP = 192
TARGET_H = 576


def atomic_write_image(dst: Path, img):
    dst.parent.mkdir(parents=True, exist_ok=True)

    tmp = dst.with_name(
        dst.stem + ".crop_tmp" + dst.suffix
    )

    if not cv2.imwrite(str(tmp), img):
        raise RuntimeError(f"Failed to write: {tmp}")

    os.replace(tmp, dst)


def crop_image_inplace(path: Path):
    img = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED,
    )

    if img is None:
        raise RuntimeError(f"Failed to read: {path}")

    h, w = img.shape[:2]

    # Resume-safe
    if h == TARGET_H:
        return "skip"

    if h != ORIGINAL_H:
        raise RuntimeError(
            f"Unexpected image size {w}x{h}: {path}"
        )

    cropped = img[CROP_TOP:, ...]

    atomic_write_image(path, cropped)

    return "crop"


def update_camera_entry(cam: dict):
    """
    Crop only changes image coordinate origin.

    1024x768 -> 1024x576
    cy_new = cy_old - 192

    fx, fy, cx and extrinsics remain unchanged.
    """

    height = cam.get("height")

    # Already processed
    if height == TARGET_H:
        return

    if height is not None and height != ORIGINAL_H:
        raise RuntimeError(
            f"Unexpected camera height: {height}"
        )

    if "height" in cam:
        cam["height"] = TARGET_H

    if "cy" in cam:
        cam["cy"] = float(cam["cy"]) - CROP_TOP

    if "K" in cam:
        cam["K"][1][2] = (
            float(cam["K"][1][2]) - CROP_TOP
        )

    if "K_inv" in cam:
        fx = float(cam["fx"])
        fy = float(cam["fy"])
        cx = float(cam["cx"])
        cy = float(cam["cy"])

        cam["K_inv"] = [
            [1.0 / fx, 0.0, -cx / fx],
            [0.0, 1.0 / fy, -cy / fy],
            [0.0, 0.0, 1.0],
        ]


def update_route_calibration(path: Path):
    """
    Route-level calibration:
      rgb_left  -> crop calibration
      rgb_right -> crop calibration

    depth / semantic are untouched.
    """

    backup = path.with_name(
        "calibration.pre_crop.json"
    )

    if not backup.exists():
        shutil.copy2(path, backup)

    with path.open("r", encoding="utf-8") as f:
        calib = json.load(f)

    if "cameras" in calib:
        for name in [
            "rgb_left",
            "rgb_right",
        ]:
            if name in calib["cameras"]:
                update_camera_entry(
                    calib["cameras"][name]
                )

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            calib,
            f,
            indent=2,
            ensure_ascii=False,
        )
        f.write("\n")


def update_global_calibration(path: Path):
    """
    Global compact calibration.

    camera_model:
        cropped RGB model (1024x576, cy=192)

    full_camera_model:
        uncropped camera model for depth / semantic
        (1024x768, cy=384)
    """

    backup = path.with_name(
        "calibration.pre_crop.json"
    )

    if not backup.exists():
        shutil.copy2(path, backup)

    with path.open("r", encoding="utf-8") as f:
        calib = json.load(f)

    if "camera_model" not in calib:
        raise RuntimeError(
            "Global calibration has no camera_model"
        )

    # Preserve original model before modifying it.
    if "full_camera_model" not in calib:
        calib["full_camera_model"] = copy.deepcopy(
            calib["camera_model"]
        )

    # camera_model becomes cropped RGB model.
    update_camera_entry(
        calib["camera_model"]
    )

    sensors = calib.get("sensors", {})

    if "rgb_left" in sensors:
        sensors["rgb_left"][
            "camera_model"
        ] = "camera_model"

    if "rgb_right" in sensors:
        sensors["rgb_right"][
            "camera_model"
        ] = "camera_model"

    # Uncropped modalities
    if "depth" in sensors:
        sensors["depth"][
            "camera_model"
        ] = "full_camera_model"

    if "semantic" in sensors:
        sensors["semantic"][
            "camera_model"
        ] = "full_camera_model"

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            calib,
            f,
            indent=2,
            ensure_ascii=False,
        )
        f.write("\n")


def gather_tasks(route: Path):
    tasks = []

    # --------------------------------------------------------
    # All weather RGB
    # --------------------------------------------------------
    conditions_root = route / "conditions"

    if conditions_root.exists():
        for condition in sorted(
            conditions_root.iterdir()
        ):
            if not condition.is_dir():
                continue

            for camera in [
                "rgb_left",
                "rgb_right",
            ]:
                folder = condition / camera

                if not folder.exists():
                    continue

                tasks.extend(
                    sorted(folder.glob("*.png"))
                )

    # --------------------------------------------------------
    # Disparity
    # --------------------------------------------------------
    disparity = (
        route
        / "geometry"
        / "disparity"
    )

    if disparity.exists():
        tasks.extend(
            sorted(disparity.glob("*.png"))
        )

    return tasks


def process_route(
    route: Path,
    workers: int,
):
    tasks = gather_tasks(route)

    stats = {
        "cropped": 0,
        "skipped": 0,
    }

    print()
    print("=" * 70)
    print(f"ROUTE: {route}")
    print(f"FILES: {len(tasks):,}")
    print("=" * 70)

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:

        futures = {
            executor.submit(
                crop_image_inplace,
                p,
            ): p
            for p in tasks
        }

        total = len(futures)
        completed = 0

        for future in as_completed(futures):
            path = futures[future]

            try:
                result = future.result()
            except Exception as e:
                raise RuntimeError(
                    f"FAILED: {path}\n{e}"
                ) from e

            if result == "crop":
                stats["cropped"] += 1
            else:
                stats["skipped"] += 1

            completed += 1

            if (
                completed % 1000 == 0
                or completed == total
            ):
                print(
                    f"[{completed:,}/{total:,}] "
                    f"cropped={stats['cropped']:,} "
                    f"skipped={stats['skipped']:,}"
                )

    route_calib = (
        route
        / "geometry"
        / "calibration.json"
    )

    if route_calib.exists():
        update_route_calibration(
            route_calib
        )

    return stats


def validate_dataset(routes):
    print()
    print("=" * 70)
    print("FINAL VALIDATION")
    print("=" * 70)

    errors = []

    for route in routes:
        if not route.is_dir():
            continue

        # ----------------------------------------------------
        # RGB
        # ----------------------------------------------------
        conditions = route / "conditions"

        if conditions.exists():
            for condition in conditions.iterdir():
                if not condition.is_dir():
                    continue

                for camera in [
                    "rgb_left",
                    "rgb_right",
                ]:
                    folder = condition / camera

                    if not folder.exists():
                        continue

                    for p in folder.glob("*.png"):
                        img = cv2.imread(
                            str(p),
                            cv2.IMREAD_UNCHANGED,
                        )

                        if (
                            img is None
                            or img.shape[0] != TARGET_H
                            or img.shape[1] != 1024
                        ):
                            errors.append(
                                f"RGB: {p}"
                            )
                            break

        # ----------------------------------------------------
        # Disparity
        # ----------------------------------------------------
        disparity = (
            route
            / "geometry"
            / "disparity"
        )

        if disparity.exists():
            for p in disparity.glob("*.png"):
                img = cv2.imread(
                    str(p),
                    cv2.IMREAD_UNCHANGED,
                )

                if (
                    img is None
                    or img.shape[0] != TARGET_H
                    or img.shape[1] != 1024
                ):
                    errors.append(
                        f"DISPARITY: {p}"
                    )
                    break

    if errors:
        print("[FAIL]")

        for e in errors[:50]:
            print(" ", e)

        raise RuntimeError(
            f"{len(errors)} validation error(s)"
        )

    print(
        "[PASS] RGB and disparity are all 1024x576."
    )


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
        "--workers",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--town",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--route",
        type=str,
        default=None,
    )

    args = parser.parse_args()

    root = args.dataset_root.resolve()

    if args.town is not None and args.route is not None:
        routes = [
            root / args.town / args.route
        ]

    elif args.town is not None:
        routes = sorted(
            p for p in (root / args.town).glob("route_*")
            if p.is_dir()
        )

    else:
        routes = sorted(
            p for p in root.glob("Town*/route_*")
            if p.is_dir()
        )

    print("=" * 70)
    print("CARLA DATASET TOP CROP")
    print("=" * 70)
    print(f"Dataset   : {root}")
    print(f"Routes    : {len(routes)}")
    print(f"Crop      : top {CROP_TOP}px")
    print("RGB       : 1024x768 -> 1024x576")
    print("Disparity : 1024x768 -> 1024x576")
    print("Semantic  : UNCHANGED")
    print("Depth     : UNCHANGED")
    print(f"Workers   : {args.workers}")

    total_crop = 0
    total_skip = 0

    for i, route in enumerate(
        routes,
        1,
    ):
        print()
        print(
            f"[{i}/{len(routes)}] "
            f"{route.relative_to(root)}"
        )

        stats = process_route(
            route,
            args.workers,
        )

        total_crop += stats["cropped"]
        total_skip += stats["skipped"]

    global_calib = (
        root
        / "calibration.json"
    )

    if global_calib.exists():
        update_global_calibration(
            global_calib
        )

    print()
    print("=" * 70)
    print("PROCESSING COMPLETE")
    print("=" * 70)
    print(f"Cropped : {total_crop:,}")
    print(f"Skipped : {total_skip:,}")

    validate_dataset(routes)

    print()
    print("DONE")
    print(
        "Semantic and depth were NOT modified."
    )
    print(
        "Original calibration is preserved as "
        "calibration.pre_crop.json."
    )


if __name__ == "__main__":
    main()