#!/usr/bin/env python3

from pathlib import Path
import argparse

import cv2
import numpy as np
import matplotlib.pyplot as plt


def stem_set(path):
    if not path.exists():
        return set()
    return {
        p.stem
        for p in path.iterdir()
        if p.is_file()
    }


def find_file(directory, stem):
    files = list(directory.glob(f"{stem}.*"))
    if not files:
        return None
    return files[0]


def load_image(path):
    if path is None:
        return None

    suffix = path.suffix.lower()

    # --------------------------------------------------------
    # NumPy array
    # --------------------------------------------------------
    if suffix == ".npy":
        return np.load(path)

    if suffix == ".npz":
        data = np.load(path)
        key = list(data.keys())[0]
        return data[key]

    # --------------------------------------------------------
    # Normal image
    # --------------------------------------------------------
    img = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED,
    )

    if img is None:
        raise RuntimeError(
            f"Failed to read {path}"
        )

    if img.ndim == 3:
        img = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB,
        )

    return img


def load_array(path):
    if path is None:
        return None

    suffix = path.suffix.lower()

    if suffix == ".npy":
        return np.load(path)

    if suffix == ".npz":
        data = np.load(path)
        key = list(data.keys())[0]
        return data[key]

    if suffix in [".txt", ".csv"]:
        return np.loadtxt(path)

    raise RuntimeError(
        f"Unsupported array format: {path}"
    )


def normalize_for_display(img):
    if img is None:
        return None

    arr = img.astype(np.float32)

    valid = np.isfinite(arr)

    if not np.any(valid):
        return np.zeros_like(arr)

    lo = np.percentile(
        arr[valid],
        2,
    )

    hi = np.percentile(
        arr[valid],
        98,
    )

    if hi <= lo:
        hi = lo + 1.0

    arr = np.clip(
        (arr - lo) / (hi - lo),
        0,
        1,
    )

    return arr


def plot_lidar_bev(ax, points):
    if points is None or len(points) == 0:
        ax.text(
            0.5,
            0.5,
            "No LiDAR",
            ha="center",
            va="center",
        )
        return

    points = np.asarray(points)

    if points.ndim != 2 or points.shape[1] < 3:
        ax.text(
            0.5,
            0.5,
            f"Unexpected LiDAR shape\n{points.shape}",
            ha="center",
            va="center",
        )
        return

    x = points[:, 0]
    y = points[:, 1]

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x >= -5)
        & (x <= 120)
        & (np.abs(y) <= 40)
    )

    x = x[valid]
    y = y[valid]

    ax.scatter(
        x,
        y,
        s=0.5,
    )

    # Ego vehicle
    ax.plot(
        [0],
        [0],
        marker="x",
        markersize=8,
    )

    ax.set_xlim(-5, 120)
    ax.set_ylim(-40, 40)

    ax.set_aspect("equal")

    ax.set_xlabel("X / forward [m]")
    ax.set_ylabel("Y / right [m]")

    ax.grid(
        True,
        alpha=0.2,
    )


def plot_radar_bev(ax, points):
    if points is None or len(points) == 0:
        ax.text(
            0.5,
            0.5,
            "No Radar",
            ha="center",
            va="center",
        )
        return

    points = np.asarray(points)

    if points.ndim != 2 or points.shape[1] < 2:
        ax.text(
            0.5,
            0.5,
            f"Unexpected Radar shape\n{points.shape}",
            ha="center",
            va="center",
        )
        return

    # Dataset is expected to store Cartesian radar coordinates
    x = points[:, 0]
    y = points[:, 1]

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x >= -5)
        & (x <= 120)
        & (np.abs(y) <= 60)
    )

    x = x[valid]
    y = y[valid]

    ax.scatter(
        x,
        y,
        s=4,
    )

    ax.plot(
        [0],
        [0],
        marker="x",
        markersize=8,
    )

    ax.set_xlim(-5, 120)
    ax.set_ylim(-60, 60)

    ax.set_aspect("equal")

    ax.set_xlabel("X / forward [m]")
    ax.set_ylabel("Y / right [m]")

    ax.grid(
        True,
        alpha=0.2,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default=(
            "/home/gpuadmin/Dataset/carla/"
            "sensor_layout_test_seed1/"
            "Town10/route_0"
        ),
    )

    parser.add_argument(
        "--condition",
        default="day_clear",
    )

    parser.add_argument(
        "--frame",
        default=None,
        help="Frame stem. Default: middle common frame.",
    )

    parser.add_argument(
        "--output",
        default="sensor_test_visualization.png",
    )

    args = parser.parse_args()

    root = Path(args.root)

    rgb_left_dir = (
        root
        / "conditions"
        / args.condition
        / "rgb_left"
    )

    rgb_right_dir = (
        root
        / "conditions"
        / args.condition
        / "rgb_right"
    )

    disparity_dir = (
        root
        / "geometry"
        / "disparity"
    )

    semantic_dir = (
        root
        / "geometry"
        / "semantic"
    )

    lidar_dir = (
        root
        / "geometry"
        / "lidar"
    )

    radar_dir = (
        root
        / "geometry"
        / "radar"
    )

    modalities = {
        "rgb_left": stem_set(rgb_left_dir),
        "rgb_right": stem_set(rgb_right_dir),
        "disparity": stem_set(disparity_dir),
        "semantic": stem_set(semantic_dir),
        "lidar": stem_set(lidar_dir),
        "radar": stem_set(radar_dir),
    }

    print()
    print("=" * 70)
    print("MODALITY COUNTS")
    print("=" * 70)

    for name, stems in modalities.items():
        print(
            f"{name:<12}: {len(stems)}"
        )

    common = None

    for stems in modalities.values():
        if not stems:
            continue

        if common is None:
            common = set(stems)
        else:
            common &= stems

    if not common:
        raise RuntimeError(
            "No frame common to all modalities."
        )

    common = sorted(common)

    print()
    print(
        f"Common frames : {len(common)}"
    )

    if args.frame is not None:
        frame = args.frame

        if frame not in common:
            raise RuntimeError(
                f"Frame {frame} is not common "
                "to all modalities."
            )

    else:
        frame = common[
            len(common) // 2
        ]

    print(
        f"Selected frame: {frame}"
    )

    print("=" * 70)

    rgb_left = load_image(
        find_file(
            rgb_left_dir,
            frame,
        )
    )

    rgb_right = load_image(
        find_file(
            rgb_right_dir,
            frame,
        )
    )

    disparity = load_image(
        find_file(
            disparity_dir,
            frame,
        )
    )

    semantic = load_image(
        find_file(
            semantic_dir,
            frame,
        )
    )

    lidar = load_array(
        find_file(
            lidar_dir,
            frame,
        )
    )

    radar = load_array(
        find_file(
            radar_dir,
            frame,
        )
    )

    print()
    print("DATA SHAPES")

    print(
        "RGB left :",
        None if rgb_left is None else rgb_left.shape,
    )

    print(
        "RGB right:",
        None if rgb_right is None else rgb_right.shape,
    )

    print(
        "Disparity:",
        None if disparity is None else disparity.shape,
    )

    print(
        "Semantic :",
        None if semantic is None else semantic.shape,
    )

    print(
        "LiDAR    :",
        None if lidar is None else lidar.shape,
    )

    print(
        "Radar    :",
        None if radar is None else radar.shape,
    )

    fig = plt.figure(
        figsize=(18, 11)
    )

    # --------------------------------------------------------
    # RGB Left
    # --------------------------------------------------------

    ax = fig.add_subplot(
        2,
        3,
        1,
    )

    ax.imshow(rgb_left)
    ax.set_title("RGB Left")
    ax.axis("off")

    # --------------------------------------------------------
    # RGB Right
    # --------------------------------------------------------

    ax = fig.add_subplot(
        2,
        3,
        2,
    )

    ax.imshow(rgb_right)
    ax.set_title("RGB Right")
    ax.axis("off")

    # --------------------------------------------------------
    # Disparity
    # --------------------------------------------------------

    ax = fig.add_subplot(
        2,
        3,
        3,
    )

    disp_vis = normalize_for_display(
        disparity
    )

    im = ax.imshow(
        disp_vis,
        cmap="turbo",
    )

    ax.set_title("Disparity")
    ax.axis("off")

    fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )

    # --------------------------------------------------------
    # Semantic
    # --------------------------------------------------------

    ax = fig.add_subplot(
        2,
        3,
        4,
    )

    ax.imshow(
        semantic,
        cmap=(
            "tab20"
            if semantic.ndim == 2
            else None
        ),
    )

    ax.set_title("Semantic")
    ax.axis("off")

    # --------------------------------------------------------
    # LiDAR
    # --------------------------------------------------------

    ax = fig.add_subplot(
        2,
        3,
        5,
    )

    plot_lidar_bev(
        ax,
        lidar,
    )

    ax.set_title(
        f"LiDAR BEV\nshape={lidar.shape}"
    )

    # --------------------------------------------------------
    # Radar
    # --------------------------------------------------------

    ax = fig.add_subplot(
        2,
        3,
        6,
    )

    plot_radar_bev(
        ax,
        radar,
    )

    ax.set_title(
        f"Radar BEV\nshape={radar.shape}"
    )

    fig.suptitle(
        f"Town10 / route_0 / {args.condition} / frame {frame}",
        fontsize=16,
    )

    plt.tight_layout()

    output = Path(args.output)

    if not output.is_absolute():
        output = (
            Path.cwd()
            / output
        )

    plt.savefig(
        output,
        dpi=180,
        bbox_inches="tight",
    )

    print()
    print(
        f"[SAVE] {output}"
    )


if __name__ == "__main__":
    main()
