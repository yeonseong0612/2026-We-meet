import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def load_lidar(path: Path):
    pts = np.load(path)

    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"Unexpected LiDAR shape: {pts.shape}")

    xyz = pts[:, :3]

    intensity = None
    if pts.shape[1] >= 4:
        intensity = pts[:, 3]

    return xyz, intensity


def load_channel(path: Path | None, expected_points: int):
    if path is None:
        return None

    if not path.exists():
        raise FileNotFoundError(path)

    ch = np.load(path)

    ch = np.asarray(ch).reshape(-1)

    if len(ch) != expected_points:
        raise ValueError(
            f"LiDAR/channel length mismatch: "
            f"lidar={expected_points}, channel={len(ch)}"
        )

    return ch


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--lidar",
        required=True,
        help="Path to LiDAR .npy file",
    )

    parser.add_argument(
        "--channel",
        default=None,
        help="Optional matching lidar_channel .npy file",
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Output image path. If omitted, plt.show() is used.",
    )

    parser.add_argument(
        "--range",
        type=float,
        default=60.0,
        help="Forward visualization range [m]",
    )

    parser.add_argument(
        "--side-range",
        type=float,
        default=30.0,
        help="Left/right visualization range [m]",
    )

    parser.add_argument(
        "--z-min",
        type=float,
        default=-3.0,
    )

    parser.add_argument(
        "--z-max",
        type=float,
        default=8.0,
    )

    parser.add_argument(
        "--min-radius",
        type=float,
        default=0.0,
        help="Remove points closer than this XY radius [m]",
    )

    parser.add_argument(
        "--color-by",
        choices=["z", "channel", "intensity"],
        default="z",
    )

    args = parser.parse_args()

    lidar_path = Path(args.lidar)

    channel_path = (
        Path(args.channel)
        if args.channel is not None
        else None
    )

    xyz, intensity = load_lidar(lidar_path)

    channel = load_channel(
        channel_path,
        expected_points=len(xyz),
    )

    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]

    radius_xy = np.sqrt(x**2 + y**2)

    mask = (
        (x >= 0.0)
        & (x <= args.range)
        & (y >= -args.side_range)
        & (y <= args.side_range)
        & (z >= args.z_min)
        & (z <= args.z_max)
        & (radius_xy >= args.min_radius)
    )

    x = x[mask]
    y = y[mask]
    z = z[mask]

    if intensity is not None:
        intensity = intensity[mask]

    if channel is not None:
        channel = channel[mask]

    if len(x) == 0:
        raise RuntimeError("No points remain after filtering.")

    print("=" * 60)
    print("LiDAR visualization")
    print("=" * 60)
    print(f"LiDAR file    : {lidar_path}")
    print(f"Points kept   : {len(x):,}")
    print(f"X range       : {x.min():.2f} ~ {x.max():.2f} m")
    print(f"Y range       : {y.min():.2f} ~ {y.max():.2f} m")
    print(f"Z range       : {z.min():.2f} ~ {z.max():.2f} m")

    if channel is not None:
        unique_channels = np.unique(channel)
        print(
            f"Channels      : {len(unique_channels)} "
            f"({unique_channels.min()} ~ {unique_channels.max()})"
        )

    print("=" * 60)

    if args.color_by == "channel":
        if channel is None:
            raise ValueError(
                "--color-by channel requires --channel"
            )

        color = channel
        color_label = "LiDAR channel"

    elif args.color_by == "intensity":
        if intensity is None:
            raise ValueError(
                "LiDAR file does not contain intensity."
            )

        color = intensity
        color_label = "Intensity"

    else:
        color = z
        color_label = "Z [m]"

    fig = plt.figure(
        figsize=(18, 8),
        constrained_layout=True,
    )

    # ============================================================
    # BEV
    # ============================================================
    ax1 = fig.add_subplot(1, 2, 1)

    sc1 = ax1.scatter(
        x,
        y,
        c=color,
        s=1.0,
        linewidths=0,
    )

    ax1.scatter(
        [0],
        [0],
        marker="x",
        s=100,
        linewidths=2,
        label="LiDAR",
    )

    ax1.set_title("LiDAR BEV")

    ax1.set_xlabel("X [m] (forward)")
    ax1.set_ylabel("Y [m] (CARLA: right +)")

    ax1.set_xlim(
        0,
        args.range,
    )

    ax1.set_ylim(
        -args.side_range,
        args.side_range,
    )

    ax1.set_aspect(
        "equal",
        adjustable="box",
    )

    ax1.grid(
        True,
        alpha=0.25,
    )

    ax1.legend(
        loc="upper left",
    )

    cb1 = fig.colorbar(
        sc1,
        ax=ax1,
        fraction=0.046,
        pad=0.04,
    )

    cb1.set_label(
        color_label
    )

    # ============================================================
    # 3D perspective
    # ============================================================
    ax2 = fig.add_subplot(
        1,
        2,
        2,
        projection="3d",
    )

    sc2 = ax2.scatter(
        x,
        y,
        z,
        c=color,
        s=1.0,
        linewidths=0,
        depthshade=False,
    )

    ax2.scatter(
        [0],
        [0],
        [0],
        marker="x",
        s=80,
        linewidths=2,
    )

    ax2.set_title(
        "LiDAR Perspective View"
    )

    ax2.set_xlabel(
        "X [m] (forward)"
    )

    ax2.set_ylabel(
        "Y [m] (CARLA: right +)"
    )

    ax2.set_zlabel(
        "Z [m]"
    )

    ax2.set_xlim(
        0,
        args.range,
    )

    ax2.set_ylim(
        -args.side_range,
        args.side_range,
    )

    ax2.set_zlim(
        args.z_min,
        args.z_max,
    )

    # 중요:
    # matplotlib 3D 기본 비율은 실제 거리비를 보존하지 않으므로
    # X/Y/Z 범위를 실제 길이에 비례하게 설정
    ax2.set_box_aspect(
        (
            args.range,
            args.side_range * 2,
            args.z_max - args.z_min,
        )
    )

    # 차량 뒤쪽/위에서 앞을 바라보는 느낌
    ax2.view_init(
        elev=25,
        azim=-135,
    )

    ax2.grid(True)

    cb2 = fig.colorbar(
        sc2,
        ax=ax2,
        fraction=0.046,
        pad=0.08,
        shrink=0.75,
    )

    cb2.set_label(
        color_label
    )

    fig.suptitle(
        f"{lidar_path.parent.parent.parent.parent.name} / "
        f"{lidar_path.parent.parent.parent.name} / "
        f"{lidar_path.stem}",
        fontsize=14,
    )

    if args.output:
        output_path = Path(args.output)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight",
        )

        print(f"[SAVE] {output_path}")

    else:
        plt.show()


if __name__ == "__main__":
    main()