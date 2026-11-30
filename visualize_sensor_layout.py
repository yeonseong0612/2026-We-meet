#!/usr/bin/env python3

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


# ============================================================
# Project root
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from CFG.config import cfg


# ============================================================
# CARLA Tesla Model 3 bounding box
# measured previously
# ============================================================

BB_X_MIN = -2.367
BB_X_MAX =  2.425

BB_Y_MIN = -1.082
BB_Y_MAX =  1.082

BB_Z_MIN = -0.008
BB_Z_MAX =  1.480


# ============================================================
# Sensor configuration from CFG
# ============================================================

def get_sensors_from_cfg():
    sensors = []

    # --------------------------------------------------------
    # Stereo cameras
    # --------------------------------------------------------

    cam = cfg.SENSOR.CAMERA
    stereo = cfg.SENSOR.STEREO

    sensors.append({
        "name": "CAMERA_LEFT",
        "type": "camera",
        "x": float(cam.X),
        "y": float(stereo.LEFT_Y),
        "z": float(cam.Z),
        "roll": float(cam.ROLL),
        "pitch": float(cam.PITCH),
        "yaw": float(cam.YAW),
    })

    sensors.append({
        "name": "CAMERA_RIGHT",
        "type": "camera",
        "x": float(cam.X),
        "y": float(stereo.RIGHT_Y),
        "z": float(cam.Z),
        "roll": float(cam.ROLL),
        "pitch": float(cam.PITCH),
        "yaw": float(cam.YAW),
    })

    # --------------------------------------------------------
    # LiDAR
    # --------------------------------------------------------

    lidar = cfg.SENSOR.LIDAR

    sensors.append({
        "name": "LIDAR",
        "type": "lidar",
        "x": float(lidar.X),
        "y": float(lidar.Y),
        "z": float(lidar.Z),
        "roll": float(lidar.ROLL),
        "pitch": float(lidar.PITCH),
        "yaw": float(lidar.YAW),
    })

    # --------------------------------------------------------
    # Radar sensors
    # --------------------------------------------------------

    radar_names = [
        "RADAR",
        "RADAR_FRONT_LEFT",
        "RADAR_FRONT_RIGHT",
    ]

    for name in radar_names:
        radar = getattr(cfg.SENSOR, name)

        sensors.append({
            "name": name,
            "type": "radar",
            "x": float(radar.X),
            "y": float(radar.Y),
            "z": float(radar.Z),
            "roll": float(radar.ROLL),
            "pitch": float(radar.PITCH),
            "yaw": float(radar.YAW),
        })

    return sensors


# ============================================================
# Print configuration
# ============================================================

def print_sensor_table(sensors):
    print()
    print("=" * 95)
    print("SENSOR LAYOUT FROM CFG")
    print("=" * 95)

    print(
        f"{'Sensor':<22}"
        f"{'Type':<10}"
        f"{'X':>9}"
        f"{'Y':>9}"
        f"{'Z':>9}"
        f"{'Roll':>9}"
        f"{'Pitch':>9}"
        f"{'Yaw':>9}"
    )

    print("-" * 95)

    for s in sensors:
        print(
            f"{s['name']:<22}"
            f"{s['type']:<10}"
            f"{s['x']:>9.3f}"
            f"{s['y']:>9.3f}"
            f"{s['z']:>9.3f}"
            f"{s['roll']:>9.1f}"
            f"{s['pitch']:>9.1f}"
            f"{s['yaw']:>9.1f}"
        )

    print("=" * 95)


# ============================================================
# Plot helpers
# ============================================================

MARKERS = {
    "camera": "s",
    "lidar": "*",
    "radar": "D",
}

SIZES = {
    "camera": 100,
    "lidar": 180,
    "radar": 90,
}


def draw_sensor(ax, sensor, px, py):
    ax.scatter(
        px,
        py,
        marker=MARKERS[sensor["type"]],
        s=SIZES[sensor["type"]],
        label=sensor["name"],
        zorder=5,
    )

    ax.annotate(
        sensor["name"],
        xy=(px, py),
        xytext=(7, 7),
        textcoords="offset points",
        fontsize=8,
        zorder=6,
    )


def draw_origin(ax, px=0.0, py=0.0):
    ax.scatter(
        px,
        py,
        marker="x",
        s=110,
        linewidth=2.2,
        label="Vehicle origin",
        zorder=7,
    )


def unique_legend(ax):
    handles, labels = ax.get_legend_handles_labels()

    unique = {}

    for handle, label in zip(handles, labels):
        if label not in unique:
            unique[label] = handle

    ax.legend(
        unique.values(),
        unique.keys(),
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
    )


# ============================================================
# Axis arrows
# ============================================================

def draw_top_axes(ax):
    # +X
    ax.annotate(
        "",
        xy=(2.8, 0.0),
        xytext=(0.25, 0.0),
        arrowprops=dict(
            arrowstyle="->",
            linewidth=1.5,
        ),
        zorder=10,
    )

    ax.text(
        0.85,
        0.08,
        "+X / Forward",
        ha="center",
        va="bottom",
    )

    # +Y
    ax.annotate(
        "",
        xy=(0.0, 1.4),
        xytext=(0.0, 0.25),
        arrowprops=dict(
            arrowstyle="->",
            linewidth=1.5,
        ),
        zorder=10,
    )

    ax.text(
        0.08,
        0.78,
        "+Y / Right",
        ha="left",
        va="center",
    )


def draw_side_axes(ax):
    # +X
    ax.annotate(
        "",
        xy=(2.8, 0.0),
        xytext=(0.25, 0.0),
        arrowprops=dict(
            arrowstyle="->",
            linewidth=1.5,
        ),
        zorder=10,
    )

    ax.text(
        0.85,
        0.08,
        "+X / Forward",
        ha="center",
        va="bottom",
    )

    # +Z
    ax.annotate(
        "",
        xy=(0.0, 1.95),
        xytext=(0.0, 0.25),
        arrowprops=dict(
            arrowstyle="->",
            linewidth=1.5,
        ),
        zorder=10,
    )

    ax.text(
        0.08,
        1.1,
        "+Z / Up",
        ha="left",
        va="center",
    )


def draw_front_axes(ax):
    # +Y
    ax.annotate(
        "",
        xy=(1.35, 0.0),
        xytext=(0.2, 0.0),
        arrowprops=dict(
            arrowstyle="->",
            linewidth=1.5,
        ),
        zorder=10,
    )

    ax.text(
        0.65,
        0.08,
        "+Y / Right",
        ha="center",
        va="bottom",
    )

    # +Z
    ax.annotate(
        "",
        xy=(0.0, 1.95),
        xytext=(0.0, 0.25),
        arrowprops=dict(
            arrowstyle="->",
            linewidth=1.5,
        ),
        zorder=10,
    )

    ax.text(
        0.08,
        1.1,
        "+Z / Up",
        ha="left",
        va="center",
    )


# ============================================================
# Side View X-Z
# ============================================================

def plot_side(sensors, output_dir):
    fig, ax = plt.subplots(figsize=(12, 6))

    vehicle = Rectangle(
        (BB_X_MIN, BB_Z_MIN),
        BB_X_MAX - BB_X_MIN,
        BB_Z_MAX - BB_Z_MIN,
        fill=False,
        linewidth=2,
        label="Vehicle bounding box",
        zorder=2,
    )

    ax.add_patch(vehicle)

    draw_origin(ax)

    for sensor in sensors:
        draw_sensor(
            ax,
            sensor,
            sensor["x"],
            sensor["z"],
        )

        ax.plot(
            [sensor["x"], sensor["x"]],
            [0, sensor["z"]],
            linestyle=":",
            linewidth=0.8,
            alpha=0.6,
        )

    ax.axhline(
        0,
        linewidth=1,
        alpha=0.5,
    )

    ax.axvline(
        0,
        linewidth=1,
        alpha=0.5,
    )

    draw_side_axes(ax)

    ax.set_xlim(-2.8, 3.0)
    ax.set_ylim(-0.2, 2.1)

    ax.set_xlabel("X [m]  (front →)")
    ax.set_ylabel("Z [m]")

    ax.set_title(
        "CARLA Tesla Model 3 — Sensor Layout (Side View)"
    )

    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    unique_legend(ax)

    plt.tight_layout()

    output = output_dir / "sensor_layout_side.png"

    plt.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    print(f"[SAVE] {output}")

    plt.close(fig)


# ============================================================
# Top View X-Y
# ============================================================

def plot_top(sensors, output_dir):
    fig, ax = plt.subplots(figsize=(12, 6))

    vehicle = Rectangle(
        (BB_X_MIN, BB_Y_MIN),
        BB_X_MAX - BB_X_MIN,
        BB_Y_MAX - BB_Y_MIN,
        fill=False,
        linewidth=2,
        label="Vehicle bounding box",
        zorder=2,
    )

    ax.add_patch(vehicle)

    draw_origin(ax)

    for sensor in sensors:
        draw_sensor(
            ax,
            sensor,
            sensor["x"],
            sensor["y"],
        )

    ax.axhline(
        0,
        linewidth=1,
        alpha=0.5,
    )

    ax.axvline(
        0,
        linewidth=1,
        alpha=0.5,
    )

    draw_top_axes(ax)

    ax.set_xlim(-2.8, 3.0)
    ax.set_ylim(-1.5, 1.5)

    ax.set_xlabel("X [m]  (front →)")
    ax.set_ylabel("Y [m]  (right →)")

    ax.set_title(
        "CARLA Tesla Model 3 — Sensor Layout (Top View)"
    )

    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    unique_legend(ax)

    plt.tight_layout()

    output = output_dir / "sensor_layout_top.png"

    plt.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    print(f"[SAVE] {output}")

    plt.close(fig)


# ============================================================
# Front View Y-Z
# ============================================================

def plot_front(sensors, output_dir):
    fig, ax = plt.subplots(figsize=(8, 7))

    vehicle = Rectangle(
        (BB_Y_MIN, BB_Z_MIN),
        BB_Y_MAX - BB_Y_MIN,
        BB_Z_MAX - BB_Z_MIN,
        fill=False,
        linewidth=2,
        label="Vehicle bounding box",
        zorder=2,
    )

    ax.add_patch(vehicle)

    draw_origin(ax)

    for sensor in sensors:
        draw_sensor(
            ax,
            sensor,
            sensor["y"],
            sensor["z"],
        )

    ax.axhline(
        0,
        linewidth=1,
        alpha=0.5,
    )

    ax.axvline(
        0,
        linewidth=1,
        alpha=0.5,
    )

    draw_front_axes(ax)

    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-0.2, 2.1)

    ax.set_xlabel("Y [m]  (right →)")
    ax.set_ylabel("Z [m]")

    ax.set_title(
        "CARLA Tesla Model 3 — Sensor Layout (Front View)"
    )

    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    unique_legend(ax)

    plt.tight_layout()

    output = output_dir / "sensor_layout_front.png"

    plt.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    print(f"[SAVE] {output}")

    plt.close(fig)


# ============================================================
# Main
# ============================================================

def main():
    sensors = get_sensors_from_cfg()

    print_sensor_table(sensors)

    output_dir = (
        PROJECT_ROOT
        / "sensor_layout_visualization"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    plot_side(
        sensors,
        output_dir,
    )

    plot_top(
        sensors,
        output_dir,
    )

    plot_front(
        sensors,
        output_dir,
    )

    print()
    print(f"[DONE] {output_dir}")


if __name__ == "__main__":
    main()