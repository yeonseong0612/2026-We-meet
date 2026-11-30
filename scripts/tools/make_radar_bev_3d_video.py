#!/usr/bin/env python3
"""
scripts/tools/make_radar_bev_3d_video.py

PPT-oriented radar visualization.

Output:
    1600 x 600

    +------------------------+------------------------+
    |                        |                        |
    |       Radar BEV        | Radar 3D Perspective   |
    |                        |                        |
    +------------------------+------------------------+

No:
    - RGB projection
    - panel titles
    - frame number
    - radar point count
    - velocity statistics
    - sensor statistics
    - color legend
    - range / coverage text
    - outer margins
    - gap between panels

Inputs:
    geometry/radar/NNNNNN.npy
        float32 (N, 4)
        [x_ego, y_ego, z_ego, radial_velocity]

    geometry/radar_sensor_id/NNNNNN.npy
        uint8 (N,)
        0 = radar
        1 = radar_front_left
        2 = radar_front_right

    geometry/calibration.json
"""

import argparse
import os
import sys

import cv2
import numpy as np


# ============================================================
# Project
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

sys.path.insert(
    0,
    PROJECT_ROOT,
)


from CFG.config import cfg  # noqa: E402

from src.data.layout import geometry_dir  # noqa: E402

from src.data.radar_io import (  # noqa: E402
    RADAR_SENSOR_ORDER,
    load_radar_frame,
)

from scripts.tools.make_qa_videos import (  # noqa: E402
    RADAR_CFG_ATTR,
    RADAR_SENSOR_COLOR_BGR,
    colormap_colors,
    paint_pixels,
    read_json,
    sensor_extrinsic,
)

from scripts.tools.make_lidar_qa_video import (  # noqa: E402
    VirtualCamera,
    frame_stems,
    info,
    resolve_route_root,
    warn,
)

from scripts.tools.visualize_multisensor import (  # noqa: E402
    BEV_BACKGROUND,
    bev_to_px,
    draw_bev_grid,
)


# ============================================================
# Layout
# ============================================================

# No title bar.
#
# Each panel:
#   800 x 600
#
# BEV:
#   longitudinal = 120 m
#   lateral      = 160 m
#
# aspect:
#   160 / 120 = 4 / 3
#   800 / 600 = 4 / 3
#
# Therefore BEV physical scale is preserved.

CANVAS_W = 1600
CANVAS_H = 600

PANEL_W = CANVAS_W // 2
PANEL_H = CANVAS_H


# ============================================================
# Visualization configuration
# ============================================================

BEV_ROI = {
    "x_min": 0.0,
    "x_max": 120.0,
    "y_half": 80.0,
}


VIEW3D_RANGE = {
    "x": (0.0, 100.0),
    "y": (-60.0, 60.0),
    "z": (-3.0, 10.0),
}


VIEW3D_EYE = np.array(
    [-45.0, -30.0, 40.0],
    dtype=np.float64,
)

VIEW3D_TARGET = np.array(
    [45.0, 0.0, 0.0],
    dtype=np.float64,
)

VIEW3D_HFOV_DEG = 70.0


# ============================================================
# Style
# ============================================================

VIEW3D_BG = (
    12,
    12,
    12,
)

TEXT_WHITE = (
    235,
    235,
    235,
)

TEXT_DIM = (
    170,
    170,
    170,
)

COLORMAP = cv2.COLORMAP_TURBO

COLORMAP_LOW = 0.12


SENSOR_COLORS = np.array(
    [
        RADAR_SENSOR_COLOR_BGR[name]
        for name in RADAR_SENSOR_ORDER
    ],
    dtype=np.uint8,
)


# ============================================================
# Point size
# ============================================================

def disk_offsets(radius):

    r = int(radius)

    return tuple(
        (dx, dy)
        for dy in range(-r, r + 1)
        for dx in range(-r, r + 1)
        if dx * dx + dy * dy <= r * r + r
    )


BEV_POINT_OFFSETS = disk_offsets(
    0
)

VIEW3D_POINT_OFFSETS = disk_offsets(
    0
)


# ============================================================
# Radar metadata
# ============================================================

def radar_specs(calibration):

    meta = (
        ((calibration or {}).get("radars") or {})
        .get("sensors")
        or {}
    )

    specs = []

    for name in RADAR_SENSOR_ORDER:

        entry = meta.get(
            name
        ) or {}

        sensor_cfg = getattr(
            cfg.SENSOR,
            RADAR_CFG_ATTR[name],
        )

        if (
            entry.get(
                "T_ego_from_sensor"
            )
            is not None
        ):

            T = np.asarray(
                entry[
                    "T_ego_from_sensor"
                ],
                dtype=np.float64,
            )

        else:

            T, _ = sensor_extrinsic(
                calibration,
                name,
            )


        hfov = entry.get(
            "horizontal_fov"
        )

        if hfov is None:

            hfov = (
                sensor_cfg.HORIZONTAL_FOV
            )


        rng = entry.get(
            "range"
        )

        if rng is None:

            rng = (
                sensor_cfg.RANGE
            )


        specs.append(
            {
                "name": name,

                "x": float(
                    T[0, 3]
                ),

                "y": float(
                    T[1, 3]
                ),

                "yaw_deg": float(
                    np.degrees(
                        np.arctan2(
                            T[1, 0],
                            T[0, 0],
                        )
                    )
                ),

                "hfov_deg": float(
                    hfov
                ),

                "range_m": float(
                    rng
                ),
            }
        )

    return specs


# ============================================================
# Colors
# ============================================================

def diverging_lut():

    t = np.linspace(
        -1.0,
        1.0,
        256,
    )

    # BGR

    # approaching
    negative = np.array(
        [255.0, 110.0, 30.0]
    )

    # approximately zero
    zero = np.array(
        [225.0, 225.0, 225.0]
    )

    # receding
    positive = np.array(
        [40.0, 40.0, 255.0]
    )


    a = np.abs(
        t
    )[:, None]


    lut = np.where(
        t[:, None] < 0,

        zero
        + (
            negative
            - zero
        ) * a,

        zero
        + (
            positive
            - zero
        ) * a,
    )


    return lut.astype(
        np.uint8
    )


VELOCITY_LUT = (
    diverging_lut()
)


def velocity_colors(
    velocity,
    vmax,
):

    t = np.clip(
        velocity
        / max(
            vmax,
            1e-6,
        ),
        -1.0,
        1.0,
    )


    index = np.round(
        (
            t
            + 1.0
        )
        * 127.5
    ).astype(
        np.int64
    )


    return VELOCITY_LUT[
        index
    ]


def distance_colors(
    distance,
    max_distance,
):

    pad = (
        COLORMAP_LOW
        /
        (
            1.0
            - COLORMAP_LOW
        )
        *
        max_distance
    )


    return colormap_colors(
        distance,
        -pad,
        max_distance,
        COLORMAP,
    )


def point_colors(
    mode,
    points,
    sensor_ids,
    args,
):

    if mode == "velocity":

        return velocity_colors(
            points[
                :,
                3,
            ].astype(
                np.float64
            ),
            args.velocity_range,
        )


    if mode == "distance":

        distance = np.linalg.norm(
            points[
                :,
                :3,
            ].astype(
                np.float64
            ),
            axis=1,
        )


        return distance_colors(
            distance,
            args.max_distance,
        )


    # Sensor coloring
    return SENSOR_COLORS[
        np.clip(
            sensor_ids,
            0,
            len(
                SENSOR_COLORS
            ) - 1,
        )
    ]


# ============================================================
# BEV coverage
# ============================================================

def draw_coverage_sectors(
    bev,
    specs,
    bev_w,
    bev_h,
):

    overlay = bev.copy()


    for i, spec in enumerate(
        specs
    ):

        yaw = np.radians(
            spec[
                "yaw_deg"
            ]
        )


        half = (
            np.radians(
                spec[
                    "hfov_deg"
                ]
            )
            /
            2.0
        )


        angles = np.linspace(
            yaw - half,
            yaw + half,
            48,
        )


        xs = np.concatenate(
            [
                [
                    spec[
                        "x"
                    ]
                ],

                (
                    spec[
                        "x"
                    ]
                    +
                    spec[
                        "range_m"
                    ]
                    *
                    np.cos(
                        angles
                    )
                ),

                [
                    spec[
                        "x"
                    ]
                ],
            ]
        )


        ys = np.concatenate(
            [
                [
                    spec[
                        "y"
                    ]
                ],

                (
                    spec[
                        "y"
                    ]
                    +
                    spec[
                        "range_m"
                    ]
                    *
                    np.sin(
                        angles
                    )
                ),

                [
                    spec[
                        "y"
                    ]
                ],
            ]
        )


        px, py = bev_to_px(
            xs,
            ys,
            BEV_ROI,
            bev_w,
            bev_h,
        )


        poly = np.stack(
            [
                px,
                py,
            ],
            axis=1,
        )

        poly = (
            poly
            .round()
            .astype(
                np.int32
            )
        )


        color = tuple(
            int(c)
            for c
            in SENSOR_COLORS[i]
        )


        cv2.polylines(
            overlay,
            [poly],
            False,
            color,
            1,
            cv2.LINE_AA,
        )


    cv2.addWeighted(
        overlay,
        0.45,
        bev,
        0.55,
        0.0,
        dst=bev,
    )


# ============================================================
# BEV ego
# ============================================================

def draw_ego_box(
    bev,
    bev_w,
    bev_h,
):

    corners = np.array(
        [
            [2.4, -1.0],
            [2.4, 1.0],
            [-2.4, 1.0],
            [-2.4, -1.0],
        ],
        dtype=np.float64,
    )


    px, py = bev_to_px(
        corners[:, 0],
        corners[:, 1],
        BEV_ROI,
        bev_w,
        bev_h,
    )


    poly = np.stack(
        [
            px,
            py,
        ],
        axis=1,
    )

    poly = (
        poly
        .round()
        .astype(
            np.int32
        )
    )


    cv2.fillPoly(
        bev,
        [poly],
        (
            255,
            255,
            255,
        ),
    )


    ox, oy = bev_to_px(
        0.0,
        0.0,
        BEV_ROI,
        bev_w,
        bev_h,
    )


    tx, ty = bev_to_px(
        8.0,
        0.0,
        BEV_ROI,
        bev_w,
        bev_h,
    )


    cv2.arrowedLine(
        bev,

        (
            int(
                ox
            ),
            int(
                min(
                    oy,
                    bev_h - 2,
                )
            ),
        ),

        (
            int(
                tx
            ),
            int(
                ty
            ),
        ),

        (
            255,
            255,
            255,
        ),

        2,

        cv2.LINE_AA,

        tipLength=0.35,
    )


# ============================================================
# BEV
# ============================================================

def render_bev(
    points,
    colors,
    specs,
):

    bev_w = PANEL_W
    bev_h = PANEL_H


    bev = np.full(
        (
            bev_h,
            bev_w,
            3,
        ),
        BEV_BACKGROUND,
        dtype=np.uint8,
    )


    draw_bev_grid(
        bev,
        BEV_ROI,
        bev_w,
        bev_h,
        step=20.0,
    )


    draw_coverage_sectors(
        bev,
        specs,
        bev_w,
        bev_h,
    )


    xyz = points[
        :,
        :3,
    ].astype(
        np.float64
    )


    keep = (
        (
            xyz[
                :,
                0,
            ]
            >=
            BEV_ROI[
                "x_min"
            ]
        )
        &
        (
            xyz[
                :,
                0,
            ]
            <=
            BEV_ROI[
                "x_max"
            ]
        )
        &
        (
            np.abs(
                xyz[
                    :,
                    1,
                ]
            )
            <=
            BEV_ROI[
                "y_half"
            ]
        )
    )


    px, py = bev_to_px(
        xyz[
            keep,
            0,
        ],
        xyz[
            keep,
            1,
        ],
        BEV_ROI,
        bev_w,
        bev_h,
    )


    paint_pixels(
        bev,
        px,
        py,
        colors[
            keep
        ],
        offsets=BEV_POINT_OFFSETS,
    )


    draw_ego_box(
        bev,
        bev_w,
        bev_h,
    )


    # Keep directional labels.
    # Delete these two blocks too if you want absolutely no text.

    cv2.putText(
        bev,
        "L",
        (
            18,
            bev_h - 22,
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        TEXT_WHITE,
        2,
        cv2.LINE_AA,
    )


    cv2.putText(
        bev,
        "R",
        (
            bev_w - 28,
            bev_h - 22,
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        TEXT_WHITE,
        2,
        cv2.LINE_AA,
    )


    return bev


# ============================================================
# 3D scaffold
# ============================================================

def draw_3d_scaffold(
    canvas,
    camera,
):

    (
        x0,
        x1,
    ) = VIEW3D_RANGE[
        "x"
    ]

    (
        y0,
        y1,
    ) = VIEW3D_RANGE[
        "y"
    ]

    (
        z0,
        z1,
    ) = VIEW3D_RANGE[
        "z"
    ]


    grid = (
        70,
        70,
        70,
    )


    # Ground-grid X
    for x in np.arange(
        x0,
        x1 + 1e-6,
        10.0,
    ):

        camera.line(
            canvas,

            (
                x,
                y0,
                0.0,
            ),

            (
                x,
                y1,
                0.0,
            ),

            grid,
        )


    # Ground-grid Y
    for y in np.arange(
        y0,
        y1 + 1e-6,
        10.0,
    ):

        camera.line(
            canvas,

            (
                x0,
                y,
                0.0,
            ),

            (
                x1,
                y,
                0.0,
            ),

            grid,
        )


    box = (
        110,
        110,
        110,
    )


    # Bounding box top/bottom
    for z in (
        z0,
        z1,
    ):

        camera.line(
            canvas,
            (
                x0,
                y0,
                z,
            ),
            (
                x1,
                y0,
                z,
            ),
            box,
        )

        camera.line(
            canvas,
            (
                x0,
                y1,
                z,
            ),
            (
                x1,
                y1,
                z,
            ),
            box,
        )

        camera.line(
            canvas,
            (
                x0,
                y0,
                z,
            ),
            (
                x0,
                y1,
                z,
            ),
            box,
        )

        camera.line(
            canvas,
            (
                x1,
                y0,
                z,
            ),
            (
                x1,
                y1,
                z,
            ),
            box,
        )


    # Vertical box edges
    for x in (
        x0,
        x1,
    ):

        for y in (
            y0,
            y1,
        ):

            camera.line(
                canvas,

                (
                    x,
                    y,
                    z0,
                ),

                (
                    x,
                    y,
                    z1,
                ),

                box,
            )


    # Ego axes

    # X axis
    camera.line(
        canvas,
        (
            0,
            0,
            0,
        ),
        (
            6,
            0,
            0,
        ),
        (
            60,
            60,
            255,
        ),
        2,
    )


    # Y axis
    camera.line(
        canvas,
        (
            0,
            0,
            0,
        ),
        (
            0,
            6,
            0,
        ),
        (
            60,
            255,
            60,
        ),
        2,
    )


    # Z axis
    camera.line(
        canvas,
        (
            0,
            0,
            0,
        ),
        (
            0,
            0,
            6,
        ),
        (
            255,
            120,
            60,
        ),
        2,
    )


    font = (
        cv2.FONT_HERSHEY_SIMPLEX
    )


    # Distance tick labels
    for x in (
        20.0,
        40.0,
        60.0,
        80.0,
        100.0,
    ):

        u, v, _, valid = camera.project(
            np.array(
                [
                    [
                        x,
                        y0,
                        0.0,
                    ]
                ],
                dtype=np.float64,
            )
        )


        if valid[0]:

            cv2.putText(
                canvas,
                f"{x:.0f}m",

                (
                    int(
                        u[0]
                    ) - 30,
                    int(
                        v[0]
                    ) + 4,
                ),

                font,
                0.4,
                TEXT_DIM,
                1,
                cv2.LINE_AA,
            )


    # Height tick labels
    for z in (
        z0,
        0.0,
        5.0,
        z1,
    ):

        u, v, _, valid = camera.project(
            np.array(
                [
                    [
                        x1,
                        y0,
                        z,
                    ]
                ],
                dtype=np.float64,
            )
        )


        if valid[0]:

            cv2.putText(
                canvas,
                f"z{z:+.0f}",

                (
                    int(
                        u[0]
                    ) + 4,
                    int(
                        v[0]
                    ) + 4,
                ),

                font,
                0.38,
                TEXT_DIM,
                1,
                cv2.LINE_AA,
            )


# ============================================================
# 3D
# ============================================================

def render_3d(
    points,
    colors,
):

    view = np.full(
        (
            PANEL_H,
            PANEL_W,
            3,
        ),
        VIEW3D_BG,
        dtype=np.uint8,
    )


    camera = VirtualCamera(
        VIEW3D_EYE,
        VIEW3D_TARGET,
        PANEL_W,
        PANEL_H,
        VIEW3D_HFOV_DEG,
    )


    draw_3d_scaffold(
        view,
        camera,
    )


    xyz = points[
        :,
        :3,
    ].astype(
        np.float64
    )


    (
        x0,
        x1,
    ) = VIEW3D_RANGE[
        "x"
    ]

    (
        y0,
        y1,
    ) = VIEW3D_RANGE[
        "y"
    ]

    (
        z0,
        z1,
    ) = VIEW3D_RANGE[
        "z"
    ]


    keep = (
        (
            xyz[
                :,
                0,
            ]
            >= x0
        )
        &
        (
            xyz[
                :,
                0,
            ]
            <= x1
        )
        &
        (
            xyz[
                :,
                1,
            ]
            >= y0
        )
        &
        (
            xyz[
                :,
                1,
            ]
            <= y1
        )
        &
        (
            xyz[
                :,
                2,
            ]
            >= z0
        )
        &
        (
            xyz[
                :,
                2,
            ]
            <= z1
        )
    )


    u, v, depth, valid = camera.project(
        xyz[
            keep
        ]
    )


    # Far points first
    order = np.argsort(
        -depth[
            valid
        ]
    )


    paint_pixels(
        view,

        u[
            valid
        ][
            order
        ],

        v[
            valid
        ][
            order
        ],

        colors[
            keep
        ][
            valid
        ][
            order
        ],

        offsets=VIEW3D_POINT_OFFSETS,
    )


    return view


# ============================================================
# Complete frame
# ============================================================

def render_frame(
    points,
    sensor_ids,
    specs,
    args,
):

    colors = point_colors(
        args.color_by,
        points,
        sensor_ids,
        args,
    )


    canvas = np.empty(
        (
            CANVAS_H,
            CANVAS_W,
            3,
        ),
        dtype=np.uint8,
    )


    # No outer margins.
    # No title.
    # No gap.
    # No divider.

    # Left
    canvas[
        :,
        :PANEL_W,
    ] = render_bev(
        points,
        colors,
        specs,
    )


    # Right
    canvas[
        :,
        PANEL_W:,
    ] = render_3d(
        points,
        colors,
    )


    return canvas


# ============================================================
# CLI
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "PPT radar video: "
            "BEV + 3D perspective only, "
            "without panel titles."
        )
    )


    parser.add_argument(
        "--route-root",
        required=True,
        help=(
            "route_x directory "
            "containing geometry/"
        ),
    )


    parser.add_argument(
        "--output",
        default=None,
    )


    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
    )


    parser.add_argument(
        "--stride",
        type=int,
        default=1,
    )


    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
    )


    parser.add_argument(
        "--color-by",
        choices=(
            "sensor",
            "velocity",
            "distance",
        ),
        default="sensor",
    )


    parser.add_argument(
        "--velocity-range",
        type=float,
        default=30.0,
        help=(
            "velocity color scale "
            "[-V, +V] m/s"
        ),
    )


    parser.add_argument(
        "--max-distance",
        type=float,
        default=120.0,
    )


    return parser.parse_args()


# ============================================================
# Main
# ============================================================

def main():

    args = parse_args()


    route_root = resolve_route_root(
        args.route_root
    )


    geometry = geometry_dir(
        route_root
    )


    radar_dir = os.path.join(
        geometry,
        "radar",
    )


    sensor_id_dir = os.path.join(
        geometry,
        "radar_sensor_id",
    )


    if not os.path.isdir(
        sensor_id_dir
    ):

        raise FileNotFoundError(
            (
                f"No {sensor_id_dir} -- "
                "expected unified radar format "
                "radar/ + radar_sensor_id/."
            )
        )


    # --------------------------------------------------------
    # Calibration
    # --------------------------------------------------------

    calibration = read_json(
        os.path.join(
            geometry,
            "calibration.json",
        )
    )


    if calibration is None:

        warn(
            (
                "geometry/calibration.json "
                "missing -- radar FOV "
                "falls back to CFG"
            )
        )


    specs = radar_specs(
        calibration
    )


    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    town = os.path.basename(
        os.path.dirname(
            route_root
        )
    )


    route_name = os.path.basename(
        route_root
    )


    output = (
        args.output
        or
        os.path.join(
            PROJECT_ROOT,
            "outputs",
            "radar_bev_3d",
            (
                f"{town}_"
                f"{route_name}_"
                f"{args.color_by}.mp4"
            ),
        )
    )


    # --------------------------------------------------------
    # Frames
    # --------------------------------------------------------

    stems = frame_stems(
        radar_dir,
        ".npy",
    )[
        ::max(
            1,
            args.stride,
        )
    ]


    if not stems:

        raise FileNotFoundError(
            f"No radar frames under {radar_dir}"
        )


    info(
        (
            f"route={route_root} "
            f"frames={len(stems)} "
            f"color={args.color_by} "
            f"fps={args.fps} "
            f"max_frames={args.max_frames}"
        )
    )


    # --------------------------------------------------------
    # Writer
    # --------------------------------------------------------

    os.makedirs(
        (
            os.path.dirname(
                os.path.abspath(
                    output
                )
            )
            or "."
        ),
        exist_ok=True,
    )


    writer = cv2.VideoWriter(
        output,

        cv2.VideoWriter_fourcc(
            *"mp4v"
        ),

        float(
            args.fps
        ),

        (
            CANVAS_W,
            CANVAS_H,
        ),
    )


    if not writer.isOpened():

        raise RuntimeError(
            (
                f"cv2.VideoWriter could "
                f"not open {output} "
                "using mp4v"
            )
        )


    written = 0
    skipped = 0


    # --------------------------------------------------------
    # Render
    # --------------------------------------------------------

    try:

        for stem in stems:

            if (
                args.max_frames is not None
                and
                written >= args.max_frames
            ):

                break


            radar_path = os.path.join(
                radar_dir,
                f"{stem}.npy",
            )


            sensor_id_path = os.path.join(
                sensor_id_dir,
                f"{stem}.npy",
            )


            if not os.path.isfile(
                sensor_id_path
            ):

                warn(
                    (
                        f"{stem}: "
                        "radar_sensor_id missing "
                        "-- skip"
                    )
                )

                skipped += 1
                continue


            try:

                points, sensor_ids = (
                    load_radar_frame(
                        radar_path,
                        sensor_id_path,
                    )
                )


            except (
                ValueError,
                OSError,
            ) as exc:

                warn(
                    f"{stem}: {exc} -- skip"
                )

                skipped += 1
                continue


            frame = render_frame(
                points,
                sensor_ids,
                specs,
                args,
            )


            writer.write(
                frame
            )


            written += 1


            if written % 50 == 0:

                info(
                    f"{written} frames written"
                )


    finally:

        writer.release()


    info(
        (
            f"done: "
            f"{written} frames written, "
            f"{skipped} skipped "
            f"-> {output}"
        )
    )


if __name__ == "__main__":
    main()