#!/usr/bin/env python3
"""
scripts/tools/make_multisensor_demo_video.py

PPT multisensor synchronized demo.

Layout
------
+-----------------------+-----------------------+
| RGB + 3D BBox GT      | Disparity             |
+-----------------------+-----------------------+
| LiDAR BEV             | Radar BEV             |
+-----------------------+-----------------------+

Output
------
1600 x 900

Each panel
----------
800 x 450

No:
- titles
- labels
- legends
- panel gaps
- outer margins
- frame numbers
"""

import argparse
import json
import os

import cv2
import numpy as np


# ============================================================
# Layout
# ============================================================

CANVAS_W = 1600
CANVAS_H = 900

PANEL_W = CANVAS_W // 2
PANEL_H = CANVAS_H // 2


BACKGROUND = (
    15,
    15,
    15,
)

GRID_COLOR = (
    55,
    55,
    55,
)

EGO_COLOR = (
    240,
    240,
    240,
)


# ============================================================
# Point colors
# OpenCV BGR
# ============================================================

# Cyan-ish
LIDAR_POINT_COLOR = np.array(
    [255, 220, 80],
    dtype=np.uint8,
)

# Orange
RADAR_POINT_COLOR = np.array(
    [40, 150, 255],
    dtype=np.uint8,
)


# ============================================================
# BEV ROI
#
# 160 m / 90 m = 16 / 9
#
# Therefore:
# physical aspect ratio == panel aspect ratio.
#
# No geometric stretching.
# ============================================================

LIDAR_ROI = {
    "x_min": 0.0,
    "x_max": 90.0,
    "y_min": -80.0,
    "y_max": 80.0,
}

RADAR_ROI = {
    "x_min": 0.0,
    "x_max": 90.0,
    "y_min": -80.0,
    "y_max": 80.0,
}


# ============================================================
# 3D Bounding Box
# ============================================================

BOX_EDGES = [
    # vertical
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),

    # bottom
    (0, 2),
    (2, 6),
    (6, 4),
    (4, 0),

    # top
    (1, 3),
    (3, 7),
    (7, 5),
    (5, 1),
]


# BGR
BOX_COLORS = {
    "vehicle": (
        0,
        210,
        255,
    ),

    "motorcyclist": (
        255,
        170,
        0,
    ),

    "motorcycle": (
        255,
        170,
        0,
    ),

    "pedestrian": (
        60,
        60,
        255,
    ),

    "cyclist": (
        80,
        255,
        80,
    ),
}

DEFAULT_BOX_COLOR = (
    0,
    255,
    255,
)


# ============================================================
# CLI
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Create synchronized 2x2 CARLA multisensor "
            "demo video for PPT."
        )
    )

    parser.add_argument(
        "--route-root",
        required=True,
    )

    parser.add_argument(
        "--condition",
        default="day_clear",
    )

    parser.add_argument(
        "--output",
        required=True,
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
        "--start-frame",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--box-thickness",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--min-visible-fraction",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--max-disparity",
        type=float,
        default=192.0,
    )

    return parser.parse_args()


# ============================================================
# IO
# ============================================================

def load_json(path):

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

        return json.load(f)


# ============================================================
# Resize
# ============================================================

def resize_panel(
    image,
    interpolation=cv2.INTER_AREA,
):

    return cv2.resize(
        image,
        (
            PANEL_W,
            PANEL_H,
        ),
        interpolation=interpolation,
    )


# ============================================================
# BEV
# ============================================================

def bev_to_pixel(
    x,
    y,
    roi,
    width,
    height,
):

    # lateral -> screen x
    px = (
        (y - roi["y_min"])
        /
        (roi["y_max"] - roi["y_min"])
        *
        (width - 1)
    )

    # forward -> screen up
    py = (
        (roi["x_max"] - x)
        /
        (roi["x_max"] - roi["x_min"])
        *
        (height - 1)
    )

    return (
        np.round(px).astype(
            np.int32
        ),
        np.round(py).astype(
            np.int32
        ),
    )


def draw_grid(
    image,
    roi,
    step=20.0,
):

    h, w = image.shape[:2]


    x = (
        np.ceil(
            roi["x_min"] / step
        )
        * step
    )


    while x <= roi["x_max"]:

        px1, py1 = bev_to_pixel(
            np.array([x]),
            np.array(
                [
                    roi["y_min"]
                ]
            ),
            roi,
            w,
            h,
        )

        px2, py2 = bev_to_pixel(
            np.array([x]),
            np.array(
                [
                    roi["y_max"]
                ]
            ),
            roi,
            w,
            h,
        )

        cv2.line(
            image,
            (
                int(px1[0]),
                int(py1[0]),
            ),
            (
                int(px2[0]),
                int(py2[0]),
            ),
            GRID_COLOR,
            1,
            cv2.LINE_AA,
        )

        x += step


    y = (
        np.ceil(
            roi["y_min"] / step
        )
        * step
    )


    while y <= roi["y_max"]:

        px1, py1 = bev_to_pixel(
            np.array(
                [
                    roi["x_min"]
                ]
            ),
            np.array([y]),
            roi,
            w,
            h,
        )

        px2, py2 = bev_to_pixel(
            np.array(
                [
                    roi["x_max"]
                ]
            ),
            np.array([y]),
            roi,
            w,
            h,
        )

        cv2.line(
            image,
            (
                int(px1[0]),
                int(py1[0]),
            ),
            (
                int(px2[0]),
                int(py2[0]),
            ),
            GRID_COLOR,
            1,
            cv2.LINE_AA,
        )

        y += step


def draw_ego(
    image,
    roi,
):

    h, w = image.shape[:2]

    corners = np.array(
        [
            [2.4, -1.0],
            [2.4, 1.0],
            [-2.4, 1.0],
            [-2.4, -1.0],
        ],
        dtype=np.float64,
    )

    px, py = bev_to_pixel(
        corners[:, 0],
        corners[:, 1],
        roi,
        w,
        h,
    )

    poly = np.stack(
        [
            px,
            py,
        ],
        axis=1,
    ).astype(
        np.int32
    )

    cv2.fillPoly(
        image,
        [poly],
        EGO_COLOR,
    )


def draw_points(
    image,
    px,
    py,
    colors,
):

    h, w = image.shape[:2]

    valid = (
        (px >= 0)
        &
        (px < w)
        &
        (py >= 0)
        &
        (py < h)
    )

    px = px[
        valid
    ].astype(
        np.int32
    )

    py = py[
        valid
    ].astype(
        np.int32
    )

    colors = colors[
        valid
    ]

    # 1 px square.
    # No antialiasing / circle deformation.
    image[
        py,
        px,
    ] = colors


# ============================================================
# Transform
# ============================================================

def transform_points(
    xyz,
    T,
):

    if len(xyz) == 0:

        return xyz.copy()


    xyz1 = np.concatenate(
        [
            xyz[
                :,
                :3,
            ],

            np.ones(
                (
                    len(xyz),
                    1,
                ),
                dtype=np.float64,
            ),
        ],
        axis=1,
    )


    result = (
        np.asarray(
            T,
            dtype=np.float64,
        )
        @ xyz1.T
    ).T


    return result[
        :,
        :3,
    ]


def lidar_to_ego(
    xyz,
    calibration,
):

    lidar_cfg = (
        calibration
        .get(
            "lidars",
            {},
        )
        .get(
            "lidar",
            {},
        )
    )


    for key in (
        "T_ego_from_sensor",
        "T_ego_from_lidar",
    ):

        if key in lidar_cfg:

            return transform_points(
                xyz,
                lidar_cfg[key],
            )


    sensors = calibration.get(
        "sensors",
        {},
    )

    sensor_cfg = sensors.get(
        "lidar",
        {},
    )


    if (
        "T_ego_from_sensor"
        in sensor_cfg
    ):

        return transform_points(
            xyz,
            sensor_cfg[
                "T_ego_from_sensor"
            ],
        )


    # Geometry shape is still correct because the CARLA
    # LiDAR frame has the same axis convention.
    return xyz


# ============================================================
# LiDAR
# ============================================================

def render_lidar(
    path,
    calibration,
):

    points = np.load(
        path
    )


    if (
        points.ndim != 2
        or
        points.shape[1] < 3
    ):

        raise ValueError(
            f"Unexpected LiDAR shape: "
            f"{points.shape}"
        )


    xyz = points[
        :,
        :3,
    ].astype(
        np.float64
    )


    xyz = lidar_to_ego(
        xyz,
        calibration,
    )


    canvas = np.full(
        (
            PANEL_H,
            PANEL_W,
            3,
        ),
        BACKGROUND,
        dtype=np.uint8,
    )


    draw_grid(
        canvas,
        LIDAR_ROI,
    )


    keep = (
        (
            xyz[:, 0]
            >= LIDAR_ROI["x_min"]
        )
        &
        (
            xyz[:, 0]
            <= LIDAR_ROI["x_max"]
        )
        &
        (
            xyz[:, 1]
            >= LIDAR_ROI["y_min"]
        )
        &
        (
            xyz[:, 1]
            <= LIDAR_ROI["y_max"]
        )
    )


    xyz = xyz[
        keep
    ]


    if len(xyz):

        px, py = bev_to_pixel(
            xyz[:, 0],
            xyz[:, 1],
            LIDAR_ROI,
            PANEL_W,
            PANEL_H,
        )


        colors = np.tile(
            LIDAR_POINT_COLOR[
                None,
                :
            ],
            (
                len(xyz),
                1,
            ),
        )


        draw_points(
            canvas,
            px,
            py,
            colors,
        )


    draw_ego(
        canvas,
        LIDAR_ROI,
    )


    return canvas


# ============================================================
# Radar
# ============================================================

def render_radar(path):

    points = np.load(
        path
    )


    if (
        points.ndim != 2
        or
        points.shape[1] < 3
    ):

        raise ValueError(
            f"Unexpected Radar shape: "
            f"{points.shape}"
        )


    xyz = points[
        :,
        :3,
    ].astype(
        np.float64
    )


    canvas = np.full(
        (
            PANEL_H,
            PANEL_W,
            3,
        ),
        BACKGROUND,
        dtype=np.uint8,
    )


    draw_grid(
        canvas,
        RADAR_ROI,
    )


    keep = (
        (
            xyz[:, 0]
            >= RADAR_ROI["x_min"]
        )
        &
        (
            xyz[:, 0]
            <= RADAR_ROI["x_max"]
        )
        &
        (
            xyz[:, 1]
            >= RADAR_ROI["y_min"]
        )
        &
        (
            xyz[:, 1]
            <= RADAR_ROI["y_max"]
        )
    )


    xyz = xyz[
        keep
    ]


    if len(xyz):

        px, py = bev_to_pixel(
            xyz[:, 0],
            xyz[:, 1],
            RADAR_ROI,
            PANEL_W,
            PANEL_H,
        )


        colors = np.tile(
            RADAR_POINT_COLOR[
                None,
                :
            ],
            (
                len(xyz),
                1,
            ),
        )


        draw_points(
            canvas,
            px,
            py,
            colors,
        )


    draw_ego(
        canvas,
        RADAR_ROI,
    )


    return canvas


# ============================================================
# Disparity
# ============================================================

def find_disparity_path(
    geometry_root,
    stem,
):

    root = os.path.join(
        geometry_root,
        "disparity",
    )


    for ext in (
        ".png",
        ".npy",
    ):

        path = os.path.join(
            root,
            stem + ext,
        )

        if os.path.isfile(
            path
        ):

            return path


    return None


def load_disparity(path):

    ext = os.path.splitext(
        path
    )[1].lower()


    if ext == ".npy":

        disp = np.load(
            path
        )

    else:

        disp = cv2.imread(
            path,
            cv2.IMREAD_UNCHANGED,
        )


        if disp is None:

            raise FileNotFoundError(
                path
            )


    if disp.ndim == 3:

        disp = disp[
            :,
            :,
            0,
        ]


    return disp.astype(
        np.float32
    )


def render_disparity(
    path,
    max_disparity,
):

    disparity = load_disparity(
        path
    )


    valid = (
        np.isfinite(
            disparity
        )
        &
        (
            disparity
            > 0
        )
    )


    normalized = np.zeros_like(
        disparity,
        dtype=np.float32,
    )


    if np.any(
        valid
    ):

        valid_values = disparity[
            valid
        ]


        observed_max = float(
            np.max(
                valid_values
            )
        )


        # Normal float disparity.
        if (
            observed_max
            <= max_disparity
            * 2.0
        ):

            scale_max = (
                max_disparity
            )

        else:

            # Fixed-point / encoded disparity.
            # For visualization use robust percentile.
            scale_max = float(
                np.percentile(
                    valid_values,
                    99.0,
                )
            )


        normalized[
            valid
        ] = np.clip(
            disparity[
                valid
            ]
            /
            max(
                scale_max,
                1e-6,
            ),
            0.0,
            1.0,
        )


    gray = (
        normalized
        * 255
    ).astype(
        np.uint8
    )


    vis = cv2.applyColorMap(
        gray,
        cv2.COLORMAP_TURBO,
    )


    # invalid -> black
    vis[
        ~valid
    ] = 0


    return cv2.resize(
        vis,
        (
            PANEL_W,
            PANEL_H,
        ),
        interpolation=cv2.INTER_NEAREST,
    )


# ============================================================
# Camera projection
# ============================================================

def get_camera_projection(
    calibration,
):

    camera = calibration[
        "cameras"
    ][
        "rgb_left"
    ]


    K = np.asarray(
        camera[
            "K"
        ],
        dtype=np.float64,
    )


    T_camera_from_ego = np.asarray(
        camera[
            "T_camera_from_ego"
        ],
        dtype=np.float64,
    )


    T_cv_from_carla = np.asarray(
        calibration[
            "coordinate_systems"
        ][
            "T_cv_from_carla"
        ],
        dtype=np.float64,
    )


    return (
        K,
        T_camera_from_ego,
        T_cv_from_carla,
    )


def project_ego_points(
    points,
    calibration,
):

    (
        K,
        T_camera_from_ego,
        T_cv_from_carla,
    ) = get_camera_projection(
        calibration
    )


    points = np.asarray(
        points,
        dtype=np.float64,
    )


    homogeneous = np.concatenate(
        [
            points,

            np.ones(
                (
                    len(points),
                    1,
                ),
                dtype=np.float64,
            ),
        ],
        axis=1,
    )


    camera_carla = (
        T_camera_from_ego
        @ homogeneous.T
    )


    camera_cv = (
        T_cv_from_carla
        @ camera_carla
    )


    xyz = camera_cv[
        :3,
        :
    ].T


    depth = xyz[
        :,
        2,
    ]


    valid = (
        depth
        > 1e-4
    )


    projected = (
        K
        @ xyz.T
    ).T


    uv = np.zeros(
        (
            len(points),
            2,
        ),
        dtype=np.float64,
    )


    uv[
        valid,
        0,
    ] = (
        projected[
            valid,
            0,
        ]
        /
        projected[
            valid,
            2,
        ]
    )


    uv[
        valid,
        1,
    ] = (
        projected[
            valid,
            1,
        ]
        /
        projected[
            valid,
            2,
        ]
    )


    return (
        uv,
        valid,
    )


# ============================================================
# 3D boxes
# ============================================================

def get_box_color(obj):

    category = str(
        obj.get(
            "category",
            "",
        )
    ).lower()


    semantic = str(
        obj.get(
            "semantic_name",
            "",
        )
    ).lower()


    if category in BOX_COLORS:

        return BOX_COLORS[
            category
        ]


    if semantic in BOX_COLORS:

        return BOX_COLORS[
            semantic
        ]


    if "vehicle" in category:

        return BOX_COLORS[
            "vehicle"
        ]


    if "pedestrian" in category:

        return BOX_COLORS[
            "pedestrian"
        ]


    return DEFAULT_BOX_COLOR


def render_rgb_label(
    rgb_path,
    label_path,
    calibration,
    thickness,
    min_visible_fraction,
):

    image = cv2.imread(
        rgb_path,
        cv2.IMREAD_COLOR,
    )


    if image is None:

        raise FileNotFoundError(
            rgb_path
        )


    data = load_json(
        label_path
    )


    objects = data.get(
        "objects",
        [],
    )


    for obj in objects:

        projection_meta = obj.get(
            "camera_projection",
            {},
        )


        if (
            projection_meta
            and
            not projection_meta.get(
                "camera_valid",
                True,
            )
        ):

            continue


        visible_fraction = float(
            projection_meta.get(
                "visible_fraction",
                1.0,
            )
        )


        if (
            visible_fraction
            <
            min_visible_fraction
        ):

            continue


        vertices = (
            obj
            .get(
                "bbox_3d",
                {},
            )
            .get(
                "vertices_ego_m"
            )
        )


        if vertices is None:

            continue


        vertices = np.asarray(
            vertices,
            dtype=np.float64,
        )


        if vertices.shape != (
            8,
            3,
        ):

            continue


        uv, valid = project_ego_points(
            vertices,
            calibration,
        )


        color = get_box_color(
            obj
        )


        for a, b in BOX_EDGES:

            if (
                not valid[a]
                or
                not valid[b]
            ):

                continue


            p1 = (
                int(
                    round(
                        uv[a, 0]
                    )
                ),
                int(
                    round(
                        uv[a, 1]
                    )
                ),
            )


            p2 = (
                int(
                    round(
                        uv[b, 0]
                    )
                ),
                int(
                    round(
                        uv[b, 1]
                    )
                ),
            )


            cv2.line(
                image,
                p1,
                p2,
                color,
                thickness,
                cv2.LINE_AA,
            )


    return cv2.resize(
        image,
        (
            PANEL_W,
            PANEL_H,
        ),
        interpolation=cv2.INTER_AREA,
    )


# ============================================================
# Find common frames
# ============================================================

def stems_in_dir(
    directory,
    extensions,
):

    if not os.path.isdir(
        directory
    ):

        return set()


    result = set()


    for name in os.listdir(
        directory
    ):

        stem, ext = os.path.splitext(
            name
        )


        if (
            ext.lower()
            in extensions
        ):

            result.add(
                stem
            )


    return result


def common_frame_stems(
    rgb_dir,
    disparity_dir,
    lidar_dir,
    radar_dir,
    label_dir,
):

    rgb = stems_in_dir(
        rgb_dir,
        {
            ".png",
            ".jpg",
            ".jpeg",
        },
    )


    disparity = stems_in_dir(
        disparity_dir,
        {
            ".png",
            ".npy",
        },
    )


    lidar = stems_in_dir(
        lidar_dir,
        {
            ".npy",
        },
    )


    radar = stems_in_dir(
        radar_dir,
        {
            ".npy",
        },
    )


    labels = stems_in_dir(
        label_dir,
        {
            ".json",
        },
    )


    common = (
        rgb
        &
        disparity
        &
        lidar
        &
        radar
        &
        labels
    )


    return sorted(
        common,
        key=lambda x: int(x),
    )


# ============================================================
# Main
# ============================================================

def main():

    args = parse_args()


    route_root = os.path.abspath(
        args.route_root
    )


    geometry = os.path.join(
        route_root,
        "geometry",
    )


    rgb_dir = os.path.join(
        route_root,
        "conditions",
        args.condition,
        "rgb_left",
    )


    disparity_dir = os.path.join(
        geometry,
        "disparity",
    )


    lidar_dir = os.path.join(
        geometry,
        "lidar",
    )


    radar_dir = os.path.join(
        geometry,
        "radar",
    )


    label_dir = os.path.join(
        geometry,
        "labels",
        "object_3d",
    )


    calibration_path = os.path.join(
        geometry,
        "calibration.json",
    )


    calibration = load_json(
        calibration_path
    )


    stems = common_frame_stems(
        rgb_dir,
        disparity_dir,
        lidar_dir,
        radar_dir,
        label_dir,
    )


    if args.start_frame is not None:

        stems = [
            stem
            for stem in stems
            if int(stem)
            >= args.start_frame
        ]


    stems = stems[
        ::max(
            args.stride,
            1,
        )
    ]


    if args.max_frames is not None:

        stems = stems[
            :args.max_frames
        ]


    if not stems:

        raise RuntimeError(
            "No common frames found."
        )


    print(
        f"[INFO] route      : {route_root}"
    )

    print(
        f"[INFO] condition  : {args.condition}"
    )

    print(
        f"[INFO] frames     : {len(stems)}"
    )

    print(
        f"[INFO] first      : {stems[0]}"
    )

    print(
        f"[INFO] last       : {stems[-1]}"
    )

    print(
        f"[INFO] fps        : {args.fps}"
    )


    output_dir = os.path.dirname(
        os.path.abspath(
            args.output
        )
    )


    os.makedirs(
        output_dir,
        exist_ok=True,
    )


    writer = cv2.VideoWriter(
        args.output,

        cv2.VideoWriter_fourcc(
            *"mp4v"
        ),

        args.fps,

        (
            CANVAS_W,
            CANVAS_H,
        ),
    )


    if not writer.isOpened():

        raise RuntimeError(
            f"Cannot open VideoWriter: "
            f"{args.output}"
        )


    written = 0


    try:

        for stem in stems:

            rgb_path = os.path.join(
                rgb_dir,
                stem + ".png",
            )


            if not os.path.isfile(
                rgb_path
            ):

                for ext in (
                    ".jpg",
                    ".jpeg",
                ):

                    alt = os.path.join(
                        rgb_dir,
                        stem + ext,
                    )

                    if os.path.isfile(
                        alt
                    ):

                        rgb_path = alt
                        break


            disparity_path = (
                find_disparity_path(
                    geometry,
                    stem,
                )
            )


            lidar_path = os.path.join(
                lidar_dir,
                stem + ".npy",
            )


            radar_path = os.path.join(
                radar_dir,
                stem + ".npy",
            )


            label_path = os.path.join(
                label_dir,
                stem + ".json",
            )


            # ----------------------------------------------
            # Render four synchronized panels
            # ----------------------------------------------

            rgb_label = render_rgb_label(
                rgb_path,
                label_path,
                calibration,
                args.box_thickness,
                args.min_visible_fraction,
            )


            disparity = render_disparity(
                disparity_path,
                args.max_disparity,
            )


            lidar = render_lidar(
                lidar_path,
                calibration,
            )


            radar = render_radar(
                radar_path
            )


            # ----------------------------------------------
            # Compose
            # ----------------------------------------------

            canvas = np.empty(
                (
                    CANVAS_H,
                    CANVAS_W,
                    3,
                ),
                dtype=np.uint8,
            )


            # Top-left
            canvas[
                0:PANEL_H,
                0:PANEL_W,
            ] = rgb_label


            # Top-right
            canvas[
                0:PANEL_H,
                PANEL_W:CANVAS_W,
            ] = disparity


            # Bottom-left
            canvas[
                PANEL_H:CANVAS_H,
                0:PANEL_W,
            ] = lidar


            # Bottom-right
            canvas[
                PANEL_H:CANVAS_H,
                PANEL_W:CANVAS_W,
            ] = radar


            writer.write(
                canvas
            )


            written += 1


            if (
                written % 50
                == 0
            ):

                print(
                    f"[INFO] {written} "
                    "frames written"
                )


    finally:

        writer.release()


    print(
        f"[DONE] {written} frames "
        f"-> {args.output}"
    )


if __name__ == "__main__":
    main()