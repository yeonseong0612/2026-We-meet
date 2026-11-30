#!/usr/bin/env python3
"""
scripts/tools/make_multisensor_ppt_image.py

PPT-ready 2x2 visualization:

+-----------------------+-----------------------+
| RGB + 3D BBox GT      | Disparity Map         |
+-----------------------+-----------------------+
| LiDAR BEV             | Radar BEV             |
+-----------------------+-----------------------+

No:
- titles
- labels
- panel gaps
- outer margins
- legends

Output:
    1600 x 900

Each panel:
    800 x 450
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

BACKGROUND = (15, 15, 15)

GRID_COLOR = (60, 60, 60)
EGO_COLOR = (240, 240, 240)


# ============================================================
# Point colors
# OpenCV = BGR
# ============================================================

# LiDAR: cyan
LIDAR_POINT_COLOR = np.array(
    [255, 220, 80],
    dtype=np.uint8,
)

# Radar: orange
RADAR_POINT_COLOR = np.array(
    [40, 150, 255],
    dtype=np.uint8,
)


# ============================================================
# BEV ROI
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
# 3D box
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
    "vehicle": (0, 210, 255),
    "motorcyclist": (255, 170, 0),
    "motorcycle": (255, 170, 0),
    "pedestrian": (60, 60, 255),
    "cyclist": (80, 255, 80),
}

DEFAULT_BOX_COLOR = (0, 255, 255)


# ============================================================
# CLI
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--route-root",
        required=True,
    )

    parser.add_argument(
        "--frame",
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
        help="Maximum disparity used for visualization.",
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

def resize_exact(image):

    return cv2.resize(
        image,
        (PANEL_W, PANEL_H),
        interpolation=cv2.INTER_AREA,
    )


# ============================================================
# BEV utilities
# ============================================================

def bev_to_pixel(
    x,
    y,
    roi,
    width,
    height,
):

    px = (
        (y - roi["y_min"])
        /
        (roi["y_max"] - roi["y_min"])
        *
        (width - 1)
    )

    py = (
        (roi["x_max"] - x)
        /
        (roi["x_max"] - roi["x_min"])
        *
        (height - 1)
    )

    return (
        np.round(px).astype(np.int32),
        np.round(py).astype(np.int32),
    )


def draw_grid(
    image,
    roi,
    step=20.0,
):

    h, w = image.shape[:2]

    # Forward
    x = np.ceil(
        roi["x_min"] / step
    ) * step

    while x <= roi["x_max"]:

        px1, py1 = bev_to_pixel(
            np.array([x]),
            np.array([roi["y_min"]]),
            roi,
            w,
            h,
        )

        px2, py2 = bev_to_pixel(
            np.array([x]),
            np.array([roi["y_max"]]),
            roi,
            w,
            h,
        )

        cv2.line(
            image,
            (int(px1[0]), int(py1[0])),
            (int(px2[0]), int(py2[0])),
            GRID_COLOR,
            1,
            cv2.LINE_AA,
        )

        x += step


    # Lateral
    y = np.ceil(
        roi["y_min"] / step
    ) * step

    while y <= roi["y_max"]:

        px1, py1 = bev_to_pixel(
            np.array([roi["x_min"]]),
            np.array([y]),
            roi,
            w,
            h,
        )

        px2, py2 = bev_to_pixel(
            np.array([roi["x_max"]]),
            np.array([y]),
            roi,
            w,
            h,
        )

        cv2.line(
            image,
            (int(px1[0]), int(py1[0])),
            (int(px2[0]), int(py2[0])),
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
        [px, py],
        axis=1,
    ).astype(np.int32)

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
    size=1,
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

    px = px[valid].astype(np.int32)
    py = py[valid].astype(np.int32)
    colors = colors[valid]

    # 1 px square
    if size <= 1:

        image[
            py,
            px,
        ] = colors

        return


    half = size // 2

    for x, y, color in zip(
        px,
        py,
        colors,
    ):

        x1 = max(
            0,
            x - half,
        )

        x2 = min(
            w,
            x + half + 1,
        )

        y1 = max(
            0,
            y - half,
        )

        y2 = min(
            h,
            y + half + 1,
        )

        image[
            y1:y2,
            x1:x2,
        ] = color


# ============================================================
# LiDAR coordinate transform
# ============================================================

def transform_points(
    points,
    T,
):

    if len(points) == 0:
        return points.copy()

    xyz1 = np.concatenate(
        [
            points[:, :3],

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

    transformed = (
        np.asarray(
            T,
            dtype=np.float64,
        )
        @ xyz1.T
    ).T

    return transformed[
        :,
        :3,
    ]


def lidar_to_ego(
    xyz,
    calibration,
):

    lidar_entry = (
        calibration
        .get("lidars", {})
        .get("lidar", {})
    )

    candidates = [
        "T_ego_from_sensor",
        "T_ego_from_lidar",
    ]

    for key in candidates:

        if key in lidar_entry:

            return transform_points(
                xyz,
                lidar_entry[key],
            )


    sensors = calibration.get(
        "sensors",
        {},
    )

    lidar_sensor = sensors.get(
        "lidar",
        {},
    )

    if "T_ego_from_sensor" in lidar_sensor:

        return transform_points(
            xyz,
            lidar_sensor["T_ego_from_sensor"],
        )


    print(
        "[WARN] LiDAR ego extrinsic not found. "
        "Using sensor-local XYZ."
    )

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
            f"Unexpected LiDAR shape: {points.shape}"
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
        step=20.0,
    )


    keep = (
        (xyz[:, 0] >= LIDAR_ROI["x_min"])
        &
        (xyz[:, 0] <= LIDAR_ROI["x_max"])
        &
        (xyz[:, 1] >= LIDAR_ROI["y_min"])
        &
        (xyz[:, 1] <= LIDAR_ROI["y_max"])
    )


    xyz = xyz[
        keep
    ]


    if len(xyz) > 0:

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
            size=1,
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
            f"Unexpected Radar shape: {points.shape}"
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
        step=20.0,
    )


    keep = (
        (xyz[:, 0] >= RADAR_ROI["x_min"])
        &
        (xyz[:, 0] <= RADAR_ROI["x_max"])
        &
        (xyz[:, 1] >= RADAR_ROI["y_min"])
        &
        (xyz[:, 1] <= RADAR_ROI["y_max"])
    )


    xyz_keep = xyz[
        keep
    ]


    if len(xyz_keep) > 0:

        px, py = bev_to_pixel(
            xyz_keep[:, 0],
            xyz_keep[:, 1],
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
                len(xyz_keep),
                1,
            ),
        )


        draw_points(
            canvas,
            px,
            py,
            colors,
            size=1,
        )


    draw_ego(
        canvas,
        RADAR_ROI,
    )

    return canvas


# ============================================================
# Disparity
# ============================================================

def load_disparity(path):
    """
    Supports common saved disparity formats:

    - uint8 PNG
    - uint16 PNG
    - float32 NPY

    Returned value:
        float32 (H, W)
    """

    ext = os.path.splitext(
        path
    )[1].lower()


    if ext == ".npy":

        disp = np.load(
            path
        ).astype(
            np.float32
        )

        if disp.ndim != 2:

            raise ValueError(
                f"Unexpected disparity shape: {disp.shape}"
            )

        return disp


    disp = cv2.imread(
        path,
        cv2.IMREAD_UNCHANGED,
    )


    if disp is None:

        raise FileNotFoundError(
            f"Disparity not found: {path}"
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

    disp = load_disparity(
        path
    )


    finite = np.isfinite(
        disp
    )


    valid = (
        finite
        &
        (disp > 0.0)
    )


    # --------------------------------------------------------
    # Robust handling:
    #
    # If the data already looks like an 8-bit visualization,
    # retain its numeric scale.
    #
    # Otherwise normalize by --max-disparity.
    # --------------------------------------------------------

    if np.any(valid):

        max_value = float(
            np.nanmax(
                disp[valid]
            )
        )

    else:

        max_value = 0.0


    if max_value <= 255.0:

        norm = np.clip(
            disp / max(
                max_disparity,
                1e-6,
            ),
            0.0,
            1.0,
        )

    else:

        # Common fixed-point disparity possibility:
        # if values are much larger than expected disparity,
        # scale against observed data for presentation.
        #
        # This avoids producing an all-white visualization.
        upper = np.percentile(
            disp[valid],
            99.0,
        ) if np.any(valid) else 1.0

        norm = np.clip(
            disp / max(
                float(upper),
                1e-6,
            ),
            0.0,
            1.0,
        )


    gray = (
        norm
        * 255.0
    ).astype(
        np.uint8
    )


    # Invalid disparity = black
    gray[
        ~valid
    ] = 0


    # Turbo works well for presentation:
    # low disparity  -> blue
    # high disparity -> yellow/red
    vis = cv2.applyColorMap(
        gray,
        cv2.COLORMAP_TURBO,
    )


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

def camera_projection_matrices(
    calibration,
):

    camera = calibration[
        "cameras"
    ][
        "rgb_left"
    ]


    K = np.asarray(
        camera["K"],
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
    points_ego,
    calibration,
):

    points_ego = np.asarray(
        points_ego,
        dtype=np.float64,
    )


    (
        K,
        T_camera_from_ego,
        T_cv_from_carla,
    ) = camera_projection_matrices(
        calibration
    )


    ones = np.ones(
        (
            len(points_ego),
            1,
        ),
        dtype=np.float64,
    )


    p_ego_h = np.concatenate(
        [
            points_ego,
            ones,
        ],
        axis=1,
    )


    # Ego -> CARLA camera coordinates
    p_camera_carla = (
        T_camera_from_ego
        @ p_ego_h.T
    )


    # CARLA camera -> OpenCV camera coordinates
    p_camera_cv = (
        T_cv_from_carla
        @ p_camera_carla
    )


    xyz = p_camera_cv[
        :3,
        :
    ].T


    depth = xyz[
        :,
        2,
    ]


    uvw = (
        K
        @ xyz.T
    ).T


    uv = np.zeros(
        (
            len(points_ego),
            2,
        ),
        dtype=np.float64,
    )


    valid = depth > 1e-4


    uv[
        valid,
        0,
    ] = (
        uvw[
            valid,
            0,
        ]
        /
        uvw[
            valid,
            2,
        ]
    )


    uv[
        valid,
        1,
    ] = (
        uvw[
            valid,
            1,
        ]
        /
        uvw[
            valid,
            2,
        ]
    )


    return (
        uv,
        depth,
        valid,
    )


# ============================================================
# 3D bounding boxes
# ============================================================

def object_color(obj):

    category = str(
        obj.get(
            "category",
            "",
        )
    ).lower()


    semantic_name = str(
        obj.get(
            "semantic_name",
            "",
        )
    ).lower()


    if category in BOX_COLORS:

        return BOX_COLORS[
            category
        ]


    if semantic_name in BOX_COLORS:

        return BOX_COLORS[
            semantic_name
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


def render_3d_boxes(
    rgb_path,
    label_path,
    calibration,
    box_thickness,
    min_visible_fraction,
):

    image = cv2.imread(
        rgb_path,
        cv2.IMREAD_COLOR,
    )


    if image is None:

        raise FileNotFoundError(
            f"RGB not found: {rgb_path}"
        )


    labels = load_json(
        label_path
    )


    objects = labels.get(
        "objects",
        [],
    )


    drawn = 0


    for obj in objects:

        bbox3d = obj.get(
            "bbox_3d",
            {},
        )


        vertices = bbox3d.get(
            "vertices_ego_m"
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


        camera_projection = obj.get(
            "camera_projection",
            {},
        )


        if (
            camera_projection
            and
            not camera_projection.get(
                "camera_valid",
                True,
            )
        ):
            continue


        visible_fraction = float(
            camera_projection.get(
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


        uv, depth, valid = project_ego_points(
            vertices,
            calibration,
        )


        if np.count_nonzero(
            valid
        ) < 4:

            continue


        color = object_color(
            obj
        )


        for i, j in BOX_EDGES:

            if (
                not valid[i]
                or
                not valid[j]
            ):
                continue


            p1 = (
                int(
                    round(
                        uv[i, 0]
                    )
                ),
                int(
                    round(
                        uv[i, 1]
                    )
                ),
            )


            p2 = (
                int(
                    round(
                        uv[j, 0]
                    )
                ),
                int(
                    round(
                        uv[j, 1]
                    )
                ),
            )


            cv2.line(
                image,
                p1,
                p2,
                color,
                box_thickness,
                cv2.LINE_AA,
            )


        drawn += 1


    print(
        f"[3D BOX] drew {drawn} objects"
    )


    return resize_exact(
        image
    )


# ============================================================
# Find disparity file
# ============================================================

def find_disparity_path(
    geometry_root,
    frame,
):

    disparity_root = os.path.join(
        geometry_root,
        "disparity",
    )


    candidates = [
        os.path.join(
            disparity_root,
            f"{frame}.png",
        ),

        os.path.join(
            disparity_root,
            f"{frame}.npy",
        ),
    ]


    for path in candidates:

        if os.path.isfile(
            path
        ):

            return path


    raise FileNotFoundError(
        "Disparity file not found. Tried:\n"
        + "\n".join(
            candidates
        )
    )


# ============================================================
# Main
# ============================================================

def main():

    args = parse_args()


    route_root = os.path.abspath(
        args.route_root
    )


    geometry_root = os.path.join(
        route_root,
        "geometry",
    )


    condition_root = os.path.join(
        route_root,
        "conditions",
        args.condition,
    )


    rgb_path = os.path.join(
        condition_root,
        "rgb_left",
        f"{args.frame}.png",
    )


    disparity_path = find_disparity_path(
        geometry_root,
        args.frame,
    )


    lidar_path = os.path.join(
        geometry_root,
        "lidar",
        f"{args.frame}.npy",
    )


    radar_path = os.path.join(
        geometry_root,
        "radar",
        f"{args.frame}.npy",
    )


    label_path = os.path.join(
        geometry_root,
        "labels",
        "object_3d",
        f"{args.frame}.json",
    )


    calibration_path = os.path.join(
        geometry_root,
        "calibration.json",
    )


    print(
        f"[RGB]       {rgb_path}"
    )

    print(
        f"[Disparity] {disparity_path}"
    )

    print(
        f"[LiDAR]     {lidar_path}"
    )

    print(
        f"[Radar]     {radar_path}"
    )

    print(
        f"[3D Box]    {label_path}"
    )

    print(
        f"[Calib]     {calibration_path}"
    )


    calibration = load_json(
        calibration_path
    )


    # ========================================================
    # Render
    # ========================================================

    rgb_label = render_3d_boxes(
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


    # ========================================================
    # Exact 2x2 composition
    #
    # Top-left     : RGB + 3D Label
    # Top-right    : Disparity
    # Bottom-left  : LiDAR
    # Bottom-right : Radar
    #
    # No margins.
    # No titles.
    # No gaps.
    # ========================================================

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


    # ========================================================
    # Save
    # ========================================================

    output_dir = os.path.dirname(
        os.path.abspath(
            args.output
        )
    )


    os.makedirs(
        output_dir,
        exist_ok=True,
    )


    ok = cv2.imwrite(
        args.output,
        canvas,
    )


    if not ok:

        raise RuntimeError(
            f"Failed to write {args.output}"
        )


    print(
        f"[DONE] {args.output}"
    )


if __name__ == "__main__":
    main()