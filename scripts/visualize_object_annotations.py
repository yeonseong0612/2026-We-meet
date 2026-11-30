
#!/usr/bin/env python3
"""
Visualize CARLA object annotations.

Input:
    final_v3_seed{seed}/{town}/{route}/
        geometry/labels/object_3d/*.json
        conditions/{weather}/rgb_left/*.png

Output:
    final_v3_seed{seed}/{town}/{route}/
        visualization/{weather}/
            bbox_2d/*.png
            bbox_3d/*.png

Default:
    seed=1, town=Town10, route=route_1, weather=day_clear

Dependencies:
    numpy, opencv-python
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# 1. Configuration
# ============================================================

DATASET_ROOT = Path("/home/gpuadmin/Dataset/carla")

IMAGE_WIDTH = 1024
IMAGE_HEIGHT = 768

# RGB-left camera intrinsic matrix
K = np.array(
    [
        [886.8100134752652, 0.0, 512.0],
        [0.0, 886.8100134752652, 384.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Ego -> RGB-left camera (CARLA coordinate system)
T_CAMERA_FROM_EGO = np.array(
    [
        [0.9999999832893353, 0.0, 0.0, -1.9999983598525533],
        [0.0, 0.9999999832893353, 0.0, 0.11999061767133429],
        [0.0, 0.0, 1.0, -1.0999999195337296],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# CARLA camera -> OpenCV camera
# CARLA: x-forward, y-right, z-up
# OpenCV: x-right, y-down, z-forward
T_CV_FROM_CARLA = np.array(
    [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

T_CV_FROM_EGO = T_CV_FROM_CARLA @ T_CAMERA_FROM_EGO

NEAR_PLANE = 0.05

# OpenCV BGR colors
CATEGORY_COLORS = {
    "vehicle": (0, 220, 0),
    "pedestrian": (0, 220, 255),
    "cyclist": (255, 200, 0),
    "motorcyclist": (255, 0, 255),
}

DEFAULT_COLOR = (255, 255, 255)

# Vertex ordering in annotation:
# 0,2,4,6 = bottom
# 1,3,5,7 = top
BBOX_EDGES = [
    (0, 2), (2, 6), (6, 4), (4, 0),
    (1, 3), (3, 7), (7, 5), (5, 1),
    (0, 1), (2, 3), (4, 5), (6, 7),
]


# ============================================================
# 2. Utility
# ============================================================

def get_color(category):
    return CATEGORY_COLORS.get(category, DEFAULT_COLOR)


def get_label(obj):
    category = obj.get("category", "unknown")
    logical_id = obj.get("logical_id", "?")
    return f"{category} #{logical_id}"


def draw_label(image, text, x, y, color):
    h, w = image.shape[:2]

    x = int(np.clip(x, 0, w - 1))
    y = int(np.clip(y, 16, h - 1))

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1

    (tw, th), baseline = cv2.getTextSize(
        text, font, scale, thickness
    )

    x = min(x, max(0, w - tw - 4))
    top = max(0, y - th - 4)
    bottom = min(h - 1, y + baseline + 2)

    cv2.rectangle(
        image,
        (x, top),
        (min(w - 1, x + tw + 4), bottom),
        color,
        -1,
    )

    cv2.putText(
        image,
        text,
        (x + 2, y),
        font,
        scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )


# ============================================================
# 3. 3D Coordinate Transformation
# ============================================================

def ego_to_camera_cv(vertices_ego):
    """
    Transform ego-frame vertices into OpenCV camera coordinates.

    Returns:
        points_cv: (8, 3)
    """
    vertices = np.asarray(vertices_ego, dtype=np.float64)

    if vertices.shape != (8, 3):
        raise ValueError(
            f"Expected (8, 3), got {vertices.shape}"
        )

    ones = np.ones((8, 1), dtype=np.float64)
    vertices_h = np.concatenate([vertices, ones], axis=1)

    points_cv_h = (
        T_CV_FROM_EGO @ vertices_h.T
    ).T

    return points_cv_h[:, :3]


def project_point(point_cv):
    """
    Project one OpenCV camera point to image coordinates.
    """
    x, y, z = point_cv

    if z <= NEAR_PLANE or not np.isfinite(point_cv).all():
        return None

    p = K @ point_cv

    return np.array(
        [p[0] / p[2], p[1] / p[2]],
        dtype=np.float64,
    )


def clip_edge_near_plane(p1, p2):
    """
    Clip a 3D edge against the camera near plane.
    """
    z1 = p1[2]
    z2 = p2[2]

    if z1 < NEAR_PLANE and z2 < NEAR_PLANE:
        return None

    p1 = p1.copy()
    p2 = p2.copy()

    if z1 < NEAR_PLANE:
        t = (NEAR_PLANE - z1) / (z2 - z1)
        p1 = p1 + t * (p2 - p1)

    elif z2 < NEAR_PLANE:
        t = (NEAR_PLANE - z1) / (z2 - z1)
        p2 = p1 + t * (p2 - p1)

    return p1, p2


def project_edge(p1_cv, p2_cv):
    """
    Clip a 3D edge, then project both endpoints.
    """
    if not (
        np.isfinite(p1_cv).all()
        and np.isfinite(p2_cv).all()
    ):
        return None

    clipped = clip_edge_near_plane(p1_cv, p2_cv)

    if clipped is None:
        return None

    p1, p2 = clipped

    # Allow points exactly on the near plane.
    p1[2] = max(p1[2], NEAR_PLANE + 1e-9)
    p2[2] = max(p2[2], NEAR_PLANE + 1e-9)

    uv1 = project_point(p1)
    uv2 = project_point(p2)

    if uv1 is None or uv2 is None:
        return None

    return uv1, uv2


# ============================================================
# 4. 2D Bounding Box
# ============================================================

def draw_2d_bbox(image, obj):
    projection = obj.get("camera_projection", {})

    if not projection.get("camera_valid", False):
        return False

    bbox = projection.get("bbox_2d_xyxy")

    if bbox is None:
        return False

    bbox = np.asarray(bbox, dtype=np.float64)

    if bbox.shape != (4,) or not np.isfinite(bbox).all():
        return False

    h, w = image.shape[:2]

    x1, y1, x2, y2 = bbox

    x1 = int(np.clip(x1, 0, w - 1))
    x2 = int(np.clip(x2, 0, w - 1))
    y1 = int(np.clip(y1, 0, h - 1))
    y2 = int(np.clip(y2, 0, h - 1))

    if x2 <= x1 or y2 <= y1:
        return False

    category = obj.get("category", "unknown")
    color = get_color(category)

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        2,
        cv2.LINE_AA,
    )

    draw_label(
        image,
        get_label(obj),
        x1,
        y1 - 5,
        color,
    )

    return True


# ============================================================
# 5. 3D Bounding Box
# ============================================================

def draw_3d_bbox(image, obj):
    projection = obj.get("camera_projection", {})

    if not projection.get("camera_valid", False):
        return False

    bbox_3d = obj.get("bbox_3d", {})
    vertices = bbox_3d.get("vertices_ego_m")

    if vertices is None:
        return False

    try:
        points_cv = ego_to_camera_cv(vertices)
    except (ValueError, TypeError):
        return False

    h, w = image.shape[:2]

    category = obj.get("category", "unknown")
    color = get_color(category)

    drawn = False
    visible_points = []

    for a, b in BBOX_EDGES:
        projected = project_edge(
            points_cv[a],
            points_cv[b],
        )

        if projected is None:
            continue

        uv1, uv2 = projected

        # Avoid integer overflow for near-plane projections.
        uv1 = np.clip(uv1, -1e7, 1e7)
        uv2 = np.clip(uv2, -1e7, 1e7)

        p1 = tuple(np.rint(uv1).astype(int))
        p2 = tuple(np.rint(uv2).astype(int))

        visible, q1, q2 = cv2.clipLine(
            (0, 0, w, h),
            p1,
            p2,
        )

        if not visible:
            continue

        cv2.line(
            image,
            q1,
            q2,
            color,
            2,
            cv2.LINE_AA,
        )

        visible_points.extend([q1, q2])
        drawn = True

    if drawn and visible_points:
        visible_points = np.asarray(visible_points)

        x = int(np.min(visible_points[:, 0]))
        y = int(np.min(visible_points[:, 1]) - 5)

        draw_label(
            image,
            get_label(obj),
            x,
            y,
            color,
        )

    return drawn


# ============================================================
# 6. Frame Processing
# ============================================================

def process_frame(image_path, label_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    h, w = image.shape[:2]

    if (w, h) != (IMAGE_WIDTH, IMAGE_HEIGHT):
        raise ValueError(
            f"Unexpected image resolution: {w}x{h}"
        )

    with label_path.open("r", encoding="utf-8") as f:
        annotation = json.load(f)

    image_2d = image.copy()
    image_3d = image.copy()

    count_2d = 0
    count_3d = 0

    # rejected_objects intentionally excluded.
    objects = annotation.get("objects", [])

    for obj in objects:
        if draw_2d_bbox(image_2d, obj):
            count_2d += 1

        if draw_3d_bbox(image_3d, obj):
            count_3d += 1

    return image_2d, image_3d, count_2d, count_3d


# ============================================================
# 7. Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="CARLA 2D / 3D BBox Visualization"
    )

    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--town", default="Town10")
    parser.add_argument("--route", default="route_1")
    parser.add_argument("--weather", default="day_clear")
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    route_dir = (
        DATASET_ROOT
        / f"final_v3_seed{args.seed}"
        / args.town
        / args.route
    )

    label_dir = (
        route_dir
        / "geometry"
        / "labels"
        / "object_3d"
    )

    image_dir = (
        route_dir
        / "conditions"
        / args.weather
        / "rgb_left"
    )

    output_root = (
        route_dir
        / "visualization"
        / args.weather
    )

    output_2d = output_root / "bbox_2d"
    output_3d = output_root / "bbox_3d"

    if not label_dir.is_dir():
        raise FileNotFoundError(label_dir)

    if not image_dir.is_dir():
        raise FileNotFoundError(image_dir)

    image_paths = sorted(image_dir.glob("*.png"))

    if not image_paths:
        raise RuntimeError(f"No PNG files found in {image_dir}")

    output_2d.mkdir(parents=True, exist_ok=True)
    output_3d.mkdir(parents=True, exist_ok=True)

    stats = {
        "total_images": len(image_paths),
        "processed": 0,
        "skipped_existing": 0,
        "missing_labels": 0,
        "failed": 0,
        "bbox_2d": 0,
        "bbox_3d": 0,
    }

    print("=" * 60)
    print("CARLA Annotation Visualization")
    print("=" * 60)
    print(f"Seed       : {args.seed}")
    print(f"Town       : {args.town}")
    print(f"Route      : {args.route}")
    print(f"Weather    : {args.weather}")
    print(f"Frames     : {len(image_paths)}")
    print(f"Input RGB  : {image_dir}")
    print(f"Input JSON : {label_dir}")
    print(f"Output 2D  : {output_2d}")
    print(f"Output 3D  : {output_3d}")
    print("=" * 60)

    for index, image_path in enumerate(image_paths, start=1):
        frame_id = image_path.stem
        label_path = label_dir / f"{frame_id}.json"

        dst_2d = output_2d / image_path.name
        dst_3d = output_3d / image_path.name

        if not label_path.exists():
            stats["missing_labels"] += 1
            print(f"[WARN] Missing label: {frame_id}")
            continue

        if (
            not args.overwrite
            and dst_2d.exists()
            and dst_3d.exists()
        ):
            stats["skipped_existing"] += 1
            continue

        try:
            img_2d, img_3d, n2d, n3d = process_frame(
                image_path,
                label_path,
            )

            ok_2d = cv2.imwrite(str(dst_2d), img_2d)
            ok_3d = cv2.imwrite(str(dst_3d), img_3d)

            if not ok_2d or not ok_3d:
                raise IOError(
                    f"Failed to write output for {frame_id}"
                )

            stats["processed"] += 1
            stats["bbox_2d"] += n2d
            stats["bbox_3d"] += n3d

        except Exception as exc:
            stats["failed"] += 1
            print(f"[ERROR] Frame {frame_id}: {exc}")

        if index % 200 == 0 or index == len(image_paths):
            print(
                f"[{index:6d}/{len(image_paths):6d}] "
                f"processed={stats['processed']} "
                f"failed={stats['failed']}"
            )

    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)

    for key, value in stats.items():
        print(f"{key:20s}: {value}")

    print("\nOutput directories:")
    print(f"2D: {output_2d}")
    print(f"3D: {output_3d}")


if __name__ == "__main__":
    main()
