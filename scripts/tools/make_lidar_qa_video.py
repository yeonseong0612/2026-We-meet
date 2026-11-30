"""
scripts/tools/make_lidar_qa_video.py

LiDAR-only visual QC video for ONE already-collected route directory.

    python scripts/tools/make_lidar_qa_video.py \
        --route-root /path/Town01/route_0 --condition day_clear \
        --output outputs/lidar_qa/Town01_route0.mp4 --color-by channel

Each output frame (1920x1080):

    +----------------------+----------------------+
    | LiDAR BEV            | LiDAR 3D perspective |
    +----------------------+----------------------+
    | RGB Left + LiDAR projection        | stats  |
    +---------------------------------------------+

Inputs (row i of lidar/ and lidar_channel/ is the same return):

    geometry/lidar/NNNNNN.npy           float32 (N, 4) [x, y, z, intensity], LiDAR frame
    geometry/lidar_channel/NNNNNN.npy   uint8 (N,) CARLA-native, 0 = upper, C-1 = lower
    geometry/calibration.json           sensors.lidar.T_ego_from_sensor,
                                        cameras.rgb_left.K / T_camera_from_ego,
                                        lidars.lidar.channels
    conditions/<condition>/rgb_left/NNNNNN.png

All three panels are drawn in the ego frame (CARLA: x forward, y right,
z up) and every point keeps one colour across all three panels.

Read-only: nothing under the dataset directory is written.

Reused (imported, not re-implemented):
    src.data.lidar_io.validate_lidar_channels           points / channels pairing
    src.data.layout.geometry_dir / condition_dir         route layout
    scripts.tools.make_qa_videos.sensor_extrinsic        T_ego_from_sensor
    scripts.tools.make_qa_videos.scaled_projector        ego -> camera -> image
    scripts.tools.make_qa_videos.colormap_colors / paint_pixels / text_box
    scripts.tools.visualize_multisensor.sensor_xyz_to_ego / bev_to_px / draw_bev_grid
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

sys.path.insert(0, PROJECT_ROOT)

from CFG.config import cfg  # noqa: E402
from src.data.layout import condition_dir, geometry_dir  # noqa: E402
from src.data.lidar_io import validate_lidar_channels  # noqa: E402
from scripts.tools.make_qa_videos import (  # noqa: E402
    colormap_colors,
    paint_pixels,
    scaled_projector,
    sensor_extrinsic,
    text_box,
)
from scripts.tools.visualize_multisensor import (  # noqa: E402
    BEV_BACKGROUND,
    bev_to_px,
    draw_bev_grid,
    sensor_xyz_to_ego,
)


CANVAS_W, CANVAS_H = 1920, 1080
TOP_H = 520
BOTTOM_H = CANVAS_H - TOP_H
TITLE_H = 26

BEV_ROI = {"x_min": 0.0, "x_max": 120.0, "y_half": 40.0}
VIEW3D_RANGE = {"x": (0.0, 80.0), "y": (-30.0, 30.0), "z": (-3.0, 15.0)}

# Virtual 3D camera: behind, left of and above the ego, looking forward-down.
VIEW3D_EYE = np.array([-22.0, -22.0, 20.0])
VIEW3D_TARGET = np.array([35.0, 0.0, 0.0])
VIEW3D_HFOV_DEG = 62.0

COLORMAP = cv2.COLORMAP_TURBO
# TURBO's lowest ~12% is near-black and vanishes on the dark panels; skip it.
COLORMAP_LOW = 0.12
RGB_POINT_OFFSETS = ((0, 0), (1, 0), (0, 1), (1, 1))  # 2x2 px
RGB_POINT_ALPHA = 0.8
PANEL_BG = (24, 24, 24)
TEXT_WHITE = (235, 235, 235)


def warn(message):
    print(f"[WARN] {message}", flush=True)


def info(message):
    print(f"[INFO] {message}", flush=True)


def read_json(path):
    if not os.path.isfile(path):
        return None

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_route_root(path):
    path = os.path.abspath(path)

    if os.path.basename(path) == "geometry":
        path = os.path.dirname(path)

    if not os.path.isdir(geometry_dir(path)):
        raise FileNotFoundError(f"No geometry/ directory under {path}")

    return path


def frame_stems(directory, extension):
    if not os.path.isdir(directory):
        return []

    return sorted(name[:-len(extension)] for name in os.listdir(directory) if name.endswith(extension))


def lidar_num_channels(calibration):
    lidar = ((calibration or {}).get("lidars") or {}).get("lidar") or {}

    if lidar.get("channels"):
        return int(lidar["channels"])

    return int(cfg.SENSOR.LIDAR.CHANNELS)


# ------------------------------------------------------------------
# Colours (one BGR per point, shared by all panels)
# ------------------------------------------------------------------

def mapped_colors(values, vmin, vmax):
    pad = COLORMAP_LOW / (1.0 - COLORMAP_LOW) * (vmax - vmin)

    return colormap_colors(values, vmin - pad, vmax, COLORMAP)


def point_colors(mode, channels, distance, intensity, num_channels, max_distance):
    if mode == "channel":
        return mapped_colors(channels, 0.0, max(num_channels - 1, 1))

    if mode == "distance":
        return mapped_colors(distance, 0.0, max_distance)

    return mapped_colors(intensity, 0.0, 1.0)


def color_scale(mode, num_channels, max_distance):
    """(title, top label, bottom label, flip) -- flip puts vmin at the top."""

    if mode == "channel":
        return "LiDAR channel", "0 = upper", f"{num_channels - 1} = lower", True

    if mode == "distance":
        return "Distance [m]", f"{max_distance:.0f} m", "0 m", False

    return "Intensity", "1.0", "0.0", False


def draw_colorbar(canvas, x, y, w, h, mode, num_channels, max_distance):
    title, top, bottom, flip = color_scale(mode, num_channels, max_distance)

    ramp = np.linspace(COLORMAP_LOW * 255.0, 255.0, h).astype(np.uint8)

    if not flip:
        ramp = ramp[::-1]

    bar = cv2.applyColorMap(ramp.reshape(-1, 1), COLORMAP)
    canvas[y:y + h, x:x + w] = np.repeat(bar, w, axis=1)
    cv2.rectangle(canvas, (x - 1, y - 1), (x + w, y + h), (200, 200, 200), 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, title, (x, y - 10), font, 0.5, TEXT_WHITE, 1, cv2.LINE_AA)
    cv2.putText(canvas, top, (x + w + 8, y + 12), font, 0.45, TEXT_WHITE, 1, cv2.LINE_AA)
    cv2.putText(canvas, bottom, (x + w + 8, y + h), font, 0.45, TEXT_WHITE, 1, cv2.LINE_AA)


def put_title(panel, title):
    cv2.rectangle(panel, (0, 0), (panel.shape[1], TITLE_H), (10, 10, 10), -1)
    cv2.putText(panel, title, (8, TITLE_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT_WHITE, 1, cv2.LINE_AA)

    return panel


# ------------------------------------------------------------------
# Panel 1 -- BEV (forward = up, +y right = screen right)
# ------------------------------------------------------------------

def render_bev(xyz, colors, width, height):
    panel = np.full((height, width, 3), PANEL_BG, dtype=np.uint8)

    bev_h = height - TITLE_H - 8
    span_x = BEV_ROI["x_max"] - BEV_ROI["x_min"]
    bev_w = int(round(bev_h * 2.0 * BEV_ROI["y_half"] / span_x))

    bev = np.full((bev_h, bev_w, 3), BEV_BACKGROUND, dtype=np.uint8)
    draw_bev_grid(bev, BEV_ROI, bev_w, bev_h, step=20.0)

    keep = (
        (xyz[:, 0] >= BEV_ROI["x_min"]) & (xyz[:, 0] <= BEV_ROI["x_max"])
        & (np.abs(xyz[:, 1]) <= BEV_ROI["y_half"])
    )
    pts, cols = xyz[keep], colors[keep]
    order = np.argsort(pts[:, 2])  # higher points painted on top
    px, py = bev_to_px(pts[order, 0], pts[order, 1], BEV_ROI, bev_w, bev_h)
    paint_pixels(bev, px, py, cols[order], offsets=((0, 0), (1, 0)))

    # Redraw the ego marker over the points.
    ex, ey = bev_to_px(0.0, 0.0, BEV_ROI, bev_w, bev_h)
    ex, ey = int(round(ex)), int(round(min(ey, bev_h - 1)))
    cv2.drawMarker(bev, (ex, ey), (0, 0, 0), cv2.MARKER_TRIANGLE_UP, 20, 4)
    cv2.drawMarker(bev, (ex, ey), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 16, 2)

    cv2.putText(bev, "L", (24, bev_h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_WHITE, 2, cv2.LINE_AA)
    cv2.putText(bev, "R", (bev_w - 18, bev_h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_WHITE, 2, cv2.LINE_AA)

    ox = 8
    panel[TITLE_H + 4:TITLE_H + 4 + bev_h, ox:ox + bev_w] = bev

    put_title(panel, f"1. LiDAR BEV  x 0-{BEV_ROI['x_max']:.0f} m (up = forward), y +/-{BEV_ROI['y_half']:.0f} m")

    return panel, ox + bev_w


# ------------------------------------------------------------------
# Panel 2 -- 3D perspective (virtual pinhole camera, no matplotlib)
# ------------------------------------------------------------------

class VirtualCamera:
    def __init__(self, eye, target, width, height, hfov_deg):
        forward = target - eye
        forward /= np.linalg.norm(forward)
        up = np.array([0.0, 0.0, 1.0])
        # CARLA is left-handed (y right): screen-right = up x forward.
        right = np.cross(up, forward)
        right /= np.linalg.norm(right)

        self.eye = eye
        self.R = np.stack([right, np.cross(forward, right), forward])  # rows: right, up, forward
        self.f = 0.5 * width / np.tan(np.radians(hfov_deg) / 2.0)
        self.cx = width / 2.0
        self.cy = height / 2.0

    def project(self, xyz):
        cam = (xyz - self.eye) @ self.R.T
        depth = cam[:, 2]
        valid = depth > 0.1
        safe = np.where(valid, depth, 1.0)
        u = self.cx + self.f * cam[:, 0] / safe
        v = self.cy - self.f * cam[:, 1] / safe

        return u, v, depth, valid

    def line(self, canvas, a, b, color, thickness=1):
        u, v, _, valid = self.project(np.array([a, b], dtype=np.float64))

        if valid.all():
            cv2.line(canvas, (int(u[0]), int(v[0])), (int(u[1]), int(v[1])), color, thickness, cv2.LINE_AA)


def draw_3d_scaffold(canvas, camera):
    (x0, x1), (y0, y1), (z0, z1) = VIEW3D_RANGE["x"], VIEW3D_RANGE["y"], VIEW3D_RANGE["z"]
    grid = (70, 70, 70)

    for x in np.arange(x0, x1 + 1e-6, 10.0):
        camera.line(canvas, (x, y0, 0.0), (x, y1, 0.0), grid)

    for y in np.arange(y0, y1 + 1e-6, 10.0):
        camera.line(canvas, (x0, y, 0.0), (x1, y, 0.0), grid)

    # Bounding box of the plotted volume.
    box = (110, 110, 110)

    for z in (z0, z1):
        camera.line(canvas, (x0, y0, z), (x1, y0, z), box)
        camera.line(canvas, (x0, y1, z), (x1, y1, z), box)
        camera.line(canvas, (x0, y0, z), (x0, y1, z), box)
        camera.line(canvas, (x1, y0, z), (x1, y1, z), box)

    for x in (x0, x1):
        for y in (y0, y1):
            camera.line(canvas, (x, y, z0), (x, y, z1), box)

    # Ego axes: x red, y green, z blue (BGR).
    camera.line(canvas, (0, 0, 0), (5, 0, 0), (60, 60, 255), 2)
    camera.line(canvas, (0, 0, 0), (0, 5, 0), (60, 255, 60), 2)
    camera.line(canvas, (0, 0, 0), (0, 0, 5), (255, 120, 60), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX

    for x in (20.0, 40.0, 60.0, 80.0):
        u, v, _, valid = camera.project(np.array([[x, y0, 0.0]]))

        if valid[0]:
            cv2.putText(canvas, f"{x:.0f}m", (int(u[0]) - 30, int(v[0]) + 4), font, 0.4, (170, 170, 170), 1, cv2.LINE_AA)


def render_3d(xyz, colors, width, height, max_points, rng):
    panel = np.full((height, width, 3), PANEL_BG, dtype=np.uint8)
    view_h = height - TITLE_H
    view = np.full((view_h, width, 3), (12, 12, 12), dtype=np.uint8)

    camera = VirtualCamera(VIEW3D_EYE, VIEW3D_TARGET, width, view_h, VIEW3D_HFOV_DEG)
    draw_3d_scaffold(view, camera)

    (x0, x1), (y0, y1), (z0, z1) = VIEW3D_RANGE["x"], VIEW3D_RANGE["y"], VIEW3D_RANGE["z"]
    keep = (
        (xyz[:, 0] >= x0) & (xyz[:, 0] <= x1)
        & (xyz[:, 1] >= y0) & (xyz[:, 1] <= y1)
        & (xyz[:, 2] >= z0) & (xyz[:, 2] <= z1)
    )
    idx = np.flatnonzero(keep)
    shown_of = idx.size

    if max_points and idx.size > max_points:
        idx = np.sort(rng.choice(idx, max_points, replace=False))

    u, v, depth, valid = camera.project(xyz[idx])
    order = np.argsort(-depth[valid])  # far first
    paint_pixels(
        view, u[valid][order], v[valid][order], colors[idx][valid][order],
        offsets=((0, 0), (1, 0)),
    )

    panel[TITLE_H:] = view
    put_title(panel, "2. LiDAR 3D perspective  x 0-80, y +/-30, z -3..15 m (ego frame)")
    text_box(panel, f"drawn {idx.size:,} / {shown_of:,} in volume", (width - 230, height - 8), scale=0.42)

    return panel


# ------------------------------------------------------------------
# Panel 3 -- RGB-left + LiDAR projection
# ------------------------------------------------------------------

def render_rgb_projection(rgb, xyz, colors, calibration, width, height):
    panel = np.full((height, width, 3), PANEL_BG, dtype=np.uint8)
    avail_h = height - TITLE_H

    scale = min(width / rgb.shape[1], avail_h / rgb.shape[0])
    w, h = int(round(rgb.shape[1] * scale)), int(round(rgb.shape[0] * scale))
    image = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    projected = 0

    if calibration is not None and "rgb_left" in calibration.get("cameras", {}):
        projector = scaled_projector(calibration, "rgb_left", w / rgb.shape[1])
        cv_points = projector.ego_to_cv(xyz)
        uv, valid = projector.project(cv_points)  # drops points behind the camera

        u, v, z, cols = uv[valid, 0], uv[valid, 1], cv_points[valid, 2], colors[valid]
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v, z, cols = u[inside], v[inside], z[inside], cols[inside]
        order = np.argsort(-z)

        overlay = image.copy()
        paint_pixels(overlay, u[order], v[order], cols[order], offsets=RGB_POINT_OFFSETS)
        image = cv2.addWeighted(overlay, RGB_POINT_ALPHA, image, 1.0 - RGB_POINT_ALPHA, 0.0)
        projected = int(z.size)
    else:
        text_box(image, "calibration.json / cameras.rgb_left missing -- no projection", (10, 30), (0, 0, 255), 0.6)

    panel[TITLE_H:TITLE_H + h, :w] = image
    put_title(panel, f"3. RGB Left + LiDAR projection  ({projected:,} pts in image)")

    return panel, w


# ------------------------------------------------------------------
# Frame
# ------------------------------------------------------------------

def stats_lines(stem, points, channels, distance, num_channels, mode):
    present = np.unique(channels)
    lines = [
        f"Frame: {stem}",
        f"Points: {len(points):,}",
        f"Channels present: {present.size}/{num_channels}",
        f"Channel range: {int(present.min())}-{int(present.max())}" if present.size else "Channel range: -",
        f"Color: {mode}",
    ]

    if mode == "distance":
        lines.append(f"Distance max: {distance.max():.1f} m" if distance.size else "Distance max: -")

    if mode == "intensity":
        intensity = points[:, 3]
        lines.append(
            f"Intensity min/max: {intensity.min():.3f} / {intensity.max():.3f}" if intensity.size
            else "Intensity min/max: -"
        )

    return lines


def render_frame(stem, points, channels, rgb, ctx, args, rng):
    xyz = sensor_xyz_to_ego(points[:, :3].astype(np.float64), ctx["T_ego_from_lidar"])
    distance = np.linalg.norm(points[:, :3].astype(np.float64), axis=1)  # sensor-frame range
    colors = point_colors(args.color_by, channels, distance, points[:, 3], ctx["num_channels"], args.max_distance)

    canvas = np.full((CANVAS_H, CANVAS_W, 3), PANEL_BG, dtype=np.uint8)
    half = CANVAS_W // 2

    bev, bev_right = render_bev(xyz, colors, half, TOP_H)
    canvas[:TOP_H, :half] = bev
    canvas[:TOP_H, half:] = render_3d(xyz, colors, CANVAS_W - half, TOP_H, args.max_points, rng)

    if rgb is not None:
        rgb_panel, rgb_w = render_rgb_projection(rgb, xyz, colors, ctx["calibration"], CANVAS_W, BOTTOM_H)
    else:
        rgb_panel = put_title(np.full((BOTTOM_H, CANVAS_W, 3), PANEL_BG, dtype=np.uint8), "3. RGB Left -- missing")
        rgb_w = 0

    canvas[TOP_H:] = rgb_panel
    cv2.line(canvas, (0, TOP_H), (CANVAS_W, TOP_H), (90, 90, 90), 1)
    cv2.line(canvas, (half, 0), (half, TOP_H), (90, 90, 90), 1)

    # Stats + colorbar in the free space right of the BEV.
    sx = bev_right + 30
    font = cv2.FONT_HERSHEY_SIMPLEX

    for i, line in enumerate(stats_lines(stem, points, channels, distance, ctx["num_channels"], args.color_by)):
        cv2.putText(canvas, line, (sx, TITLE_H + 40 + 26 * i), font, 0.55, TEXT_WHITE, 1, cv2.LINE_AA)

    cv2.putText(canvas, ctx["label"], (sx, TOP_H - 20), font, 0.45, (170, 170, 170), 1, cv2.LINE_AA)
    draw_colorbar(canvas, sx + 10, TITLE_H + 240, 24, 200, args.color_by, ctx["num_channels"], args.max_distance)

    if rgb_w and CANVAS_W - rgb_w > 200:
        cv2.putText(
            canvas, "points: 2x2 px, alpha 0.8, far drawn first", (rgb_w + 20, TOP_H + TITLE_H + 30),
            font, 0.45, (170, 170, 170), 1, cv2.LINE_AA,
        )

    return canvas


def parse_args():
    parser = argparse.ArgumentParser(description="LiDAR-only QC video (BEV / 3D / RGB-left projection).")
    parser.add_argument("--route-root", required=True, help="route_x directory (containing geometry/, conditions/)")
    parser.add_argument("--condition", default="day_clear", help="condition whose rgb_left is used (default: day_clear)")
    parser.add_argument("--output", default=None, help="output .mp4 (default: outputs/lidar_qa/<Town>_<route>.mp4)")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--color-by", choices=("channel", "distance", "intensity"), default="channel")
    parser.add_argument("--max-distance", type=float, default=120.0, help="distance colour range [m]")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--max-points", type=int, default=20000,
        help="3D panel only: subsample to at most this many points (0 = all). Stats use all points.",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    route_root = resolve_route_root(args.route_root)
    geometry = geometry_dir(route_root)
    lidar_dir = os.path.join(geometry, "lidar")
    channel_dir = os.path.join(geometry, "lidar_channel")
    rgb_dir = os.path.join(condition_dir(route_root, args.condition), "rgb_left")

    calibration = read_json(os.path.join(geometry, "calibration.json"))

    if calibration is None:
        warn("geometry/calibration.json missing -- extrinsic falls back to CFG, RGB projection disabled")

    T_ego_from_lidar, extrinsic_source = sensor_extrinsic(calibration, "lidar")
    num_channels = lidar_num_channels(calibration)

    town = os.path.basename(os.path.dirname(route_root))
    route_name = os.path.basename(route_root)
    output = args.output or os.path.join(PROJECT_ROOT, "outputs", "lidar_qa", f"{town}_{route_name}.mp4")

    stems = frame_stems(lidar_dir, ".npy")[::max(1, args.stride)]

    if not stems:
        raise FileNotFoundError(f"No LiDAR frames under {lidar_dir}")

    info(f"route={route_root} condition={args.condition} frames={len(stems)} "
         f"channels={num_channels} extrinsic={extrinsic_source} color={args.color_by}")

    os.makedirs(os.path.dirname(os.path.abspath(output)) or ".", exist_ok=True)
    writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"), float(args.fps), (CANVAS_W, CANVAS_H))

    if not writer.isOpened():
        raise RuntimeError(
            f"cv2.VideoWriter could not open {output} with codec 'mp4v' -- "
            "this OpenCV build may lack an MP4 encoder."
        )

    ctx = {
        "calibration": calibration,
        "T_ego_from_lidar": T_ego_from_lidar,
        "num_channels": num_channels,
        "label": f"{town}/{route_name}  {args.condition}  extrinsic: {extrinsic_source}",
    }
    rng = np.random.default_rng(0)
    written = skipped = 0

    try:
        for stem in stems:
            if args.max_frames is not None and written >= args.max_frames:
                break

            channel_path = os.path.join(channel_dir, f"{stem}.npy")
            rgb_path = os.path.join(rgb_dir, f"{stem}.png")

            if not os.path.isfile(channel_path):
                warn(f"{stem}: lidar_channel missing -- skip")
                skipped += 1
                continue

            points = np.load(os.path.join(lidar_dir, f"{stem}.npy"))
            channels = np.load(channel_path)

            try:
                validate_lidar_channels(points, channels, num_channels)
            except ValueError as exc:
                warn(f"{stem}: {exc} -- skip")
                skipped += 1
                continue

            rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR) if os.path.isfile(rgb_path) else None

            if rgb is None:
                warn(f"{stem}: rgb_left missing ({rgb_path}) -- skip")
                skipped += 1
                continue

            writer.write(render_frame(stem, points, channels, rgb, ctx, args, rng))
            written += 1

            if written % 50 == 0:
                info(f"{written} frames written")
    finally:
        writer.release()

    info(f"done: {written} frames written, {skipped} skipped -> {output}")


if __name__ == "__main__":
    main()
