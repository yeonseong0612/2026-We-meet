"""
scripts/tools/make_radar_qa_video.py

Unified-radar-only visual QC video for ONE already-collected route directory.

    python scripts/tools/make_radar_qa_video.py \
        --route-root /path/Town01/route_0 --condition day_clear \
        --output outputs/radar_qa/Town01_route0_sensor.mp4 --color-by sensor

Each output frame (1920x1080):

    +----------------------+----------------------+
    | Unified Radar BEV    | Radar 3D perspective |
    +----------------------+----------------------+
    | RGB Left + Radar projection                 |
    +---------------------------------------------+

Inputs (row i of radar/ and radar_sensor_id/ is the same detection):

    geometry/radar/NNNNNN.npy            float32 (N, 4) [x_ego, y_ego, z_ego, radial_velocity]
    geometry/radar_sensor_id/NNNNNN.npy  uint8 (N,) 0 = radar (front), 1 = front_left, 2 = front_right
    geometry/calibration.json            radars.sensors.<name> (fov / range / T_ego_from_sensor),
                                         cameras.rgb_left.K / T_camera_from_ego
    conditions/<condition>/rgb_left/NNNNNN.png

Radar XYZ is already in the ego frame (CARLA: x forward, y right, z up), so
no radar extrinsic is applied to the points; the extrinsic is only used to
draw the approximate coverage sectors. radial_velocity is drawn exactly as
stored (raw CARLA value, no scaling, no ego-motion compensation).

Read-only: nothing under the dataset directory is written.

Reused (imported, not re-implemented):
    src.data.radar_io.load_radar_frame / RADAR_SENSOR_ORDER   unified format
    src.data.layout.geometry_dir / condition_dir               route layout
    scripts.tools.make_qa_videos.scaled_projector              ego -> camera -> image
    scripts.tools.make_qa_videos.sensor_extrinsic / RADAR_CFG_ATTR / RADAR_SENSOR_COLOR_BGR
    scripts.tools.make_lidar_qa_video.VirtualCamera / put_title / resolve_route_root / frame_stems
    scripts.tools.visualize_multisensor.bev_to_px / draw_bev_grid
"""

import argparse
import os
import sys

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

sys.path.insert(0, PROJECT_ROOT)

from CFG.config import cfg  # noqa: E402
from src.data.layout import condition_dir, geometry_dir  # noqa: E402
from src.data.radar_io import RADAR_SENSOR_ORDER, load_radar_frame  # noqa: E402
from scripts.tools.make_qa_videos import (  # noqa: E402
    RADAR_CFG_ATTR,
    RADAR_SENSOR_COLOR_BGR,
    colormap_colors,
    paint_pixels,
    read_json,
    scaled_projector,
    sensor_extrinsic,
    text_box,
)
from scripts.tools.make_lidar_qa_video import (  # noqa: E402
    VirtualCamera,
    frame_stems,
    info,
    put_title,
    resolve_route_root,
    warn,
)
from scripts.tools.visualize_multisensor import (  # noqa: E402
    BEV_BACKGROUND,
    bev_to_px,
    draw_bev_grid,
)


CANVAS_W, CANVAS_H = 1920, 1080
TOP_H = 540
BOTTOM_H = CANVAS_H - TOP_H
TITLE_H = 26

BEV_ROI = {"x_min": 0.0, "x_max": 120.0, "y_half": 80.0}
VIEW3D_RANGE = {"x": (0.0, 100.0), "y": (-60.0, 60.0), "z": (-3.0, 10.0)}

# Virtual 3D camera: behind, left of and above the ego, looking forward-down.
VIEW3D_EYE = np.array([-45.0, -30.0, 40.0])
VIEW3D_TARGET = np.array([45.0, 0.0, 0.0])
VIEW3D_HFOV_DEG = 70.0

SENSOR_LABELS = {
    "radar": "Front",
    "radar_front_left": "Front-left",
    "radar_front_right": "Front-right",
}
SENSOR_COLORS = np.array([RADAR_SENSOR_COLOR_BGR[name] for name in RADAR_SENSOR_ORDER], dtype=np.uint8)


def disk_offsets(radius):
    r = int(radius)

    return tuple((dx, dy) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dx * dx + dy * dy <= r * r + r)


BEV_POINT_OFFSETS = disk_offsets(0)
VIEW3D_POINT_OFFSETS = disk_offsets(0)
RGB_POINT_OFFSETS = disk_offsets(0)       # ~5 px dot
RGB_OUTLINE_OFFSETS = disk_offsets(1)     # dark rim under it, so dots read on bright sky / road

PANEL_BG = (24, 24, 24)
TEXT_WHITE = (235, 235, 235)
TEXT_DIM = (170, 170, 170)
COLORMAP = cv2.COLORMAP_TURBO
# TURBO's lowest ~12% is near-black and vanishes on the dark panels; skip it.
COLORMAP_LOW = 0.12


# ------------------------------------------------------------------
# Radar metadata (calibration.json radars block, CFG fallback)
# ------------------------------------------------------------------

def radar_specs(calibration):
    """
    [{name, x, y, yaw_deg, hfov_deg, range_m, source}] in RADAR_SENSOR_ORDER,
    for the coverage overlay only (points are never transformed).
    """

    meta = ((calibration or {}).get("radars") or {}).get("sensors") or {}
    specs = []

    for name in RADAR_SENSOR_ORDER:
        entry = meta.get(name) or {}
        sensor_cfg = getattr(cfg.SENSOR, RADAR_CFG_ATTR[name])

        if entry.get("T_ego_from_sensor") is not None:
            T, source = np.asarray(entry["T_ego_from_sensor"], dtype=np.float64), "calibration"
        else:
            T, _ = sensor_extrinsic(calibration, name)
            source = "cfg"

        hfov = entry.get("horizontal_fov")
        rng = entry.get("range")

        if hfov is None or rng is None:
            source = "cfg"

        specs.append({
            "name": name,
            "x": float(T[0, 3]),
            "y": float(T[1, 3]),
            "yaw_deg": float(np.degrees(np.arctan2(T[1, 0], T[0, 0]))),
            "hfov_deg": float(hfov if hfov is not None else sensor_cfg.HORIZONTAL_FOV),
            "range_m": float(rng if rng is not None else sensor_cfg.RANGE),
            "source": source,
        })

    return specs


def coverage_lines(specs):
    front = specs[0]
    corners = specs[1:]
    corner_range = min(s["range_m"] for s in corners)
    lo = min(s["yaw_deg"] - s["hfov_deg"] / 2.0 for s in specs)
    hi = max(s["yaw_deg"] + s["hfov_deg"] / 2.0 for s in specs)
    f_lo = front["yaw_deg"] - front["hfov_deg"] / 2.0
    f_hi = front["yaw_deg"] + front["hfov_deg"] / 2.0

    return [
        f"Range: Front {front['range_m']:.0f} m, Corners {corner_range:.0f} m",
        f"Coverage: {lo:+.0f} ~ {hi:+.0f} deg within {corner_range:.0f} m",
        f"          {f_lo:+.0f} ~ {f_hi:+.0f} deg up to {front['range_m']:.0f} m",
    ]


# ------------------------------------------------------------------
# Colours (one BGR per point, shared by all panels)
# ------------------------------------------------------------------

def diverging_lut():
    """256x3 BGR blue (negative) -> light gray (0) -> red (positive)."""

    t = np.linspace(-1.0, 1.0, 256)
    neg = np.array([255.0, 110.0, 30.0])     # BGR blue  = approaching
    mid = np.array([225.0, 225.0, 225.0])
    pos = np.array([40.0, 40.0, 255.0])      # BGR red   = receding
    a = np.abs(t)[:, None]
    lut = np.where(t[:, None] < 0, mid + (neg - mid) * a, mid + (pos - mid) * a)

    return lut.astype(np.uint8)


VELOCITY_LUT = diverging_lut()


def velocity_colors(velocity, vmax):
    t = np.clip(velocity / max(vmax, 1e-6), -1.0, 1.0)

    return VELOCITY_LUT[np.round((t + 1.0) * 127.5).astype(np.int64)]


def distance_colors(distance, max_distance):
    pad = COLORMAP_LOW / (1.0 - COLORMAP_LOW) * max_distance

    return colormap_colors(distance, -pad, max_distance, COLORMAP)


def point_colors(mode, points, sensor_ids, args):
    if mode == "velocity":
        return velocity_colors(points[:, 3].astype(np.float64), args.velocity_range)

    if mode == "distance":
        return distance_colors(np.linalg.norm(points[:, :3].astype(np.float64), axis=1), args.max_distance)

    return SENSOR_COLORS[np.clip(sensor_ids, 0, len(SENSOR_COLORS) - 1)]


def draw_color_key(canvas, x, y, mode, args):
    font = cv2.FONT_HERSHEY_SIMPLEX

    if mode == "sensor":
        cv2.putText(canvas, "Legend", (x, y), font, 0.5, TEXT_WHITE, 1, cv2.LINE_AA)

        for i, name in enumerate(RADAR_SENSOR_ORDER):
            cy = y + 24 + 24 * i
            cv2.circle(canvas, (x + 8, cy - 5), 6, tuple(int(c) for c in SENSOR_COLORS[i]), -1, cv2.LINE_AA)
            cv2.putText(canvas, f"{i} {SENSOR_LABELS[name]}", (x + 24, cy), font, 0.5, TEXT_WHITE, 1, cv2.LINE_AA)

        return

    w, h = 22, 150

    if mode == "velocity":
        ramp = VELOCITY_LUT[::-1].reshape(-1, 1, 3)  # +vmax on top
        title = ["Radial velocity [m/s]", "negative = approaching", "positive = receding"]
        top, mid, bottom = f"+{args.velocity_range:g}", "0", f"-{args.velocity_range:g}"
    else:
        ramp = cv2.applyColorMap(np.linspace(255.0, COLORMAP_LOW * 255.0, 256).astype(np.uint8).reshape(-1, 1), COLORMAP)
        title = ["Distance [m]"]
        top, mid, bottom = f"{args.max_distance:g} m", "", "0 m"

    for i, line in enumerate(title):
        cv2.putText(canvas, line, (x, y + 18 * i), font, 0.45, TEXT_WHITE if i == 0 else TEXT_DIM, 1, cv2.LINE_AA)

    by = y + 18 * len(title) + 4
    bar = cv2.resize(ramp, (w, h), interpolation=cv2.INTER_NEAREST)
    canvas[by:by + h, x:x + w] = bar
    cv2.rectangle(canvas, (x - 1, by - 1), (x + w, by + h), (200, 200, 200), 1)
    cv2.putText(canvas, top, (x + w + 8, by + 10), font, 0.45, TEXT_WHITE, 1, cv2.LINE_AA)
    cv2.putText(canvas, mid, (x + w + 8, by + h // 2 + 5), font, 0.45, TEXT_WHITE, 1, cv2.LINE_AA)
    cv2.putText(canvas, bottom, (x + w + 8, by + h), font, 0.45, TEXT_WHITE, 1, cv2.LINE_AA)


# ------------------------------------------------------------------
# Panel 1 -- BEV (forward = up, +y right = screen right)
# ------------------------------------------------------------------

def draw_coverage_sectors(bev, specs, bev_w, bev_h):
    overlay = bev.copy()

    for i, spec in enumerate(specs):
        yaw = np.radians(spec["yaw_deg"])
        half = np.radians(spec["hfov_deg"]) / 2.0
        angles = np.linspace(yaw - half, yaw + half, 48)
        xs = np.concatenate([[spec["x"]], spec["x"] + spec["range_m"] * np.cos(angles), [spec["x"]]])
        ys = np.concatenate([[spec["y"]], spec["y"] + spec["range_m"] * np.sin(angles), [spec["y"]]])
        px, py = bev_to_px(xs, ys, BEV_ROI, bev_w, bev_h)
        poly = np.stack([px, py], axis=1).round().astype(np.int32)
        cv2.polylines(overlay, [poly], False, tuple(int(c) for c in SENSOR_COLORS[i]), 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.45, bev, 0.55, 0.0, dst=bev)


def draw_ego_box(bev, bev_w, bev_h):
    # ~4.8 x 2.0 m footprint centred on the ego origin, plus a heading arrow.
    corners = np.array([[2.4, -1.0], [2.4, 1.0], [-2.4, 1.0], [-2.4, -1.0]])
    px, py = bev_to_px(corners[:, 0], corners[:, 1], BEV_ROI, bev_w, bev_h)
    poly = np.stack([px, py], axis=1).round().astype(np.int32)
    cv2.fillPoly(bev, [poly], (255, 255, 255))
    ox, oy = bev_to_px(0.0, 0.0, BEV_ROI, bev_w, bev_h)
    tx, ty = bev_to_px(8.0, 0.0, BEV_ROI, bev_w, bev_h)
    cv2.arrowedLine(bev, (int(ox), int(min(oy, bev_h - 2))), (int(tx), int(ty)), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.35)


def render_bev(points, colors, specs, width, height):
    panel = np.full((height, width, 3), PANEL_BG, dtype=np.uint8)

    bev_h = height - TITLE_H - 8
    span_x = BEV_ROI["x_max"] - BEV_ROI["x_min"]
    bev_w = int(round(bev_h * 2.0 * BEV_ROI["y_half"] / span_x))

    bev = np.full((bev_h, bev_w, 3), BEV_BACKGROUND, dtype=np.uint8)
    draw_bev_grid(bev, BEV_ROI, bev_w, bev_h, step=20.0)
    draw_coverage_sectors(bev, specs, bev_w, bev_h)

    xyz = points[:, :3].astype(np.float64)
    keep = (
        (xyz[:, 0] >= BEV_ROI["x_min"]) & (xyz[:, 0] <= BEV_ROI["x_max"])
        & (np.abs(xyz[:, 1]) <= BEV_ROI["y_half"])
    )
    px, py = bev_to_px(xyz[keep, 0], xyz[keep, 1], BEV_ROI, bev_w, bev_h)
    paint_pixels(bev, px, py, colors[keep], offsets=BEV_POINT_OFFSETS)

    draw_ego_box(bev, bev_w, bev_h)

    cv2.putText(bev, "L", (24, bev_h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_WHITE, 2, cv2.LINE_AA)
    cv2.putText(bev, "R", (bev_w - 18, bev_h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_WHITE, 2, cv2.LINE_AA)

    ox = 8
    panel[TITLE_H + 4:TITLE_H + 4 + bev_h, ox:ox + bev_w] = bev

    put_title(panel, f"1. Unified Radar BEV  x 0-{BEV_ROI['x_max']:.0f} m (up = forward), y +/-{BEV_ROI['y_half']:.0f} m")

    return panel, ox + bev_w


# ------------------------------------------------------------------
# Panel 2 -- 3D perspective (virtual pinhole camera, no matplotlib)
# ------------------------------------------------------------------

def draw_3d_scaffold(canvas, camera):
    (x0, x1), (y0, y1), (z0, z1) = VIEW3D_RANGE["x"], VIEW3D_RANGE["y"], VIEW3D_RANGE["z"]
    grid = (70, 70, 70)

    for x in np.arange(x0, x1 + 1e-6, 10.0):
        camera.line(canvas, (x, y0, 0.0), (x, y1, 0.0), grid)

    for y in np.arange(y0, y1 + 1e-6, 10.0):
        camera.line(canvas, (x0, y, 0.0), (x1, y, 0.0), grid)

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
    camera.line(canvas, (0, 0, 0), (6, 0, 0), (60, 60, 255), 2)
    camera.line(canvas, (0, 0, 0), (0, 6, 0), (60, 255, 60), 2)
    camera.line(canvas, (0, 0, 0), (0, 0, 6), (255, 120, 60), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX

    for x in (20.0, 40.0, 60.0, 80.0, 100.0):
        u, v, _, valid = camera.project(np.array([[x, y0, 0.0]]))

        if valid[0]:
            cv2.putText(canvas, f"{x:.0f}m", (int(u[0]) - 30, int(v[0]) + 4), font, 0.4, TEXT_DIM, 1, cv2.LINE_AA)

    # Height ticks on the far-left vertical edge.
    for z in (z0, 0.0, 5.0, z1):
        u, v, _, valid = camera.project(np.array([[x1, y0, z]]))

        if valid[0]:
            cv2.putText(canvas, f"z{z:+.0f}", (int(u[0]) + 4, int(v[0]) + 4), font, 0.38, TEXT_DIM, 1, cv2.LINE_AA)


def render_3d(points, colors, width, height, coverage):
    panel = np.full((height, width, 3), PANEL_BG, dtype=np.uint8)
    view_h = height - TITLE_H
    view = np.full((view_h, width, 3), (12, 12, 12), dtype=np.uint8)

    camera = VirtualCamera(VIEW3D_EYE, VIEW3D_TARGET, width, view_h, VIEW3D_HFOV_DEG)
    draw_3d_scaffold(view, camera)

    xyz = points[:, :3].astype(np.float64)
    (x0, x1), (y0, y1), (z0, z1) = VIEW3D_RANGE["x"], VIEW3D_RANGE["y"], VIEW3D_RANGE["z"]
    keep = (
        (xyz[:, 0] >= x0) & (xyz[:, 0] <= x1)
        & (xyz[:, 1] >= y0) & (xyz[:, 1] <= y1)
        & (xyz[:, 2] >= z0) & (xyz[:, 2] <= z1)
    )

    u, v, depth, valid = camera.project(xyz[keep])
    order = np.argsort(-depth[valid])  # far first
    paint_pixels(view, u[valid][order], v[valid][order], colors[keep][valid][order], offsets=VIEW3D_POINT_OFFSETS)

    panel[TITLE_H:] = view
    put_title(panel, "2. Radar 3D perspective  x 0-100, y +/-60, z -3..10 m (ego frame)")
    text_box(panel, f"{int(keep.sum()):,} / {len(points):,} in volume", (width - 200, height - 8), scale=0.42)

    for i, line in enumerate(coverage):
        cv2.putText(panel, line, (10, TITLE_H + 20 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_DIM, 1, cv2.LINE_AA)

    return panel


# ------------------------------------------------------------------
# Panel 3 -- RGB-left + radar projection
# ------------------------------------------------------------------

def render_rgb_projection(rgb, points, colors, calibration, width, height):
    panel = np.full((height, width, 3), PANEL_BG, dtype=np.uint8)
    avail_h = height - TITLE_H

    if rgb is None:
        return put_title(panel, "3. RGB Left -- missing"), 0

    scale = min(width / rgb.shape[1], avail_h / rgb.shape[0])
    w, h = int(round(rgb.shape[1] * scale)), int(round(rgb.shape[0] * scale))
    image = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    projected = 0

    if calibration is not None and "rgb_left" in calibration.get("cameras", {}):
        projector = scaled_projector(calibration, "rgb_left", w / rgb.shape[1])
        cv_points = projector.ego_to_cv(points[:, :3])
        uv, valid = projector.project(cv_points)  # drops points behind the camera

        u, v, z, cols = uv[valid, 0], uv[valid, 1], cv_points[valid, 2], colors[valid]
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v, z, cols = u[inside], v[inside], z[inside], cols[inside]
        order = np.argsort(-z)  # far first, near on top

        paint_pixels(image, u[order], v[order], np.zeros_like(cols[order]), offsets=RGB_OUTLINE_OFFSETS)
        paint_pixels(image, u[order], v[order], cols[order], offsets=RGB_POINT_OFFSETS)
        projected = int(z.size)
    else:
        text_box(image, "calibration.json / cameras.rgb_left missing -- no projection", (10, 30), (0, 0, 255), 0.6)

    x0 = (width - w) // 2
    panel[TITLE_H:TITLE_H + h, x0:x0 + w] = image
    put_title(panel, f"3. RGB Left + Radar projection  ({projected:,} / {len(points):,} pts in image)")

    return panel, x0 + w


# ------------------------------------------------------------------
# Frame
# ------------------------------------------------------------------

def stats_lines(stem, points, sensor_ids, mode):
    counts = np.bincount(sensor_ids.astype(np.int64), minlength=len(RADAR_SENSOR_ORDER))
    lines = [
        f"Frame: {stem}",
        "",
        f"Radar points: {len(points):,}",
    ]
    lines += [f"  {SENSOR_LABELS[name] + ':':<13}{counts[i]:>7,}" for i, name in enumerate(RADAR_SENSOR_ORDER)]
    lines += ["", "Velocity:"]

    if len(points):
        velocity = points[:, 3].astype(np.float64)
        lines += [
            f"  min  {velocity.min():+.1f} m/s",
            f"  max  {velocity.max():+.1f} m/s",
            f"  mean {velocity.mean():+.1f} m/s",
        ]
    else:
        lines.append("  - (no points)")

    lines += ["", f"Color: {mode}"]

    return lines


def render_frame(stem, points, sensor_ids, rgb, ctx, args):
    colors = point_colors(args.color_by, points, sensor_ids, args)

    canvas = np.full((CANVAS_H, CANVAS_W, 3), PANEL_BG, dtype=np.uint8)
    half = CANVAS_W // 2

    bev, bev_right = render_bev(points, colors, ctx["specs"], half, TOP_H)
    canvas[:TOP_H, :half] = bev
    canvas[:TOP_H, half:] = render_3d(points, colors, CANVAS_W - half, TOP_H, ctx["coverage"])

    rgb_panel, _ = render_rgb_projection(rgb, points, colors, ctx["calibration"], CANVAS_W, BOTTOM_H)
    canvas[TOP_H:] = rgb_panel
    cv2.line(canvas, (0, TOP_H), (CANVAS_W, TOP_H), (90, 90, 90), 1)
    cv2.line(canvas, (half, 0), (half, TOP_H), (90, 90, 90), 1)

    # Stats + legend / colorbar in the free space right of the BEV.
    sx = bev_right + 16
    font = cv2.FONT_HERSHEY_SIMPLEX
    y = TITLE_H + 30

    for line in stats_lines(stem, points, sensor_ids, args.color_by):
        cv2.putText(canvas, line, (sx, y), font, 0.5, TEXT_WHITE, 1, cv2.LINE_AA)
        y += 20 if line else 10

    draw_color_key(canvas, sx, y + 16, args.color_by, args)

    cv2.putText(canvas, ctx["label"], (sx, TOP_H - 12), font, 0.36, TEXT_DIM, 1, cv2.LINE_AA)

    return canvas


def parse_args():
    parser = argparse.ArgumentParser(description="Unified radar QC video (BEV / 3D / RGB-left projection).")
    parser.add_argument("--route-root", required=True, help="route_x directory (containing geometry/, conditions/)")
    parser.add_argument("--condition", default="day_clear", help="condition whose rgb_left is used (default: day_clear)")
    parser.add_argument("--output", default=None, help="output .mp4 (default: outputs/radar_qa/<Town>_<route>_<color>.mp4)")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--color-by", choices=("sensor", "velocity", "distance"), default="sensor")
    parser.add_argument(
        "--velocity-range", type=float, default=30.0,
        help="velocity colour range is fixed to [-V, +V] m/s, values outside are clipped (display only)",
    )
    parser.add_argument("--max-distance", type=float, default=120.0, help="distance colour range [m]")

    return parser.parse_args()


def main():
    args = parse_args()
    route_root = resolve_route_root(args.route_root)
    geometry = geometry_dir(route_root)
    radar_dir = os.path.join(geometry, "radar")
    sensor_id_dir = os.path.join(geometry, "radar_sensor_id")
    rgb_dir = os.path.join(condition_dir(route_root, args.condition), "rgb_left")

    if not os.path.isdir(sensor_id_dir):
        raise FileNotFoundError(
            f"No {sensor_id_dir} -- this tool only reads the unified radar format (radar/ + radar_sensor_id/)."
        )

    calibration = read_json(os.path.join(geometry, "calibration.json"))

    if calibration is None:
        warn("geometry/calibration.json missing -- coverage falls back to CFG, RGB projection disabled")

    specs = radar_specs(calibration)
    spec_source = "calibration" if all(s["source"] == "calibration" for s in specs) else "cfg"

    town = os.path.basename(os.path.dirname(route_root))
    route_name = os.path.basename(route_root)
    output = args.output or os.path.join(
        PROJECT_ROOT, "outputs", "radar_qa", f"{town}_{route_name}_{args.color_by}.mp4"
    )

    stems = frame_stems(radar_dir, ".npy")[::max(1, args.stride)]

    if not stems:
        raise FileNotFoundError(f"No radar frames under {radar_dir}")

    info(f"route={route_root} condition={args.condition} frames={len(stems)} "
         f"coverage={spec_source} color={args.color_by}")

    os.makedirs(os.path.dirname(os.path.abspath(output)) or ".", exist_ok=True)
    writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"), float(args.fps), (CANVAS_W, CANVAS_H))

    if not writer.isOpened():
        raise RuntimeError(
            f"cv2.VideoWriter could not open {output} with codec 'mp4v' -- "
            "this OpenCV build may lack an MP4 encoder."
        )

    ctx = {
        "calibration": calibration,
        "specs": specs,
        "coverage": coverage_lines(specs),
        "label": f"{town}/{route_name}  {args.condition}  coverage: {spec_source}",
    }
    written = skipped = 0

    try:
        for stem in stems:
            if args.max_frames is not None and written >= args.max_frames:
                break

            sensor_id_path = os.path.join(sensor_id_dir, f"{stem}.npy")

            if not os.path.isfile(sensor_id_path):
                warn(f"{stem}: radar_sensor_id missing -- skip")
                skipped += 1
                continue

            try:
                points, sensor_ids = load_radar_frame(os.path.join(radar_dir, f"{stem}.npy"), sensor_id_path)
            except (ValueError, OSError) as exc:
                warn(f"{stem}: {exc} -- skip")
                skipped += 1
                continue

            rgb_path = os.path.join(rgb_dir, f"{stem}.png")
            rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR) if os.path.isfile(rgb_path) else None

            if rgb is None:
                warn(f"{stem}: rgb_left missing ({rgb_path}) -- RGB panel left empty")

            writer.write(render_frame(stem, points, sensor_ids, rgb, ctx, args))
            written += 1

            if written % 50 == 0:
                info(f"{written} frames written")
    finally:
        writer.release()

    info(f"done: {written} frames written, {skipped} skipped -> {output}")


if __name__ == "__main__":
    main()
