"""
scripts/tests/diag_town12_streaming_warmup.py

Remote-server CARLA 0.9.15 diagnostic for the "low-poly trees in the first
RGB frames of Town12 route_5 (--background-policy detection_far)" report.

Hypothesis under test: the first RGB frame is captured before Large Map tile
streaming / mesh LOD streaming / texture streaming has settled around a
freshly placed hero (production records frame 0 on the 23rd world tick after
the ego is spawned, with no Town12-specific wait).

What one capture run does, per vehicle-count condition (default 0 / 10 / 24):

  1. load_world(Town12) (fresh, --reload-world always) and the same world
     preparation as production (sync 20 Hz, map-embedded static vehicles /
     pedestrians disabled, day_clear weather),
  2. place the hero ego at the production route_5 start transform (same
     blueprint, role_name=hero, same ego_spawn_candidates() order) with
     physics OFF, attach the production left RGB camera + a semantic camera
     at the same transform (same blueprints, same sensor_tick),
  3. place N static vehicles (physics OFF) with the production
     DetectionFarSpawnManager placement rules (40-90 m bands, lane centres,
     lane yaw), N=10 reproducing the production initial_fill band targets,
  4. tick the world, re-applying every recorded transform before each tick
     (ego and vehicles never move), and capture the RGB + semantic image at
     each checkpoint (default 0, 20, 50, 100, 200, 400 ticks),
  5. analyse vegetation (semantic tag 9) and background structures against
     the last checkpoint (reference) and write images / metrics.

Tick definition: checkpoint T = the first image rendered on world tick
max(T, 1) or later, counted from the moment ego + cameras are placed (no
image exists before the first tick, so T=0 is "the very first render").
The production camera keeps sensor_tick=0.1 s (one image per 2 ticks), so
the actual capture tick is recorded (capture_tick) and may be T+1.
Production frame 0 corresponds to about T=22 (camera spawn -> 1 resolve tick
+ 20 warm-up ticks -> record tick); pass --checkpoints 0 20 22 50 100 200 400
to include it explicitly.

Isolation:
  * scripts/collect_dataset.py, src/ and CFG/ are imported read-only, never
    modified; no dataset directory is read or written (the output root must
    be a new directory owned by this tool, see prepare_output_root()).
  * every actor / sensor this tool spawns is destroyed, the weather and the
    world settings it found are restored, even on errors.
  * assumes a DEDICATED CARLA server (it switches the world to synchronous
    mode and reloads the map); the production RPC port (cfg.CARLA.PORT) is
    refused unless --allow-production-port is given.

Usage (remote Ubuntu server, CARLA 0.9.15, dedicated server on RPC 7000):

    python scripts/tests/diag_town12_streaming_warmup.py --port 7000
    python scripts/tests/diag_town12_streaming_warmup.py --mode compare \\
        --output-root outputs/diag_town12_streaming_warmup

Outputs (<output-root>/):
    veh00/, veh10/, veh24/       one directory per vehicle-count condition
        rgb/tick_XXXX.png              original RGB (carla.Image.save_to_disk)
        semantic/tick_XXXX_cityscapes.png  semantic, CARLA CityScapes palette
        semantic/tick_XXXX_labels.png  raw semantic tags (uint8, 0..28)
        masks/tick_XXXX_vegetation.png vegetation mask (0 / 255)
        compare/tick_XXXX.png          RGB | vegetation overlay | |diff| vs reference
        grid_rgb_2x3.png               all checkpoints (RGB)
        grid_vegetation_zoom_2x3.png   densest-vegetation crop, 2x nearest upscale
        analysis/tick_XXXX.npz         rgb + labels arrays (compare mode input)
        metrics.csv, ticks.csv, metadata.json
    vehicle_count_comparison/
        metrics_by_condition.csv, summary.json,
        grid_rgb_by_condition.png, grid_vegetation_zoom_by_condition.png
    metrics.csv                  all conditions
    metadata.json                server / args / conditions
    run.log

GPU memory is NOT sampled continuously by this script; run nvidia-smi in a
second shell (see the report / --help epilog). --nvidia-smi-gpu adds a
one-shot reading per checkpoint when the server GPU is on this machine.

Not named test_*.py on purpose: it needs a live server and must not be
picked up by `python -m unittest discover`.
"""

import argparse
import csv
import datetime
import json
import math
import os
import queue
import shutil
import struct
import subprocess
import sys
import time
import traceback
import zlib
from copy import deepcopy
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
# Same as scripts/collect_dataset.py: src.navigation.route needs
# <CARLA_ROOT>/PythonAPI/carla (agents.*).
sys.path.insert(0, str(Path(os.environ.get("CARLA_ROOT", r"C:\CARLA")) / "PythonAPI" / "carla"))

from CFG.config import cfg  # noqa: E402
from scripts.tests import diag_spawn_blur_ab as ab  # noqa: E402  (reused, unchanged)
from scripts.tests import diag_render_quality as drq  # noqa: E402  (reused, unchanged)

TOOL_NAME = "diag_town12_streaming_warmup"
MARKER_FILE = ".diag_town12_streaming_warmup"
DEFAULT_OUTPUT_ROOT = "outputs/diag_town12_streaming_warmup"
DEFAULT_TOWN = "Town12"
DEFAULT_ROUTE = "5"
DEFAULT_WEATHER = "day_clear"
DEFAULT_CHECKPOINTS = (0, 20, 50, 100, 200, 400)
DEFAULT_VEHICLE_COUNTS = (0, 10, 24)
MAX_CHECKPOINT_TICK = 5000
MAX_VEHICLES = 60
DEFAULT_SENSOR_WAIT_S = 10.0
SENSOR_POLL_S = 0.005
EXTRA_TICKS_AFTER_LAST_CHECKPOINT = 40

# CARLA 0.9.15 semantic tags (same table as src/data/annotation.py SEMANTIC_MAP;
# checked by the offline test).
VEGETATION_LABEL = 9
# building, wall, fence, pole, static, bridge, guard rail
STRUCTURE_LABELS = (3, 4, 5, 6, 20, 26, 28)
# pedestrian, rider, car, truck, bus, train, motorcycle, bicycle
DYNAMIC_LABELS = (12, 13, 14, 15, 16, 17, 18, 19)

DIFF_CHANGED_THRESHOLD = 16.0     # gray levels: a pixel counts as "changed"
DEFAULT_CONVERGED_MAD = 2.0       # vegetation mean |diff| vs reference (gray levels)
DEFAULT_CONVERGED_IOU = 0.98      # vegetation mask IoU vs reference
DIFF_GAIN = 4.0                   # |diff| visualisation gain
ZOOM_WINDOW = (256, 192)          # (w, h) of the vegetation crop, upscaled 2x
ZOOM_STRIDE = 16
VEGETATION_TINT = np.array([255, 0, 255], dtype=np.float64)
VEGETATION_TINT_ALPHA = 0.45

# Placement relaxation for counts the production rules cannot reach in one
# pass (e.g. 24 vehicles in 40-90 m): only same-lane gap and 2D occlusion are
# relaxed, distance band / lane centre / lane yaw / FOV / OBB rules stay.
RELAXED_FAR_RULES = {"MIN_SAME_LANE_GAP_M": 8.0, "MAX_SPAWN_OCCLUSION_RATIO": 1.0}
DIAG_MIN_SPAWN_RETRIES = 40

METRIC_FIELDS = [
    "condition", "vehicle_count_requested", "vehicle_count_placed", "checkpoint_tick",
    "capture_tick", "capture_frame", "rgb_frame", "semantic_frame", "is_reference",
    "sim_s_since_placement", "wall_s_since_placement", "wall_clock_iso", "capture_tick_wall_s",
    "veg_pixels", "veg_fraction", "veg_lapvar", "veg_interior_lapvar", "veg_edge_density",
    "veg_perimeter_ratio", "veg_iou_vs_ref", "veg_mad_vs_ref", "veg_changed_frac_vs_ref",
    "struct_pixels", "struct_lapvar", "struct_interior_lapvar", "struct_edge_density",
    "struct_mad_vs_ref", "struct_changed_frac_vs_ref",
    "full_lapvar", "full_mad_vs_ref", "full_psnr_vs_ref", "dynamic_pixels",
    "tile_stream_distance", "actor_active_distance", "synchronous_mode", "no_rendering_mode",
    "hero_count", "vehicle_actor_count", "sensor_actor_count", "max_pose_error_m",
    "gpu_mem_used_mib", "gpu_util_pct", "rgb_png", "edge_method",
]
TICK_FIELDS = ["tick", "frame", "sim_s_since_placement", "wall_s_since_placement", "tick_wall_s",
               "rgb_arrived", "semantic_arrived", "event"]


class DiagRefused(Exception):
    """The run cannot start safely; nothing in the world was changed."""


# ============================================================
# CLI
# ============================================================

GPU_EPILOG = """\
GPU memory (second shell, same machine as the CARLA server; GPU 6):
  nvidia-smi -i 6 --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu \\
      --format=csv -lms 500 > <output-root>/gpu6_memory.csv
Align its timestamps with metrics.csv wall_clock_iso.
"""


def _nonneg_int(value):
    n = int(value)

    if n < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {n}")

    return n


def parse_checkpoints(values):
    """Sorted unique tick checkpoints; the largest one is the reference."""
    ticks = sorted({int(v) for v in values})

    if len(ticks) < 2:
        raise ValueError("need at least 2 checkpoints (the largest is the reference)")
    if ticks[0] < 0 or ticks[-1] > MAX_CHECKPOINT_TICK:
        raise ValueError(f"checkpoints must be in [0, {MAX_CHECKPOINT_TICK}]")

    return ticks


def parse_vehicle_counts(values):
    counts = []

    for v in values:
        n = int(v)

        if not 0 <= n <= MAX_VEHICLES:
            raise ValueError(f"vehicle counts must be in [0, {MAX_VEHICLES}], got {n}")
        if n not in counts:
            counts.append(n)

    if not counts:
        raise ValueError("need at least one vehicle count")

    return counts


def parse_roi(text):
    parts = [int(p) for p in str(text).split(",")]

    if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0 or parts[0] < 0 or parts[1] < 0:
        raise argparse.ArgumentTypeError("ROI must be x,y,w,h with w,h > 0")

    return tuple(parts)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Town12 route_5 RGB warm-up / Large Map streaming diagnostic (CARLA 0.9.15).",
        epilog=GPU_EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["run", "compare"], default="run",
                        help="run = capture on a live server (then compare); compare = offline report")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--host", default=cfg.CARLA.HOST)
    parser.add_argument("--port", type=int, default=None, help="RPC port of the DEDICATED server (required for run)")
    parser.add_argument("--allow-production-port", action="store_true",
                        help=f"allow --port {cfg.CARLA.PORT} (cfg.CARLA.PORT); never needed for the dedicated server")
    parser.add_argument("--town", default=DEFAULT_TOWN)
    parser.add_argument("--route", default=DEFAULT_ROUTE)
    parser.add_argument("--weather", default=DEFAULT_WEATHER)
    parser.add_argument("--checkpoints", nargs="+", default=list(DEFAULT_CHECKPOINTS),
                        help="world ticks after ego+camera placement; the largest is the reference")
    parser.add_argument("--vehicle-counts", nargs="+", default=list(DEFAULT_VEHICLE_COUNTS),
                        help="one fresh-world condition per count (static detection_far vehicles)")
    parser.add_argument("--seed", type=int, default=None, help="cfg.SPAWN.SEED override for vehicle placement")
    parser.add_argument("--vehicle-spawn-after-ticks", type=_nonneg_int, default=0,
                        help="0 = vehicles placed together with ego/camera (before tick 1); "
                             "1 = after the first tick, like production initial_fill")
    parser.add_argument("--no-relax-placement", action="store_true",
                        help="never relax same-lane gap / occlusion when the count is not reached")
    parser.add_argument("--no-ground-fallback", action="store_true",
                        help="reject a vehicle when ground_projection misses (production behaviour) "
                             "instead of using the lane waypoint z")
    parser.add_argument("--rig", choices=["minimal", "detection"], default="minimal",
                        help="minimal = rgb_left + semantic; detection = production detection sensor profile")
    parser.add_argument("--sensor-tick", choices=["production", "every-tick"], default="production",
                        help="production = cfg.RECORDING.SAMPLE_INTERVAL_SECONDS (minimal rig only for every-tick)")
    parser.add_argument("--hold", choices=["reapply", "physics-off"], default="reapply",
                        help="reapply = ApplyTransform every tick (like weather replay); physics-off only")
    parser.add_argument("--reload-world", choices=["always", "if-different", "never"], default="always",
                        help="always = cold Town12 for every condition (recommended)")
    parser.add_argument("--keep-static-traffic", action="store_true",
                        help="do not disable map-embedded static vehicles/pedestrians (production disables them)")
    parser.add_argument("--allow-existing-actors", action="store_true",
                        help="continue when vehicles/sensors already exist in the world (only with --reload-world never)")
    parser.add_argument("--min-pre-tick-wall-s", type=float, default=0.0,
                        help="pad the wall time between placement and the first tick to at least this "
                             "(equalises the placement RPC time across vehicle counts)")
    parser.add_argument("--load-timeout", type=float, default=float(cfg.MEDIAN.LOAD_WORLD_TIMEOUT_S))
    parser.add_argument("--tick-timeout", type=float, default=float(cfg.MEDIAN.WARMUP_TIMEOUT_S))
    parser.add_argument("--sensor-wait-s", type=float, default=DEFAULT_SENSOR_WAIT_S)
    parser.add_argument("--converged-mad", type=float, default=DEFAULT_CONVERGED_MAD)
    parser.add_argument("--converged-iou", type=float, default=DEFAULT_CONVERGED_IOU)
    parser.add_argument("--zoom-roi", type=parse_roi, default=None,
                        help="x,y,w,h crop for the zoom grids (default: densest vegetation window)")
    parser.add_argument("--grid-scale", type=float, default=0.5, help="RGB grid cell scale (0.1..1)")
    parser.add_argument("--server-args", default=None,
                        help="server launch arguments as used (recorded; checked for -quality-level=Epic)")
    parser.add_argument("--nvidia-smi-gpu", type=int, default=None,
                        help="optional one-shot nvidia-smi reading of this GPU index at every checkpoint")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an output root previously written by THIS tool")

    args = parser.parse_args(argv)

    try:
        args.checkpoints = parse_checkpoints(args.checkpoints)
        args.vehicle_counts = parse_vehicle_counts(args.vehicle_counts)
    except ValueError as exc:
        parser.error(str(exc))

    if not 0.1 <= args.grid_scale <= 1.0:
        parser.error("--grid-scale must be in [0.1, 1]")

    if args.mode == "run":
        if args.port is None:
            parser.error("--port is required for --mode run (dedicated CARLA server)")
        if args.port == cfg.CARLA.PORT and not args.allow_production_port:
            parser.error(f"--port {args.port} is the production port (cfg.CARLA.PORT); use a dedicated "
                         f"server or pass --allow-production-port")
        if args.rig == "detection" and args.sensor_tick != "production":
            parser.error("--sensor-tick every-tick is only supported with --rig minimal")
        if args.vehicle_spawn_after_ticks >= args.checkpoints[-1]:
            parser.error("--vehicle-spawn-after-ticks must be smaller than the reference checkpoint")

    return args


def condition_name(vehicle_count):
    return f"veh{int(vehicle_count):02d}"


def tick_tag(tick):
    return f"tick_{int(tick):04d}"


# ============================================================
# Output protection
# ============================================================

def _looks_like_dataset(path):
    """True when path or one of its parents is (inside) a collect_dataset.py route directory."""
    path = Path(path).resolve()

    for p in [path] + list(path.parents)[:4]:
        if (p / "geometry").is_dir() or (p / "sequence.json").is_file() or (p / "conditions").is_dir():
            return True

    return False


def prepare_output_root(output_root, overwrite):
    """
    New / empty directory, or one previously written by this tool (marker
    file) when overwrite is set. A non-empty directory without the marker is
    never touched, with or without --overwrite.
    """
    root = Path(output_root)

    if _looks_like_dataset(root):
        raise DiagRefused(f"{root} is (inside) a dataset directory; choose a separate output root")

    if root.exists() and any(root.iterdir()):
        if not (root / MARKER_FILE).is_file():
            raise DiagRefused(f"{root} is not empty and was not written by {TOOL_NAME}; refusing to touch it")
        if not overwrite:
            raise DiagRefused(f"{root} already holds a {TOOL_NAME} run; pass --overwrite to replace it")

        shutil.rmtree(root)

    root.mkdir(parents=True, exist_ok=True)
    (root / MARKER_FILE).write_text(f"{TOOL_NAME}\n", encoding="utf-8")

    return root


def prepare_condition_dir(root, name):
    cond = Path(root) / name

    for sub in ("rgb", "semantic", "masks", "compare", "analysis"):
        (cond / sub).mkdir(parents=True, exist_ok=True)

    return cond


# ============================================================
# Image I/O (cv2 when available, else a minimal zlib PNG encoder)
# ============================================================

def _cv2():
    try:
        import cv2
    except ImportError:
        return None

    return cv2


def _png_bytes(arr):
    arr = np.ascontiguousarray(arr, dtype=np.uint8)

    if arr.ndim == 2:
        color_type, channels = 0, 1
    elif arr.ndim == 3 and arr.shape[2] == 3:
        color_type, channels = 2, 3
    else:
        raise ValueError(f"unsupported image shape {arr.shape}")

    h, w = arr.shape[:2]
    rows = arr.reshape(h, w * channels)
    raw = b"".join(b"\x00" + rows[y].tobytes() for y in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def write_png(path, arr):
    """RGB (H,W,3) or gray (H,W) uint8 -> PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2 = _cv2()
    arr = np.asarray(arr, dtype=np.uint8)

    if cv2 is not None:
        out = arr[..., ::-1] if arr.ndim == 3 else arr

        if not cv2.imwrite(str(path), np.ascontiguousarray(out)):
            raise RuntimeError(f"cv2.imwrite failed: {path}")

        return path

    path.write_bytes(_png_bytes(arr))

    return path


def put_label(img, text):
    """Label in the top-left corner (cv2 only; without cv2 the image is returned unchanged)."""
    cv2 = _cv2()

    if cv2 is None:
        return img

    out = np.ascontiguousarray(img.copy())
    scale = max(0.4, img.shape[1] / 900.0)
    thick = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.rectangle(out, (0, 0), (tw + 8, th + base + 8), (0, 0, 0), -1)
    cv2.putText(out, text, (4, th + 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)

    return out


def resize_nearest(img, scale):
    if scale == 1.0:
        return img

    h, w = img.shape[:2]
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    ys = np.minimum((np.arange(nh) / scale).astype(int), h - 1)
    xs = np.minimum((np.arange(nw) / scale).astype(int), w - 1)

    return img[ys][:, xs]


def resize_area(img, scale):
    """Downscale for overview grids (cv2.INTER_AREA when available)."""
    if scale == 1.0:
        return img

    cv2 = _cv2()

    if cv2 is not None:
        h, w = img.shape[:2]
        return cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                          interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_NEAREST)

    return resize_nearest(img, scale)


def make_grid(cells, cols, pad=4, fill=32):
    """Cells (same shape, RGB uint8) -> one image, row-major, `cols` columns."""
    if not cells:
        raise ValueError("no cells")

    h, w = cells[0].shape[:2]
    rows = int(math.ceil(len(cells) / float(cols)))
    out = np.full((rows * h + (rows + 1) * pad, cols * w + (cols + 1) * pad, 3), fill, dtype=np.uint8)

    for i, cell in enumerate(cells):
        if cell.shape[:2] != (h, w):
            raise ValueError("grid cells must share one shape")

        r, c = divmod(i, cols)
        y, x = pad + r * (h + pad), pad + c * (w + pad)
        out[y:y + h, x:x + w] = cell

    return out


def grid_columns(n):
    """2x3 for the default 6 checkpoints; 3 columns otherwise (min(n, 3))."""
    return min(3, n)


# ============================================================
# Metrics (no CARLA needed)
# ============================================================

def labels_from_bgra(bgra):
    """CARLA semantic raw image (BGRA, tag in R) -> uint8 tag array."""
    return np.array(bgra[..., 2], dtype=np.uint8, copy=True)


def erode(mask, iterations=1):
    """4-neighbour binary erosion (image border counts as outside)."""
    m = np.asarray(mask, dtype=bool)

    for _ in range(iterations):
        p = np.pad(m, 1, constant_values=False)
        m = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]

    return m


def laplacian_map(gray):
    """4-neighbour Laplacian, same stencil as diag_spawn_blur_ab.laplacian_variance, zero on the border."""
    g = np.asarray(gray, dtype=np.float64)
    lap = np.zeros_like(g)

    if g.shape[0] >= 3 and g.shape[1] >= 3:
        lap[1:-1, 1:-1] = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]

    return lap


def edge_map(gray):
    """(edges, method): Canny 50/150 of diag_render_quality when cv2 exists, else a Sobel fallback."""
    if _cv2() is not None:
        return drq.edge_map(gray), "canny_50_150"

    g = np.asarray(gray, dtype=np.float64)
    p = np.pad(g, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])

    return np.hypot(gx, gy) > 150.0, "sobel_150"


def _masked_var(values, mask):
    m = np.asarray(mask, dtype=bool)
    # Laplacian is undefined on the 1-px border.
    m = m.copy()
    m[0, :] = m[-1, :] = False
    m[:, 0] = m[:, -1] = False

    return float(values[m].var()) if m.sum() >= 2 else None


def _masked_mean(values, mask):
    m = np.asarray(mask, dtype=bool)

    return float(values[m].mean()) if m.any() else None


def perimeter_ratio(mask):
    """Boundary pixels / mask pixels: smoother (low-poly) silhouettes give lower values."""
    m = np.asarray(mask, dtype=bool)
    area = int(m.sum())

    if area == 0:
        return None

    return float((m & ~erode(m, 1)).sum()) / area


def mask_iou(a, b, valid=None):
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)

    if valid is not None:
        a, b = a & valid, b & valid

    union = int((a | b).sum())

    return float((a & b).sum()) / union if union else None


def _round(value, digits=5):
    return None if value is None else round(float(value), digits)


def frame_metrics(rgb, labels, ref_rgb, ref_labels):
    """
    Vegetation / structure / full-image metrics of one checkpoint image, and
    its difference to the reference checkpoint. Reference regions are taken
    from the reference semantic mask, minus dynamic pixels (vehicles,
    pedestrians) of either frame, so spawned vehicles never count as
    vegetation change.
    """
    gray = ab.to_gray(rgb)
    ref_gray = ab.to_gray(ref_rgb)
    lap = laplacian_map(gray)
    edges, edge_method = edge_map(gray)
    diff = np.abs(gray - ref_gray)

    veg = labels == VEGETATION_LABEL
    struct_ = np.isin(labels, STRUCTURE_LABELS)
    dyn = np.isin(labels, DYNAMIC_LABELS) | np.isin(ref_labels, DYNAMIC_LABELS)
    ref_veg = (ref_labels == VEGETATION_LABEL) & ~dyn
    ref_struct = np.isin(ref_labels, STRUCTURE_LABELS) & ~dyn
    static_px = ~dyn

    mse = float(((np.asarray(rgb, np.float64) - np.asarray(ref_rgb, np.float64)) ** 2)[static_px].mean()) \
        if static_px.any() else 0.0

    return {
        "veg_pixels": int(veg.sum()),
        "veg_fraction": _round(veg.mean(), 6),
        "veg_lapvar": _round(_masked_var(lap, veg), 3),
        "veg_interior_lapvar": _round(_masked_var(lap, erode(veg, 2)), 3),
        "veg_edge_density": _round(_masked_mean(edges, veg), 5),
        "veg_perimeter_ratio": _round(perimeter_ratio(veg), 5),
        "veg_iou_vs_ref": _round(mask_iou(veg, ref_labels == VEGETATION_LABEL, static_px), 5),
        "veg_mad_vs_ref": _round(_masked_mean(diff, ref_veg), 4),
        "veg_changed_frac_vs_ref": _round(_masked_mean(diff > DIFF_CHANGED_THRESHOLD, ref_veg), 5),
        "struct_pixels": int(struct_.sum()),
        "struct_lapvar": _round(_masked_var(lap, struct_), 3),
        "struct_interior_lapvar": _round(_masked_var(lap, erode(struct_, 2)), 3),
        "struct_edge_density": _round(_masked_mean(edges, struct_), 5),
        "struct_mad_vs_ref": _round(_masked_mean(diff, ref_struct), 4),
        "struct_changed_frac_vs_ref": _round(_masked_mean(diff > DIFF_CHANGED_THRESHOLD, ref_struct), 5),
        "full_lapvar": _round(ab.laplacian_variance(gray), 3),
        "full_mad_vs_ref": _round(_masked_mean(diff, static_px), 4),
        "full_psnr_vs_ref": None if mse <= 0.0 else _round(10.0 * math.log10(255.0 ** 2 / mse), 3),
        "dynamic_pixels": int(np.isin(labels, DYNAMIC_LABELS).sum()),
        "edge_method": edge_method,
    }


def densest_window(mask, window=ZOOM_WINDOW, stride=ZOOM_STRIDE):
    """(x, y, w, h) of the window holding most mask pixels (integral image); top-left on ties."""
    m = np.asarray(mask, dtype=np.int64)
    h, w = m.shape
    ww, wh = min(window[0], w), min(window[1], h)
    ii = np.zeros((h + 1, w + 1), dtype=np.int64)
    ii[1:, 1:] = m.cumsum(0).cumsum(1)
    best, best_xy = -1, (0, 0)

    for y in range(0, h - wh + 1, stride):
        for x in range(0, w - ww + 1, stride):
            s = ii[y + wh, x + ww] - ii[y, x + ww] - ii[y + wh, x] + ii[y, x]

            if s > best:
                best, best_xy = s, (x, y)

    return (best_xy[0], best_xy[1], ww, wh)


def clamp_roi(roi, width, height):
    x, y, w, h = roi
    x, y = min(max(0, x), width - 1), min(max(0, y), height - 1)

    return (x, y, max(1, min(w, width - x)), max(1, min(h, height - y)))


def crop(img, roi):
    x, y, w, h = roi

    return img[y:y + h, x:x + w]


def vegetation_overlay(rgb, labels):
    """Copy of rgb with vegetation tinted (the original array is not modified)."""
    out = np.asarray(rgb, dtype=np.float64).copy()
    veg = labels == VEGETATION_LABEL
    out[veg] = out[veg] * (1.0 - VEGETATION_TINT_ALPHA) + VEGETATION_TINT * VEGETATION_TINT_ALPHA

    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def diff_heatmap(rgb, ref_rgb, gain=DIFF_GAIN):
    """|gray diff| x gain as a black-red-yellow-white ramp."""
    d = np.clip(np.abs(ab.to_gray(rgb) - ab.to_gray(ref_rgb)) * gain / 255.0, 0.0, 1.0)
    out = np.stack([np.clip(d * 3.0, 0, 1), np.clip(d * 3.0 - 1.0, 0, 1), np.clip(d * 3.0 - 2.0, 0, 1)], axis=-1)

    return np.rint(out * 255.0).astype(np.uint8)


def comparison_panel(rgb, labels, ref_rgb, label_text):
    cells = [
        put_label(np.asarray(rgb, np.uint8), f"{label_text} RGB"),
        put_label(vegetation_overlay(rgb, labels), "vegetation (semantic tag 9)"),
        put_label(diff_heatmap(rgb, ref_rgb), f"|diff| vs reference x{DIFF_GAIN:g}"),
    ]

    return make_grid(cells, cols=3)


def convergence_tick(rows, mad_threshold, iou_threshold):
    """
    First checkpoint from which every later checkpoint (reference included)
    has veg_mad_vs_ref <= mad_threshold and veg_iou_vs_ref >= iou_threshold.
    Returns (tick, converged_before_reference).
    """
    ordered = sorted(rows, key=lambda r: int(r["checkpoint_tick"]))

    def ok(row):
        mad, iou = row.get("veg_mad_vs_ref"), row.get("veg_iou_vs_ref")

        if mad in (None, "") or iou in (None, ""):
            return False

        return float(mad) <= mad_threshold and float(iou) >= iou_threshold

    tick = int(ordered[-1]["checkpoint_tick"])

    for row in reversed(ordered[:-1]):
        if not ok(row):
            break

        tick = int(row["checkpoint_tick"])

    return tick, tick < int(ordered[-1]["checkpoint_tick"])


# ============================================================
# Vehicle placement helpers (no CARLA needed)
# ============================================================

def band_targets_for(count, bands):
    """
    Production DISTANCE_BANDS ((lo, hi, target), ...) rescaled to `count`
    vehicles by largest remainder (ties -> farther band). count == the
    production total reproduces the production targets exactly.
    """
    bands = [(float(lo), float(hi), int(t)) for lo, hi, t in bands]
    total = sum(t for _lo, _hi, t in bands)

    if total <= 0:
        raise ValueError("production DISTANCE_BANDS have no target")

    raw = [count * t / float(total) for _lo, _hi, t in bands]
    out = [int(math.floor(r)) for r in raw]
    order = sorted(range(len(bands)), key=lambda i: (-(raw[i] - out[i]), -i))

    for i in order[: count - sum(out)]:
        out[i] += 1

    return tuple((lo, hi, k) for (lo, hi, _t), k in zip(bands, out))


def diag_far_cfg(base_cfg, count, seed=None, min_retries=DIAG_MIN_SPAWN_RETRIES):
    """Deep copy of cfg for the diagnostic placer; base_cfg itself is never modified."""
    local = deepcopy(base_cfg)

    if seed is not None:
        local.SPAWN.SEED = int(seed)

    targets = band_targets_for(count, base_cfg.DETECTION_FAR.DISTANCE_BANDS)
    local.DETECTION_FAR.DISTANCE_BANDS = targets
    local.DETECTION_FAR.MAX_MANAGED_PER_BAND = max(int(base_cfg.DETECTION_FAR.MAX_MANAGED_PER_BAND),
                                                   max(t for _lo, _hi, t in targets))
    overrides = local.DETECTION_FAR.DETECTION_OVERRIDES
    overrides.MAX_MANAGED_OBJECTS = max(int(overrides.MAX_MANAGED_OBJECTS), int(count))
    overrides.MAX_SPAWN_RETRIES = max(int(overrides.MAX_SPAWN_RETRIES), int(min_retries))

    return local


def remaining_band_queue(bands, managed_per_band, count_left):
    """Round-robin (farthest band first) over bands still below target, at most count_left slots."""
    remaining = {i: max(0, int(b["target"]) - int(managed_per_band.get(i, 0))) for i, b in enumerate(bands)}
    queue_ = []

    while len(queue_) < count_left and any(v > 0 for v in remaining.values()):
        for i in sorted(remaining, reverse=True):
            if remaining[i] > 0 and len(queue_) < count_left:
                queue_.append((i, bands[i]["min"], bands[i]["max"]))
                remaining[i] -= 1

    return queue_


class FixedPoseEgo:
    """
    Ego handle for the placer: the pose is the fixed placement transform and
    the ego is at rest, independent of whether a tick has refreshed the
    client-side actor snapshot yet. Everything else is the real actor.
    """

    def __init__(self, actor, transform, zero_vector):
        self._actor = actor
        self._transform = transform
        self._zero = zero_vector

    def get_transform(self):
        return self._transform

    def get_location(self):
        return self._transform.location

    def get_velocity(self):
        return self._zero

    def get_angular_velocity(self):
        return self._zero

    def __getattr__(self, name):
        return getattr(self._actor, name)


# ============================================================
# Tick / capture loop (CARLA objects duck-typed)
# ============================================================

def _drain(sensor_queue, key, buffers, min_frame, current_frame):
    arrived = False

    while True:
        try:
            item = sensor_queue.get_nowait()
        except queue.Empty:
            return arrived

        if item.frame > current_frame:
            raise RuntimeError(f"{key} sensor frame {item.frame} ahead of world frame {current_frame}")

        if item.frame >= min_frame:
            buffers.setdefault(item.frame, {})[key] = item
            arrived = arrived or item.frame == current_frame


def _drop_all(sensor_queue):
    while True:
        try:
            sensor_queue.get_nowait()
        except queue.Empty:
            return


def run_tick_schedule(world, rgb_queue, semantic_queue, checkpoints, base_frame, *,
                      other_queues=(), period_ticks=1, sensor_wait_s=DEFAULT_SENSOR_WAIT_S,
                      poll_s=SENSOR_POLL_S, before_tick=None, on_capture=None,
                      clock=time.perf_counter, extra_ticks=EXTRA_TICKS_AFTER_LAST_CHECKPOINT):
    """
    Tick until every checkpoint T has an RGB + semantic pair from the same
    frame >= base_frame + max(T, 1). before_tick(next_tick) runs before each
    world.tick() (transform hold, delayed vehicle placement); it may return an
    event string for ticks.csv. on_capture(T, frame, {"rgb", "semantic"},
    tick_info) is called once per checkpoint. Returns the per-tick rows.

    Waiting is long (sensor_wait_s) only on ticks where a sensor image is due
    (a pending checkpoint and >= period_ticks since the last image), so the
    production sensor_tick (one image per 2 ticks) never stalls the loop.
    """
    pending = sorted({int(t) for t in checkpoints})
    buffers = {}
    tick_rows = []
    last_emit_tick = None
    t_start = clock()
    base_sim = world.get_snapshot().timestamp.elapsed_seconds
    tick_limit = pending[-1] + int(extra_ticks)
    n = 0

    while pending:
        if n >= tick_limit:
            raise RuntimeError(f"checkpoints {pending} not captured within {tick_limit} ticks")

        event = before_tick(n + 1) if before_tick is not None else None
        t0 = clock()
        frame = world.tick()
        tick_wall = clock() - t0
        n = frame - base_frame
        snapshot = world.get_snapshot()
        min_target = base_frame + max(pending[0], 1)
        due = any(base_frame + max(t, 1) <= frame for t in pending)
        wait = sensor_wait_s if due and (last_emit_tick is None or n - last_emit_tick >= period_ticks) else 0.0
        deadline = time.monotonic() + wait
        got_rgb = got_sem = False

        while True:
            got_rgb = _drain(rgb_queue, "rgb", buffers, min_target, frame) or got_rgb
            got_sem = _drain(semantic_queue, "semantic", buffers, min_target, frame) or got_sem

            if got_rgb and got_sem:
                break
            if time.monotonic() >= deadline:
                break

            time.sleep(poll_s)

        for q in other_queues:
            _drop_all(q)

        if got_rgb or got_sem:
            last_emit_tick = n

        info = {
            "tick": n, "frame": frame,
            "sim_s_since_placement": round(snapshot.timestamp.elapsed_seconds - base_sim, 6),
            "wall_s_since_placement": round(clock() - t_start, 6),
            "tick_wall_s": round(tick_wall, 6),
            "rgb_arrived": int(got_rgb), "semantic_arrived": int(got_sem),
            "event": event or "",
        }
        tick_rows.append(info)

        for t in list(pending):
            target = base_frame + max(t, 1)
            ready = sorted(f for f, b in buffers.items() if f >= target and "rgb" in b and "semantic" in b)

            if ready:
                if on_capture is not None:
                    on_capture(t, ready[0], buffers[ready[0]], info)

                pending.remove(t)

        if pending:
            keep_from = base_frame + max(pending[0], 1)
            buffers = {f: b for f, b in buffers.items() if f >= keep_from}

    return tick_rows


# ============================================================
# Live CARLA helpers
# ============================================================

def _settings_dict(s):
    out = drq._settings_dict(s)

    for key in ("tile_stream_distance", "actor_active_distance", "spectator_as_ego"):
        if hasattr(s, key):
            out[key] = getattr(s, key)

    return out


def actor_census(world):
    vehicles = heroes = sensors = 0

    for actor in world.get_actors():
        type_id = actor.type_id

        if type_id.startswith("vehicle."):
            vehicles += 1
            heroes += int(actor.attributes.get("role_name") == "hero")
        elif type_id.startswith("sensor."):
            sensors += 1

    return {"hero_count": heroes, "vehicle_actor_count": vehicles, "sensor_actor_count": sensors}


def query_gpu(gpu_index, timeout_s=5.0):
    """One nvidia-smi reading of this machine's GPU; empty dict when unavailable."""
    if gpu_index is None:
        return {}

    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", str(gpu_index), "--query-gpu=memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout_s, check=True,
        ).stdout.strip().splitlines()[0]
        used, util = (p.strip() for p in out.split(","))

        return {"gpu_mem_used_mib": float(used), "gpu_util_pct": float(util)}
    except Exception:
        return {}


def _pose_error(actor, transform):
    loc, ref = actor.get_transform().location, transform.location

    return math.sqrt((loc.x - ref.x) ** 2 + (loc.y - ref.y) ** 2 + (loc.z - ref.z) ** 2)


def spawn_route_start_ego(world, dense_route, carla_mod, blueprint_id, z_offsets, max_forward):
    """
    Production ego (scripts/collect_dataset.py spawn_ego_at_route_start()):
    same blueprint, role_name=hero, same select_route_start() /
    ego_spawn_candidates() order -- but also returns the transform used,
    which the diagnostic holds fixed.
    """
    from src.navigation.debug_start import ego_spawn_candidates, select_route_start
    from src.simulation.median_streaming import is_rpc_timeout

    blueprint = world.get_blueprint_library().find(blueprint_id)

    if blueprint.has_attribute("role_name"):
        blueprint.set_attribute("role_name", "hero")

    _wp, start_index = select_route_start(dense_route, None)
    failures = []

    for index, forward_m, z_offset in ego_spawn_candidates(dense_route, start_index, z_offsets, max_forward):
        waypoint = dense_route[index][0]
        transform = carla_mod.Transform(waypoint.transform.location, waypoint.transform.rotation)
        transform.location.z += z_offset

        try:
            ego = world.spawn_actor(blueprint, transform)
        except RuntimeError as exc:
            if is_rpc_timeout(exc):
                raise
            failures.append(f"idx={index} fwd={forward_m:.1f}m z+{z_offset:.1f}: {exc}")
            continue

        return ego, transform, {"route_index": index, "forward_m": forward_m, "z_offset_m": z_offset,
                                "rejected_candidates": failures}

    raise RuntimeError(f"ego spawn failed at route start: {failures}")


class SensorSet:
    """rgb_left + semantic queues (+ any other production-profile sensors, drained every tick)."""

    def __init__(self):
        self.actors = {}
        self.queues = {}
        self.rig = None

    @property
    def rgb_queue(self):
        return self.queues["rgb_left"]

    @property
    def semantic_queue(self):
        return self.queues["semantic"]

    def other_queues(self):
        return [q for name, q in self.queues.items() if name not in ("rgb_left", "semantic")]

    def all_actors(self):
        return list(self.actors.values())

    def destroy(self):
        from src.sensors.utils import destroy_sensors

        if self.rig is not None:
            self.rig.destroy()
        else:
            destroy_sensors(list(self.actors.values()))

        self.actors.clear()
        self.queues.clear()


def spawn_sensors(world, ego, args):
    """Production camera blueprints / transforms (src/sensors/camera.py, SensorRig)."""
    from src.sensors.camera import create_camera_rig_transforms, create_rgb_blueprint, create_semantic_blueprint
    from src.sensors.sensor_rig import SensorRig
    from src.sensors.utils import spawn_sensor

    sensors = SensorSet()

    if args.rig == "detection":
        rig = SensorRig(world, ego, cfg)
        sensors.rig = rig

        try:
            rig.spawn(profile="detection")
        except Exception:
            rig.destroy()   # sensors attached before the failure
            raise

        sensors.actors = dict(rig.sensors)
        sensors.queues = dict(rig.queues)

        return sensors

    transforms = create_camera_rig_transforms(cfg)
    blueprints = {"rgb_left": create_rgb_blueprint(world, cfg), "semantic": create_semantic_blueprint(world, cfg)}

    for name, blueprint in blueprints.items():
        if args.sensor_tick == "every-tick":
            blueprint.set_attribute("sensor_tick", "0.0")

        try:
            actor = spawn_sensor(world, ego, blueprint, transforms[name])
        except Exception:
            sensors.destroy()
            raise

        sensor_queue = queue.Queue()
        actor.listen(sensor_queue.put)
        sensors.actors[name] = actor
        sensors.queues[name] = sensor_queue

    return sensors


def make_placer_class(base_cls):
    """
    DetectionFarSpawnManager subclass (the production file is not touched):
    counts ground_projection misses and, unless disabled, falls back to the
    lane waypoint z so placement does not depend on whether the Large Map
    collision tile is already loaded.
    """

    class DiagFarPlacer(base_cls):
        ground_fallback_enabled = True

        def _ground_z(self, x, y, z, category):
            self.ground_probe_calls = getattr(self, "ground_probe_calls", 0) + 1
            hit = super()._ground_z(x, y, z, category)

            if hit is not None:
                return hit

            self.ground_probe_misses = getattr(self, "ground_probe_misses", 0) + 1

            if not self.ground_fallback_enabled:
                return None

            self.ground_fallbacks = getattr(self, "ground_fallbacks", 0) + 1

            return float(z)

    return DiagFarPlacer


def place_vehicles(placer, count, relax, log=print):
    """Production initial_fill (bands rescaled to `count`), then an optional relaxed pass."""
    from collections import Counter

    first = placer.initial_fill(0)
    passes = [{"pass": "production_rules", "spawned": int(first)}]

    if relax and len(placer.managed_actors) < count:
        for key, value in RELAXED_FAR_RULES.items():
            placer.far[key] = value

        context = placer._make_context(0)
        per_band = Counter()

        for managed in placer.managed_actors:
            for i, band in enumerate(placer.bands):
                if band["name"] == managed["spawn_band"]:
                    per_band[i] += 1

        work = remaining_band_queue(placer.bands, per_band, count - len(placer.managed_actors))
        spawned_by_band, _failures, _rej_by_band, rejected = placer._run_requests(0, context, work)
        n2 = int(sum(spawned_by_band.values()))
        passes.append({"pass": "relaxed_rules", "rules": dict(RELAXED_FAR_RULES), "spawned": n2,
                       "rejected": dict(rejected)})
        log(f"[diag] relaxed placement pass: +{n2} (rules {RELAXED_FAR_RULES})")

    for i, managed in enumerate(placer.managed_actors):
        managed["diag_pass"] = "production_rules" if i < first else "relaxed_rules"

    return passes


# ============================================================
# Capture run
# ============================================================

def run_capture(args):
    try:
        root = prepare_output_root(args.output_root, args.overwrite)
    except DiagRefused as exc:
        print(f"[diag] REFUSED: {exc}")
        return 2

    log_file = open(root / "run.log", "w", encoding="utf-8")
    stdout, stderr = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = drq.Tee(stdout, log_file), drq.Tee(stderr, log_file)

    try:
        print(f"[diag] {time.strftime('%Y-%m-%d %H:%M:%S')} argv: {' '.join(sys.argv)}")
        return _run_capture(args, root)
    except DiagRefused as exc:
        print(f"[diag] REFUSED: {exc}")
        (root / "REFUSED.txt").write_text(str(exc) + "\n", encoding="utf-8")
        return 2
    finally:
        sys.stdout, sys.stderr = stdout, stderr
        log_file.close()


def _server_info(args):
    local = args.host in ("localhost", "127.0.0.1", "::1")
    argv = drq.detect_server_cmdline(args.port) if local else None
    text = " ".join(argv) if argv else (args.server_args or "")
    epic = None if not text else ("-quality-level=Epic" in text)

    if argv is None and not args.server_args:
        print("[diag] WARNING: server launch arguments unknown (pass --server-args); Epic quality unverified")
    elif not epic:
        print("[diag] WARNING: server command line lacks -quality-level=Epic")

    return {"detected_argv": argv, "declared_args": args.server_args, "quality_level_epic": epic,
            "source": "proc" if argv else ("declared" if args.server_args else "unknown")}


def _run_capture(args, root):
    import carla
    from scripts.collect_dataset import (
        EGO_BLUEPRINT, EGO_SPAWN_MAX_FORWARD_M, EGO_SPAWN_Z_OFFSETS_M,
        prepare_route, resolve_carla_map_name, route_xml_path,
    )

    server = _server_info(args)
    client = carla.Client(args.host, args.port)
    client.set_timeout(args.tick_timeout)
    world = client.get_world()
    original_settings = world.get_settings()
    original_map = world.get_map().name
    xml_path = route_xml_path(args.town)
    carla_map_name = resolve_carla_map_name(xml_path)
    production = {
        "ego_blueprint": EGO_BLUEPRINT, "ego_spawn_z_offsets_m": list(EGO_SPAWN_Z_OFFSETS_M),
        "ego_spawn_max_forward_m": EGO_SPAWN_MAX_FORWARD_M,
        "pre_record_warmup_ticks": int(cfg.SPAWN.PRE_RECORD_WARMUP_TICKS),
        "fixed_delta_seconds": float(cfg.SIMULATION.FIXED_DELTA_SECONDS),
        "rgb_sensor_tick_s": float(cfg.RECORDING.SAMPLE_INTERVAL_SECONDS),
        "detection_far_bands": [list(b) for b in cfg.DETECTION_FAR.DISTANCE_BANDS],
        "production_frame0_ticks_after_camera_spawn": 1 + int(cfg.SPAWN.PRE_RECORD_WARMUP_TICKS) + 1,
    }
    root_meta = {
        "tool": TOOL_NAME, "argv": sys.argv, "args": {k: v for k, v in vars(args).items()},
        "started": datetime.datetime.now().isoformat(timespec="milliseconds"),
        "server": server, "original_map": original_map, "original_settings": _settings_dict(original_settings),
        "carla_map": carla_map_name, "route_xml": str(xml_path), "production_reference": production,
        "tick_definition": "checkpoint T = first RGB+semantic pair rendered on world tick >= max(T,1) "
                           "after ego+camera placement",
        "conditions": [],
    }
    all_rows = []
    status = 0

    try:
        for count in args.vehicle_counts:
            world = _ensure_world(client, world, carla_map_name, args)
            result = run_condition(client, world, carla, args, count, root, xml_path,
                                   prepare_route, EGO_BLUEPRINT, EGO_SPAWN_Z_OFFSETS_M, EGO_SPAWN_MAX_FORWARD_M,
                                   original_settings)
            root_meta["conditions"].append(result["summary"])
            all_rows.extend(result["rows"])
    except DiagRefused:
        raise
    except Exception as exc:
        status = 1
        root_meta["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        try:
            world.apply_settings(original_settings)
        except Exception as exc:
            print(f"[diag] WARNING: could not restore world settings: {exc}")

        root_meta["finished"] = datetime.datetime.now().isoformat(timespec="milliseconds")
        root_meta["map_left_loaded"] = carla_map_name if args.reload_world != "never" else original_map
        _write_csv(root / "metrics.csv", METRIC_FIELDS, all_rows)
        _write_json(root / "metadata.json", root_meta)

    if all_rows:
        run_compare(root, mad_threshold=args.converged_mad, iou_threshold=args.converged_iou,
                    zoom_roi=args.zoom_roi)

    return status


def _ensure_world(client, world, carla_map_name, args):
    current = Path(world.get_map().name).name

    if args.reload_world == "always" or (args.reload_world == "if-different" and current != carla_map_name):
        print(f"[diag] load_world({carla_map_name}) (timeout {args.load_timeout:.0f} s)")
        client.set_timeout(args.load_timeout)
        t0 = time.perf_counter()
        world = client.load_world(carla_map_name)
        client.set_timeout(args.tick_timeout)
        print(f"[diag] load_world done in {time.perf_counter() - t0:.1f} s")
    elif current != carla_map_name:
        raise DiagRefused(f"world is {current}, not {carla_map_name}, and --reload-world never")

    return world


def run_condition(client, world, carla_mod, args, count, root, xml_path, prepare_route,
                  ego_blueprint, z_offsets, max_forward, original_settings):
    name = condition_name(count)
    cond_dir = prepare_condition_dir(root, name)
    meta = {"tool": TOOL_NAME, "condition": name, "vehicle_count_requested": int(count)}
    print(f"\n[diag] ===== condition {name}: {count} vehicles =====")

    census_before = actor_census(world)
    meta["actors_before_placement"] = census_before

    if (census_before["vehicle_actor_count"] or census_before["sensor_actor_count"]) and not args.allow_existing_actors:
        raise DiagRefused(f"world already holds actors {census_before} (stale hero / sensors would add streaming "
                          f"sources); use --reload-world always or --allow-existing-actors")

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = cfg.SIMULATION.FIXED_DELTA_SECONDS
    settings.no_rendering_mode = False
    world.apply_settings(settings)
    meta["settings_applied"] = _settings_dict(world.get_settings())
    pre_weather = world.get_weather()

    ego = None
    sensors = None
    placer = None
    vehicle_ids = []
    rows = []

    try:
        if not args.keep_static_traffic:
            from src.simulation.environment import disable_static_traffic_objects
            meta["static_traffic_disabled"] = disable_static_traffic_objects(world)

        _town, _cps, dense_route = prepare_route(world, xml_path, args.route)
        from src.simulation.weather import apply_weather
        apply_weather(world, args.weather)
        meta["weather"] = drq._weather_dict(world.get_weather())

        # Placer (candidate index over the whole route) is built BEFORE the
        # hero exists, so its client-side cost never sits between placement
        # and the first tick.
        if count > 0:
            from src.simulation.detection_far_spawn import DetectionFarSpawnManager
            placer_cls = make_placer_class(DetectionFarSpawnManager)
            placer_cls.ground_fallback_enabled = not args.no_ground_fallback
            local_cfg = diag_far_cfg(cfg, count, seed=args.seed)
            ego_handle = FixedPoseEgo(None, None, carla_mod.Vector3D(0.0, 0.0, 0.0))
            placer = placer_cls(world, client, ego_handle, dense_route, local_cfg, output_root=None,
                                route_key=f"{args.town}/{args.route}", vehicle_hazard_checker=None)
            meta["placement_cfg"] = {
                "seed": int(local_cfg.SPAWN.SEED),
                "bands": [list(b) for b in local_cfg.DETECTION_FAR.DISTANCE_BANDS],
                "max_managed_per_band": int(local_cfg.DETECTION_FAR.MAX_MANAGED_PER_BAND),
                "ground_fallback": not args.no_ground_fallback,
                "relax_allowed": not args.no_relax_placement,
            }

        # ---------------- placement (tick origin) ----------------
        t_place = time.perf_counter()
        ego, ego_tf, ego_info = spawn_route_start_ego(world, dense_route, carla_mod, ego_blueprint,
                                                      z_offsets, max_forward)
        client.apply_batch_sync([carla_mod.command.SetSimulatePhysics(ego.id, False),
                                 carla_mod.command.ApplyTransform(ego.id, ego_tf)], False)
        sensors = spawn_sensors(world, ego, args)
        base_frame = world.get_snapshot().frame
        meta["ego"] = {"actor_id": ego.id, "blueprint": ego_blueprint,
                       "role_name": ego.attributes.get("role_name"), "transform": ab.transform_dict(ego_tf),
                       **ego_info}
        meta["sensors"] = {n: {"type_id": a.type_id, "attributes": dict(a.attributes)}
                           for n, a in sensors.actors.items()}
        meta["base_frame"] = int(base_frame)
        spectator = world.get_spectator().get_transform()
        meta["spectator_at_placement"] = ab.transform_dict(spectator)
        vehicles = []
        placement_done = [count == 0]

        def do_place(tick_label):
            placement_done[0] = True
            t0 = time.perf_counter()
            placer.ego._actor = ego
            placer.ego._transform = ego_tf
            passes = place_vehicles(placer, count, relax=not args.no_relax_placement)

            for m in placer.managed_actors:
                vehicles.append((m["actor"], m["transform"]))
                vehicle_ids.append(m["actor_id"])

            meta["placement"] = {
                "at": tick_label, "wall_s": round(time.perf_counter() - t0, 4), "passes": passes,
                "placed": len(vehicles),
                "ground_probe_calls": getattr(placer, "ground_probe_calls", 0),
                "ground_probe_misses": getattr(placer, "ground_probe_misses", 0),
                "ground_fallbacks": getattr(placer, "ground_fallbacks", 0),
                "rejected": {k: int(v) for k, v in placer.rejected_spawn_counts.items()},
                "vehicles": [{
                    "actor_id": int(m["actor_id"]), "blueprint_id": m["blueprint_id"], "color": m.get("color"),
                    "subtype": m.get("subtype"), "band": m.get("spawn_band"), "distance_m": m.get("spawn_distance_m"),
                    "direction": m.get("direction"), "pass": m.get("diag_pass"),
                    "transform": ab.transform_dict(m["transform"]),
                } for m in placer.managed_actors],
            }
            print(f"[diag] placed {len(vehicles)}/{count} vehicles ({meta['placement']['wall_s']} s, "
                  f"ground misses {meta['placement']['ground_probe_misses']}, "
                  f"fallbacks {meta['placement']['ground_fallbacks']})")

            if len(vehicles) < count:
                print(f"[diag] WARNING: only {len(vehicles)} of {count} vehicles could be placed")

            return f"vehicles_placed={len(vehicles)}"

        if count > 0 and args.vehicle_spawn_after_ticks == 0:
            do_place("before_tick_1")

        pre_tick_wall = time.perf_counter() - t_place

        if pre_tick_wall < args.min_pre_tick_wall_s:
            time.sleep(args.min_pre_tick_wall_s - pre_tick_wall)

        meta["placement_to_first_tick_wall_s"] = round(time.perf_counter() - t_place, 4)

        def before_tick(next_tick):
            event = None

            if not placement_done[0] and next_tick == args.vehicle_spawn_after_ticks + 1:
                event = do_place(f"after_tick_{args.vehicle_spawn_after_ticks}")

            if args.hold == "reapply":
                commands = [carla_mod.command.ApplyTransform(ego.id, ego_tf)]
                commands += [carla_mod.command.ApplyTransform(a.id, tf) for a, tf in vehicles]
                client.apply_batch_sync(commands, False)

            return event

        captures = {}

        def on_capture(t, frame, pair, info):
            tag = tick_tag(t)
            rgb_img, sem_img = pair["rgb"], pair["semantic"]
            rgb = ab.image_to_rgb(rgb_img).copy()
            labels = labels_from_bgra(np.frombuffer(sem_img.raw_data, dtype=np.uint8)
                                      .reshape(sem_img.height, sem_img.width, 4))
            rgb_path = cond_dir / "rgb" / f"{tag}.png"
            rgb_img.save_to_disk(str(rgb_path))
            sem_img.save_to_disk(str(cond_dir / "semantic" / f"{tag}_cityscapes.png"),
                                 carla_mod.ColorConverter.CityScapesPalette)
            write_png(cond_dir / "semantic" / f"{tag}_labels.png", labels)
            write_png(cond_dir / "masks" / f"{tag}_vegetation.png",
                      (labels == VEGETATION_LABEL).astype(np.uint8) * 255)
            np.savez_compressed(cond_dir / "analysis" / f"{tag}.npz", rgb=rgb, labels=labels)
            live = world.get_settings()
            pose_err = _pose_error(ego, ego_tf)

            for actor, tf in vehicles:
                pose_err = max(pose_err, _pose_error(actor, tf))

            captures[t] = {"rgb": rgb, "labels": labels, "row": {
                "condition": name, "vehicle_count_requested": int(count), "checkpoint_tick": int(t),
                "capture_tick": int(frame - base_frame), "capture_frame": int(frame),
                "rgb_frame": int(rgb_img.frame), "semantic_frame": int(sem_img.frame),
                "sim_s_since_placement": info["sim_s_since_placement"],
                "wall_s_since_placement": info["wall_s_since_placement"],
                "wall_clock_iso": datetime.datetime.now().isoformat(timespec="milliseconds"),
                "capture_tick_wall_s": info["tick_wall_s"],
                "tile_stream_distance": getattr(live, "tile_stream_distance", None),
                "actor_active_distance": getattr(live, "actor_active_distance", None),
                "synchronous_mode": live.synchronous_mode, "no_rendering_mode": live.no_rendering_mode,
                "max_pose_error_m": round(pose_err, 4), "rgb_png": str(rgb_path.relative_to(root)),
                **actor_census(world), **query_gpu(args.nvidia_smi_gpu),
            }}
            print(f"[diag] {name} checkpoint {t:4d}: capture tick {frame - base_frame} "
                  f"wall {info['wall_s_since_placement']:.1f} s")

        period = 1 if args.sensor_tick == "every-tick" else max(
            1, int(round(cfg.RECORDING.SAMPLE_INTERVAL_SECONDS / cfg.SIMULATION.FIXED_DELTA_SECONDS)))
        tick_rows = run_tick_schedule(
            world, sensors.rgb_queue, sensors.semantic_queue, args.checkpoints, base_frame,
            other_queues=sensors.other_queues(), period_ticks=period, sensor_wait_s=args.sensor_wait_s,
            before_tick=before_tick, on_capture=on_capture,
        )
        _write_csv(cond_dir / "ticks.csv", TICK_FIELDS, tick_rows)
        rows = analyse_condition(cond_dir, name, count, len(vehicles), captures, args.checkpoints,
                                 grid_scale=args.grid_scale, zoom_roi=args.zoom_roi)
        meta["vehicle_count_placed"] = len(vehicles)
        meta["status"] = "ok"
    except DiagRefused:
        raise
    except Exception as exc:
        meta["status"] = "failed"
        meta["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        raise
    finally:
        meta["cleanup"] = _cleanup(client, world, carla_mod, ego, sensors, placer, vehicle_ids,
                                   pre_weather, original_settings)
        _write_json(cond_dir / "metadata.json", meta)

    return {"rows": rows, "summary": {k: meta.get(k) for k in (
        "condition", "vehicle_count_requested", "vehicle_count_placed", "status", "placement_to_first_tick_wall_s")}}


def _cleanup(client, world, carla_mod, ego, sensors, placer, vehicle_ids, pre_weather, original_settings):
    """Destroy everything this condition spawned, restore weather + settings. Never raises."""
    report = {}

    def step(key, fn):
        try:
            fn()
            report[key] = "ok"
        except Exception as exc:
            report[key] = f"{type(exc).__name__}: {exc}"

    if sensors is not None:
        step("sensors", sensors.destroy)

    # vehicle_ids + anything the placer still manages (placement interrupted
    # by an exception before vehicle_ids was filled).
    ids = list(dict.fromkeys(list(vehicle_ids) + [
        m["actor_id"] for m in (placer.managed_actors if placer is not None else [])]))

    if ids:
        step("vehicles", lambda: client.apply_batch_sync(
            [carla_mod.command.DestroyActor(i) for i in ids], False))

    if placer is not None:
        placer.managed_actors = []

    if ego is not None:
        step("ego", ego.destroy)

    # Process the destroy requests while still synchronous (as production does).
    step("tick_after_destroy", world.tick)
    step("weather", lambda: world.set_weather(pre_weather))
    step("settings", lambda: world.apply_settings(original_settings))

    return report


# ============================================================
# Analysis / outputs (no CARLA needed)
# ============================================================

def _write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()

        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fields})


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def analyse_condition(cond_dir, name, count, placed, captures, checkpoints, grid_scale=0.5, zoom_roi=None):
    """captures: {T: {"rgb", "labels", "row"}} -> metrics rows + compare/grid images."""
    cond_dir = Path(cond_dir)
    ref_t = max(checkpoints)
    ref = captures[ref_t]
    height, width = ref["labels"].shape
    roi = clamp_roi(zoom_roi, width, height) if zoom_roi else densest_window(
        (ref["labels"] == VEGETATION_LABEL) & ~np.isin(ref["labels"], DYNAMIC_LABELS))
    rows, rgb_cells, zoom_cells = [], [], []

    for t in sorted(checkpoints):
        cap = captures[t]
        row = dict(cap["row"])
        row.update(frame_metrics(cap["rgb"], cap["labels"], ref["rgb"], ref["labels"]))
        row["vehicle_count_placed"] = int(placed)
        row["is_reference"] = int(t == ref_t)
        rows.append(row)
        label = f"{name} T={t} (tick {row.get('capture_tick', t)})"
        write_png(cond_dir / "compare" / f"{tick_tag(t)}.png",
                  comparison_panel(cap["rgb"], cap["labels"], ref["rgb"], label))
        rgb_cells.append(put_label(resize_area(cap["rgb"], grid_scale), label))
        zoom_cells.append(put_label(resize_nearest(crop(cap["rgb"], roi), 2.0), f"T={t}"))

    cols = grid_columns(len(rgb_cells))
    write_png(cond_dir / "grid_rgb_2x3.png", make_grid(rgb_cells, cols))
    write_png(cond_dir / "grid_vegetation_zoom_2x3.png", make_grid(zoom_cells, cols))
    _write_csv(cond_dir / "metrics.csv", METRIC_FIELDS, rows)
    _write_json(cond_dir / "analysis" / "zoom_roi.json", {"x": roi[0], "y": roi[1], "w": roi[2], "h": roi[3]})

    return rows


def _load_npz(cond_dir, t):
    data = np.load(Path(cond_dir) / "analysis" / f"{tick_tag(t)}.npz")

    return data["rgb"], data["labels"]


def discover_conditions(root):
    out = []

    for d in sorted(Path(root).iterdir()):
        meta_path = d / "metadata.json"

        if not (d.is_dir() and meta_path.is_file() and (d / "metrics.csv").is_file()):
            continue

        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        if meta.get("tool") == TOOL_NAME and meta.get("condition"):
            out.append((int(meta.get("vehicle_count_requested", 0)), d, meta))

    return sorted(out, key=lambda x: x[0])


COMPARE_METRICS = (
    "veg_mad_vs_ref", "veg_iou_vs_ref", "veg_changed_frac_vs_ref", "veg_lapvar", "veg_interior_lapvar",
    "veg_edge_density", "veg_perimeter_ratio", "struct_mad_vs_ref", "struct_interior_lapvar",
    "full_mad_vs_ref", "capture_tick", "capture_tick_wall_s", "wall_s_since_placement",
    "vehicle_actor_count", "hero_count", "tile_stream_distance", "actor_active_distance", "gpu_mem_used_mib",
)


def interpretation(per_condition, baseline_name):
    """Hints only; read together with the images."""
    notes = []
    base = per_condition.get(baseline_name)

    if base is not None:
        if base["converged_before_reference"] and base["convergence_tick"] > base["first_checkpoint"]:
            notes.append(f"{baseline_name}: vegetation keeps changing until T={base['convergence_tick']} with no "
                         f"vehicles -> warm-up / streaming effect reproduced (supports hypothesis A/E).")
        elif base["convergence_tick"] == base["first_checkpoint"]:
            notes.append(f"{baseline_name}: first checkpoint already matches the reference -> no warm-up effect "
                         f"reproduced at this pose (re-check images; try --rig detection).")
        else:
            notes.append(f"{baseline_name}: vegetation still differs just before the reference -> streaming not "
                         f"settled by T={base['reference_tick']}; extend --checkpoints.")

    others = [(c["vehicle_count"], c["convergence_tick"], n) for n, c in per_condition.items() if n != baseline_name]

    if base is not None and others:
        later = [n for _cnt, tick, n in others if tick > base["convergence_tick"]]

        if later:
            notes.append(f"converges later than {baseline_name}: {later} -> vehicle spawn load delays vegetation "
                         f"streaming (supports hypothesis C).")
        else:
            notes.append(f"no condition converges later than {baseline_name} -> vehicle count does not delay "
                         f"vegetation streaming (C/D not indicated).")

    notes.append("Same-tick veg_mad_vs_baseline: vegetation difference to the baseline condition at the same "
                 "checkpoint (vehicle pixels excluded); large early values that vanish later point to "
                 "load-dependent streaming, small values throughout to a vehicle-independent cause.")

    return notes


def run_compare(root, mad_threshold=DEFAULT_CONVERGED_MAD, iou_threshold=DEFAULT_CONVERGED_IOU, zoom_roi=None):
    root = Path(root)
    conditions = discover_conditions(root)

    if not conditions:
        print(f"[diag] compare: no {TOOL_NAME} condition directories under {root}")
        return 2

    out_dir = root / "vehicle_count_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_by = {d.name: _read_csv(d / "metrics.csv") for _c, d, _m in conditions}
    names = [d.name for _c, d, _m in conditions]
    baseline_count, baseline_dir, _bm = conditions[0]
    ticks = sorted({int(r["checkpoint_tick"]) for rows in rows_by.values() for r in rows})
    common = [t for t in ticks if all(any(int(r["checkpoint_tick"]) == t for r in rows_by[n]) for n in names)]

    # Same-tick vegetation difference to the baseline condition.
    cross = {n: {} for n in names}
    images = {}

    for _c, d, _m in conditions:
        for t in common:
            try:
                images[(d.name, t)] = _load_npz(d, t)
            except (OSError, KeyError):
                images[(d.name, t)] = None

    for n in names:
        for t in common:
            a, b = images.get((n, t)), images.get((baseline_dir.name, t))

            if a is None or b is None or a[0].shape != b[0].shape:
                cross[n][t] = None
                continue

            region = (b[1] == VEGETATION_LABEL) & ~np.isin(a[1], DYNAMIC_LABELS) & ~np.isin(b[1], DYNAMIC_LABELS)
            diff = np.abs(ab.to_gray(a[0]) - ab.to_gray(b[0]))
            cross[n][t] = _round(_masked_mean(diff, region), 4)

    table = []

    for t in common:
        for metric in COMPARE_METRICS + ("veg_mad_vs_baseline",):
            entry = {"checkpoint_tick": t, "metric": metric}

            for n in names:
                if metric == "veg_mad_vs_baseline":
                    entry[n] = cross[n].get(t)
                else:
                    row = next(r for r in rows_by[n] if int(r["checkpoint_tick"]) == t)
                    entry[n] = row.get(metric, "")

            table.append(entry)

    _write_csv(out_dir / "metrics_by_condition.csv", ["checkpoint_tick", "metric"] + names, table)

    per_condition = {}

    for count, d, meta in conditions:
        tick, ok = convergence_tick(rows_by[d.name], mad_threshold, iou_threshold)
        per_condition[d.name] = {
            "vehicle_count": count, "vehicle_count_placed": meta.get("vehicle_count_placed"),
            "convergence_tick": tick, "converged_before_reference": ok,
            "first_checkpoint": min(int(r["checkpoint_tick"]) for r in rows_by[d.name]),
            "reference_tick": max(int(r["checkpoint_tick"]) for r in rows_by[d.name]),
            "placement_to_first_tick_wall_s": meta.get("placement_to_first_tick_wall_s"),
            "ground_probe_misses": (meta.get("placement") or {}).get("ground_probe_misses"),
        }

    # Overview grids: rows = conditions, cols = common checkpoints.
    if zoom_roi is None:
        roi_file = baseline_dir / "analysis" / "zoom_roi.json"
        zoom_roi = tuple(json.loads(roi_file.read_text())[k] for k in ("x", "y", "w", "h")) \
            if roi_file.is_file() else None

    rgb_cells, zoom_cells = [], []

    for n in names:
        for t in common:
            img = images.get((n, t))

            if img is None:
                continue

            rgb_cells.append(put_label(resize_area(img[0], 0.25), f"{n} T={t}"))

            if zoom_roi is not None:
                roi = clamp_roi(zoom_roi, img[0].shape[1], img[0].shape[0])
                zoom_cells.append(put_label(crop(img[0], roi), f"{n} T={t}"))

    if rgb_cells and len(rgb_cells) == len(names) * len(common):
        write_png(out_dir / "grid_rgb_by_condition.png", make_grid(rgb_cells, len(common)))
    if zoom_cells and len(zoom_cells) == len(names) * len(common):
        write_png(out_dir / "grid_vegetation_zoom_by_condition.png", make_grid(zoom_cells, len(common)))

    summary = {
        "tool": TOOL_NAME, "conditions": names, "baseline_condition": baseline_dir.name,
        "checkpoints": common,
        "thresholds": {"converged_mad": mad_threshold, "converged_iou": iou_threshold,
                       "changed_pixel_gray": DIFF_CHANGED_THRESHOLD},
        "per_condition": per_condition,
        "veg_mad_vs_baseline": {n: {str(t): v for t, v in cross[n].items()} for n in names},
        "interpretation": interpretation(per_condition, baseline_dir.name),
    }
    _write_json(out_dir / "summary.json", summary)

    for line in summary["interpretation"]:
        print(f"[diag] {line}")

    return 0


# ============================================================
# Entry
# ============================================================

def main(argv=None):
    args = parse_args(argv)

    if args.mode == "compare":
        return run_compare(args.output_root, mad_threshold=args.converged_mad,
                           iou_threshold=args.converged_iou, zoom_roi=args.zoom_roi)

    return run_capture(args)


if __name__ == "__main__":
    sys.exit(main())
