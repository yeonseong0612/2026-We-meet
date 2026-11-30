"""
scripts/tools/recompute_annotation_validity.py

Offline re-judging of camera_valid / invalid_reason in already generated
labels/object_3d/*.json under the CURRENT validity policy
(src/data/annotation_validity.classify_camera_validity: Rule A
bbox_too_small, Rule B bbox_truncated_small, too_occluded, too_small).

Uses only the metrics stored in each object's camera_projection
(bbox_width_px, bbox_height_px, image_fraction, visible_fraction,
visible_area_px). Nothing is re-rendered and CARLA is not needed; no other
key is touched. An object whose camera_valid flips is moved between
"objects" and "rejected_objects" (appended at the end of its new list).

Objects that are NOT re-judged (left exactly as stored, counted in the
report):
  * pre-measurement rejects (projection_invalid / outside_fov /
    too_truncated): decided before visible_fraction / visible_area_px
    were measured -- their stored values are placeholders, and replay's
    no-pixel exemption depends on these reasons (src/simulation/replay.py);
  * objects with any of the five metrics missing / None (e.g. labels
    written without a camera).

Dry-run is the default; files are only rewritten with --write.

Usage
-----
    python scripts/tools/recompute_annotation_validity.py \
        --route-root /path/Town10/route_0 --dry-run

    python scripts/tools/recompute_annotation_validity.py \
        --route-root /path/Town10/route_0 --write --backup-suffix .bak

--route-root accepts route_x, route_x/geometry or route_x/conditions/<cond>
(src/data/layout.resolve_geometry_root); it may be given several times.
"""

import argparse
import glob
import json
import os
import shutil
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from CFG.config import cfg  # noqa: E402
from src.data.layout import resolve_geometry_root  # noqa: E402
from src.data.annotation_validity import (  # noqa: E402
    BBOX_TOO_SMALL,
    BBOX_TRUNCATED_SMALL,
    PRE_MEASUREMENT_REJECT_REASONS,
    classify_camera_validity,
)

REQUIRED_METRICS = ("bbox_width_px", "bbox_height_px", "image_fraction", "visible_fraction", "visible_area_px")

STATUS_REEVALUATED = "reevaluated"
STATUS_PRE_MEASUREMENT = "pre_measurement_reject"
STATUS_MISSING_METRICS = "missing_metrics"


def reevaluate_object(obj, annotation_cfg):
    """
    Returns (status, camera_valid, invalid_reason). For a non-re-evaluated
    status the stored camera_valid / invalid_reason are returned unchanged.
    Never mutates obj.
    """

    projection = obj.get("camera_projection")

    if not isinstance(projection, dict):
        return STATUS_MISSING_METRICS, None, None

    stored_valid = projection.get("camera_valid")
    stored_reason = projection.get("invalid_reason")

    if stored_valid is False and stored_reason in PRE_MEASUREMENT_REJECT_REASONS:
        return STATUS_PRE_MEASUREMENT, stored_valid, stored_reason

    values = [projection.get(key) for key in REQUIRED_METRICS]

    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
        return STATUS_MISSING_METRICS, stored_valid, stored_reason

    camera_valid, invalid_reason = classify_camera_validity(*values, annotation_cfg)

    return STATUS_REEVALUATED, camera_valid, invalid_reason


def reevaluate_frame(data, annotation_cfg, stats, frame_name="?"):
    """
    Re-judges every object of one loaded object_3d JSON dict in place and
    accumulates into stats (see new_stats). Returns True if anything changed.
    """

    objects = data.get("objects", [])
    rejected_objects = data.get("rejected_objects", [])
    new_objects, new_rejected = [], []
    moved_to_rejected, moved_to_objects = [], []
    changed = False

    for list_name, items in (("objects", objects), ("rejected_objects", rejected_objects)):
        for obj in items:
            status, camera_valid, invalid_reason = reevaluate_object(obj, annotation_cfg)
            stats["status"][status] += 1
            projection = obj.get("camera_projection") or {}
            old_valid = projection.get("camera_valid")
            old_reason = projection.get("invalid_reason")

            if status == STATUS_PRE_MEASUREMENT:
                stats["kept_pre_measurement_by_reason"][old_reason] += 1
                if old_reason == "too_truncated" and min(
                    projection.get("bbox_width_px") or 0, projection.get("bbox_height_px") or 0
                ) > 0:
                    # Older-policy too_truncated (image_fraction based):
                    # not reproducible from stored metrics.
                    stats["legacy_too_truncated_nonzero_bbox"] += 1

            if status != STATUS_REEVALUATED:
                (new_objects if list_name == "objects" else new_rejected).append(obj)
                continue

            if invalid_reason == BBOX_TOO_SMALL:
                stats["rule_a_rejects"] += 1
            elif invalid_reason == BBOX_TRUNCATED_SMALL:
                stats["rule_b_rejects"] += 1

            if camera_valid != old_valid or invalid_reason != old_reason:
                changed = True
                projection["camera_valid"] = camera_valid
                projection["invalid_reason"] = invalid_reason
                stats["reason_transitions"][(old_reason, invalid_reason)] += 1

                if old_valid is True and camera_valid is False:
                    stats["true_to_false"] += 1
                elif old_valid is False and camera_valid is True:
                    stats["false_to_true"] += 1

                if len(stats["examples"]) < stats["max_examples"]:
                    stats["examples"].append({
                        "frame": frame_name,
                        "logical_id": obj.get("logical_id"),
                        "actor_id": obj.get("actor_id"),
                        "category": obj.get("category"),
                        "bbox_px": (projection.get("bbox_width_px"), projection.get("bbox_height_px")),
                        "image_fraction": projection.get("image_fraction"),
                        "visible_fraction": projection.get("visible_fraction"),
                        "old": (old_valid, old_reason),
                        "new": (camera_valid, invalid_reason),
                    })

            if camera_valid:
                (new_objects if list_name == "objects" else moved_to_objects).append(obj)
            else:
                (new_rejected if list_name == "rejected_objects" else moved_to_rejected).append(obj)

    if changed:
        data["objects"] = new_objects + moved_to_objects
        data["rejected_objects"] = new_rejected + moved_to_rejected

    return changed


def new_stats(max_examples=20):
    return {
        "files": 0,
        "frames_modified": 0,
        "status": Counter(),
        "kept_pre_measurement_by_reason": Counter(),
        "legacy_too_truncated_nonzero_bbox": 0,
        "true_to_false": 0,
        "false_to_true": 0,
        "reason_transitions": Counter(),
        "rule_a_rejects": 0,
        "rule_b_rejects": 0,
        "examples": [],
        "max_examples": max_examples,
    }


def _write_json_atomic(path, data):
    tmp_path = path + ".tmp"

    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)  # same formatting as AnnotationWriter.write_frame

    os.replace(tmp_path, path)


def process_route(route_root, annotation_cfg, write=False, backup_suffix=None, stats=None):
    stats = stats if stats is not None else new_stats()
    label_dir = os.path.join(resolve_geometry_root(route_root), "labels", "object_3d")

    if not os.path.isdir(label_dir):
        raise FileNotFoundError(f"labels/object_3d not found for {route_root} (looked in {label_dir})")

    for path in sorted(glob.glob(os.path.join(label_dir, "*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        stats["files"] += 1
        frame_name = os.path.splitext(os.path.basename(path))[0]

        if not reevaluate_frame(data, annotation_cfg, stats, frame_name):
            continue

        stats["frames_modified"] += 1

        if write:
            if backup_suffix:
                backup_path = path + backup_suffix
                # Never overwrite an existing backup: it holds the oldest original.
                if not os.path.exists(backup_path):
                    shutil.copy2(path, backup_path)

            _write_json_atomic(path, data)

    return stats, label_dir


def print_report(stats, annotation_cfg, write):
    print("=" * 70)
    print("Mode: " + ("WRITE (files rewritten)" if write else "DRY-RUN (no file modified)"))
    print(
        f"Policy: Rule A min_dim < {annotation_cfg.MIN_BBOX_DIM_PX} -> {BBOX_TOO_SMALL}; "
        f"Rule B image_fraction < {annotation_cfg.TRUNCATED_MIN_IMAGE_FRACTION} AND "
        f"min_dim < {annotation_cfg.TRUNCATED_MIN_BBOX_DIM_PX} -> {BBOX_TRUNCATED_SMALL}"
    )
    print(f"Frames scanned:            {stats['files']}")
    print(f"Frames {'modified' if write else 'to modify'}:  {stats['frames_modified']}")
    print(f"Objects re-evaluated:      {stats['status'][STATUS_REEVALUATED]}")
    print(f"Objects kept (pre-measurement reject, not re-judged): {stats['status'][STATUS_PRE_MEASUREMENT]}")
    for reason, count in sorted(stats["kept_pre_measurement_by_reason"].items()):
        print(f"    {reason}: {count}")
    if stats["legacy_too_truncated_nonzero_bbox"]:
        print(
            f"  WARNING: {stats['legacy_too_truncated_nonzero_bbox']} too_truncated object(s) have a non-zero "
            "clipped bbox (older image_fraction-based policy?) -- left unchanged, cannot be re-judged reliably."
        )
    print(f"Objects kept (missing metrics, not re-judged): {stats['status'][STATUS_MISSING_METRICS]}")
    print(f"camera_valid True -> False: {stats['true_to_false']}")
    print(f"camera_valid False -> True: {stats['false_to_true']}")
    print("Reason transitions (old -> new):")
    if not stats["reason_transitions"]:
        print("    (none)")
    for (old, new), count in sorted(stats["reason_transitions"].items(), key=lambda kv: -kv[1]):
        print(f"    {old} -> {new}: {count}")
    print(f"Rule A rejects (bbox_too_small, after re-evaluation):       {stats['rule_a_rejects']}")
    print(f"Rule B rejects (bbox_truncated_small, after re-evaluation): {stats['rule_b_rejects']}")
    if stats["examples"]:
        print(f"Examples (first {len(stats['examples'])}):")
        for ex in stats["examples"]:
            print(
                f"    frame={ex['frame']} logical_id={ex['logical_id']} actor_id={ex['actor_id']} "
                f"{ex['category']} bbox={ex['bbox_px'][0]}x{ex['bbox_px'][1]} "
                f"image_fraction={ex['image_fraction']:.4f} visible_fraction={ex['visible_fraction']:.4f} "
                f"{ex['old']} -> {ex['new']}"
            )
    print("=" * 70)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Re-judge camera_valid / invalid_reason of stored object_3d labels offline.")
    parser.add_argument("--route-root", action="append", required=True,
                        help="route_x, route_x/geometry or route_x/conditions/<cond>; repeatable")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Report only (default)")
    mode.add_argument("--write", action="store_true", help="Rewrite the label JSON files in place")
    parser.add_argument("--backup-suffix", default=None,
                        help="With --write: copy each modified file to <file><suffix> first (e.g. .bak)")
    parser.add_argument("--max-examples", type=int, default=20)
    args = parser.parse_args(argv)

    if args.backup_suffix and not args.write:
        print("Note: --backup-suffix only applies with --write (dry-run writes nothing).")

    stats = new_stats(args.max_examples)

    for route_root in args.route_root:
        _, label_dir = process_route(route_root, cfg.ANNOTATION, args.write, args.backup_suffix, stats)
        print(f"Scanned: {label_dir}")

    print_report(stats, cfg.ANNOTATION, args.write)

    return stats


if __name__ == "__main__":
    main()
