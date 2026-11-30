"""
diagnose_replay_frame_counts.py

Read-only scan of paired datasets for replay frame-count mismatches. Needs no
CARLA and writes nothing under the scanned roots.

For every route: world_state files and the frame_id inside each file, the
counts in COMPLETE / sequence.json, every geometry modality, and for every
condition the rgb_left / rgb_right frame ids, COMPLETE marker and
condition.json validation. Each condition gets one verdict:

    OK                      every frame id present
    ROUTE_ENDED_SHORT       geometry is self-consistent but shorter than
                            --expected-frames and not truncated: the
                            canonical route finished there; replay is correct
    CAP_TRUNCATED_SHORT     same, but truncated by a --max-frames cap
    WORLD_STATE_MISSING     world_state lost frames geometry declares
    PARTIAL_NOT_COMPLETE    frames missing, no COMPLETE: replay failed, was
                            interrupted or is still running
    COMPLETE_BUT_MISSING    frames missing despite COMPLETE
    LEFT_RIGHT_MISMATCH     the two cameras hold different frame ids
    NOT_RENDERED            no RGB at all

Usage:
    python scripts/tools/diagnose_replay_frame_counts.py \
        --root /path/to/dataset --expected-frames 2000 \
        --output /tmp/replay_frame_report.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.layout import (  # noqa: E402
    COMPLETE_MARKER,
    CONDITIONS_DIRNAME,
    GEOMETRY_DIRNAME,
    condition_dir,
    geometry_dir,
    recorded_geometry_sensor_extensions,
)
from src.data.replay_frames import (  # noqa: E402
    REPORT_ID_LIMIT,
    check_condition_frames,
    declared_geometry_frames,
    list_frame_stems,
    missing_frame_ids,
)
from src.data.world_state import WORLD_STATE_DIRNAME  # noqa: E402


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def find_routes(root):
    routes = []

    for current, dirs, _files in os.walk(root):
        if GEOMETRY_DIRNAME in dirs:
            routes.append(current)
            dirs[:] = []

    return sorted(routes)


def inspect_geometry(route, check_frame_ids=True):
    geometry = geometry_dir(route)
    state_dir = os.path.join(geometry, WORLD_STATE_DIRNAME)
    stems = list_frame_stems(state_dir, ".json") or []
    declared = declared_geometry_frames(geometry)
    modalities = {}

    for name, extension in recorded_geometry_sensor_extensions(geometry).items():
        found = list_frame_stems(os.path.join(geometry, name), extension)
        modalities[name] = None if found is None else len(found)

    labels = list_frame_stems(os.path.join(geometry, "labels", "object_3d"), ".json")
    modalities["labels/object_3d"] = None if labels is None else len(labels)

    wrong_ids = []
    carla_frames = []

    if check_frame_ids:
        for stem in stems:
            state = _read_json(os.path.join(state_dir, f"{stem}.json"))

            if state is None or f"{state.get('frame_id', -1):06d}" != stem:
                wrong_ids.append(stem)
            else:
                carla_frames.append(state.get("carla_frame"))

    complete = _read_json(os.path.join(geometry, COMPLETE_MARKER)) or {}
    sequence = _read_json(os.path.join(geometry, "sequence.json")) or {}
    candidates = [v for v in (declared["complete"], declared["sequence"]) if v is not None]
    candidates += [v for v in modalities.values() if v is not None]
    declared_frames = max(candidates + [len(stems)])

    return {
        "world_state_frames": len(stems),
        "world_state_missing_ids": missing_frame_ids(stems, declared_frames)[:REPORT_ID_LIMIT],
        "world_state_wrong_frame_ids": wrong_ids[:REPORT_ID_LIMIT],
        "first_carla_frame": carla_frames[0] if carla_frames else None,
        "last_carla_frame": carla_frames[-1] if carla_frames else None,
        "declared": declared,
        "declared_frames": declared_frames,
        "modalities": modalities,
        "geometry_complete": os.path.isfile(os.path.join(geometry, COMPLETE_MARKER)),
        "truncated": bool(complete.get("truncated") or sequence.get("truncated")),
    }


def classify(geometry, frame_check, complete, expected_frames=None):
    """One verdict for a condition; see the module docstring."""

    cameras = frame_check["cameras"]
    left, right = cameras["rgb_left"], cameras["rgb_right"]

    if geometry["world_state_frames"] < geometry["declared_frames"]:
        return "WORLD_STATE_MISSING"

    if left["count"] == 0 and right["count"] == 0:
        return "NOT_RENDERED"

    if left["missing_ids"] != right["missing_ids"] or left["extra"] != right["extra"]:
        return "LEFT_RIGHT_MISMATCH"

    if not frame_check["ok"]:
        return "COMPLETE_BUT_MISSING" if complete else "PARTIAL_NOT_COMPLETE"

    if expected_frames is not None and geometry["declared_frames"] < expected_frames:
        return "CAP_TRUNCATED_SHORT" if geometry["truncated"] else "ROUTE_ENDED_SHORT"

    return "OK"


def inspect_route(route, expected_frames=None, check_frame_ids=True):
    geometry = inspect_geometry(route, check_frame_ids=check_frame_ids)
    conditions_root = os.path.join(route, CONDITIONS_DIRNAME)
    names = sorted(os.listdir(conditions_root)) if os.path.isdir(conditions_root) else []
    conditions = {}

    for name in names:
        path = condition_dir(route, name)

        if not os.path.isdir(path):
            continue

        frame_check = check_condition_frames(path, geometry["declared_frames"])
        complete = os.path.isfile(os.path.join(path, COMPLETE_MARKER))
        meta = _read_json(os.path.join(path, "condition.json")) or {}
        replay = meta.get("replay_validation") or {}

        conditions[name] = {
            "verdict": classify(geometry, frame_check, complete, expected_frames),
            "complete": complete,
            "frame_check": frame_check,
            "condition_json_num_frames": meta.get("num_frames"),
            "replay_passed": replay.get("passed"),
            "frames_verified": replay.get("frames_verified"),
        }

    return {"route": route, "geometry": geometry, "conditions": conditions}


def scan(roots, expected_frames=None, check_frame_ids=True):
    routes = [
        inspect_route(route, expected_frames, check_frame_ids)
        for root in roots
        for route in find_routes(root)
    ]
    verdicts = {}

    for route in routes:
        for condition in route["conditions"].values():
            verdicts[condition["verdict"]] = verdicts.get(condition["verdict"], 0) + 1

    return {"routes": routes, "verdict_counts": verdicts}


def output_inside_roots(output, roots):
    output = os.path.realpath(output)

    return any(
        os.path.commonpath([output, os.path.realpath(root)]) == os.path.realpath(root)
        for root in roots
    )


def print_report(report):
    for route in report["routes"]:
        geometry = route["geometry"]

        for name, condition in route["conditions"].items():
            if condition["verdict"] == "OK":
                continue

            cameras = condition["frame_check"]["cameras"]
            print(
                f"{condition['verdict']:<22} {route['route']} {name} "
                f"world_state={geometry['world_state_frames']} "
                f"declared={geometry['declared_frames']} "
                f"left={cameras['rgb_left']['count']} right={cameras['rgb_right']['count']} "
                f"missing_left={cameras['rgb_left']['missing_ids'][:10]} "
                f"missing_right={cameras['rgb_right']['missing_ids'][:10]} "
                f"complete={condition['complete']}"
            )

    print(f"Routes: {len(report['routes'])}  Verdicts: {report['verdict_counts']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", nargs="+", required=True, help="Dataset root(s) to scan.")
    parser.add_argument("--expected-frames", type=int, default=None, help="Nominal frames per route, e.g. 2000.")
    parser.add_argument("--output", default=None, help="JSON report path, outside every --root.")
    parser.add_argument("--skip-frame-id-check", action="store_true", help="Do not open each world_state JSON.")
    args = parser.parse_args()

    if args.output and output_inside_roots(args.output, args.root):
        raise SystemExit("--output must be outside every --root (this tool never writes into a dataset).")

    report = scan(args.root, args.expected_frames, not args.skip_frame_id_check)
    print_report(report)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
