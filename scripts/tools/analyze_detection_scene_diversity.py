"""
analyze_detection_scene_diversity.py

Read-only scene-diversity metrics of a detection-mode canonical geometry
(world_state/ + actors.json + labels/object_3d/): how much the object
configuration changes from canonical frame n to n+1.

A frame's configuration = set of (category, blueprint, color, x, y, z, yaw)
of every recorded object; CARLA / logical ids are not part of it (a reused id
with a new pose is a new scene).

Usage:
    python scripts/tools/analyze_detection_scene_diversity.py \
        --geometry D:/detection_policy_test/per_frame/Town01/route_0/geometry \
        [--out metrics.json]
"""

import argparse
import json
import math
import os
from collections import Counter

import numpy as np

POSITION_TOL_M = 0.05
YAW_TOL_DEG = 0.5


def load_frames(geometry):
    with open(os.path.join(geometry, "actors.json"), encoding="utf-8") as f:
        actors = {int(k): v for k, v in json.load(f).items()}

    state_dir = os.path.join(geometry, "world_state")
    names = sorted(n for n in os.listdir(state_dir) if n.endswith(".json"))
    frames = []

    for name in names:
        with open(os.path.join(state_dir, name), encoding="utf-8") as f:
            state = json.load(f)

        objects = []

        for logical_id, record in state["actors"].items():
            info = actors[int(logical_id)]
            t = record["transform"]
            objects.append({
                "logical_id": int(logical_id),
                "category": info["category"],
                "blueprint": info["blueprint_id"],
                "color": info.get("attributes", {}).get("color"),
                "x": t["x"], "y": t["y"], "z": t["z"], "yaw": t["yaw"],
            })

        frames.append({"frame_id": state["frame_id"], "objects": objects})

    return frames


def config_key(objects):
    return frozenset(
        (o["category"], o["blueprint"], o["color"], round(o["x"], 2), round(o["y"], 2), round(o["z"], 2), round(o["yaw"] % 360.0, 1))
        for o in objects
    )


def same_object(a, b):
    return (
        a["blueprint"] == b["blueprint"] and a["color"] == b["color"]
        and math.hypot(a["x"] - b["x"], a["y"] - b["y"]) <= POSITION_TOL_M
        and abs((a["yaw"] - b["yaw"] + 180.0) % 360.0 - 180.0) <= YAW_TOL_DEG
    )


def camera_valid_counts(geometry, frame_ids):
    label_dir = os.path.join(geometry, "labels", "object_3d")
    counts = []

    for frame_id in frame_ids:
        path = os.path.join(label_dir, f"{frame_id:06d}.json")

        if not os.path.exists(path):
            counts.append(None)
            continue

        with open(path, encoding="utf-8") as f:
            objects = json.load(f)["objects"]

        counts.append(Counter(
            o["category"] for o in objects if o.get("camera_projection", {}).get("camera_valid")
        ))

    return counts


def analyze(geometry):
    frames = load_frames(geometry)
    n_pairs = len(frames) - 1
    keys = [config_key(f["objects"]) for f in frames]
    id_sets = [frozenset(o["logical_id"] for o in f["objects"]) for f in frames]
    counts = np.array([len(f["objects"]) for f in frames])

    identical = sum(keys[i] == keys[i + 1] for i in range(n_pairs))
    identical_nonempty = sum(keys[i] == keys[i + 1] and len(keys[i]) > 0 for i in range(n_pairs))
    subset_changed = sum(id_sets[i] != id_sets[i + 1] for i in range(n_pairs))
    count_changed = sum(counts[i] != counts[i + 1] for i in range(n_pairs))

    carried = 0
    total_next = 0
    yaw_changes = []

    for i in range(n_pairs):
        prev = frames[i]["objects"]

        for obj in frames[i + 1]["objects"]:
            total_next += 1
            if any(same_object(obj, p) for p in prev):
                carried += 1

        prev_by_id = {o["logical_id"]: o for o in prev}
        for obj in frames[i + 1]["objects"]:
            if obj["logical_id"] in prev_by_id:
                yaw_changes.append(abs((obj["yaw"] - prev_by_id[obj["logical_id"]]["yaw"] + 180.0) % 360.0 - 180.0))

    composition = [Counter(o["category"] for o in f["objects"]) for f in frames]
    composition_changed = sum(composition[i] != composition[i + 1] for i in range(n_pairs))
    class_freq = Counter()
    for c in composition:
        class_freq.update(c)
    total_objects = sum(class_freq.values())

    valid = camera_valid_counts(geometry, [f["frame_id"] for f in frames])
    valid_totals = np.array([sum(c.values()) for c in valid if c is not None])
    valid_freq = Counter()
    for c in valid:
        if c is not None:
            valid_freq.update(c)

    unique_blueprint_color = len({(o["blueprint"], o["color"]) for f in frames for o in f["objects"]})

    return {
        "geometry": os.path.abspath(geometry),
        "frames": len(frames),
        "consecutive_pairs": n_pairs,
        "identical_configuration_pairs": int(identical),
        "identical_nonempty_configuration_pairs": int(identical_nonempty),
        "consecutive_identical_scene_ratio": identical / n_pairs if n_pairs else None,
        "changed_configuration_pairs": int(n_pairs - identical),
        "active_actor_subset_change_rate": subset_changed / n_pairs if n_pairs else None,
        "object_count_change_rate": count_changed / n_pairs if n_pairs else None,
        "class_composition_change_rate": composition_changed / n_pairs if n_pairs else None,
        "carried_over_object_ratio": carried / total_next if total_next else None,
        "position_change_rate": 1.0 - carried / total_next if total_next else None,
        "same_actor_yaw_change_mean_deg": float(np.mean(yaw_changes)) if yaw_changes else None,
        "placed_object_count_mean": float(counts.mean()),
        "placed_object_count_std": float(counts.std()),
        "placed_object_count_max": int(counts.max()),
        "empty_frame_ratio": float(np.mean(counts == 0)),
        "placed_class_frequency": {k: v / total_objects for k, v in sorted(class_freq.items())} if total_objects else {},
        "camera_valid_count_mean": float(valid_totals.mean()) if valid_totals.size else None,
        "camera_valid_count_std": float(valid_totals.std()) if valid_totals.size else None,
        "camera_valid_class_counts": dict(sorted(valid_freq.items())),
        "unique_logical_ids": len({o["logical_id"] for f in frames for o in f["objects"]}),
        "unique_blueprint_color_pairs": unique_blueprint_color,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    metrics = analyze(args.geometry)

    for key, value in metrics.items():
        print(f"{key:<42}: {value}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
