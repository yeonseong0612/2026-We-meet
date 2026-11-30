"""
make_detection_policy_test_video.py

QC video of a detection-mode route: left RGB of one condition with the
camera-valid 2D boxes (labels/object_3d) and a per-frame overlay of frame
index and object counts (total / vehicle / motorcycle / bicycle / pedestrian).
Read-only on the dataset; writes only the MP4.

Usage:
    python scripts/tools/make_detection_policy_test_video.py \
        --route-root D:/detection_policy_test/per_frame/Town01/route_0 \
        --condition day_clear --fps 10 \
        --output qc_videos/Town01_route_0_per_frame_randomization_test.mp4
"""

import argparse
import json
import os

import cv2

CATEGORY_COLORS = {  # BGR
    "vehicle": (0, 200, 255),
    "motorcyclist": (255, 120, 0),
    "cyclist": (0, 255, 0),
    "pedestrian": (255, 0, 255),
}
CATEGORY_SHORT = (("vehicle", "veh"), ("motorcyclist", "moto"), ("cyclist", "bike"), ("pedestrian", "ped"))


def load_objects(label_path):
    if not os.path.exists(label_path):
        return []

    with open(label_path, encoding="utf-8") as f:
        objects = json.load(f)["objects"]

    return [o for o in objects if o.get("camera_projection", {}).get("camera_valid")]


def draw_text(img, lines, origin=(8, 22), scale=0.55):
    x, y = origin

    for line in lines:
        cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
        y += int(26 * scale / 0.55)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--route-root", required=True)
    parser.add_argument("--condition", default="day_clear")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--label", default="")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rgb_dir = os.path.join(args.route_root, "conditions", args.condition, "rgb_left")
    label_dir = os.path.join(args.route_root, "geometry", "labels", "object_3d")
    names = sorted(n for n in os.listdir(rgb_dir) if n.endswith(".png"))

    if args.max_frames is not None:
        names = names[: args.max_frames]

    if not names:
        raise SystemExit(f"no frames in {rgb_dir}")

    first = cv2.imread(os.path.join(rgb_dir, names[0]))
    height, width = first.shape[:2]
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height))

    if not writer.isOpened():
        raise SystemExit("cv2.VideoWriter failed to open")

    for name in names:
        frame_id = int(name[:-4])
        img = cv2.imread(os.path.join(rgb_dir, name))
        objects = load_objects(os.path.join(label_dir, f"{frame_id:06d}.json"))
        counts = {key: 0 for key, _ in CATEGORY_SHORT}

        for obj in objects:
            category = obj["category"]
            counts[category] = counts.get(category, 0) + 1
            x1, y1, x2, y2 = (int(round(v)) for v in obj["camera_projection"]["bbox_2d_xyxy"])
            color = CATEGORY_COLORS.get(category, (255, 255, 255))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, obj.get("subcategory") or category, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

        draw_text(img, [
            f"{args.label} {args.condition} frame {frame_id:06d}".strip(),
            f"objects {len(objects)}  " + "  ".join(f"{short} {counts[key]}" for key, short in CATEGORY_SHORT),
        ])
        writer.write(img)

    writer.release()
    print(f"[Video] {args.output} ({len(names)} frames @ {args.fps:g} fps)")


if __name__ == "__main__":
    main()
