
import argparse
from pathlib import Path

import cv2
import numpy as np


ROOT = Path("/home/gpuadmin/Dataset/carla")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--town", default="Town10")
    parser.add_argument("--route", default="route_0")
    parser.add_argument("--weather", default="day_clear")
    args = parser.parse_args()

    base = (
        ROOT / f"final_v3_seed{args.seed}"
        / args.town / args.route
        / "visualization" / args.weather
    )

    dir_2d = base / "bbox_2d"
    dir_3d = base / "bbox_3d"

    # Match frames by filename.
    files_2d = {p.name: p for p in dir_2d.glob("*.png")}
    files_3d = {p.name: p for p in dir_3d.glob("*.png")}

    names = sorted(set(files_2d) & set(files_3d))

    if not names:
        raise RuntimeError("No matching 2D/3D frames found.")

    idx = 0
    playing = False
    delay = 100  # 10 FPS

    window = "CARLA Annotation Viewer"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    while True:
        name = names[idx]

        img2d = cv2.imread(str(files_2d[name]))
        img3d = cv2.imread(str(files_3d[name]))

        if img2d is None or img3d is None:
            print(f"[WARN] Cannot read {name}")
            idx = (idx + 1) % len(names)
            continue

        # Resize to half resolution for side-by-side display.
        img2d = cv2.resize(img2d, (768, 576))
        img3d = cv2.resize(img3d, (768, 576))

        combined = np.hstack((img2d, img3d))

        cv2.putText(
            combined,
            "2D BBox",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            combined,
            "3D BBox",
            (788, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            combined,
            f"Frame: {name} ({idx + 1}/{len(names)})",
            (20, 555),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        cv2.imshow(window, combined)

        key = cv2.waitKeyEx(delay if playing else 0)

        if key in (27, ord("q")):
            break

        elif key in (2555904, 65363, 83, ord("d")):
            idx = min(idx + 1, len(names) - 1)

        elif key in (2424832, 65361, 81, ord("a")):
            idx = max(idx - 1, 0)

        elif key == 32:
            playing = not playing

        elif key == ord("r"):
            idx = 0

        elif key == ord("f"):
            cv2.setWindowProperty(
                window,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN,
            )

        elif key == -1 and playing:
            idx = (idx + 1) % len(names)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

