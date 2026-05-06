"""Interactive ROI bounding-box selector for lane configuration."""

import json
import sys

import cv2
import numpy as np


LANES = ["N", "S", "E", "W"]
COLOURS = [(255, 100, 0), (0, 200, 100), (0, 100, 255), (200, 0, 200)]


def select_rois(source, output_path: str = "data/rois.json") -> dict:
    """
    Open a video frame and let the user draw one ROI per lane.
    Returns dict: {lane_id: [x1, y1, x2, y2]}
    Saved to output_path as JSON.
    """
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("Could not read frame from source")

    rois = {}
    print("Draw ROI boxes for each lane. Press ENTER/SPACE to confirm, C to cancel.")

    for i, lane in enumerate(LANES):
        clone = frame.copy()
        # Draw already-selected ROIs for reference
        for prev_lane, box in rois.items():
            x1, y1, x2, y2 = box
            cv2.rectangle(clone, (x1, y1), (x2, y2), COLOURS[LANES.index(prev_lane)], 2)
            cv2.putText(clone, prev_lane, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOURS[LANES.index(prev_lane)], 2)

        print(f"  Draw ROI for lane {lane} ...")
        roi = cv2.selectROI(f"Select ROI — Lane {lane}", clone, fromCenter=False)
        cv2.destroyAllWindows()

        if roi == (0, 0, 0, 0):
            print(f"  Skipped lane {lane}")
            continue

        x, y, w, h = roi
        rois[lane] = [x, y, x + w, y + h]
        print(f"  Lane {lane}: {rois[lane]}")

    with open(output_path, "w") as f:
        json.dump(rois, f, indent=2)
    print(f"ROIs saved → {output_path}")
    return rois


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "0"
    out = sys.argv[2] if len(sys.argv) > 2 else "data/rois.json"
    select_rois(src, out)
