"""YOLOv8-based vehicle detector with per-lane ROI support."""

import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple


VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class VehicleDetector:
    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.4,
                 vehicle_classes: Optional[List[int]] = None):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.vehicle_classes = set(vehicle_classes or VEHICLE_CLASSES.keys())
        # roi_boxes: {lane_id: (x1, y1, x2, y2)}
        self._rois: Dict[str, Tuple[int, int, int, int]] = {}

    def set_roi(self, lane_id: str, bbox: Tuple[int, int, int, int]) -> None:
        """Register a region of interest bounding box for a lane."""
        self._rois[lane_id] = bbox

    def detect(self, frame: np.ndarray) -> Dict[str, int]:
        """Run detection on a frame; return vehicle count per configured lane."""
        results = self.model(frame, conf=self.confidence, verbose=False)[0]
        counts = {lane: 0 for lane in self._rois} if self._rois else {"all": 0}

        for box in results.boxes:
            cls = int(box.cls[0])
            if cls not in self.vehicle_classes:
                continue

            bx1, by1, bx2, by2 = map(int, box.xyxy[0])
            cx = (bx1 + bx2) // 2
            cy = (by1 + by2) // 2

            if self._rois:
                for lane, (rx1, ry1, rx2, ry2) in self._rois.items():
                    if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                        counts[lane] += 1
                        break
            else:
                counts["all"] += 1

        return counts

    def draw_detections(self, frame: np.ndarray) -> np.ndarray:
        """Return frame annotated with bounding boxes and ROI overlays."""
        results = self.model(frame, conf=self.confidence, verbose=False)[0]
        annotated = frame.copy()

        for box in results.boxes:
            cls = int(box.cls[0])
            if cls not in self.vehicle_classes:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = VEHICLE_CLASSES.get(cls, str(cls))
            conf = float(box.conf[0])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, f"{label} {conf:.2f}", (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        for lane, (rx1, ry1, rx2, ry2) in self._rois.items():
            cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (255, 165, 0), 2)
            cv2.putText(annotated, f"Lane {lane}", (rx1, ry1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)

        return annotated

    @staticmethod
    def open_source(source) -> cv2.VideoCapture:
        """Open a video file or webcam index."""
        cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")
        return cap
