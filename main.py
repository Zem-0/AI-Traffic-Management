"""
main.py — AI Adaptive Traffic Management entry point.

Usage:
  python main.py --source data/sample_video.mp4   # video file
  python main.py --source 0                        # webcam
  python main.py --simulate                        # simulation-only (no camera)
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import yaml


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_detector(config: dict, roi_path: str = None):
    from detector import VehicleDetector
    det_cfg = config["detection"]
    det = VehicleDetector(
        model_path=det_cfg["model"],
        confidence=det_cfg["confidence"],
        vehicle_classes=det_cfg["vehicle_classes"],
    )
    if roi_path and os.path.exists(roi_path):
        with open(roi_path) as f:
            rois = json.load(f)
        for lane, box in rois.items():
            det.set_roi(lane, tuple(box))
        print(f"[Main] Loaded ROIs from {roi_path}")
    return det


def build_predictor(config: dict):
    from lstm_predictor import TrafficPredictor
    lstm_cfg = config["lstm"]
    return TrafficPredictor(
        model_path=lstm_cfg["model_path"],
        window_size=lstm_cfg["window_size"],
        hidden_size=lstm_cfg["hidden_size"],
        num_layers=lstm_cfg["num_layers"],
        dropout=lstm_cfg.get("dropout", 0.2),
        prediction_steps=lstm_cfg.get("prediction_steps", 5),
    )


def simulate_counts(frame_num: int) -> dict:
    """Generate plausible synthetic counts for simulation-only mode."""
    t = frame_num / 30.0  # seconds
    base = {"N": 5, "S": 4, "E": 6, "W": 3}
    out = {}
    for i, lane in enumerate(("N", "S", "E", "W")):
        noise = int(np.random.normal(0, 1.5))
        wave = int(2 * np.sin(t / 20 + i * 1.5))
        out[lane] = max(0, base[lane] + wave + noise)
    return out


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    config = load_config(args.config)

    from signal_controller import SignalController
    from simulation import IntersectionSimulation
    from utils.metrics import MetricsTracker

    controller = SignalController(config)
    predictor = build_predictor(config)
    sim = IntersectionSimulation(config)
    metrics = MetricsTracker(
        csv_path=config["logging"]["metrics_csv"],
        log_interval=config["logging"]["log_interval"],
    )

    detector = None
    cap = None
    if not args.simulate:
        detector = build_detector(config, args.rois)
        cap = detector.open_source(args.source)

    fps_target = config["simulation"]["fps"]
    prev_time = time.time()
    frame_num = 0
    counts = {"N": 0, "S": 0, "E": 0, "W": 0}
    predictions = {"N": 0.0, "S": 0.0, "E": 0.0, "W": 0.0}

    print("[Main] Starting — press ESC or close window to quit.")

    try:
        while True:
            now = time.time()
            delta = now - prev_time
            prev_time = now

            # --- Detection ---
            if args.simulate:
                counts = simulate_counts(frame_num)
                raw_frame = None
            else:
                ret, raw_frame = cap.read()
                if not ret:
                    if args.loop and cap is not None:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, raw_frame = cap.read()
                    if not ret:
                        print("[Main] Video ended.")
                        break
                counts = detector.detect(raw_frame)

            # --- LSTM prediction ---
            predictor.update(counts)
            pred_multi = predictor.predict()
            predictions = {lane: vals[0] for lane, vals in pred_multi.items()}

            # --- Signal controller ---
            controller.update_counts(counts, predictions)
            controller.tick(delta)
            state = controller.get_state()

            # Emergency check
            for lane, cnt in counts.items():
                if cnt >= config["controller"]["emergency_threshold"]:
                    controller.emergency_extend(lane)

            # --- Metrics ---
            snap = metrics.maybe_log(state.get("cycle", 0), state.get("phase", ""))
            current_metrics = snap or metrics.snapshot(
                state.get("cycle", 0), state.get("phase", "")
            )

            # Record green utilization
            if state.get("stage") == "green":
                occupied = counts.get(state.get("phase", ""), 0) > 0
                metrics.record_green_tick(state.get("phase", ""), delta, occupied)

            # --- Simulation display ---
            running = sim.update(counts, predictions, state, current_metrics)
            if not running:
                break

            # --- Optional: show detection overlay ---
            if raw_frame is not None and args.show_feed:
                annotated = detector.draw_detections(raw_frame)
                cv2.imshow("Detection Feed", annotated)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

            frame_num += 1

    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        sim.quit()
        metrics.close()
        print("[Main] Shutdown complete.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Traffic Management System")
    parser.add_argument("--source", default="0",
                        help="Video file path or webcam index (default: 0)")
    parser.add_argument("--simulate", action="store_true",
                        help="Run in simulation-only mode (no camera/video)")
    parser.add_argument("--config", default="config.yaml",
                        help="Path to config YAML (default: config.yaml)")
    parser.add_argument("--rois", default="data/rois.json",
                        help="Path to ROI JSON file (default: data/rois.json)")
    parser.add_argument("--show-feed", action="store_true",
                        help="Show raw detection feed in a separate window")
    parser.add_argument("--loop", action="store_true",
                        help="Loop video file indefinitely")
    args = parser.parse_args()

    run(args)
