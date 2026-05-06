"""Traffic signal performance metrics tracker."""

import csv
import os
import time
from collections import defaultdict
from typing import Dict, List, Optional


class MetricsTracker:
    def __init__(self, csv_path: str = "data/metrics_log.csv", log_interval: float = 30):
        self.csv_path = csv_path
        self.log_interval = log_interval
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)

        self._last_log = time.time()
        self._cycle_greens: Dict[str, float] = defaultdict(float)
        self._cycle_occupied: Dict[str, float] = defaultdict(float)
        self._vehicles_cleared: int = 0
        self._wait_samples: List[float] = []
        self._lstm_errors: List[float] = []
        self._cycle_start = time.time()

        self._writer: Optional[csv.DictWriter] = None
        self._file = None
        self._init_csv()

    def _init_csv(self) -> None:
        write_header = not os.path.exists(self.csv_path)
        self._file = open(self.csv_path, "a", newline="")
        fieldnames = [
            "timestamp", "cycle", "phase",
            "avg_wait_s", "throughput_veh_per_min",
            "green_utilization", "prediction_mae", "cycle_efficiency",
        ]
        self._writer = csv.DictWriter(self._file, fieldnames=fieldnames)
        if write_header:
            self._writer.writeheader()
            self._file.flush()

    # ------------------------------------------------------------------

    def record_green_tick(self, phase: str, delta: float,
                          occupied: bool) -> None:
        """Call each simulation tick while a phase is in green."""
        self._cycle_greens[phase] += delta
        if occupied:
            self._cycle_occupied[phase] += delta

    def record_vehicle_cleared(self, count: int = 1) -> None:
        self._vehicles_cleared += count

    def record_wait(self, seconds: float) -> None:
        self._wait_samples.append(seconds)

    def record_prediction_error(self, actual: float, predicted: float) -> None:
        self._lstm_errors.append(abs(actual - predicted))

    def snapshot(self, cycle: int, phase: str) -> dict:
        """Compute and return current metric values."""
        elapsed_min = max((time.time() - self._cycle_start) / 60, 1e-6)
        total_green = sum(self._cycle_greens.values()) or 1.0
        total_occupied = sum(self._cycle_occupied.values())

        avg_wait = (sum(self._wait_samples) / len(self._wait_samples)
                    if self._wait_samples else 0.0)
        throughput = self._vehicles_cleared / elapsed_min
        utilization = total_occupied / total_green
        mae = (sum(self._lstm_errors) / len(self._lstm_errors)
               if self._lstm_errors else 0.0)
        # Cycle efficiency: ratio of occupied green to total cycle time
        total_cycle = time.time() - self._cycle_start
        efficiency = total_occupied / total_cycle if total_cycle > 0 else 0.0

        return {
            "avg_wait_s": round(avg_wait, 2),
            "throughput_veh_per_min": round(throughput, 2),
            "green_utilization": round(utilization, 3),
            "prediction_mae": round(mae, 3),
            "cycle_efficiency": round(efficiency, 3),
        }

    def maybe_log(self, cycle: int, phase: str) -> Optional[dict]:
        """Log to CSV if log_interval has elapsed; return metrics or None."""
        now = time.time()
        if now - self._last_log < self.log_interval:
            return None
        self._last_log = now
        snap = self.snapshot(cycle, phase)
        if self._writer:
            self._writer.writerow({
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "cycle": cycle,
                "phase": phase,
                **snap,
            })
            self._file.flush()
        return snap

    def close(self) -> None:
        if self._file:
            self._file.close()
