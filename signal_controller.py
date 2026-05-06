"""Adaptive 4-phase traffic signal controller."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


PHASES = ["N", "S", "E", "W"]


@dataclass
class PhaseState:
    phase: str
    green_time: float
    elapsed: float = 0.0
    stage: str = "green"   # green | yellow | clearance


class SignalController:
    """
    Cycles through N→S→E→W phases.  Green duration is demand-proportional;
    yellow and all-red clearance are fixed.
    """

    def __init__(self, config: dict):
        ctrl = config.get("controller", {})
        self.min_green: float = ctrl.get("min_green", 10)
        self.max_green: float = ctrl.get("max_green", 90)
        self.yellow_time: float = ctrl.get("yellow_time", 3)
        self.clearance_time: float = ctrl.get("clearance_time", 2)
        self.base_green: float = ctrl.get("base_green", 20)
        self.pred_weight: float = ctrl.get("prediction_weight", 0.4)
        self.emergency_threshold: int = ctrl.get("emergency_threshold", 20)

        self._phase_idx: int = 0
        self._current: Optional[PhaseState] = None
        self._counts: Dict[str, int] = {p: 0 for p in PHASES}
        self._predictions: Dict[str, float] = {p: 0.0 for p in PHASES}
        self._cycle_count: int = 0
        self._emergency_queue: List[str] = []
        self._skipped: Dict[str, bool] = {p: False for p in PHASES}

        self._advance_phase()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_phase_duration(self, counts: Dict[str, int],
                                predictions: Dict[str, float]) -> Dict[str, float]:
        """Return computed green time for every phase."""
        durations = {}
        for phase in PHASES:
            c = counts.get(phase, 0)
            p = predictions.get(phase, 0.0)
            raw = self.base_green + (c + self.pred_weight * p)
            durations[phase] = float(
                max(self.min_green, min(self.max_green, raw))
            )
        return durations

    def tick(self, delta_time: float) -> None:
        """Advance controller by delta_time seconds."""
        if self._current is None:
            return

        self._current.elapsed += delta_time
        limit = self._stage_limit()

        if self._current.elapsed >= limit:
            self._current.elapsed = 0.0
            if self._current.stage == "green":
                self._current.stage = "yellow"
            elif self._current.stage == "yellow":
                self._current.stage = "clearance"
            else:
                self._advance_phase()

    def update_counts(self, counts: Dict[str, int],
                      predictions: Dict[str, float]) -> None:
        """Feed new detection counts and LSTM predictions."""
        self._counts = counts
        self._predictions = predictions

    def emergency_extend(self, lane_id: str) -> None:
        """Immediately extend green for the given lane if it is active."""
        if self._current and self._current.phase == lane_id \
                and self._current.stage == "green":
            self._current.green_time = min(
                self._current.green_time + 15, self.max_green
            )
        else:
            if lane_id not in self._emergency_queue:
                self._emergency_queue.append(lane_id)

    def get_state(self) -> dict:
        """Return a snapshot suitable for the UI and metrics logger."""
        if self._current is None:
            return {}
        signals = {}
        for phase in PHASES:
            if phase == self._current.phase:
                signals[phase] = self._current.stage   # green / yellow / clearance
            else:
                signals[phase] = "red"

        return {
            "phase": self._current.phase,
            "stage": self._current.stage,
            "green_time": self._current.green_time,
            "elapsed": self._current.elapsed,
            "remaining": max(0.0, self._stage_limit() - self._current.elapsed),
            "signals": signals,
            "cycle": self._cycle_count,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _stage_limit(self) -> float:
        stage = self._current.stage
        if stage == "green":
            return self._current.green_time
        if stage == "yellow":
            return self.yellow_time
        return self.clearance_time

    def _advance_phase(self) -> None:
        # Handle emergency queue first
        if self._emergency_queue:
            next_phase = self._emergency_queue.pop(0)
        else:
            # Cycle; skip phases with zero vehicles (after the first cycle)
            attempts = 0
            while attempts < len(PHASES):
                self._phase_idx = (self._phase_idx + 1) % len(PHASES)
                candidate = PHASES[self._phase_idx]
                if self._cycle_count == 0 or self._counts.get(candidate, 0) > 0:
                    break
                attempts += 1
            next_phase = PHASES[self._phase_idx]
            if next_phase == PHASES[0]:
                self._cycle_count += 1

        durations = self.compute_phase_duration(self._counts, self._predictions)
        green = durations.get(next_phase, self.base_green)

        # Check emergency threshold
        if self._counts.get(next_phase, 0) >= self.emergency_threshold:
            green = self.max_green

        self._current = PhaseState(
            phase=next_phase,
            green_time=green,
        )
