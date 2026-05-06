"""LSTM-based traffic flow predictor."""

from collections import deque
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn


LANES = ["N", "S", "E", "W"]


class TrafficLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64,
                 num_layers: int = 2, dropout: float = 0.2,
                 output_steps: int = 5):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_steps = output_steps

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, input_size * output_steps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_size)
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])          # last timestep
        out = self.fc(out)                          # (batch, input_size * output_steps)
        batch = x.size(0)
        return out.view(batch, self.output_steps, x.size(2))


class TrafficPredictor:
    def __init__(self, model_path: str, window_size: int = 10,
                 hidden_size: int = 64, num_layers: int = 2,
                 dropout: float = 0.2, prediction_steps: int = 5,
                 lanes: List[str] = None):
        self.lanes = lanes or LANES
        self.window_size = window_size
        self.prediction_steps = prediction_steps
        self.input_size = len(self.lanes)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = TrafficLSTM(
            input_size=self.input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            output_steps=prediction_steps,
        ).to(self.device)

        self._buffer: deque = deque(maxlen=window_size)
        self._scales = np.ones(self.input_size)   # MinMax scale factors
        self._mins = np.zeros(self.input_size)

        try:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint["model_state"])
            self._scales = np.array(checkpoint.get("scales", self._scales))
            self._mins = np.array(checkpoint.get("mins", self._mins))
            self.model.eval()
            print(f"[Predictor] Loaded weights from {model_path}")
        except (FileNotFoundError, KeyError):
            print(f"[Predictor] No pretrained weights at {model_path} — running untrained.")
            self.model.eval()

    def _to_vec(self, counts: Dict[str, int]) -> np.ndarray:
        return np.array([counts.get(l, 0) for l in self.lanes], dtype=np.float32)

    def _normalize(self, vec: np.ndarray) -> np.ndarray:
        denom = self._scales - self._mins
        denom = np.where(denom == 0, 1.0, denom)
        return (vec - self._mins) / denom

    def _denormalize(self, vec: np.ndarray) -> np.ndarray:
        return vec * (self._scales - self._mins) + self._mins

    def update(self, counts: Dict[str, int]) -> None:
        """Push the latest counts into the sliding window."""
        self._buffer.append(self._normalize(self._to_vec(counts)))

    def predict(self) -> Dict[str, List[float]]:
        """Return predicted counts for the next prediction_steps intervals."""
        if len(self._buffer) < self.window_size:
            # Not enough history yet — return zeros
            return {lane: [0.0] * self.prediction_steps for lane in self.lanes}

        seq = np.stack(list(self._buffer), axis=0)          # (T, features)
        x = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            out = self.model(x).squeeze(0).cpu().numpy()    # (steps, features)

        result: Dict[str, List[float]] = {}
        for i, lane in enumerate(self.lanes):
            preds = [max(0.0, float(self._denormalize(out[s])[i]))
                     for s in range(self.prediction_steps)]
            result[lane] = preds
        return result

    def predict_next(self) -> Dict[str, float]:
        """Convenience: return only the immediate next-step prediction."""
        preds = self.predict()
        return {lane: vals[0] for lane, vals in preds.items()}
