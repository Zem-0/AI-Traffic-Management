"""Generates synthetic traffic time-series data for LSTM training."""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import argparse
import os


LANES = ["N", "S", "E", "W"]


def _rush_hour_multiplier(hour: float) -> float:
    """Return a traffic density multiplier based on hour of day."""
    peaks = [(8.0, 2.5, 1.0), (17.5, 3.0, 1.2)]  # (center, amplitude, width_scale)
    val = 1.0
    for center, amp, scale in peaks:
        val += amp * np.exp(-((hour - center) ** 2) / (2 * scale**2))
    return val


def generate_day(
    date: datetime,
    interval_seconds: int = 30,
    base_count: int = 5,
    noise_std: float = 1.5,
    seed: int = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []
    t = date.replace(hour=0, minute=0, second=0, microsecond=0)
    end = t + timedelta(days=1)

    lane_offsets = {"N": 0.0, "S": 0.3, "E": -0.2, "W": 0.1}  # phase diversity

    while t < end:
        hour = t.hour + t.minute / 60.0
        row = {"timestamp": t}
        for lane in LANES:
            multiplier = _rush_hour_multiplier(hour + lane_offsets[lane])
            count = base_count * multiplier + rng.normal(0, noise_std)
            row[f"lane_{lane}_count"] = max(0, int(round(count)))
        records.append(row)
        t += timedelta(seconds=interval_seconds)

    return pd.DataFrame(records)


def generate_dataset(
    days: int = 30,
    interval_seconds: int = 30,
    output_path: str = "data/synthetic_traffic.csv",
    seed: int = 42,
) -> pd.DataFrame:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    start = datetime(2025, 1, 1)
    frames = []
    for d in range(days):
        day = start + timedelta(days=d)
        frames.append(generate_day(day, interval_seconds=interval_seconds, seed=seed + d))

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df):,} rows -> {output_path}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic traffic data")
    parser.add_argument("--days", type=int, default=30, help="Number of days to simulate")
    parser.add_argument("--interval", type=int, default=30, help="Sample interval in seconds")
    parser.add_argument("--output", default="data/synthetic_traffic.csv", help="Output CSV path")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_dataset(
        days=args.days,
        interval_seconds=args.interval,
        output_path=args.output,
        seed=args.seed,
    )
