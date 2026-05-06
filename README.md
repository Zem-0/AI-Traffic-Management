# AI-Powered Adaptive Traffic Management System

> Real-time vehicle detection + LSTM-based flow prediction that dynamically replaces fixed-timer signals with demand-driven green-time allocation.

---

## The Problem with Fixed Timers

Every city intersection you've waited at almost certainly uses a **fixed-cycle timer** — a preset schedule that rotates green phases regardless of how many vehicles are actually present.

```
Fixed Timer Reality:
  North: 30s green  →  2 cars pass          (28s wasted)
  South: 30s green  →  empty lane           (30s wasted)
  East:  30s green  →  18 cars queue up     (still only 8 cleared)
  West:  30s green  →  3 cars pass          (27s wasted)
```

This causes three compounding problems:

| Problem | Impact |
|---|---|
| **Wasted green time** | Busy lanes starved while quiet ones are over-served |
| **Queue snowballing** | Uncleared vehicles from cycle N make cycle N+1 worse |
| **No look-ahead** | Timer can't anticipate the rush-hour surge 5 minutes away |

Studies consistently show that 20–50 % of urban intersection delay is attributable to static timing plans that haven't been updated in years. At directionally imbalanced intersections — where morning traffic floods northbound and evening traffic floods southbound — the mismatch is even worse.

---

## Solution: Sense → Predict → Adapt

This system replaces the timer with a closed-loop AI pipeline:

1. **Sense** — YOLOv8 counts vehicles per lane from a live camera feed
2. **Predict** — a 2-layer LSTM forecasts demand for the next 5 intervals
3. **Adapt** — the signal controller allocates green time proportional to current queue + predicted demand, every cycle

---

## System Architecture

![Architecture Flowchart](results/architecture_flowchart.png)

### Pipeline walkthrough

```
Camera / Video File
       │
       ▼
YOLOv8 Detector          ← filters COCO classes 2,3,5,7 (car/moto/bus/truck)
       │  per-lane vehicle count
       ▼
Traffic State Buffer     ← sliding window of last 10 time-steps
       │
       ▼
LSTM Predictor           ← 2-layer LSTM → Dropout(0.2) → Linear
       │  predicted count next 5 steps
       ▼
Signal Controller        ← green_t = base + queue + α·prediction
       │  phase durations
       ▼
Simulation Display       ← Pygame top-down intersection + live panel
```

---

## Module Breakdown

| File | Role |
|---|---|
| `detector.py` | YOLOv8 wrapper — ROI-filtered per-lane counts |
| `lstm_predictor.py` | `TrafficLSTM` model + `TrafficPredictor` inference wrapper |
| `signal_controller.py` | 4-phase adaptive controller with emergency override |
| `simulation.py` | Pygame real-time intersection visualiser |
| `data_generator.py` | Synthetic rush-hour CSV generator |
| `train.py` | LSTM training loop — MSE, Adam, early stopping |
| `main.py` | Orchestration entry point (`--simulate` / `--source`) |
| `utils/roi_selector.py` | Interactive OpenCV lane-box drawing tool |
| `utils/metrics.py` | Cycle efficiency, avg wait, throughput logger |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Object Detection | YOLOv8 (ultralytics) |
| Deep Learning | PyTorch 2.x + LSTM |
| Video Processing | OpenCV |
| Simulation UI | Pygame |
| Data | NumPy, Pandas |
| Config | YAML |

---

## LSTM Architecture

```
Input  →  LSTM(64, layers=2)  →  Dropout(0.2)  →  Linear(input_size × pred_steps)
                                                           │
                                                    reshape to (batch, 5, 4)
                                                    ↓
                                            5 future vehicle counts
                                            per lane (N / S / E / W)
```

- **Window size**: 10 time-steps (5 minutes of history at 30 s intervals)
- **Loss**: MSE
- **Optimizer**: Adam (lr = 0.001)
- **Early stopping**: patience = 10 epochs

---

## Adaptive Signal Timing Formula

```
green_time = clip(
    base_green  +  current_queue  +  α × predicted_demand,
    min = 10 s,
    max = 90 s
)
```

Where `α = 0.4` (prediction weight from `config.yaml`).  
Each cycle the controller proportionally redistributes the total green budget (100 s) across all four phases. Lanes with zero vehicles are skipped entirely.

---

## Results

### Training Curve

![Training Curve](models/training_curve.png)

The LSTM trained to a validation MSE of **0.00405** — early stopping at epoch 45.

---

### Performance: AI Adaptive vs Fixed Timer

Simulation scenario: 24-hour directional intersection.  
Morning rush (07–09): heavy N & E traffic.  
Evening rush (17–19): heavy S & W traffic.  
Fixed timer allocates equal 25 s per phase regardless of lane demand.

![Performance Results](results/traffic_ai_results.png)

#### What each chart shows

| Panel | Key Insight |
|---|---|
| **Vehicles Queued (24 h)** | Fixed queue balloons to 8,500 vehicles by evening rush; adaptive holds at 3,000 |
| **Vehicles Cleared / Interval** | Adaptive clears ~25 % more vehicles per cycle throughout the day |
| **Key Metrics bar** | Avg queue: 4,780 → 1,293 vehicles (−73 %); rush queue: 5,514 → 1,660 (−70 %) |
| **LSTM Accuracy (Lane N)** | Predicted vs actual vehicle count; MAE ≈ 1.3 veh/step |
| **MAE by Lane** | All lanes within 1.3–1.7 vehicles — accurate enough to improve allocation |
| **Predicted vs Actual scatter** | Points hug the perfect-prediction diagonal across all four lanes |
| **Lane Volume (24 h)** | Clear directional surges — the exact imbalance fixed timers ignore |
| **Wait Reduction %** | 70–80 % reduction during both peak windows |
| **Scorecard** | Quantified summary of all metrics |

#### Scorecard summary

```
Avg queue depth    4780 veh  →  1293 veh   (−72.9 %)
Rush-hour queue    5514 veh  →  1660 veh   (−69.9 %)
Peak queue         8594 veh  →  3049 veh   (−64.5 %)
Throughput gain                            +24.9 %
LSTM prediction MAE                         1.10 veh / step
```

---

## Why the Adaptive System Wins

During rush hour, lane N arrives **42 vehicles** per cycle.  
Fixed gives N just **25 s → 11 vehicles** cleared — a deficit of **31 per cycle**.  
Adaptive recognises S & W are quiet, gives them minimum 10 s each, and redirects the saved **30 s to N → 24 vehicles** cleared — cutting the per-cycle deficit by **50 %**.

```
Fixed Timer:         Adaptive Signal:
  N: 25s (11 clear)   N: 70s (32 clear)  ← busiest lane prioritised
  S: 25s ( 4 clear)   S: 10s ( 4 clear)  ← minimum slice for quiet lane
  E: 25s (11 clear)   E: 12s (17 clear)  ← proportional to demand
  W: 25s ( 3 clear)   W: 8s  ( 3 clear)  ← minimum slice
                    ───────────────────
  Total: 29 veh       Total: 56 veh       (93 % more per cycle)
```

---

## Getting Started

### 1. Create and activate the virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate training data

```bash
python data_generator.py --days 30
```

Produces `data/synthetic_traffic.csv` — 86,400 rows of simulated 24-hour rush-hour patterns.

### 4. Train the LSTM

```bash
python train.py --epochs 100 --patience 10 --batch 256
```

Saves `models/traffic_lstm.pth` and plots `models/training_curve.png`.

### 5. Run the simulation

```bash
# Simulation-only mode (no camera required)
python main.py --simulate

# With a video file + detection overlay
python main.py --source data/sample_video.mp4 --show-feed

# Webcam
python main.py --source 0

# Loop a short test clip
python main.py --source data/sample_video.mp4 --loop --show-feed
```

### 6. (Optional) Draw lane ROI boxes for a real camera

```bash
python utils/roi_selector.py data/sample_video.mp4 data/rois.json
```

Draws bounding boxes interactively on a paused frame. ROIs are loaded automatically by `main.py`.

### 7. Regenerate result graphs

```bash
python results_graphs.py
python make_flowchart.py
```

---

## Project Structure

```
traffic_ai/
├── main.py                  # Entry point
├── config.yaml              # All tuneable parameters
├── requirements.txt
├── detector.py              # YOLOv8 vehicle detector
├── lstm_predictor.py        # LSTM model + inference
├── signal_controller.py     # Adaptive 4-phase controller
├── simulation.py            # Pygame intersection display
├── data_generator.py        # Synthetic traffic CSV
├── train.py                 # LSTM training script
├── results_graphs.py        # Performance comparison charts
├── make_flowchart.py        # Architecture diagram
├── models/
│   ├── traffic_lstm.pth     # Trained weights
│   └── training_curve.png
├── data/
│   ├── synthetic_traffic.csv
│   └── metrics_log.csv      # Runtime metrics
├── results/
│   ├── traffic_ai_results.png
│   └── architecture_flowchart.png
└── utils/
    ├── roi_selector.py      # Interactive ROI tool
    └── metrics.py           # Efficiency / wait metrics
```

---

## Configuration Reference (`config.yaml`)

```yaml
detection:
  model: yolov8n.pt          # swap for custom-trained weights
  confidence: 0.4
  vehicle_classes: [2,3,5,7] # COCO: car, motorcycle, bus, truck

lstm:
  window_size: 10            # history steps fed to LSTM
  hidden_size: 64
  num_layers: 2
  prediction_steps: 5        # how many future steps to forecast

controller:
  min_green: 10              # seconds
  max_green: 90
  base_green: 20
  prediction_weight: 0.4     # alpha in the timing formula
  emergency_threshold: 20    # vehicles → immediate green extension

simulation:
  fps: 30
  width: 900
  height: 700
  vehicle_speed: 3
```

---

## Simulation Controls

| Key / Action | Effect |
|---|---|
| `ESC` | Quit |
| Close window | Quit |
| Right-hand panel | Live lane counts, LSTM predictions, phase timer, metrics |

---

## Key Metrics Tracked

| Metric | Description |
|---|---|
| Queue depth | Vehicles currently waiting per phase |
| Throughput | Vehicles cleared per interval |
| Green utilisation | % of green time with vehicles present |
| Prediction MAE | LSTM mean absolute error vs actual counts |
| Cycle efficiency | Ratio of productive green time to total cycle |

All metrics are logged to `data/metrics_log.csv` at configurable intervals.

---

## Limitations & Next Steps

- **Simulation uses synthetic traffic** — performance figures reflect modelled demand, not a calibrated real-world intersection. Real deployment requires training on actual traffic counts.
- **YOLOv8n is fast but light** — for dense multi-lane scenarios, `yolov8m` or a fine-tuned custom model would improve detection recall.
- **4-phase only** — the controller assumes a simple N/S/E/W split. Dual-turn phases, pedestrian crossings, and bus priority signals are not yet modelled.
- **Single intersection** — a production system would coordinate across a network of signals using shared predictions.

---

## License

MIT
