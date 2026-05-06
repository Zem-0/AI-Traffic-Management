"""Train the LSTM traffic flow predictor on synthetic or real CSV data."""

import argparse
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — no window, no blocking
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from lstm_predictor import TrafficLSTM


LANES = ["N", "S", "E", "W"]
COLUMNS = [f"lane_{l}_count" for l in LANES]


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_sequences(csv_path: str, window: int, pred_steps: int):
    df = pd.read_csv(csv_path)
    for col in COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Column {col} not found in {csv_path}")

    data = df[COLUMNS].values.astype(np.float32)

    scaler = MinMaxScaler()
    data_norm = scaler.fit_transform(data)

    X, y = [], []
    for i in range(len(data_norm) - window - pred_steps + 1):
        X.append(data_norm[i : i + window])
        y.append(data_norm[i + window : i + window + pred_steps])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    return X, y, scaler


def split(X, y, ratio=0.8):
    n = int(len(X) * ratio)
    return X[:n], y[:n], X[n:], y[n:]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(
    csv_path: str = "data/synthetic_traffic.csv",
    model_out: str = "models/traffic_lstm.pth",
    window: int = 10,
    pred_steps: int = 5,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
    lr: float = 1e-3,
    epochs: int = 100,
    batch_size: int = 64,
    patience: int = 10,
):
    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    X, y, scaler = load_sequences(csv_path, window, pred_steps)
    X_train, y_train, X_val, y_val = split(X, y)
    print(f"Train: {len(X_train):,}  Val: {len(X_val):,}")

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size)

    model = TrafficLSTM(
        input_size=len(LANES),
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        output_steps=pred_steps,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    no_improve = 0
    train_losses, val_losses = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        t_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            t_loss += loss.item() * len(xb)
        t_loss /= len(train_ds)

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                v_loss += criterion(model(xb), yb).item() * len(xb)
        v_loss /= len(val_ds)

        train_losses.append(t_loss)
        val_losses.append(v_loss)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{epochs}  train={t_loss:.5f}  val={v_loss:.5f}")

        if v_loss < best_val:
            best_val = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stop at epoch {epoch} (patience={patience})")
                break

    torch.save(
        {
            "model_state": best_state,
            "scales": scaler.data_max_.astype(np.float32),
            "mins": scaler.data_min_.astype(np.float32),
            "config": {
                "input_size": len(LANES),
                "hidden_size": hidden_size,
                "num_layers": num_layers,
                "dropout": dropout,
                "output_steps": pred_steps,
                "window_size": window,
            },
        },
        model_out,
    )
    print(f"Best val loss: {best_val:.5f}  →  saved to {model_out}")

    _plot_losses(train_losses, val_losses)


def _plot_losses(train_losses, val_losses):
    plt.figure(figsize=(9, 4))
    plt.plot(train_losses, label="Train MSE")
    plt.plot(val_losses, label="Val MSE")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("LSTM Training Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig("models/training_curve.png", dpi=120)
    plt.close()
    print("Saved training curve -> models/training_curve.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LSTM traffic predictor")
    parser.add_argument("--data", default="data/synthetic_traffic.csv")
    parser.add_argument("--model-out", default="models/traffic_lstm.pth")
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--pred-steps", type=int, default=5)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()

    train(
        csv_path=args.data,
        model_out=args.model_out,
        window=args.window,
        pred_steps=args.pred_steps,
        hidden_size=args.hidden,
        num_layers=args.layers,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        patience=args.patience,
    )
