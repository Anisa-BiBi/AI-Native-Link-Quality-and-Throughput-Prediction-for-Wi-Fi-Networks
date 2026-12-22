#!/usr/bin/env python3
"""STRETCH GOAL: LSTM/GRU degradation forecaster on sliding windows,
predicting `degrade_next_5s` (will throughput drop >50% in the next ~5s).

Only attempt this after the conservative goal (clean dataset + regressors
beating the RSSI baseline on held-out locations) is done -- per the
proposal's 1-week plan, this is Day 5+ work, and the proposal's own risk
list says to fall back to gradient boosting on lagged features if the
dataset is too small for a sequence model to learn anything.

Usage:
    python train_forecaster.py [--version v1] [--window 10] [--epochs 20]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from config import DATA_PROCESSED_DIR, MODELS_SAVED_DIR, RESULTS_DIR  # noqa: E402

SEQ_FEATURES = ["estimated_rssi_dbm", "link_bitrate_mbps", "aps_same_channel", "tcp_mbps"]


class DegradeGRU(nn.Module):
    def __init__(self, n_features, hidden=32):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        _, h = self.gru(x)
        return torch.sigmoid(self.head(h[-1])).squeeze(-1)


def make_sequences(df, feature_cols, label_col, window):
    seqs, labels, loc_ids = [], [], []
    for loc, g in df.groupby("location_id"):
        g = g.sort_values("timestamp")
        vals = g[feature_cols].values
        labs = g[label_col].values
        for i in range(len(g) - window):
            seqs.append(vals[i:i + window])
            labels.append(labs[i + window - 1])
            loc_ids.append(loc)
    return np.array(seqs), np.array(labels), np.array(loc_ids)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", default="v1")
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()

    in_path = DATA_PROCESSED_DIR / f"dataset_{args.version}_features.csv"
    if not in_path.exists():
        print(f"{in_path} not found. Run build_features.py first.")
        return

    df = pd.read_csv(in_path, parse_dates=["timestamp"])
    feature_cols = [c for c in SEQ_FEATURES if c in df.columns]
    df = df.dropna(subset=feature_cols + ["degrade_next_5s", "location_id"])

    if df["location_id"].nunique() < 2 or len(df) < args.window * 20:
        print("Not enough data/locations yet for a sequence model. "
              "This is expected early on -- fall back to the gradient-boosted "
              "regressors (train_regressors.py) with lag features for now, "
              "per the proposal's risk mitigation. Revisit once you have "
              "more walking-trace data.")
        return

    X, y, groups = make_sequences(df, feature_cols, "degrade_next_5s", args.window)
    if len(X) == 0:
        print("No sequences could be built (too few rows per location).")
        return

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    # Normalize using train stats only
    mean, std = X[train_idx].mean(axis=(0, 1)), X[train_idx].std(axis=(0, 1)) + 1e-6
    X_norm = (X - mean) / std

    X_train = torch.tensor(X_norm[train_idx], dtype=torch.float32)
    y_train = torch.tensor(y[train_idx], dtype=torch.float32)
    X_test = torch.tensor(X_norm[test_idx], dtype=torch.float32)
    y_test = y[test_idx]

    model = DegradeGRU(n_features=len(feature_cols))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCELoss()

    for epoch in range(args.epochs):
        model.train()
        opt.zero_grad()
        pred = model(X_train)
        loss = loss_fn(pred, y_train)
        loss.backward()
        opt.step()
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(f"  epoch {epoch}: loss={loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        test_pred = (model(X_test).numpy() > 0.5).astype(int)

    metrics = {
        "precision": precision_score(y_test, test_pred, zero_division=0),
        "recall": recall_score(y_test, test_pred, zero_division=0),
        "f1": f1_score(y_test, test_pred, zero_division=0),
        "window_sec": args.window,
    }
    print("Forecaster test metrics:", metrics)

    MODELS_SAVED_DIR.joinpath("forecaster").mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std,
                "feature_cols": feature_cols, "window": args.window},
               MODELS_SAVED_DIR / "forecaster" / "degrade_gru.pt")

    RESULTS_DIR.joinpath("tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(
        RESULTS_DIR / "tables" / "forecaster_metrics.csv", index=False)
    print("Saved forecaster model + metrics.")


if __name__ == "__main__":
    main()
