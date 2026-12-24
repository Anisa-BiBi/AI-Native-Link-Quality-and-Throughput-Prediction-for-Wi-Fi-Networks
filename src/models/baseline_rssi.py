#!/usr/bin/env python3
"""Baseline: predict throughput from RSSI alone (simple linear fit),
held out by location. This is the bar the real regressors must beat.

Metrics note: tcp_mbps is constant within any single static position (one
throughput reading per position), so a held-out location's test fold can
have ~zero variance in the true values -- R2 computed per-fold on that would
be mathematically degenerate (dividing by ~0). Instead, out-of-fold
predictions from every fold are pooled first, then RMSE/MAE/R2 are computed
once on the combined set, which spans multiple locations and has real variance.

Usage:
    python baseline_rssi.py [--version v1]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from config import DATA_PROCESSED_DIR, RESULTS_DIR  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", default="v1")
    args = ap.parse_args()

    in_path = DATA_PROCESSED_DIR / f"dataset_{args.version}_features.csv"
    if not in_path.exists():
        print(f"{in_path} not found. Run build_features.py first.")
        return

    df = pd.read_csv(in_path).dropna(subset=["estimated_rssi_dbm", "tcp_mbps", "location_id"])
    X = df[["estimated_rssi_dbm"]].values
    y = df["tcp_mbps"].values
    groups = df["location_id"].values

    n_splits = min(5, df["location_id"].nunique())
    if n_splits < 2:
        print("Need at least 2 distinct locations for a held-out-location split.")
        return

    gkf = GroupKFold(n_splits=n_splits)
    oof_pred = np.full_like(y, fill_value=np.nan, dtype=float)
    rows = []
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        model = LinearRegression().fit(X[train_idx], y[train_idx])
        pred = model.predict(X[test_idx])
        oof_pred[test_idx] = pred
        rows.append({
            "fold": fold,
            "model": "baseline_rssi_linear",
            "rmse": float(np.sqrt(mean_squared_error(y[test_idx], pred))),
            "mae": float(mean_absolute_error(y[test_idx], pred)),
            "n_test": len(test_idx),
        })

    metrics_df = pd.DataFrame(rows)
    print("Per-fold RMSE/MAE (R2 omitted here -- unstable on single/low-variance "
          "held-out locations, see pooled R2 below):")
    print(metrics_df)

    overall_rmse = float(np.sqrt(mean_squared_error(y, oof_pred)))
    overall_mae = float(mean_absolute_error(y, oof_pred))
    overall_r2 = float(r2_score(y, oof_pred))
    print(f"\nPooled held-out-location metrics (baseline_rssi_linear): "
          f"rmse={overall_rmse:.3f}, mae={overall_mae:.3f}, r2={overall_r2:.3f}")

    metrics_df = pd.concat([metrics_df, pd.DataFrame([{
        "fold": "pooled", "model": "baseline_rssi_linear",
        "rmse": overall_rmse, "mae": overall_mae, "r2": overall_r2,
        "n_test": len(y),
    }])], ignore_index=True)

    RESULTS_DIR.joinpath("tables").mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "tables" / "model_metrics.csv"
    header = not out_path.exists()
    metrics_df.to_csv(out_path, mode="a", header=header, index=False)
    print(f"Appended baseline metrics to {out_path}")


if __name__ == "__main__":
    main()