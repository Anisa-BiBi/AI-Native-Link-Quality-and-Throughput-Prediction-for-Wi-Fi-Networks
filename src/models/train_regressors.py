#!/usr/bin/env python3
"""Train Linear Regression, Random Forest, and XGBoost on all features,
held out by location, and report feature importance for the tree models.

Metrics note: tcp_mbps is constant within any single static position (one
throughput reading per position), so a held-out location's test fold can
have ~zero variance in the true values -- averaging per-fold R2 would be
mathematically degenerate there (dividing by ~0). Instead, out-of-fold
predictions from every fold are pooled first, then RMSE/MAE/R2 are computed
once on the combined set, which spans multiple locations and has real variance.

Usage:
    python train_regressors.py [--version v1]
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from config import DATA_PROCESSED_DIR, MODELS_SAVED_DIR, RESULTS_DIR  # noqa: E402

FEATURE_CANDIDATES = [
    "estimated_rssi_dbm", "link_bitrate_mbps", "aps_same_channel",
    "distance_m", "noise_dbm",
    "estimated_rssi_dbm_roll_mean", "estimated_rssi_dbm_roll_std",
    "link_bitrate_mbps_roll_mean", "link_bitrate_mbps_roll_std",
    "aps_same_channel_roll_mean",
    "estimated_rssi_dbm_lag1", "estimated_rssi_dbm_lag2",
    "link_bitrate_mbps_lag1", "link_bitrate_mbps_lag2",
]

MODELS = {
    "linear_regression": LinearRegression(),
    "random_forest": RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42),
    "xgboost": XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", default="v1")
    args = ap.parse_args()

    in_path = DATA_PROCESSED_DIR / f"dataset_{args.version}_features.csv"
    if not in_path.exists():
        print(f"{in_path} not found. Run build_features.py first.")
        return

    df = pd.read_csv(in_path)
    # Only keep a candidate feature if it actually has at least some real data --
    # e.g. noise_dbm is always blank on Windows (no `iw`-style noise reading),
    # so requiring it in dropna() would silently wipe out the whole dataset.
    feature_cols = [c for c in FEATURE_CANDIDATES if c in df.columns and df[c].notna().any()]
    df = df.dropna(subset=feature_cols + ["tcp_mbps", "location_id"])

    X = df[feature_cols].values
    y = df["tcp_mbps"].values
    groups = df["location_id"].values

    n_splits = min(5, df["location_id"].nunique())
    if n_splits < 2:
        print("Need at least 2 distinct locations for a held-out-location split.")
        return
    gkf = GroupKFold(n_splits=n_splits)

    metric_rows = []
    importances = {}

    for name, model in MODELS.items():
        oof_pred = np.full_like(y, fill_value=np.nan, dtype=float)
        for train_idx, test_idx in gkf.split(X, y, groups):
            m = model.__class__(**model.get_params())
            m.fit(X[train_idx], y[train_idx])
            pred = m.predict(X[test_idx])
            oof_pred[test_idx] = pred

        overall_rmse = float(np.sqrt(mean_squared_error(y, oof_pred)))
        overall_mae = float(mean_absolute_error(y, oof_pred))
        overall_r2 = float(r2_score(y, oof_pred))

        metric_rows.append({
            "model": name,
            "rmse_mean": overall_rmse,
            "mae_mean": overall_mae,
            "r2_mean": overall_r2,
            "n_folds": n_splits,
        })

        # Refit on everything for the saved artifact + feature importance
        final_model = model.__class__(**model.get_params())
        final_model.fit(X, y)
        MODELS_SAVED_DIR.joinpath("regressors").mkdir(parents=True, exist_ok=True)
        joblib.dump(final_model, MODELS_SAVED_DIR / "regressors" / f"{name}.pkl")

        if hasattr(final_model, "feature_importances_"):
            importances[name] = dict(zip(feature_cols, final_model.feature_importances_.tolist()))

    metrics_df = pd.DataFrame(metric_rows)
    print(metrics_df)

    RESULTS_DIR.joinpath("tables").mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "tables" / "model_metrics.csv"
    header = not out_path.exists()
    metrics_df.rename(columns={"rmse_mean": "rmse", "mae_mean": "mae", "r2_mean": "r2"}) \
        .assign(fold="all", n_test=len(y)) \
        .to_csv(out_path, mode="a", header=header, index=False)
    print(f"Appended regressor metrics to {out_path}")

    if importances:
        imp_df = pd.DataFrame(importances).fillna(0)
        imp_path = RESULTS_DIR / "tables" / "feature_importance.csv"
        imp_df.to_csv(imp_path)
        print(f"Wrote feature importances to {imp_path}")

    print(f"Saved trained models to {MODELS_SAVED_DIR / 'regressors'}")


if __name__ == "__main__":
    main()