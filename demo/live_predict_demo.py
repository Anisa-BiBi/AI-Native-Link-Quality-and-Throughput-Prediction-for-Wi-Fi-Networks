#!/usr/bin/env python3
"""Live demo: sample the current radio link once per second, predict
throughput with the saved regressor, and (optionally) compare it against
an actual short iperf3 measurement.

Usage:
    python live_predict_demo.py --server-ip 192.168.1.1 --model random_forest
"""
import argparse
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "utils"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "logger"))
from config import MODELS_SAVED_DIR  # noqa: E402
from signal_convert import to_estimated_dbm  # noqa: E402
import wifi_logger  # noqa: E402

from src.models.train_regressors import FEATURE_CANDIDATES  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="random_forest",
                     choices=["linear_regression", "random_forest", "xgboost"])
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--interval", type=float, default=1.0)
    args = ap.parse_args()

    model_path = MODELS_SAVED_DIR / "regressors" / f"{args.model}.pkl"
    if not model_path.exists():
        print(f"{model_path} not found. Run train_regressors.py first.")
        return
    model = joblib.load(model_path)

    history = []
    print(f"Live predicting with {args.model} for {args.duration}s "
          f"(Ctrl+C to stop early)...")
    t_end = time.time() + args.duration
    while time.time() < t_end:
        s = wifi_logger.sample_once()
        try:
            est_dbm = to_estimated_dbm(float(s["signal_raw"]), s["signal_type"]) \
                if s["signal_raw"] not in (None, "") else None
        except (TypeError, ValueError):
            est_dbm = None

        row = {
            "estimated_rssi_dbm": est_dbm,
            "link_bitrate_mbps": float(s["bitrate_mbps"]) if s["bitrate_mbps"] else None,
            "aps_same_channel": s["aps_same_channel"],
            "distance_m": None,
            "noise_dbm": None,
        }
        history.append(row)
        # fill rolling/lag features from recent history, defaulting to current value
        recent = pd.DataFrame(history[-5:])
        feat_row = {}
        for col in FEATURE_CANDIDATES:
            base = col.split("_roll_")[0].split("_lag")[0]
            if col in row and row[col] is not None:
                feat_row[col] = row[col]
            elif base in recent.columns:
                feat_row[col] = recent[base].mean()
            else:
                feat_row[col] = 0.0

        X = pd.DataFrame([feat_row])[FEATURE_CANDIDATES].fillna(0)
        pred_mbps = model.predict(X)[0]
        print(f"  rssi~{est_dbm} dBm | bitrate={row['link_bitrate_mbps']}Mbps "
              f"| nearby_aps={row['aps_same_channel']} -> predicted throughput "
              f"= {pred_mbps:.1f} Mbps")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
