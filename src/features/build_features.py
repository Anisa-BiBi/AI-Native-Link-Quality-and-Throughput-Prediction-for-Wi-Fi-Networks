#!/usr/bin/env python3
"""Add rolling-window, lag features, and the stretch-goal degradation label
to the processed dataset.

Usage:
    python build_features.py [--version v1]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from config import DATA_PROCESSED_DIR  # noqa: E402

ROLL_WINDOW = 5     # ~5 one-second samples
DEGRADE_HORIZON = 5  # look 5 samples (~5s) ahead
DEGRADE_DROP_FRAC = 0.5  # ">50% drop" per proposal


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", default="v1")
    args = ap.parse_args()

    in_path = DATA_PROCESSED_DIR / f"dataset_{args.version}.csv"
    if not in_path.exists():
        print(f"{in_path} not found. Run clean_merge.py first.")
        return

    df = pd.read_csv(in_path, parse_dates=["timestamp"])
    df = df.sort_values(["location_id", "timestamp"]).reset_index(drop=True)

    group = df.groupby("location_id", group_keys=False)

    # Rolling features (smooth out 1s noise)
    for col in ["estimated_rssi_dbm", "link_bitrate_mbps", "aps_same_channel", "tcp_mbps"]:
        if col in df.columns:
            df[f"{col}_roll_mean"] = group[col].transform(
                lambda s: s.rolling(ROLL_WINDOW, min_periods=1).mean())
            df[f"{col}_roll_std"] = group[col].transform(
                lambda s: s.rolling(ROLL_WINDOW, min_periods=1).std())

    # Lag features (t-1, t-2)
    for col in ["estimated_rssi_dbm", "link_bitrate_mbps", "tcp_mbps"]:
        if col in df.columns:
            df[f"{col}_lag1"] = group[col].shift(1)
            df[f"{col}_lag2"] = group[col].shift(2)

    # Stretch-goal label: will throughput drop >50% within the next N samples?
    if "tcp_mbps" in df.columns:
        def make_label(s):
            future_min = s.shift(-1).rolling(DEGRADE_HORIZON, min_periods=1).min().shift(
                -(DEGRADE_HORIZON - 1))
            return (future_min < s * (1 - DEGRADE_DROP_FRAC)).astype(float)

        df["degrade_next_5s"] = group["tcp_mbps"].transform(make_label)

    out_path = DATA_PROCESSED_DIR / f"dataset_{args.version}_features.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows with engineered features to {out_path}")


if __name__ == "__main__":
    main()
