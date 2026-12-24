#!/usr/bin/env python3
"""Concatenate all raw session CSVs, merge radio + throughput logs, standardize
units, and write the versioned processed dataset.

Merge strategy: radio logging and the throughput test run sequentially (not
simultaneously) at the same static position, so a tight timestamp match would
miss almost everything. Instead, each throughput reading represents the
whole position it was taken at, so it's averaged (if there are repeats) and
joined onto every radio row sharing the same position identity.

Usage:
    python clean_merge.py [--version v1]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from config import DATA_RAW_DIR, DATA_PROCESSED_DIR, RADIO_LOG_COLUMNS  # noqa: E402


def load_all_csvs(pattern_dirs):
    frames = []
    for d in pattern_dirs:
        for csv_path in sorted(Path(d).glob("*.csv")):
            df = pd.read_csv(csv_path)
            df["__source_file"] = csv_path.name
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def is_radio_log(df):
    return set(RADIO_LOG_COLUMNS).issubset(df.columns)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", default="v1")
    args = ap.parse_args()

    scenario_dirs = [DATA_RAW_DIR / s for s in ("static", "walking", "interference")]
    all_df = load_all_csvs(scenario_dirs)

    if all_df.empty:
        print("No raw CSVs found yet under data/raw/. Run some sessions first.")
        return

    all_df["timestamp"] = pd.to_datetime(all_df["timestamp"], errors="coerce", utc=True)

    radio_df = all_df[all_df.columns.intersection(RADIO_LOG_COLUMNS)].dropna(
        subset=["estimated_rssi_dbm"], how="all"
    ) if "estimated_rssi_dbm" in all_df.columns else pd.DataFrame()

    throughput_df = all_df[all_df.columns.intersection(
        ["timestamp", "location_id", "distance_m", "obstruction", "band_label",
         "tcp_mbps", "udp_mbps", "jitter_ms", "udp_packet_loss_pct",
         "ping_latency_ms_avg", "ping_latency_ms_jitter"]
    )].dropna(subset=["tcp_mbps"], how="all") if "tcp_mbps" in all_df.columns else pd.DataFrame()

    if radio_df.empty or throughput_df.empty:
        print(f"Found {len(radio_df)} radio rows and {len(throughput_df)} throughput rows "
              "-- need both kinds of logs to merge. Saving whichever side is present as-is.")
        merged = radio_df if not radio_df.empty else throughput_df
    else:
        radio_df = radio_df.sort_values("timestamp")
        throughput_df = throughput_df.sort_values("timestamp")
        group_keys = ["location_id", "distance_m", "obstruction", "band_label"]
        throughput_agg_cols = [c for c in throughput_df.columns
                                if c not in group_keys + ["timestamp"]]
        throughput_agg = (
            throughput_df.groupby(group_keys, as_index=False)[throughput_agg_cols]
            .mean(numeric_only=True)
        )
        merged = pd.merge(
            radio_df, throughput_agg,
            on=group_keys, how="left",
        )

    merged = merged.drop_duplicates()

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_PROCESSED_DIR / f"dataset_{args.version}.csv"
    merged.to_csv(out_path, index=False)
    print(f"Wrote {len(merged)} merged rows to {out_path}")
    if "location_id" in merged.columns:
        print(f"Distinct locations: {merged['location_id'].nunique()}")


if __name__ == "__main__":
    main()