#!/usr/bin/env python3
"""Passive radio-layer Wi-Fi logger.

Runs on the mobile (Windows) laptop you carry around. Samples radio-layer
stats once per second (SSID/BSSID, channel, signal, link bitrate, count of
nearby APs sharing your channel) and writes one row per sample to a CSV.

Does NOT run iperf3 here on purpose -- active throughput tests perturb the
link, so they're kept in a separate script (iperf_client.py) with gaps
between tests, per the proposal's risk mitigation.

Safety check: before logging starts, this script verifies the laptop is
actually associated with the SSID you intended (your phone hotspot), not
some other hostel network that Windows/Linux auto-joined. It refuses to log
if the SSID doesn't match, and records connected_ssid/connected_bssid on
every row so any session that *did* slip onto the wrong network can be
filtered out later instead of silently contaminating the dataset.

Usage:
    python wifi_logger.py --location-id room_1m --distance-m 1 \
        --obstruction none --band-label 2.4GHz --hotspot-ssid "MyHotspot" \
        --mode static --duration 10 --output ../../data/raw/static/room_1m.csv
"""
import argparse
import csv
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from config import RADIO_LOG_COLUMNS, SAMPLE_INTERVAL_SEC  # noqa: E402
from signal_convert import to_estimated_dbm  # noqa: E402

IS_WINDOWS = platform.system().lower().startswith("win")


def _run(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return out.stdout
    except Exception as exc:  # pragma: no cover - best effort CLI parsing
        print(f"[warn] command failed: {cmd} ({exc})", file=sys.stderr)
        return ""


def get_windows_interface_info():
    """Parse `netsh wlan show interfaces` for the active connection."""
    text = _run(["netsh", "wlan", "show", "interfaces"])
    info = {"ssid": None, "bssid": None, "channel": None,
             "signal_pct": None, "bitrate_mbps": None}
    patterns = {
        "ssid": r"^\s*SSID\s*:\s*(.+)$",
        "bssid": r"^\s*BSSID\s*:\s*(.+)$",
        "channel": r"^\s*Channel\s*:\s*(\d+)",
        "signal_pct": r"^\s*Signal\s*:\s*(\d+)%",
        "bitrate_mbps": r"^\s*Receive rate \(Mbps\)\s*:\s*([\d.]+)",
    }
    for line in text.splitlines():
        for key, pat in patterns.items():
            m = re.match(pat, line)
            if m:
                info[key] = m.group(1).strip()
    return info


def get_windows_same_channel_count(channel):
    """Count nearby SSIDs on the same channel via `netsh wlan show networks`."""
    if channel is None:
        return None
    text = _run(["netsh", "wlan", "show", "networks", "mode=Bssid"])
    count = 0
    for line in text.splitlines():
        m = re.match(r"^\s*Channel\s*:\s*(\d+)", line)
        if m and m.group(1).strip() == str(channel):
            count += 1
    return count


def get_linux_interface_info(iface="wlan0"):
    """Parse `nmcli` for the active connection (SSID, BSSID, channel, signal, rate)."""
    text = _run(["nmcli", "-t", "-f", "ACTIVE,SSID,BSSID,CHAN,RATE,SIGNAL", "dev", "wifi"])
    info = {"ssid": None, "bssid": None, "channel": None,
             "signal_dbm": None, "bitrate_mbps": None}
    for line in text.splitlines():
        parts = line.split(":")
        if len(parts) >= 6 and parts[0] == "yes":
            info["ssid"] = parts[1]
            info["bssid"] = parts[2]
            info["channel"] = parts[3]
            rate = parts[4].replace("Mbit/s", "").strip()
            info["bitrate_mbps"] = rate if rate else None
            info["signal_dbm"] = parts[5]  # nmcli SIGNAL is 0-100 quality too
            break
    return info


def get_linux_same_channel_count(channel):
    if channel is None:
        return None
    text = _run(["nmcli", "-t", "-f", "CHAN", "dev", "wifi"])
    chans = [c.strip() for c in text.splitlines() if c.strip()]
    return sum(1 for c in chans if c == str(channel))


def sample_once():
    """Return a dict of raw radio-layer readings for the current instant."""
    if IS_WINDOWS:
        info = get_windows_interface_info()
        same_chan = get_windows_same_channel_count(info.get("channel"))
        signal_raw = info.get("signal_pct")
        signal_type = "percent"
    else:
        info = get_linux_interface_info()
        same_chan = get_linux_same_channel_count(info.get("channel"))
        signal_raw = info.get("signal_dbm")
        signal_type = "percent"  # nmcli SIGNAL column is also 0-100; use `iw` for true dBm if preferred

    return {
        "ssid": info.get("ssid"),
        "bssid": info.get("bssid"),
        "channel": info.get("channel"),
        "signal_raw": signal_raw,
        "signal_type": signal_type,
        "bitrate_mbps": info.get("bitrate_mbps"),
        "aps_same_channel": same_chan,
    }


def verify_connected_to_hotspot(expected_ssid):
    sample = sample_once()
    actual_ssid = sample.get("ssid")
    if not actual_ssid or actual_ssid.strip('"') != expected_ssid.strip('"'):
        print(
            f"[ABORT] Expected to be connected to '{expected_ssid}' but detected "
            f"'{actual_ssid}'. Reconnect to the right network before logging.\n"
            f"  Windows check: netsh wlan show interfaces\n"
            f"  Linux check:   nmcli -f active,ssid,bssid dev wifi",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"[ok] Connected to expected network '{actual_ssid}'. Starting logger.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--location-id", required=True, help="e.g. room_1m, corridor_5m, stairwell_floor2")
    ap.add_argument("--distance-m", type=float, required=True)
    ap.add_argument("--obstruction", required=True,
                     choices=["none", "1_wall", "2_walls", "diff_floor", "body_blocking"])
    ap.add_argument("--band-label", required=True, choices=["2.4GHz", "5GHz"])
    ap.add_argument("--hotspot-ssid", required=True,
                     help="SSID you expect to be connected to; logger aborts if mismatched")
    ap.add_argument("--mode", choices=["static", "walking"], default="static")
    ap.add_argument("--duration", type=float, default=10.0, help="seconds to log")
    ap.add_argument("--interval", type=float, default=SAMPLE_INTERVAL_SEC)
    ap.add_argument("--output", required=True, help="CSV path to write/append")
    args = ap.parse_args()

    verify_connected_to_hotspot(args.hotspot_ssid)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_path.exists()

    n_samples = max(1, int(args.duration / args.interval))
    print(f"Logging {n_samples} samples every {args.interval}s "
          f"({args.mode}, location={args.location_id})...")

    with open(out_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RADIO_LOG_COLUMNS)
        if write_header:
            writer.writeheader()

        for i in range(n_samples):
            s = sample_once()
            try:
                est_dbm = to_estimated_dbm(float(s["signal_raw"]), s["signal_type"]) \
                    if s["signal_raw"] not in (None, "") else None
            except (TypeError, ValueError):
                est_dbm = None

            row = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "location_id": args.location_id,
                "distance_m": args.distance_m,
                "obstruction": args.obstruction,
                "band_label": args.band_label,
                "connected_ssid": s["ssid"],
                "connected_bssid": s["bssid"],
                "channel": s["channel"],
                "signal_metric_raw": s["signal_raw"],
                "signal_metric_type": s["signal_type"],
                "estimated_rssi_dbm": est_dbm,
                "noise_dbm": "",  # fill in if using `iw` on Linux with noise support
                "link_bitrate_mbps": s["bitrate_mbps"],
                "aps_same_channel": s["aps_same_channel"],
            }
            writer.writerow(row)
            f.flush()
            print(f"  [{i+1}/{n_samples}] ssid={row['connected_ssid']} "
                  f"rssi~{row['estimated_rssi_dbm']} chan={row['channel']} "
                  f"bitrate={row['link_bitrate_mbps']}Mbps nearby_aps={row['aps_same_channel']}")
            if i < n_samples - 1:
                time.sleep(args.interval)

    print(f"Done. Wrote samples to {out_path}")


if __name__ == "__main__":
    main()
