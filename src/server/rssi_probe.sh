#!/usr/bin/env bash
# OPTIONAL: passive RSSI/noise probe on the Linux laptop via `iw`, in case
# you want a second, independently-sourced signal reading for cross-checks
# (Linux gives true dBm, unlike Windows' %% quality). Not required if you're
# running solo with the Linux laptop fixed and unattended -- kept here for
# completeness / in case roles change.
#
# Usage:
#   bash rssi_probe.sh <interface> <output_csv> [interval_sec]

IFACE="${1:-wlan0}"
OUT="${2:-../../data/external/linux_rssi_probe.csv}"
INTERVAL="${3:-1}"

mkdir -p "$(dirname "$OUT")"
if [ ! -f "$OUT" ]; then
  echo "timestamp,signal_dbm,bitrate_mbps" > "$OUT"
fi

echo "Probing $IFACE every ${INTERVAL}s. Ctrl+C to stop. Writing to $OUT"
while true; do
  LINE=$(iw dev "$IFACE" link)
  SIGNAL=$(echo "$LINE" | grep -oP "signal:\s*\K-?\d+")
  RATE=$(echo "$LINE" | grep -oP "tx bitrate:\s*\K[\d.]+")
  TS=$(date -u +%Y-%m-%dT%H:%M:%S%z)
  echo "${TS},${SIGNAL},${RATE}" >> "$OUT"
  sleep "$INTERVAL"
done
