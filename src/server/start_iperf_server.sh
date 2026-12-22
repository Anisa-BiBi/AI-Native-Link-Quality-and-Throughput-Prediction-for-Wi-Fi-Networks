#!/usr/bin/env bash
# Starts the iperf3 server on the fixed Linux laptop and leaves it running.
# Run this once per session, after connecting this laptop to the phone
# hotspot (and verifying with `nmcli -f active,ssid,bssid dev wifi`
# or `iw dev wlan0 link` that it's on the right network).
#
# Usage:
#   bash start_iperf_server.sh [port]

PORT="${1:-5201}"

echo "Checking current Wi-Fi association..."
nmcli -f active,ssid,bssid,chan dev wifi 2>/dev/null | grep -i "^yes" \
  || echo "[warn] couldn't confirm active connection via nmcli -- check manually with 'iw dev wlan0 link'"

echo "Starting iperf3 server on port ${PORT} (Ctrl+C to stop)..."
iperf3 -s -p "${PORT}"
