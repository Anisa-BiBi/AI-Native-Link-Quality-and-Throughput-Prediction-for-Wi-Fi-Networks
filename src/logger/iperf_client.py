#!/usr/bin/env python3
"""Active app-layer test: short iperf3 TCP + UDP run, plus a ping latency check.

Runs on the mobile (Windows) laptop, pointed at the fixed Linux iperf3
server. Kept deliberately short (a few seconds) with the expectation you
leave a gap before/after, so the test traffic itself doesn't dominate what
you're trying to measure passively with wifi_logger.py.

Usage:
    python iperf_client.py --server-ip 192.168.1.1 --location-id room_1m \
        --distance-m 1 --obstruction none --band-label 2.4GHz \
        --output ../../data/raw/static/room_1m_throughput.csv
"""
import argparse
import csv
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from config import THROUGHPUT_LOG_COLUMNS, DEFAULT_IPERF_PORT  # noqa: E402

IS_WINDOWS = platform.system().lower().startswith("win")


def run_iperf_tcp(iperf_bin, server_ip, port, duration):
    cmd = [iperf_bin, "-c", server_ip, "-p", str(port), "-t", str(duration), "-J"]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=duration + 15)
    try:
        data = json.loads(out.stdout)
        return data["end"]["sum_received"]["bits_per_second"] / 1e6
    except Exception as exc:
        print(f"[warn] TCP iperf3 parse failed: {exc}\n{out.stdout[:500]}", file=sys.stderr)
        return None


def run_iperf_udp(iperf_bin, server_ip, port, duration, bandwidth="20M"):
    cmd = [iperf_bin, "-c", server_ip, "-p", str(port), "-u", "-b", bandwidth,
           "-t", str(duration), "-J"]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=duration + 15)
    try:
        data = json.loads(out.stdout)
        summary = data["end"]["sum"]
        return (
            summary["bits_per_second"] / 1e6,
            summary.get("jitter_ms"),
            summary.get("lost_percent"),
        )
    except Exception as exc:
        print(f"[warn] UDP iperf3 parse failed: {exc}\n{out.stdout[:500]}", file=sys.stderr)
        return None, None, None


def run_ping(server_ip, count=10):
    if IS_WINDOWS:
        cmd = ["ping", "-n", str(count), server_ip]
    else:
        cmd = ["ping", "-c", str(count), server_ip]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=count * 2 + 10)
    text = out.stdout

    if IS_WINDOWS:
        times = [float(m) for m in re.findall(r"time[=<]([\d.]+)ms", text)]
        avg = sum(times) / len(times) if times else None
        jitter = (max(times) - min(times)) if len(times) > 1 else None
        return avg, jitter
    else:
        m = re.search(r"= [\d.]+/([\d.]+)/[\d.]+/([\d.]+) ms", text)
        if m:
            return float(m.group(1)), float(m.group(2))  # avg (rtt), mdev (jitter proxy)
        return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server-ip", required=True)
    ap.add_argument("--iperf-bin", default="iperf3",
                     help="Path to the iperf3 executable. Defaults to 'iperf3' "
                          "(works if it's on PATH); pass the full .exe path otherwise.")
    ap.add_argument("--port", type=int, default=DEFAULT_IPERF_PORT)
    ap.add_argument("--duration", type=float, default=5.0, help="seconds per TCP/UDP test")
    ap.add_argument("--udp-bandwidth", default="20M")
    ap.add_argument("--ping-count", type=int, default=10)
    ap.add_argument("--location-id", required=True)
    ap.add_argument("--distance-m", type=float, required=True)
    ap.add_argument("--obstruction", required=True,
                     choices=["none", "1_wall", "2_walls", "diff_floor", "body_blocking"])
    ap.add_argument("--band-label", required=True, choices=["2.4GHz", "5GHz"])
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    print("Running TCP throughput test...")
    tcp_mbps = run_iperf_tcp(args.iperf_bin, args.server_ip, args.port, args.duration)
    print(f"  TCP: {tcp_mbps} Mbps")

    print("Running UDP throughput/jitter test...")
    udp_mbps, jitter_ms, loss_pct = run_iperf_udp(
        args.iperf_bin, args.server_ip, args.port, args.duration, args.udp_bandwidth)
    print(f"  UDP: {udp_mbps} Mbps, jitter={jitter_ms}ms, loss={loss_pct}%")

    print("Running ping latency test...")
    ping_avg, ping_jitter = run_ping(args.server_ip, args.ping_count)
    print(f"  Ping: avg={ping_avg}ms, jitter={ping_jitter}ms")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_path.exists()

    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "location_id": args.location_id,
        "distance_m": args.distance_m,
        "obstruction": args.obstruction,
        "band_label": args.band_label,
        "tcp_mbps": tcp_mbps,
        "udp_mbps": udp_mbps,
        "jitter_ms": jitter_ms,
        "udp_packet_loss_pct": loss_pct,
        "ping_latency_ms_avg": ping_avg,
        "ping_latency_ms_jitter": ping_jitter,
    }

    with open(out_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=THROUGHPUT_LOG_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(f"Done. Appended result to {out_path}")


if __name__ == "__main__":
    main()