"""Shared constants: column schemas and paths used across the pipeline."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DATA_EXTERNAL_DIR = ROOT_DIR / "data" / "external"
MODELS_SAVED_DIR = ROOT_DIR / "models_saved"
RESULTS_DIR = ROOT_DIR / "results"

# Columns written by wifi_logger.py (radio-layer, 1Hz passive samples)
RADIO_LOG_COLUMNS = [
    "timestamp",
    "location_id",
    "distance_m",
    "obstruction",
    "band_label",
    "connected_ssid",
    "connected_bssid",
    "channel",
    "signal_metric_raw",     # dBm on Linux, % quality on Windows
    "signal_metric_type",    # "dbm" or "percent"
    "estimated_rssi_dbm",    # converted to dBm either way
    "noise_dbm",             # NaN if unavailable (common on Windows)
    "link_bitrate_mbps",
    "aps_same_channel",
]

# Columns written by iperf_client.py (app-layer, active tests)
THROUGHPUT_LOG_COLUMNS = [
    "timestamp",
    "location_id",
    "distance_m",
    "obstruction",
    "band_label",
    "tcp_mbps",
    "udp_mbps",
    "jitter_ms",
    "udp_packet_loss_pct",
    "ping_latency_ms_avg",
    "ping_latency_ms_jitter",
]

# Final merged/cleaned schema used from clean_merge.py onward
PROCESSED_COLUMNS = list(dict.fromkeys(RADIO_LOG_COLUMNS + THROUGHPUT_LOG_COLUMNS[5:]))

DEFAULT_IPERF_PORT = 5201
SAMPLE_INTERVAL_SEC = 1.0
