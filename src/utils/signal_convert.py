"""Convert Windows' 0-100%% signal quality into an approximate RSSI in dBm.

Windows (netsh wlan show interfaces) reports "Signal" as a 0-100%% quality
value, not a dBm RSSI. There is no official reverse formula, but the
commonly used approximation (same one many Wi-Fi scanning tools use) is:

    dBm = (quality / 2) - 100       for quality in [0, 100]

which maps 100%% -> -50 dBm and 0%% -> -100 dBm. This is an approximation
-- flagged in the proposal's risk list -- good enough for relative
comparisons across your own sessions, but don't treat it as a calibrated
instrument reading. Linux (iw/nmcli) reports true dBm directly, so no
conversion is needed there.
"""


def quality_pct_to_dbm(quality_pct: float) -> float:
    """Map a 0-100 Windows signal quality percentage to approximate dBm."""
    quality_pct = max(0.0, min(100.0, float(quality_pct)))
    return (quality_pct / 2.0) - 100.0


def to_estimated_dbm(signal_metric_raw: float, signal_metric_type: str) -> float:
    """Normalize either a dBm reading or a %% quality reading to dBm."""
    if signal_metric_type == "dbm":
        return float(signal_metric_raw)
    if signal_metric_type == "percent":
        return quality_pct_to_dbm(signal_metric_raw)
    raise ValueError(f"Unknown signal_metric_type: {signal_metric_type!r}")
