"""One process-wide monitor, shared by the container launcher (app/serve.py) and the Streamlit app.

The launcher creates it at container start, so the metrics port opens immediately.
The app asks for the same object, so predictions are counted in the registry that is being served."""
import os
import threading

from prometheus_client import start_http_server

from src.monitoring.metrics import DriftDetector, NullMonitor, PrometheusMonitor

_lock = threading.Lock()
_monitor = None


def _build():
    port = int(os.getenv("METRICS_PORT", "0"))          # 0 means monitoring is off
    if not port:
        return NullMonitor()
    stats_path = os.path.join(os.getenv("MODEL_DIR", "artifacts/models"), "reference_stats.json")
    detector = DriftDetector.load(stats_path) if os.path.exists(stats_path) else None
    monitor = PrometheusMonitor(outcome_labels={1: "approved", 0: "rejected"}, drift_detector=detector)
    start_http_server(port, addr="0.0.0.0", registry=monitor.registry)   # serves /metrics on this port
    print(f"Prometheus metrics server started on port {port}", flush=True)
    return monitor


def get_monitor():
    global _monitor
    with _lock:
        if _monitor is None:
            _monitor = _build()
        return _monitor