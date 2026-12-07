import json
import logging
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client.exposition import CONTENT_TYPE_LATEST


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LOG_DIR = Path.home() / "AppData" / "Local" / "TrafficIntelligenceDashboard"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_DIR / "exporter.log", encoding="utf-8"),
    ],
)
LOGGER = logging.getLogger("traffic_intelligence_exporter")
REGISTRY = CollectorRegistry(auto_describe=True)
APP_UP = Gauge(
    "traffic_intelligence_app_up",
    "Streamlit application availability",
    registry=REGISTRY,
)

METRICS = {
    "traffic_intelligence_image_detections_total": Counter(
        "traffic_intelligence_image_detections_total",
        "Total number of successful image detection operations",
        ["source"],
        registry=REGISTRY,
    ),
    "traffic_intelligence_video_detections_total": Counter(
        "traffic_intelligence_video_detections_total",
        "Total number of successful video detection operations",
        ["source"],
        registry=REGISTRY,
    ),
    "traffic_intelligence_signs_detected_total": Counter(
        "traffic_intelligence_signs_detected_total",
        "Total road signs detected",
        ["source"],
        registry=REGISTRY,
    ),
    "traffic_intelligence_signs_by_class_total": Counter(
        "traffic_intelligence_signs_by_class_total",
        "Road sign detections grouped by class",
        ["class_name", "source"],
        registry=REGISTRY,
    ),
    "traffic_intelligence_inference_seconds": Histogram(
        "traffic_intelligence_inference_seconds",
        "YOLO model inference duration",
        ["source"],
        buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
        registry=REGISTRY,
    ),
    "traffic_intelligence_prediction_failures_total": Counter(
        "traffic_intelligence_prediction_failures_total",
        "YOLO model prediction failures",
        ["source"],
        registry=REGISTRY,
    ),
    "traffic_intelligence_application_errors_total": Counter(
        "traffic_intelligence_application_errors_total",
        "Application and inference component errors",
        ["component"],
        registry=REGISTRY,
    ),
}

for source in ("upload",):
    METRICS["traffic_intelligence_image_detections_total"].labels(source=source)
    METRICS["traffic_intelligence_video_detections_total"].labels(source=source)
for source in ("image", "video", "live"):
    METRICS["traffic_intelligence_signs_detected_total"].labels(source=source)
    METRICS["traffic_intelligence_inference_seconds"].labels(source=source)
    for class_name in ("Reflective", "Non-Reflective"):
        METRICS["traffic_intelligence_signs_by_class_total"].labels(
            class_name=class_name,
            source=source,
        )
for source in ("image", "video", "live", "startup"):
    METRICS["traffic_intelligence_prediction_failures_total"].labels(source=source)
for component in ("image_detection", "video_detection", "camera", "model_load"):
    METRICS["traffic_intelligence_application_errors_total"].labels(component=component)

LABELS = {
    "traffic_intelligence_image_detections_total": ("source",),
    "traffic_intelligence_video_detections_total": ("source",),
    "traffic_intelligence_signs_detected_total": ("source",),
    "traffic_intelligence_signs_by_class_total": ("class_name", "source"),
    "traffic_intelligence_inference_seconds": ("source",),
    "traffic_intelligence_prediction_failures_total": ("source",),
    "traffic_intelligence_application_errors_total": ("component",),
}
COUNTERS = {
    name for name, metric in METRICS.items() if isinstance(metric, Counter)
}


class MetricsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            body = b"ok\n"
            content_type = "text/plain; charset=utf-8"
            status = 200
        elif self.path == "/metrics":
            body = generate_latest(REGISTRY)
            content_type = CONTENT_TYPE_LATEST
            status = 200
        else:
            body = b"not found\n"
            content_type = "text/plain; charset=utf-8"
            status = 404
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/_internal/update":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 8192:
                raise ValueError("Invalid content length")
            payload = json.loads(self.rfile.read(length))
            name = payload["metric"]
            operation = payload["operation"]
            labels = payload["labels"]
            value = float(payload["value"])
            if not math.isfinite(value) or value < 0:
                raise ValueError("Metric update value must be finite and non-negative")
            if name not in METRICS or set(labels) != set(LABELS[name]):
                raise ValueError("Unknown metric or invalid labels")
            metric = METRICS[name].labels(**labels)
            if operation == "inc" and name in COUNTERS:
                metric.inc(value)
            elif operation == "observe" and name == "traffic_intelligence_inference_seconds":
                metric.observe(value)
            else:
                raise ValueError("Unsupported metric operation")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            LOGGER.warning("Rejected metric update: %s", exc)
            self.send_error(400, str(exc))
            return
        self.send_response(204)
        self.end_headers()

    def log_message(self, fmt, *args):
        LOGGER.info("%s - %s", self.address_string(), fmt % args)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def monitor_streamlit(stop_event: threading.Event):
    previous_state = None
    while not stop_event.is_set():
        try:
            with urlopen("http://127.0.0.1:8501/_stcore/health", timeout=1) as response:
                healthy = response.status == 200
        except (URLError, OSError):
            healthy = False
        APP_UP.set(1 if healthy else 0)
        if healthy != previous_state:
            LOGGER.info("Streamlit availability changed: %s", "up" if healthy else "down")
            previous_state = healthy
        stop_event.wait(3)


def main():
    stop_event = threading.Event()
    monitor = threading.Thread(target=monitor_streamlit, args=(stop_event,), daemon=True)
    monitor.start()

    metrics_server = ReusableThreadingHTTPServer(("0.0.0.0", 8000), MetricsHandler)
    update_server = ReusableThreadingHTTPServer(("127.0.0.1", 8001), MetricsHandler)
    update_thread = threading.Thread(target=update_server.serve_forever, daemon=True)
    update_thread.start()
    LOGGER.info("Prometheus exporter listening on 0.0.0.0:8000")
    LOGGER.info("Local metric updates listening on 127.0.0.1:8001")
    try:
        metrics_server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Exporter shutdown requested")
    finally:
        stop_event.set()
        metrics_server.server_close()
        update_server.shutdown()
        update_server.server_close()
        monitor.join(timeout=5)


if __name__ == "__main__":
    main()
