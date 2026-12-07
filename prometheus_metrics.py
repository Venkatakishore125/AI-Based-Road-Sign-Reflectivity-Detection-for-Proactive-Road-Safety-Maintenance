import json
import logging
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


LOGGER = logging.getLogger(__name__)
UPDATE_URL = "http://127.0.0.1:8001/_internal/update"
LABELS = {
    "traffic_intelligence_image_detections_total": ("source",),
    "traffic_intelligence_video_detections_total": ("source",),
    "traffic_intelligence_signs_detected_total": ("source",),
    "traffic_intelligence_signs_by_class_total": ("class_name", "source"),
    "traffic_intelligence_inference_seconds": ("source",),
    "traffic_intelligence_prediction_failures_total": ("source",),
    "traffic_intelligence_application_errors_total": ("component",),
}


class Metric:
    def __init__(self, name: str):
        if name not in LABELS:
            raise ValueError(f"Unknown Prometheus metric: {name}")
        self.name = name
        self.label_names = LABELS[name]

    def labels(self, **labels):
        if set(labels) != set(self.label_names):
            raise ValueError(
                f"{self.name} requires labels {self.label_names}, got {tuple(labels)}"
            )
        return LabeledMetric(self, labels)


class LabeledMetric:
    def __init__(self, metric: Metric, labels: dict[str, str]):
        self.metric = metric
        self.labels = labels

    def inc(self, amount: float = 1):
        self._send("inc", amount)

    def observe(self, value: float):
        self._send("observe", value)

    def _send(self, operation: str, value: float):
        if value < 0:
            raise ValueError("Prometheus update values must not be negative")
        payload = json.dumps({
            "metric": self.metric.name,
            "labels": self.labels,
            "operation": operation,
            "value": value,
        }).encode("utf-8")
        request = Request(
            UPDATE_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=0.5) as response:
                if not 200 <= response.status < 300:
                    LOGGER.error(
                        "Prometheus update rejected for %s: HTTP %s",
                        self.metric.name,
                        response.status,
                    )
        except (HTTPError, URLError, OSError) as exc:
            LOGGER.error(
                "Could not update Prometheus metric %s; exporter at %s: %s",
                self.metric.name,
                UPDATE_URL,
                exc,
            )


def counter(name: str) -> Metric:
    return Metric(name)


def histogram(name: str) -> Metric:
    return Metric(name)
