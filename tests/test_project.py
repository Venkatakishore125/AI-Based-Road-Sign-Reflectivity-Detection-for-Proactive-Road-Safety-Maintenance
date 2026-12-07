import ast
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_critical_files_exist():
    for relative in (
        "app.py",
        "lineage_tracker.py",
        "mlflow_config.py",
        "docker-compose.yml",
        "mlops/prometheus/prometheus.yml",
        "mlops/prometheus/alert_rules.yml",
    ):
        assert (ROOT / relative).is_file(), relative


def test_python_files_compile():
    for path in ROOT.glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8-sig"))


def test_quality_gate_skips_when_model_and_dataset_are_not_distributed():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/validate_model_quality.py")],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "SKIPPED: best.pt is excluded from Git" in result.stdout


def test_grafana_dashboard_is_valid_json():
    dashboard = ROOT / "mlops/grafana/dashboards/sign-detection-mlops.json"
    data = json.loads(dashboard.read_text(encoding="utf-8"))
    assert data["title"] == "Sign Detection - MLOps Monitoring"
    assert len(data["panels"]) >= 8


def test_prometheus_rules_include_required_alerts():
    rules = (ROOT / "mlops/prometheus/alert_rules.yml").read_text(encoding="utf-8")
    for alert in (
        "ApplicationUnavailable",
        "PrometheusTargetDown",
        "HighInferenceLatency",
        "IncreasedApplicationErrors",
        "ModelPredictionFailures",
    ):
        assert alert in rules


def test_remote_metric_client_sends_labeled_updates(monkeypatch, caplog):
    import json
    import prometheus_metrics

    sent = {}

    class Response:
        status = 204

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def fake_urlopen(request, timeout):
        sent["payload"] = json.loads(request.data)
        sent["timeout"] = timeout
        return Response()

    monkeypatch.setattr(prometheus_metrics, "urlopen", fake_urlopen)
    prometheus_metrics.counter(
        "traffic_intelligence_signs_detected_total"
    ).labels(source="image").inc(3)

    assert sent["payload"] == {
        "metric": "traffic_intelligence_signs_detected_total",
        "labels": {"source": "image"},
        "operation": "inc",
        "value": 3,
    }
    assert not caplog.records


def test_evaluation_audit_checks_test_images_and_labels(tmp_path):
    import yaml
    from PIL import Image
    from scripts.evaluate_model import audit_dataset

    dataset_root = tmp_path / "dataset"
    for split in ("train", "val", "test"):
        (dataset_root / "images" / split).mkdir(parents=True)
        (dataset_root / "labels" / split).mkdir(parents=True)
        Image.new("RGB", (16, 16), color="white").save(
            dataset_root / "images" / split / "sample.jpg"
        )
        (dataset_root / "labels" / split / "sample.txt").write_text(
            "1 0.5 0.5 0.25 0.25\n",
            encoding="utf-8",
        )
    config = {
        "path": str(dataset_root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 2,
        "names": {0: "Non Reflective", 1: "Reflective"},
    }
    data_yaml = tmp_path / "dataset.yaml"
    data_yaml.write_text(yaml.safe_dump(config), encoding="utf-8")

    result = audit_dataset(
        data_yaml,
        {0: "Non Reflective", 1: "Reflective"},
    )

    assert result["status"] == "valid"
    assert result["test_images_total"] == 1
    assert result["valid_samples"] == 1
    assert result["valid_instances"] == 1
    assert result["instances_by_class_id"]["1"] == 1


def test_evaluation_audit_rejects_train_test_overlap(tmp_path):
    import yaml
    from PIL import Image
    from scripts.evaluate_model import audit_dataset

    dataset_root = tmp_path / "dataset"
    images = dataset_root / "images" / "same"
    labels = dataset_root / "labels" / "same"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    Image.new("RGB", (16, 16), color="white").save(images / "sample.jpg")
    (labels / "sample.txt").write_text("", encoding="utf-8")
    data_yaml = tmp_path / "dataset.yaml"
    data_yaml.write_text(
        yaml.safe_dump({
            "path": str(dataset_root),
            "train": "images/same",
            "val": "images/same",
            "test": "images/same",
            "nc": 2,
            "names": {0: "Non Reflective", 1: "Reflective"},
        }),
        encoding="utf-8",
    )

    result = audit_dataset(
        data_yaml,
        {0: "Non Reflective", 1: "Reflective"},
    )

    assert result["status"] == "invalid"
    assert result["train_test_overlap_count"] == 1
