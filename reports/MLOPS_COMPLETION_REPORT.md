# MLOps Completion Report

Date: 2026-12-07

## Summary

The existing Streamlit app and `best.pt` checkpoint were preserved. Runtime monitoring now uses a standalone Prometheus exporter, so its availability is independent of Streamlit reruns. Two controlled Streamlit-only restart cycles completed successfully.

A genuine YOLO test evaluation could not be run: the project contains no dataset YAML defining a test split. No training or validation data was substituted, no evaluation metrics were invented, and no MLflow evaluation run was created.

## Genuine Model Evaluation Results

**Status: BLOCKED — a labeled test split is unavailable.**

| Item | Result |
|---|---|
| Model checkpoint | `best.pt` |
| Architecture / Ultralytics | YOLOv8 Small / 8.4.222 |
| Class IDs | `0: Non Reflective`, `1: Reflective` |
| Dataset YAML / test split | Not found |
| Test images audited | 0 |
| Valid / invalid samples | 0 / 0; audit could not proceed without a test split |
| Precision, recall, mAP50, mAP50-95 | Not calculated |
| Per-class metrics and plots | Not generated |
| MLflow evaluation run | Not created |
| SHA256 before evaluation | `dfbee16c0b6360ab541f32d620f6557a7c7db1c85c6ebbfa01c816397787de30` |
| SHA256 after evaluation | `dfbee16c0b6360ab541f32d620f6557a7c7db1c85c6ebbfa01c816397787de30` |
| Model integrity | Unchanged |

Audit evidence and the blocking reason are saved in [evaluation_summary.json](./model_evaluation/evaluation_summary.json) and [evaluation_report.md](./model_evaluation/evaluation_report.md). To proceed, provide a separate labeled YOLO test split and a dataset YAML defining train, validation, and test paths. Then run `.\.venv311\Scripts\python.exe .\scripts\evaluate_model.py`. The script only evaluates `split=test` and logs the measured results to MLflow after a valid audit.

The existing MLflow inference run `1eaaa4316528436299a563b89be6d10a` is a prior inference/configuration run, **not** an evaluation run and is not evidence of evaluation metrics.

## Runtime Stability and Restart Test Results

The exporter runs as a standalone process on port 8000, accepts application metric updates on loopback port 8001, and polls the Streamlit health endpoint for the app-up gauge.

Two controlled Streamlit-only restarts were tested:

1. Stopped the managed Streamlit process while leaving the exporter running. During the stop, Streamlit health was unavailable, exporter `/metrics` remained HTTP 200, `traffic_intelligence_app_up` changed to `0`, and the Prometheus `traffic-intelligence` target stayed UP.
2. Started Streamlit with the managed startup script. Streamlit health returned HTTP 200, exporter `/metrics` remained HTTP 200, `traffic_intelligence_app_up` returned to `1`, and the Prometheus target stayed UP.
3. Repeated the stop/start cycle. The same results were observed; startup did not launch a duplicate exporter.

After testing, Streamlit and the exporter were left running. Existing databases and persistent volumes were not removed or restarted. During final checks, the Marquez namespace API intermittently timed out; only the existing `marquez-api` container was restarted. Its Dropwizard health endpoint (`/healthcheck`) subsequently reported both deadlocks and PostgreSQL healthy, and the namespace endpoint returned HTTP 200 from inside the container. `marquez-db` was not restarted.

## Final Validation Summary

| Task | Status | Evidence |
|---|---|---|
| Test dataset validation | BLOCKED | No project YAML defining a test split; 0 test images scanned |
| YOLO model evaluation | BLOCKED | No evaluation metrics produced |
| MLflow evaluation logging | BLOCKED | No genuine test evaluation run was recorded |
| Streamlit health | PASS | `/_stcore/health` returned HTTP 200 after both restarts |
| Exporter health | PASS | `/health` and `/metrics` returned HTTP 200 during Streamlit restarts |
| Prometheus metrics | PASS | All required metric families present at `/metrics` |
| Restart stability | PASS | Two controlled Streamlit stop/start cycles; app-up gauge transitioned 0 → 1 |
| Prometheus targets | PASS | `prometheus=up`; `traffic-intelligence=up` |
| Model integrity | PASS | SHA256 before/after/current matches `dfbee16c0b6360ab541f32d620f6557a7c7db1c85c6ebbfa01c816397787de30` |
| Prometheus rules | PASS | `promtool` accepted all 5 rules |
| Grafana / Prometheus | PASS | Grafana health HTTP 200; Prometheus `up` query returned both targets; default Prometheus datasource is provisioned |
| Alertmanager | PASS | Health endpoint HTTP 200 |
| Marquez API | PASS | `/healthcheck` HTTP 200; deadlocks and PostgreSQL healthy |
| Docker Compose | PASS | `docker compose config --quiet` |
| Python tests / compilation | PASS | `pytest`: 7 passed; changed Python modules compiled |
| PowerShell scripts | PASS | Startup, shutdown, and validation scripts parsed successfully |

The automated validator reports 12 PASS and 3 FAIL results. The three expected failures are dataset validation, model evaluation, and MLflow evaluation logging, all blocked by the missing labeled test dataset. No infrastructure failure remained after Marquez recovered.

## Files Added or Updated for Evaluation and Runtime

- `scripts/evaluate_model.py`
- `scripts/prometheus_exporter.py`
- `scripts/start_mlops.ps1`
- `scripts/stop_mlops.ps1`
- `scripts/validate_mlops.ps1`
- `prometheus_metrics.py`
- `tests/test_project.py`
- `README.md`
- `.github/workflows/mlops-ci.yml`
- `reports/model_evaluation/evaluation_summary.json`
- `reports/model_evaluation/evaluation_report.md`

## Start and Verify

From the project directory, start the managed stack:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_mlops.ps1
```

Run the checks:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\validate_mlops.ps1
```

Run tests:

```powershell
.\.venv311\Scripts\python.exe -m pytest -q
```

Stop only managed application processes (does not stop Docker services or remove volumes):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\stop_mlops.ps1
```

Service URLs: Streamlit `http://127.0.0.1:8501`, metrics `http://127.0.0.1:8000/metrics`, Prometheus `http://localhost:9090`, Grafana `http://localhost:3000`, Alertmanager `http://localhost:9093`, MLflow `http://localhost:5001`, Marquez API `http://localhost:5012`, and Marquez UI `http://localhost:3001`.
