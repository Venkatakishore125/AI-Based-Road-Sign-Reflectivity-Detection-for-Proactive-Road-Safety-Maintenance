# AI-Based Road Sign Reflectivity Detection

A Streamlit application for detecting and classifying road signs as **Reflective** or **Non Reflective** with a custom-trained YOLOv8 Small object-detection model. The project includes local MLOps tracking, lineage, monitoring, alerting, and CI configuration.

## Live Demo

**Try the deployed application:** https://eerrljhjkeq6tmfsbyx5js.streamlit.app/

The public Streamlit app supports image and video analysis. Webcam capture through local OpenCV is intended for a camera connected to the machine running Streamlit; a remotely hosted app cannot directly access a user's local camera through OpenCV.

## Features

- Image uploads with annotated detection results and CSV export
- Video analysis with annotated MP4 and detection CSV output
- Optional local webcam inference
- Session analytics and detection history
- MLflow experiment tracking
- OpenLineage events for image and video jobs, viewable in Marquez
- Prometheus metrics, alert rules, and a provisioned Grafana dashboard
- Managed startup, shutdown, and validation scripts for the local stack

## Architecture

```text
Streamlit ── YOLOv8 model
    ├── metric updates ── Prometheus exporter ── Prometheus ── Grafana
    ├── OpenLineage events ── Marquez
    └── run metadata ── MLflow
Prometheus ── alerts ── Alertmanager
```

The standalone Prometheus exporter is independent of Streamlit reruns. The Streamlit process sends metric updates to its loopback update endpoint; Prometheus scrapes the exporter.

## Technologies

Python 3.11, Streamlit, Ultralytics YOLOv8, OpenCV, MLflow, OpenLineage, Marquez, Prometheus, Grafana, Alertmanager, Docker Compose, and GitHub Actions.

## Project structure

```text
.
├── .devcontainer/                 # Remote development configuration
├── .github/workflows/             # CI workflow
├── app.py                         # Streamlit UI and inference
├── lineage_tracker.py             # OpenLineage START/COMPLETE/FAIL events
├── mlflow_config.py               # MLflow tracking configuration
├── mlflow_test.py                 # MLflow logging smoke test
├── prometheus_metrics.py          # App-side exporter update client
├── docker-compose.yml             # MLflow, Prometheus, Grafana, Alertmanager
├── mlops/                         # Monitoring, dashboard, and Marquez config
├── scripts/                       # Exporter, evaluation, start/stop, validation
├── tests/                          # Focused project tests
├── MODEL_CARD.md                  # Model purpose and limitations
└── reports/                        # Evaluation and completion reports
```

## Setup

Python 3.11 is recommended. Create a virtual environment and install the pinned CPU-compatible PyTorch and project dependencies:

```powershell
py -3.11 -m venv .venv311
.\\.venv311\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Model weights

The trained `best.pt` file is intentionally excluded from Git. Place it beside `app.py`, in `models\\best.pt`, or set `MODEL_PATH` to its location before starting the app:

```powershell
$env:MODEL_PATH = 'C:\\path\\to\\best.pt'
```

Confirm class IDs against the dataset configuration used for training:

| Class ID | Label |
|---:|---|
| 0 | Non Reflective |
| 1 | Reflective |

Detection confidence is not overall model accuracy. Predictions are decision support only; verify them manually before road-safety or maintenance action. Webcam capture requires a camera connected to the machine running Streamlit; a remotely hosted app cannot directly access a user's local camera through OpenCV.

## Start the application and services

Docker Compose requires a local-only MLflow database password. Copy `.env.example` to `.env` and replace the placeholder with a strong local password; `.env` is ignored by Git:

```powershell
Copy-Item .env.example .env
notepad .env
docker compose config --quiet
docker compose up -d
```

Marquez is not part of this Compose file; it must be available separately for lineage tracking. Once the Compose services and Marquez are running, start the managed exporter and Streamlit:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\\scripts\\start_mlops.ps1
```

The managed script starts only existing named containers when stopped, checks service health, and avoids duplicate exporter or Streamlit processes. To stop only the managed application processes:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\\scripts\\stop_mlops.ps1
```

To run Streamlit manually, first start `scripts\\prometheus_exporter.py`, then run `python -m streamlit run app.py` in a separate terminal.

## Service URLs

| Service | URL |
|---|---|
| Public Streamlit app | https://eerrljhjkeq6tmfsbyx5js.streamlit.app/ |
| Local Streamlit | http://localhost:8501 |
| MLflow | http://localhost:5001 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |
| Alertmanager | http://localhost:9093 |
| Marquez API | http://localhost:5012 |
| Marquez UI | http://localhost:3001 |
| Prometheus exporter metrics | http://localhost:8000/metrics |

## MLflow

The tracking URI is `http://127.0.0.1:5001`; the experiment is `Road_Sign_Reflectivity_Detection`.

```powershell
.\\.venv311\\Scripts\\python.exe mlflow_test.py
```

This smoke test logs model/configuration information and actual inference duration. Precision, recall, mAP50, and mAP50-95 are only meaningful when measured against a labeled evaluation dataset; the project does not fabricate them.

## OpenLineage and Marquez

Image and video jobs send START, COMPLETE, or FAIL events with input/output dataset names to the configured Marquez API. Check the Marquez UI at http://localhost:3001.

```powershell
.\\.venv311\\Scripts\\python.exe mlops\\marquez\\test_openlineage.py
```

## Prometheus, Grafana, and alerts

The exporter exposes application availability, image/video operations, detected signs by class, inference duration, prediction failures, and application errors. Prometheus configuration and alert rules are in `mlops\\prometheus\\`; Grafana data source, dashboard provisioning, and the `Sign Detection - MLOps Monitoring` dashboard are in `mlops\\grafana\\`.

Validate the rules in a running Prometheus container:

```powershell
docker exec prometheus promtool check rules /etc/prometheus/alert_rules.yml
```

## Genuine model evaluation

Evaluation requires a separate labeled YOLO test split and a dataset YAML with train, validation, and test paths. No test split is included in this repository. Provide the dataset outside the Git repository, then run:

```powershell
.\\.venv311\\Scripts\\python.exe .\\scripts\\evaluate_model.py --data C:\\path\\to\\data.yaml --split test
```

The script audits labels, class IDs, image validity, and train/test overlap before evaluation. Actual metrics, plots, and an MLflow evaluation run are produced only after a valid audit. Until a labeled test set is supplied, the evaluation report correctly remains BLOCKED and metric thresholds are skipped.

## CI and tests

GitHub Actions runs Python compilation/import checks, unit tests, Docker Compose configuration validation, and the model quality gate on Python 3.11.

Run local checks:

```powershell
.\\.venv311\\Scripts\\python.exe -m compileall -q app.py prometheus_metrics.py lineage_tracker.py mlflow_config.py mlflow_test.py scripts tests
.\\.venv311\\Scripts\\python.exe -m pytest -q
$env:MLFLOW_DB_PASSWORD = 'validation-only'
docker compose config --quiet
docker exec prometheus promtool check rules /etc/prometheus/alert_rules.yml
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\\scripts\\validate_mlops.ps1
```

The model quality gate skips threshold checks if the model weights or evaluation dataset are not supplied; it fails rather than claiming metrics when a requested evaluation cannot run.

## Git exclusions and model distribution

Virtual environments, model weights, datasets and archives, secrets, database files, caches, backups, temporary files, and generated detection media are excluded by `.gitignore`. `best.pt` is not committed by default. If model distribution is required, review Git LFS or a GitHub Release and the file-size implications first.

## Troubleshooting

- If MLflow is unavailable, check `mlflow-server`, `mlflow-db`, and the local `MLFLOW_DB_PASSWORD`.
- If Prometheus shows the app target down, check Streamlit health and the independent exporter on port 8000.
- If Marquez is unavailable, confirm its API and database services are healthy.
- If Polars import fails, reinstall the pinned Polars version from `requirements.txt` in the project environment.
- If webcam capture fails, check OS camera permissions or try camera index 1 or 2.

## License

Add a license before redistributing this project.
