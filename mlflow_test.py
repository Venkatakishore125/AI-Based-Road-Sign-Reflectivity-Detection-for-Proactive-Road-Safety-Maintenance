import hashlib
import os
import time
from pathlib import Path

import mlflow
import ultralytics
from ultralytics import YOLO


TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
EXPERIMENT_NAME = "Road_Sign_Reflectivity_Detection"
MODEL_PATH = Path(__file__).resolve().parent / "best.pt"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

model_sha256 = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()

with mlflow.start_run(run_name="best_pt_connectivity_and_inference_test") as run:
    mlflow.log_param("model_architecture", "YOLOv8 Small")
    mlflow.log_param("model_checkpoint", MODEL_PATH.name)
    mlflow.log_param("model_sha256", model_sha256)
    mlflow.log_param("classes", "Reflective, Non-Reflective")
    mlflow.log_param("ultralytics_version", ultralytics.__version__)
    mlflow.log_param("image_size", 640)
    mlflow.log_param("confidence_threshold", 0.35)

    model = YOLO(str(MODEL_PATH))
    image_path = Path(ultralytics.__file__).resolve().parent / "assets" / "bus.jpg"

    started = time.perf_counter()
    results = model.predict(str(image_path), conf=0.35, imgsz=640, verbose=False)
    inference_seconds = time.perf_counter() - started

    mlflow.log_metric("inference_time_seconds", inference_seconds)
    mlflow.log_artifact(str(MODEL_PATH), artifact_path="model")

    print("MLflow run logged successfully!")
    print("run_id:", run.info.run_id)
    print("experiment:", EXPERIMENT_NAME)
    print("tracking_uri:", mlflow.get_tracking_uri())
    print("inference_time_seconds:", round(inference_seconds, 6))
