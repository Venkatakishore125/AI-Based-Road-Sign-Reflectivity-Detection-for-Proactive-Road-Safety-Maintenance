import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "best.pt"
OUTPUT_DIR = ROOT / "reports" / "model_evaluation"
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
EXPECTED_MODEL_SHA256 = "dfbee16c0b6360ab541f32d620f6557a7c7db1c85c6ebbfa01c816397787de30"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_name(value: str) -> str:
    return " ".join(str(value).strip().lower().replace("_", " ").replace("-", " ").split())


def class_names_by_id(names):
    if isinstance(names, dict):
        return {int(class_id): str(name) for class_id, name in names.items()}
    if isinstance(names, list):
        return {class_id: str(name) for class_id, name in enumerate(names)}
    return {}


def discover_dataset_yamls():
    candidates = []
    excluded = {".venv311", "backups", "__pycache__", ".pytest_cache", "reports"}
    for current, directories, files in os.walk(ROOT):
        directories[:] = [name for name in directories if name not in excluded]
        for filename in files:
            if not filename.lower().endswith((".yaml", ".yml")):
                continue
            yaml_path = Path(current) / filename
            try:
                config = yaml.safe_load(yaml_path.read_text(encoding="utf-8-sig"))
            except (OSError, yaml.YAMLError):
                continue
            if isinstance(config, dict) and any(key in config for key in ("train", "val", "test")):
                candidates.append(yaml_path.resolve())
    return sorted(set(candidates))


def resolve_split_paths(value, yaml_path: Path, dataset_root: Path):
    values = value if isinstance(value, list) else [value]
    images = []
    for raw_value in values:
        candidate = Path(str(raw_value)).expanduser()
        if not candidate.is_absolute():
            from_root = dataset_root / candidate
            candidate = from_root if from_root.exists() else yaml_path.parent / candidate
        candidate = candidate.resolve()
        if candidate.suffix.lower() == ".txt" and candidate.is_file():
            for line in candidate.read_text(encoding="utf-8-sig").splitlines():
                entry = line.strip()
                if not entry or entry.startswith("#"):
                    continue
                image_path = Path(entry).expanduser()
                if not image_path.is_absolute():
                    from_root = dataset_root / image_path
                    image_path = from_root if from_root.exists() else candidate.parent / image_path
                images.extend(resolve_split_paths([str(image_path)], yaml_path, dataset_root))
        elif candidate.is_dir():
            images.extend(
                path.resolve()
                for path in candidate.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
        elif candidate.is_file() and candidate.suffix.lower() in IMAGE_SUFFIXES:
            images.append(candidate)
    return sorted(set(images))


def label_path_for(image_path: Path, dataset_root: Path):
    parts = list(image_path.parts)
    image_index = next(
        (index for index in range(len(parts) - 1, -1, -1) if parts[index].lower() == "images"),
        None,
    )
    if image_index is not None:
        parts[image_index] = "labels"
        return Path(*parts).with_suffix(".txt")
    try:
        relative = image_path.relative_to(dataset_root)
    except ValueError:
        relative = Path(image_path.name)
    return (dataset_root / "labels" / relative).with_suffix(".txt")


def inspect_image(image_path: Path):
    try:
        with Image.open(image_path) as image:
            image.verify()
        return None
    except (OSError, ValueError) as exc:
        return f"corrupt image: {exc}"


def audit_dataset(yaml_path: Path, model_names):
    audit = {
        "dataset_yaml": str(yaml_path),
        "dataset_root": None,
        "splits": {},
        "status": "invalid",
        "errors": [],
        "warnings": [],
        "test_images_total": 0,
        "valid_samples": 0,
        "invalid_samples": 0,
        "missing_label_files": 0,
        "corrupt_images": 0,
        "invalid_label_files": 0,
        "valid_instances": 0,
        "instances_by_class_id": {},
        "class_names": {},
        "train_test_overlap_count": 0,
    }
    try:
        config = yaml.safe_load(yaml_path.read_text(encoding="utf-8-sig"))
    except (OSError, yaml.YAMLError) as exc:
        audit["errors"].append(f"Cannot read dataset YAML: {exc}")
        return audit
    if not isinstance(config, dict):
        audit["errors"].append("Dataset YAML must contain a mapping.")
        return audit

    dataset_root_value = config.get("path", ".")
    dataset_root = Path(str(dataset_root_value)).expanduser()
    if not dataset_root.is_absolute():
        dataset_root = yaml_path.parent / dataset_root
    dataset_root = dataset_root.resolve()
    audit["dataset_root"] = str(dataset_root)
    names = class_names_by_id(config.get("names"))
    audit["class_names"] = {str(class_id): name for class_id, name in names.items()}
    if not names:
        audit["errors"].append("Dataset YAML does not define class names.")
    if config.get("nc") is not None and int(config["nc"]) != len(names):
        audit["errors"].append("Dataset YAML nc does not match the number of names.")
    model_names = class_names_by_id(model_names)
    if names and {
        class_id: normalized_name(name) for class_id, name in names.items()
    } != {
        class_id: normalized_name(name) for class_id, name in model_names.items()
    }:
        audit["errors"].append(
            "Dataset class IDs/names do not match best.pt class IDs/names."
        )
    if "test" not in config or not config["test"]:
        audit["errors"].append("Dataset YAML has no test split.")
        return audit

    test_images = resolve_split_paths(config["test"], yaml_path, dataset_root)
    train_images = resolve_split_paths(config["train"], yaml_path, dataset_root) if config.get("train") else []
    val_images = resolve_split_paths(config["val"], yaml_path, dataset_root) if config.get("val") else []
    audit["splits"] = {
        "train": {"configured": config.get("train"), "resolved_images": len(train_images)},
        "val": {"configured": config.get("val"), "resolved_images": len(val_images)},
        "test": {"configured": config.get("test"), "resolved_images": len(test_images)},
    }
    audit["test_images_total"] = len(test_images)
    if not test_images:
        audit["errors"].append("Test split contains no resolvable images.")
        return audit
    if config.get("train") and not train_images:
        audit["errors"].append("Training split is configured but has no resolvable images.")
    overlap = set(test_images).intersection(train_images)
    audit["train_test_overlap_count"] = len(overlap)
    if overlap:
        audit["errors"].append(
            f"Test split overlaps the training split by {len(overlap)} image(s)."
        )

    counts = Counter()
    for image_path in test_images:
        sample_errors = []
        sample_counts = Counter()
        image_error = inspect_image(image_path)
        if image_error:
            audit["corrupt_images"] += 1
            sample_errors.append(image_error)
        label_path = label_path_for(image_path, dataset_root)
        if not label_path.is_file():
            audit["missing_label_files"] += 1
            sample_errors.append(f"missing label file: {label_path}")
        else:
            try:
                label_lines = [
                    line.strip()
                    for line in label_path.read_text(encoding="utf-8-sig").splitlines()
                    if line.strip()
                ]
                for line_number, line in enumerate(label_lines, start=1):
                    fields = line.split()
                    if len(fields) != 5:
                        raise ValueError(f"line {line_number}: expected 5 YOLO fields")
                    class_value = float(fields[0])
                    coords = [float(value) for value in fields[1:]]
                    if not class_value.is_integer():
                        raise ValueError(f"line {line_number}: class ID is not an integer")
                    class_id = int(class_value)
                    if class_id not in names:
                        raise ValueError(f"line {line_number}: unknown class ID {class_id}")
                    if not all(math.isfinite(value) for value in coords):
                        raise ValueError(f"line {line_number}: non-finite box coordinate")
                    x_center, y_center, width, height = coords
                    if (
                        not 0 <= x_center <= 1
                        or not 0 <= y_center <= 1
                        or not 0 < width <= 1
                        or not 0 < height <= 1
                        or x_center - width / 2 < 0
                        or x_center + width / 2 > 1
                        or y_center - height / 2 < 0
                        or y_center + height / 2 > 1
                    ):
                        raise ValueError(f"line {line_number}: invalid normalized box")
                    sample_counts[class_id] += 1
            except (OSError, UnicodeError, ValueError) as exc:
                audit["invalid_label_files"] += 1
                sample_errors.append(f"invalid label file: {exc}")
        if sample_errors:
            audit["invalid_samples"] += 1
            audit["warnings"].append(f"{image_path}: {'; '.join(sample_errors)}")
        else:
            audit["valid_samples"] += 1
            counts.update(sample_counts)

    audit["valid_instances"] = sum(counts.values())
    audit["instances_by_class_id"] = {
        str(class_id): counts.get(class_id, 0) for class_id in sorted(names)
    }
    if audit["invalid_samples"]:
        audit["errors"].append(
            f"{audit['invalid_samples']} of {audit['test_images_total']} test samples failed validation."
        )
    if not audit["errors"] and audit["valid_samples"]:
        audit["status"] = "valid"
    return audit


def write_blocked_report(model_names, hash_before, reason, audit=None, candidates=None):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if audit is None:
        audit = {
            "status": "missing",
            "test_images_total": 0,
            "valid_samples": 0,
            "invalid_samples": 0,
            "missing_label_files": None,
            "corrupt_images": None,
            "invalid_label_files": None,
            "valid_instances": None,
            "instances_by_class_id": None,
            "train_test_overlap_count": None,
            "errors": [reason],
            "note": "No test images were scanned because no dataset YAML/test split was available.",
        }
    summary = {
        "status": "BLOCKED",
        "evaluation_date_utc": datetime.now(timezone.utc).isoformat(),
        "model_checkpoint": str(MODEL_PATH),
        "model_sha256_before": hash_before,
        "model_sha256_after": sha256(MODEL_PATH),
        "model_integrity": hash_before == sha256(MODEL_PATH),
        "model_architecture": "YOLOv8 Small",
        "ultralytics_version": __import__("ultralytics").__version__,
        "model_classes_by_id": {str(k): v for k, v in class_names_by_id(model_names).items()},
        "dataset_configuration": audit.get("dataset_yaml"),
        "dataset_audit": audit,
        "dataset_yaml_candidates": [str(path) for path in (candidates or [])],
        "blocking_reason": reason,
        "metrics": None,
        "mlflow_run_id": None,
    }
    (OUTPUT_DIR / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    report = [
        "# Genuine YOLOv8 Test Evaluation",
        "",
        "**Status: BLOCKED — no verified labeled test dataset is available.**",
        "",
        f"- Reason: {reason}",
        f"- Model checkpoint: `{MODEL_PATH}`",
        f"- Model SHA256 before/after: `{hash_before}` / `{summary['model_sha256_after']}`",
        f"- Model classes by ID: `{summary['model_classes_by_id']}`",
        "- Evaluation metrics: not calculated; no validation or training split was substituted.",
        "- Confusion matrix, PR curve, and F1 curve: not generated because evaluation did not run.",
        "- MLflow evaluation run: not created because there are no measured evaluation results to log.",
        "",
        "Provide a dataset YAML with a genuine `test` split and matching YOLO image/label files, then rerun `scripts/evaluate_model.py`.",
    ]
    (OUTPUT_DIR / "evaluation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return summary


def list_of_numbers(value):
    if value is None:
        return []
    import numpy as np

    array = np.asarray(value)
    if array.ndim == 0:
        return [float(array)]
    if array.ndim > 1:
        array = array.mean(axis=tuple(range(1, array.ndim)))
    return [float(item) for item in array.tolist()]


def main():
    parser = argparse.ArgumentParser(
        description="Audit a YOLO test split, evaluate best.pt, and log real results to MLflow."
    )
    parser.add_argument("--data", help="Dataset YAML with an independent test split")
    parser.add_argument("--split", default="test", choices=("test",))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", help="Optional Ultralytics device selector; defaults to auto")
    args = parser.parse_args()

    if not MODEL_PATH.is_file():
        print(f"FAILED: model checkpoint not found: {MODEL_PATH}")
        return 1
    hash_before = sha256(MODEL_PATH)
    from ultralytics import YOLO

    model = YOLO(str(MODEL_PATH))
    model_names = class_names_by_id(model.names)
    candidates = discover_dataset_yamls()
    data_path = Path(args.data).expanduser().resolve() if args.data else None
    if data_path is None and len(candidates) == 1:
        data_path = candidates[0]
    if data_path is None:
        if len(candidates) > 1:
            reason = "Multiple dataset YAMLs were found; select the intended test dataset with --data."
        else:
            reason = "No project dataset YAML defining train/validation/test splits was found."
        write_blocked_report(model_names, hash_before, reason, candidates=candidates)
        print("BLOCKED: " + reason)
        print("Model classes by ID:", model_names)
        print("Evaluation summary:", OUTPUT_DIR / "evaluation_summary.json")
        return 2
    if not data_path.is_file():
        reason = f"Dataset YAML does not exist: {data_path}"
        write_blocked_report(model_names, hash_before, reason, candidates=candidates)
        print("BLOCKED: " + reason)
        return 2

    audit = audit_dataset(data_path, model_names)
    if audit["status"] != "valid":
        reason = "; ".join(audit["errors"]) or "Test dataset validation failed."
        write_blocked_report(model_names, hash_before, reason, audit, candidates)
        print("BLOCKED: " + reason)
        print(json.dumps(audit, indent=2))
        return 2

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    validation_root = OUTPUT_DIR / "ultralytics_runs"
    validation_args = {
        "data": str(data_path),
        "split": args.split,
        "imgsz": args.imgsz,
        "plots": True,
        "project": str(validation_root),
        "name": "test",
        "exist_ok": True,
    }
    if args.device:
        validation_args["device"] = args.device
    results = model.val(**validation_args)
    hash_after = sha256(MODEL_PATH)
    if hash_after != hash_before:
        raise RuntimeError("best.pt changed during evaluation; integrity check failed.")

    box = results.box
    precision_by_class = list_of_numbers(getattr(box, "p", None))
    recall_by_class = list_of_numbers(getattr(box, "r", None))
    map50_by_class = list_of_numbers(getattr(box, "ap50", None))
    map_by_class = list_of_numbers(getattr(box, "ap", None))
    evaluated_class_ids = [
        int(value) for value in list_of_numbers(getattr(box, "ap_class_index", None))
    ]
    per_class = {}
    for metric_index, class_id in enumerate(evaluated_class_ids):
        if class_id not in model_names:
            continue
        name = model_names[class_id]
        per_class[str(class_id)] = {
            "name": name,
            "precision": precision_by_class[metric_index] if metric_index < len(precision_by_class) else None,
            "recall": recall_by_class[metric_index] if metric_index < len(recall_by_class) else None,
            "map50": map50_by_class[metric_index] if metric_index < len(map50_by_class) else None,
            "map50_95": map_by_class[metric_index] if metric_index < len(map_by_class) else None,
            "instances": audit["instances_by_class_id"].get(str(class_id), 0),
        }
    for class_id, name in model_names.items():
        per_class.setdefault(str(class_id), {
            "name": name,
            "precision": None,
            "recall": None,
            "map50": None,
            "map50_95": None,
            "instances": audit["instances_by_class_id"].get(str(class_id), 0),
        })
    metrics = {
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "per_class": per_class,
        "evaluated_images": audit["valid_samples"],
        "evaluated_instances": audit["valid_instances"],
    }

    result_dir = Path(model.validator.save_dir).resolve()
    for plot_name in ("confusion_matrix.png", "PR_curve.png", "F1_curve.png"):
        plot_path = result_dir / plot_name
        if plot_path.is_file():
            shutil.copy2(plot_path, OUTPUT_DIR / plot_name)
    confusion = getattr(getattr(results, "confusion_matrix", None), "matrix", None)
    if confusion is None:
        confusion = getattr(getattr(model.validator, "confusion_matrix", None), "matrix", None)
    if confusion is not None:
        import numpy as np

        matrix = np.asarray(confusion)
        np.savetxt(OUTPUT_DIR / "confusion_matrix.csv", matrix, delimiter=",", fmt="%.6f")
        if not (OUTPUT_DIR / "confusion_matrix.png").is_file():
            import matplotlib.pyplot as plt

            figure, axis = plt.subplots(figsize=(7, 6))
            axis.imshow(matrix, interpolation="nearest", cmap="Blues")
            axis.set_title("Confusion Matrix")
            axis.set_xlabel("Predicted class")
            axis.set_ylabel("True class")
            figure.tight_layout()
            figure.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
            plt.close(figure)

    run_id = None
    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001"))
    mlflow.set_experiment("Road_Sign_Reflectivity_Detection")
    with mlflow.start_run(run_name="best_pt_test_evaluation") as run:
        run_id = run.info.run_id
        mlflow.log_params({
            "model_architecture": "YOLOv8 Small",
            "model_checkpoint": str(MODEL_PATH),
            "model_sha256": hash_before,
            "dataset_yaml": str(data_path),
            "dataset_split": args.split,
            "dataset_test_images": audit["valid_samples"],
            "dataset_test_instances": audit["valid_instances"],
            "image_size": args.imgsz,
            "ultralytics_version": __import__("ultralytics").__version__,
        })
        mlflow.log_metrics({
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "mAP50": metrics["map50"],
            "mAP50-95": metrics["map50_95"],
        })
        for class_id, values in per_class.items():
            class_metrics = {
                f"class_{class_id}_precision": values["precision"],
                f"class_{class_id}_recall": values["recall"],
                f"class_{class_id}_mAP50": values["map50"],
                f"class_{class_id}_mAP50_95": values["map50_95"],
            }
            mlflow.log_metrics({
                key: value for key, value in class_metrics.items() if value is not None
            })
        summary = {
            "status": "COMPLETED",
            "evaluation_date_utc": datetime.now(timezone.utc).isoformat(),
            "model_checkpoint": str(MODEL_PATH),
            "model_sha256_before": hash_before,
            "model_sha256_after": hash_after,
            "model_integrity": hash_before == hash_after,
            "model_architecture": "YOLOv8 Small",
            "ultralytics_version": __import__("ultralytics").__version__,
            "model_classes_by_id": {str(k): v for k, v in model_names.items()},
            "dataset_configuration": str(data_path),
            "dataset_audit": audit,
            "evaluation_parameters": {
                "split": args.split,
                "image_size": args.imgsz,
                "confidence": "Ultralytics default",
                "iou": "Ultralytics default",
                "device": args.device or "auto",
            },
            "metrics": metrics,
            "mlflow_run_id": run_id,
            "plots_directory": str(OUTPUT_DIR),
        }
        (OUTPUT_DIR / "evaluation_summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )
        report_lines = [
            "# Genuine YOLOv8 Test Evaluation",
            "",
            "**Status: COMPLETED.** Metrics below are from Ultralytics test-split evaluation.",
            "",
            f"- Evaluation date (UTC): {summary['evaluation_date_utc']}",
            f"- Model: `{MODEL_PATH}` (YOLOv8 Small)",
            f"- SHA256 before/after: `{hash_before}` / `{hash_after}`",
            f"- Dataset YAML: `{data_path}`",
            f"- Split: `{args.split}`",
            f"- Test images: {metrics['evaluated_images']} valid / {audit['test_images_total']} total",
            f"- Labeled instances: {metrics['evaluated_instances']}",
            f"- Precision: {metrics['precision']:.6f}",
            f"- Recall: {metrics['recall']:.6f}",
            f"- mAP50: {metrics['map50']:.6f}",
            f"- mAP50-95: {metrics['map50_95']:.6f}",
            f"- MLflow run: `{run_id}`",
            "",
            "## Per-class results",
            "",
            "| ID | Class | Precision | Recall | mAP50 | mAP50-95 | Instances |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
        for class_id, values in per_class.items():
            report_lines.append(
                f"| {class_id} | {values['name']} | {values['precision']} | "
                f"{values['recall']} | {values['map50']} | "
                f"{values['map50_95']} | {values['instances']} |"
            )
        report_lines.extend([
            "",
            "Confusion matrix, PR curve, and F1 curve are copied from the Ultralytics test evaluation output when available.",
        ])
        (OUTPUT_DIR / "evaluation_report.md").write_text(
            "\n".join(report_lines) + "\n",
            encoding="utf-8",
        )
        for artifact in OUTPUT_DIR.iterdir():
            if artifact.is_file() and artifact.name in {
                "evaluation_summary.json",
                "evaluation_report.md",
                "confusion_matrix.png",
                "confusion_matrix.csv",
                "PR_curve.png",
                "F1_curve.png",
            }:
                mlflow.log_artifact(str(artifact), artifact_path="evaluation")
    print(f"Evaluation completed. MLflow run ID: {run_id}")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
