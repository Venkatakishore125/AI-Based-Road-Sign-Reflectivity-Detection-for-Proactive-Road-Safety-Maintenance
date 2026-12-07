# Genuine YOLOv8 Test Evaluation

**Status: BLOCKED — the shared image collection is not a labeled YOLO test dataset.**

## Dataset inspection (2026-12-07)

The publicly shared Google Drive folder `Project Ai based Road Reflectivity` was inspected. It contains two top-level categories:
- `Non-Reflective/` with `Day Time/` and `Night Time/`
- `Reflective/` with `Day/` and `Night/`

The inspected leaf folders contain image files (JPG/PNG) directly. No YOLO `images/` and `labels/` structure, annotation files (`.txt`, `.xml`, or `.json`), dataset YAML, or independent train/validation/test splits were found. Class/lighting folders alone do not provide bounding-box annotations required for object-detection metrics.

## Evaluation audit

- Blocking reason: No verified labeled test split and no project dataset YAML defining train/validation/test paths.
- Model checkpoint: `best.pt` (local checkpoint; intentionally excluded from Git)
- Model architecture: YOLOv8 Small
- Model SHA256 before/after: `dfbee16c0b6360ab541f32d620f6557a7c7db1c85c6ebbfa01c816397787de30` / `dfbee16c0b6360ab541f32d620f6557a7c7db1c85c6ebbfa01c816397787de30`
- Model classes by ID: `0: Non Reflective`, `1: Reflective`
- Test images audited: 0 (no test split was configured)
- Precision, Recall, mAP50, mAP50-95: **not calculated**
- Confusion matrix, PR curve, and F1 curve: not generated
- MLflow evaluation run: not created

No training or validation data was substituted, and no metrics were invented. The original checkpoint integrity hash remains unchanged.

## What is required to unblock evaluation

1. Annotate road-sign bounding boxes in YOLO format for both classes.
2. Create independent `train`, `val`, and `test` image/label splits, ensuring no train/test image overlap.
3. Add a dataset YAML with the correct class IDs/names and split paths.
4. Place the YAML and dataset outside the Git repository, then run:

```powershell
.\\.venv311\\Scripts\\python.exe .\\scripts\\evaluate_model.py --data C:\\path\\to\\data.yaml --split test
```

The evaluation script audits image validity, label format, class IDs, and train/test overlap before inference. It writes measured metrics and plots and logs an MLflow evaluation run only after a valid audit.
