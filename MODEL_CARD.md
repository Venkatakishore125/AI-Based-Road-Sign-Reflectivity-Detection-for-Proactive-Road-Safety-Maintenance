# Model Card

## Model details
- Architecture: YOLOv8 Small
- Task: Object detection
- Expected weights path: models/best.pt

## Classes
| Class ID | Label |
|---:|---|
| 0 | Non Reflective |
| 1 | Reflective |

Verify this class order against the dataset configuration used during training.

## Intended use
Assistive analysis of road-sign images and sampled video frames. Predictions may help prioritize manual road-safety inspections.

## Limitations
- Results depend on training data, lighting, distance, occlusion, image quality, and camera angle.
- Confidence is a per-detection score, not overall model accuracy.
- Do not use this model as the sole basis for road maintenance or safety decisions.
- Report evaluation metrics only when supported by a held-out, labeled test set.

## Evaluation status
**Pending — no genuine test metrics are available yet.**

The shared project dataset was inspected on 2026-12-07. It contains road-sign images organized by reflectivity class and lighting condition, but no annotation files, YOLO dataset YAML, or independent train/validation/test splits were found. The collection is therefore not currently suitable for calculating detection Precision, Recall, mAP50, or mAP50-95.

No metrics have been estimated or substituted from training/validation results. The evaluation workflow in `scripts/evaluate_model.py` requires a verified labeled YOLO test split before it will run and log results to MLflow. See [the evaluation report](reports/model_evaluation/evaluation_report.md).

## Weights
The trained best.pt file is excluded from normal Git commits by default. Consider Git LFS or a GitHub Release for distributing large model weights.
