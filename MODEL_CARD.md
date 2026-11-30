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
- Report evaluation metrics only when supported by a held-out test set.

## Evaluation
Add the final test-set metrics from the actual evaluation run here.

## Weights
The trained best.pt file is excluded from normal Git commits by default. Consider Git LFS or a GitHub Release for distributing large model weights.
