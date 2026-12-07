# Genuine YOLOv8 Test Evaluation

**Status: BLOCKED — no verified labeled test dataset is available.**

- Reason: No project dataset YAML defining train/validation/test splits was found.
- Model checkpoint: `best.pt` (local checkpoint; excluded from Git)
- Model SHA256 before/after: `dfbee16c0b6360ab541f32d620f6557a7c7db1c85c6ebbfa01c816397787de30` / `dfbee16c0b6360ab541f32d620f6557a7c7db1c85c6ebbfa01c816397787de30`
- Model classes by ID: `{'0': 'Non Reflective', '1': 'Reflective'}`
- Evaluation metrics: not calculated; no validation or training split was substituted.
- Confusion matrix, PR curve, and F1 curve: not generated because evaluation did not run.
- MLflow evaluation run: not created because there are no measured evaluation results to log.

Provide a dataset YAML with a genuine `test` split and matching YOLO image/label files, then rerun `scripts/evaluate_model.py`.
