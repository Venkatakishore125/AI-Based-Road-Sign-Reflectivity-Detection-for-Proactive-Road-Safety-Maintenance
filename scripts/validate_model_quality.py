import argparse
import hashlib
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", help="YOLO dataset YAML containing a separate evaluation dataset")
    parser.add_argument("--precision-min", type=float, default=None)
    parser.add_argument("--recall-min", type=float, default=None)
    parser.add_argument("--map50-min", type=float, default=None)
    parser.add_argument("--map50-95-min", type=float, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    model_path = root / "best.pt"
    if not model_path.exists():
        if not args.data:
            print("SKIPPED: best.pt is excluded from Git; no evaluation dataset was supplied")
            return 0
        print("FAILED: best.pt is missing")
        return 1

    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    print(f"Model: {model_path}")
    print(f"SHA256: {model_hash}")

    if not args.data:
        print("SKIPPED: no evaluation dataset supplied; quality thresholds were not claimed")
        return 0

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = root / data_path
    if not data_path.exists():
        print(f"FAILED: evaluation dataset not found: {data_path}")
        return 1

    from ultralytics import YOLO

    model = YOLO(str(model_path))
    metrics = model.val(data=str(data_path), verbose=False)
    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)

    print(f"precision={precision:.6f}")
    print(f"recall={recall:.6f}")
    print(f"mAP50={map50:.6f}")
    print(f"mAP50-95={map50_95:.6f}")

    thresholds = (
        ("precision", precision, args.precision_min),
        ("recall", recall, args.recall_min),
        ("mAP50", map50, args.map50_min),
        ("mAP50-95", map50_95, args.map50_95_min),
    )
    failed = [name for name, value, minimum in thresholds if minimum is not None and value < minimum]
    if failed:
        print("FAILED: thresholds not met: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
