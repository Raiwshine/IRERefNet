"""Evaluate a trusted IRERefNet checkpoint on a paired validation or test split."""

import json
from pathlib import Path

from irerefnet.cli import data_parser, positive


def main():
    parser = data_parser(__doc__, training=False)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--conf", type=float, default=0.01, help="Minimum confidence for OBB evaluation.")
    parser.add_argument("--iou", type=float, default=0.7, help="Rotated NMS IoU threshold.")
    parser.add_argument("--max-det", type=positive, default=300)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()

    if not 0 <= args.conf <= 1 or not 0 <= args.iou <= 1:
        parser.error("--conf and --iou must be in [0, 1]")

    from irerefnet.checkpoints import load_model
    from irerefnet.data.config import prepare_data
    from irerefnet.engine import PairedValidator

    data = prepare_data(args.data, args.root, args.project, args.split)
    model = load_model(args.weights)
    validator = PairedValidator(
        args={
            "task": "obb",
            "mode": "val",
            "data": str(data),
            "model": str(args.weights.resolve()),
            "project": str(args.project.resolve()),
            "name": args.name or args.split,
            "device": args.device,
            "split": args.split,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "workers": args.workers,
            "conf": args.conf,
            "iou": args.iou,
            "max_det": args.max_det,
            "plots": args.plots,
        }
    )
    stats = validator(model=model)
    report = {
        "split": args.split,
        "pairs": int(validator.seen),
        "weights": args.weights.name,
        "imgsz": args.imgsz,
        "confidence": args.conf,
        "nms_iou": args.iou,
        "max_det": args.max_det,
        "metrics": {key: float(value) for key, value in stats.items()},
        "per_class": {},
    }
    box = validator.metrics.box
    for i, class_id in enumerate(box.ap_class_index):
        report["per_class"][validator.names[int(class_id)]] = {
            "mAP50": float(box.ap50[i]),
            "mAP50-95": float(box.ap[i]),
        }
    output = validator.save_dir / "metrics.json"
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Metrics saved to {output}")


if __name__ == "__main__":
    main()
