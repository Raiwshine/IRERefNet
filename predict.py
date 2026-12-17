"""Run paired inference and draw the same oriented detections on both views."""

import argparse
import csv
import json
from pathlib import Path

from irerefnet.cli import ROOT, image_size, positive


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--rgb", type=Path, required=True, help="Visible image or directory")
    parser.add_argument("--ir", type=Path, required=True, help="Registered IR image or directory")
    parser.add_argument("--save-dir", type=Path, default=ROOT / "runs" / "predict")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=image_size, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--max-det", type=positive, default=1000)
    parser.add_argument("--limit", type=positive, help="Process only the first N pairs.")
    parser.add_argument("--crop-border", type=int, default=0, help="Crop both views before inference.")
    parser.add_argument("--output-crop-border", type=int, default=0, help="Crop only the output PNG files.")
    parser.add_argument("--line-width", type=positive, default=2)
    parser.add_argument("--hide-labels", action="store_true")
    parser.add_argument("--hide-conf", action="store_true")
    parser.add_argument(
        "--legacy-input", action="store_true", help="Use the original visualization script's RGB order."
    )
    args = parser.parse_args()
    if not 0 <= args.conf <= 1 or not 0 <= args.iou <= 1:
        parser.error("--conf and --iou must be in [0, 1]")
    return args


def main():
    args = parse_args()
    import numpy as np
    from ultralytics.utils.torch_utils import select_device

    from irerefnet.checkpoints import load_model
    from irerefnet.data.pairs import pair_images, read_image, stack_pair
    from irerefnet.export import export_view
    from irerefnet.inference import predict_pair

    pairs = pair_images(args.rgb, args.ir)[: args.limit]
    if args.save_dir.exists() and any(args.save_dir.iterdir()):
        raise FileExistsError(f"Choose an empty output directory. Found files in {args.save_dir}")
    model = load_model(args.weights, select_device(args.device))
    names = model.names
    args.save_dir.mkdir(parents=True, exist_ok=True)
    with (args.save_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair", "rgb_image", "ir_image", "fused_detections", *names.values()])
        for i, (key, rgb_path, ir_path) in enumerate(pairs, 1):
            rgb, ir = read_image(rgb_path), read_image(ir_path)
            if rgb.shape != ir.shape:
                raise ValueError(f"Register both views before prediction. Shapes differ for {key}.")
            if args.legacy_input:
                image = np.concatenate([rgb[..., ::-1], ir[..., ::-1]], axis=2)
            else:
                image = stack_pair(rgb, read_image(ir_path, gray=True))
            rows, transform = predict_pair(
                model,
                image,
                size=args.imgsz,
                border=args.crop_border,
                conf=args.conf,
                iou=args.iou,
                max_det=args.max_det,
            )
            for view, path, canvas in (("rgb", rgb_path, rgb), ("ir", ir_path, ir)):
                export_view(args.save_dir / view, key, path, canvas, rows, names, args, transform)
            counts = np.bincount(rows[:, 5].astype(int), minlength=len(names))
            writer.writerow([key, rgb_path.name, ir_path.name, len(rows), *counts])
            print(f"[{i}/{len(pairs)}] {key}  {len(rows)} detections")
    summary = {
        "pairs_processed": len(pairs),
        "weights": args.weights.name,
        "classes": names,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "legacy_input": args.legacy_input,
        "metrics_computed": False,
    }
    (args.save_dir / "run_config.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved to {args.save_dir.resolve()}")


if __name__ == "__main__":
    main()
