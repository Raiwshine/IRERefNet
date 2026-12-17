"""Train a six-channel IRERefNet detector on paired YOLO-OBB labels."""

from pathlib import Path

from irerefnet.cli import CONFIGS, data_parser, positive


def main():
    parser = data_parser(__doc__, training=True)
    parser.add_argument("--model", type=Path, default=CONFIGS / "irerefnet.yaml")
    parser.add_argument("--epochs", type=positive, default=300)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--optimizer", default="auto", help="Original default is auto. Use SGD to force it.")
    parser.add_argument("--no-amp", action="store_true", help="Disable automatic mixed precision.")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    from irerefnet.data.config import prepare_data
    from irerefnet.engine import PairedTrainer

    data = prepare_data(args.data, args.root, args.project, "train")
    trainer = PairedTrainer(
        overrides={
            "model": str(args.model.resolve(strict=True)),
            "data": str(data),
            "project": str(args.project.resolve()),
            "name": args.name or args.model.stem,
            "device": args.device,
            "epochs": args.epochs,
            "batch": args.batch,
            "imgsz": args.imgsz,
            "workers": args.workers,
            "seed": args.seed,
            "patience": args.patience,
            "optimizer": args.optimizer,
            "amp": not args.no_amp,
            "plots": not args.no_plots,
            "pretrained": False,
            "cache": False,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
        }
    )
    trainer.train()
    print(f"Run directory: {trainer.save_dir}")
    if trainer.best.is_file():
        print(f"Best checkpoint: {trainer.best}")


if __name__ == "__main__":
    main()
