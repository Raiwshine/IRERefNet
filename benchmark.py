"""Measure forward speed, parameter count and estimated operations on synthetic image pairs."""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from irerefnet.cli import CONFIGS, ROOT, image_size, positive


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--weights", type=Path, help="Trusted local checkpoint")
    model.add_argument("--model", type=Path, help="Recipe for a model with random weights")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=image_size, default=640)
    parser.add_argument("--batch", type=positive, default=1)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=positive, default=200)
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--profiler", choices=("thop", "fvcore", "none"), default="thop")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "benchmark")
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    return args


def profile(model, images, profiler):
    """Estimate recognized operations only. Timing is completed before installing any hooks."""
    if profiler == "none":
        return {}
    if profiler == "thop":
        from thop import profile as count_macs

        macs, _ = count_macs(model, inputs=(images,), verbose=False)
        return {"estimated_gflops_per_pair": 2 * macs / images.shape[0] / 1e9}

    from collections import Counter

    from fvcore.nn import FlopCountAnalysis, jit_handles

    def two_flops_per_mac(handler):
        def count(inputs, outputs):
            result = handler(inputs, outputs)
            if isinstance(result, dict):
                return Counter({key: value * 2 for key, value in result.items()})
            return 2 * result

        return count

    # Match the archived benchmark's default fvcore convention for multiply-accumulate operations.
    analysis = FlopCountAnalysis(model, (images,))
    for op in ("_convolution", "addmm", "bmm", "matmul", "mm", "linear", "einsum"):
        handler = getattr(jit_handles, ("conv" if op == "_convolution" else op) + "_flop_jit")
        analysis.set_op_handle(f"aten::{op}", two_flops_per_mac(handler))
    analysis.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
    return {
        "estimated_gflops_per_pair": analysis.total() / images.shape[0] / 1e9,
        "unsupported_ops": dict(analysis.unsupported_ops()),
    }


def main():
    args = parse_args()
    import torch
    from ultralytics.utils.torch_utils import select_device

    from irerefnet.checkpoints import load_model
    from irerefnet.model import IRERefNet

    device = select_device(args.device)
    if args.half and device.type != "cuda":
        raise ValueError("--half requires a CUDA device")
    torch.manual_seed(args.seed)
    recipe = args.model or CONFIGS / "irerefnet.yaml"
    model = load_model(args.weights) if args.weights else IRERefNet(recipe)
    dtype = torch.float16 if args.half else torch.float32
    model = model.eval().to(device=device, dtype=dtype)
    images = torch.rand(args.batch, 6, args.imgsz, args.imgsz, dtype=dtype, device=device)

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    elapsed = []
    with torch.inference_mode():
        for _ in range(args.warmup):
            model(images)
        synchronize()
        for _ in range(args.iterations):
            start = time.perf_counter()
            model(images)
            synchronize()
            elapsed.append(time.perf_counter() - start)
        stats = {
            "model": (args.weights or recipe).name,
            "parameters": sum(p.numel() for p in model.parameters()),
            "input_shape": list(images.shape),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "precision": str(dtype),
            "torch": str(torch.__version__),
            "warmup": args.warmup,
            "iterations": args.iterations,
            "seed": args.seed,
            "pairs_per_second": args.batch / statistics.mean(elapsed),
            "mean_ms_per_batch": statistics.mean(elapsed) * 1000,
            "median_ms_per_batch": statistics.median(elapsed) * 1000,
            "profiler": args.profiler,
            **profile(model, images, args.profiler),
        }

    from ultralytics.utils.files import increment_path

    output = increment_path(args.output_dir, mkdir=True)
    text = json.dumps(stats, indent=2, ensure_ascii=False)
    (output / "benchmark.json").write_text(text + "\n", encoding="utf-8")
    with (output / "benchmark.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=stats.keys())
        writer.writeheader()
        writer.writerow(stats)
    print(text)
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
