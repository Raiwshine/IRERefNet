# IRERefNet

**Thermal Prior Refinement and Cross-Modal Fusion for Oriented Object Detection in Aerial RGB–Infrared Imagery**

[中文说明](README.zh-CN.md) · [Implementation and checkpoints](docs/implementation.md) · [Model configuration](configs/irerefnet.yaml)

IRERefNet predicts one set of oriented boxes from a registered visible and infrared image pair. Separate backbones extract three feature levels. Thermal priors modulate the infrared features, and a gated visible residual contributes at each level before the OBB head.

**Scope.** The default configuration reproduces the archived training entry point with thermal intensity disabled, fixed α and fixed β. The two available refinement checkpoint families are both intensity ablations. The implementation notes identify the differences from the manuscript. This source release contains no datasets, model weights or reported accuracy results.

## Start here

Use Python 3.10 or later. Install a matching PyTorch and torchvision pair for your device. Run these commands from the repository root in a clean environment.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python benchmark.py --device cpu --imgsz 128 --warmup 1 --iterations 3
```

The tests and benchmark work without external weights or images. The CPU checks used Python 3.12, PyTorch 2.7.1, torchvision 0.22.1 and Ultralytics 8.4.21. The project depends on the stock Ultralytics package. Use the scripts here to build the custom model.

## Prepare DroneVehicle

Set `--root` to the folder containing `visible` and `infrared`, or edit [configs/dronevehicle.yaml](configs/dronevehicle.yaml). A relative `path` in that YAML is resolved against the YAML file. A relative `--root` is resolved against the working directory.

| View | Image example | Annotation example |
| --- | --- | --- |
| Visible | `visible/images/train/001.jpg` | `visible/labels/train/001.txt` |
| Infrared | `infrared/images/train/001.jpg` | `infrared/labels/train/001.txt` |

Use the same layout for `val` and `test`. Images are paired by relative path without the extension, within one split. Prepare aligned 8-bit images. No image registration is performed. The loader repeats the grayscale infrared plane three times and preserves the visible channel order used by the original training code.

Each nonempty annotation line has one class ID and four normalized corners in perimeter order.

```text
class_id x1 y1 x2 y2 x3 y3 x4 y4
```

The class order is `0 car`, `1 truck`, `2 bus`, `3 van`, `4 freight_car`. Missing or empty individual label files represent empty views. The data loader merges the two annotation sets on demand. Supply the original per-view labels.

## Train

```bash
python train.py --root datasets/DroneVehicle --device 0 --batch 48 --workers 12 --epochs 300
python train.py --root datasets/DroneVehicle --model configs/dual_baseline.yaml --device 0 --batch 16
```

The first command uses `configs/irerefnet.yaml`. The second trains the concatenation baseline. Training starts from scratch at 640 pixels with seed 0, patience 50, optimizer `auto` and HSV augmentation disabled. Adjust `--batch` and `--workers` for available memory. For an explicit SGD run, pass `--optimizer SGD`. The first default run writes `runs/train/irerefnet/weights/best.pt`. Later runs receive numbered directories.

## Evaluate

```bash
python eval.py --root datasets/DroneVehicle --weights runs/train/irerefnet/weights/best.pt --split val --device 0
python eval.py --root datasets/DroneVehicle --weights runs/train/irerefnet/weights/best.pt --split test --device 0
```

Each run writes `metrics.json` under `runs/eval/` with the split, image-pair count, precision, recall, mAP50, mAP50–95 and per-class AP for evaluated classes. The displayed values are fractions. The default evaluation confidence threshold is 0.01 and rotated NMS uses 0.70. Only load trusted `.pt` files because these checkpoints contain serialized Python objects.

## Predict on paired images

```bash
python predict.py --weights runs/train/irerefnet/weights/best.pt --rgb datasets/DroneVehicle/visible/images/test --ir datasets/DroneVehicle/infrared/images/test --device 0 --save-dir runs/predict
```

Supply two images or two matching directories. The two views must have equal dimensions. Both canvases show the same fused detections. Each view has PNG, TXT and JSON outputs, with counts in `summary.csv`. Prediction TXT rows append confidence after the eight normalized coordinates. Use a fresh output directory for each run. See `python predict.py --help` for cropping and legacy input handling.

## Read the implementation

| Start with | What it controls |
| --- | --- |
| [irerefnet/model.py](irerefnet/model.py) | Branches, scale factors, layer routing, neck and OBB head |
| [irerefnet/nn/hmtpm.py](irerefnet/nn/hmtpm.py) | Thermal cues, prior pairing, per-level encoders and refinement |
| [irerefnet/nn/cpcs.py](irerefnet/nn/cpcs.py) | Shared prior mask and adaptive threshold |
| [irerefnet/nn/r2gaf.py](irerefnet/nn/r2gaf.py) | Signed response and representation-conditioned gate |
| [irerefnet/nn/ircfm.py](irerefnet/nn/ircfm.py) | Infrared-centered cross-modal residual |
| [irerefnet/data/](irerefnet/data/) | Pairing, union labels and synchronized augmentation |
| [irerefnet/engine.py](irerefnet/engine.py) | Trainer and standalone validator |
| [irerefnet/checkpoints.py](irerefnet/checkpoints.py) | Loader for current and historical checkpoints |

## Benchmark

```bash
python benchmark.py --weights runs/train/irerefnet/weights/best.pt --device 0 --imgsz 640 --warmup 50 --iterations 200
```

Timing covers the model forward pass on synthetic data already on the device. One pair counts as one sample. JSON and CSV files report throughput, batch latency, parameter count and estimated operations. THOP is the default profiler. For the original fvcore counting convention, install `fvcore` separately and pass `--profiler fvcore`. Report the profiler together with the estimate. Neither count covers every operation.

## Acknowledgments

This implementation uses [Ultralytics](https://github.com/ultralytics/ultralytics) for the detection backbone blocks, OBB head, trainer, validation utilities and loss. See [third-party notices](THIRD_PARTY_NOTICES.md).
