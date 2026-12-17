# IRERefNet 使用说明

[English](README.md) · [实现与旧权重说明](docs/implementation.md) · [模型参数](configs/irerefnet.yaml) · [数据路径](configs/dronevehicle.yaml)

IRERefNet 使用成对的可见光和红外航拍图像预测车辆旋转框。两条主干分别提取特征，红外先验在 P3、P4、P5 三个尺度调制红外特征，IRCFM 再将可见光残差加入红外分支。两幅图共享一组检测结果。

**默认配置对应原训练脚本的消融实验。** 原包中两组含 IRCFM 的权重均关闭热强度先验，区别在于 α 是否参与学习。默认配置保留固定 α 的版本。代码与论文稿在先验处理顺序、红外跨层连接和差异计算等方面还有区别，详见[实现对照](docs/implementation.md)。本包只含源码、配置、文档和测试。

## 1. 安装与快速检查

建议使用独立的 Python 3.10 或更高版本环境，先安装和本机设备匹配的 PyTorch、torchvision，再从项目根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python benchmark.py --device cpu --imgsz 128 --warmup 1 --iterations 3
```

后两条命令无需数据集和权重。测试使用 Python 3.12、PyTorch 2.7.1、torchvision 0.22.1 和 Ultralytics 8.4.21。模型由本项目的 Python 代码组装，无需向已安装的 Ultralytics 目录复制文件。

## 2. 准备数据

将 `--root` 指向包含 `visible` 与 `infrared` 的目录。也可修改 [dronevehicle.yaml](configs/dronevehicle.yaml) 的 `path`。配置内的相对路径以 YAML 所在目录为起点，命令行传入的相对路径以当前工作目录为起点。

| 模态 | 图像路径示例 | 标签路径示例 |
| --- | --- | --- |
| 可见光 | `visible/images/train/001.jpg` | `visible/labels/train/001.txt` |
| 红外 | `infrared/images/train/001.jpg` | `infrared/labels/train/001.txt` |

验证集和测试集分别使用 `val` 和 `test` 子目录。两种模态应事先配准，使用 8 位图像。相对路径和文件主名需一致，扩展名可以不同。图像缺失或同一相对路径存在多个同名图片时，程序会报告问题。

每个目标占一行。首列为类别编号，后面按轮廓顺序填写四个顶点的归一化坐标。

```text
class_id x1 y1 x2 y2 x3 y3 x4 y4
```

类别顺序沿用源码和权重中的 `0 car`、`1 truck`、`2 bus`、`3 van`、`4 freight_car`。请分别提供两种模态的原始 OBB 标签。程序按类别、外接框 IoU 和归一化中心距离配对，用最小面积矩形合并匹配框，保留其余框。单幅图的缺失或空标签按无目标处理。请检查两侧标签目录，避免误把缺失标注当作背景。

## 3. 训练

```bash
python train.py --root datasets/DroneVehicle --device 0 --batch 48 --workers 12 --epochs 300
```

训练从随机初始化开始。输入尺寸默认 640，随机种子为 0，早停耐心值为 50，优化器为 `auto`，关闭 HSV 增强。显存不足时可调小 `--batch`。如需明确指定 SGD，可加 `--optimizer SGD`。命令结束时会打印本次保存目录及最佳权重路径。

双分支拼接基线使用独立配置。

```bash
python train.py --root datasets/DroneVehicle --model configs/dual_baseline.yaml --device 0 --batch 16
```

## 4. 独立评测和预测

以下命令以首次默认训练得到的权重为例。后续同名运行会自动编号，请以实际目录为准。旧版完整模型文件也可通过 `--weights` 加载。只使用可信来源的 `.pt` 文件。

```bash
python eval.py --root datasets/DroneVehicle --weights runs/train/irerefnet/weights/best.pt --split val --device 0
python eval.py --root datasets/DroneVehicle --weights runs/train/irerefnet/weights/best.pt --split test --device 0
```

评测结果在 `runs/eval/` 下的 `metrics.json` 中，包含样本对数、精确率、召回率、mAP50、mAP50–95 和相应类别 AP。指标以小数保存。评测默认置信度阈值为 0.01，旋转 NMS 阈值为 0.70。

```bash
python predict.py --weights runs/train/irerefnet/weights/best.pt --rgb datasets/DroneVehicle/visible/images/test --ir datasets/DroneVehicle/infrared/images/test --device 0 --save-dir runs/predict
```

预测可以输入一对图像或两个目录。`rgb/` 与 `ir/` 下各有可视化图、四点坐标 TXT 和 JSON。预测 TXT 末列额外记录置信度。`summary.csv` 汇总每对图的检出数量。每次预测请使用空目录。

训练时，原数据集用 OpenCV 读入可见光图像，六通道张量按 `B,G,R,T,T,T` 排列。新版预测沿用此顺序。若需复查旧可视化脚本的输出，加 `--legacy-input`，可见光和红外均按原可视化脚本的三通道 RGB 方式读取。

## 5. 修改模型与查看速度

| 修改内容 | 入口 |
| --- | --- |
| 主干、融合位置和 OBB 头 | [model.py](irerefnet/model.py) |
| 先验组合与分尺度编码 | [hmtpm.py](irerefnet/nn/hmtpm.py) |
| 先验联合响应抑制 | [cpcs.py](irerefnet/nn/cpcs.py) |
| 响应与表征引导的自适应融合 | [r2gaf.py](irerefnet/nn/r2gaf.py) |
| 红外中心残差互补融合 | [ircfm.py](irerefnet/nn/ircfm.py) |
| 图像配对、标注合并与联合增强 | [data](irerefnet/data/) |
| 独立评测与训练器 | [engine.py](irerefnet/engine.py) |
| 兼容旧权重 | [checkpoints.py](irerefnet/checkpoints.py) |

```bash
python benchmark.py --weights runs/train/irerefnet/weights/best.pt --device 0 --imgsz 640 --warmup 50 --iterations 200
```

测速只统计设备上合成输入的前向传播，每对图像算一个样本，不含读图、预处理和 NMS。默认使用 THOP 估算计算量。若要沿用原脚本的 fvcore 统计方式，请单独安装 `fvcore` 后加 `--profiler fvcore`。比较不同方法时请统一输入尺寸、批量、精度、设备和统计方式。

项目依赖和上游许可文本见[第三方说明](THIRD_PARTY_NOTICES.md)。
