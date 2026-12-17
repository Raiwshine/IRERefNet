"""Small operations shared by the prior and fusion branches."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class RGBIRSplit(nn.Module):
    """The leading three planes are visible. The last three repeat one IR plane."""

    def forward(self, x: Tensor) -> list[Tensor]:
        if x.ndim != 4 or x.shape[1] != 6:
            raise ValueError(f"Expected [B, 6, H, W], got {tuple(x.shape)}")
        return [x[:, :3], x[:, 3:]]


class ConvBNAct(nn.Module):
    """Keep conv/bn/act names for compatibility with the original weights."""

    def __init__(self, c_in: int, c_out: int, kernel: int = 1, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel, padding=kernel // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.bn(self.conv(x)))


def resize_like(x: Tensor, reference: Tensor) -> Tensor:
    if x.shape[-2:] == reference.shape[-2:]:
        return x
    return F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)


def normalize(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Min-max normalization per sample and channel over spatial dimensions."""
    low = x.amin(dim=(-2, -1), keepdim=True)
    high = x.amax(dim=(-2, -1), keepdim=True)
    return (x - low) / (high - low + eps)


def register_scalar(module: nn.Module, name: str, value: float, learnable: bool) -> None:
    scalar = torch.tensor(float(value), dtype=torch.float32)
    if learnable:
        module.register_parameter(name, nn.Parameter(scalar))
    else:
        module.register_buffer(name, scalar)
