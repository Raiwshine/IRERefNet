"""Hierarchical Mechanism-Aware Thermal Prior Modeling (HMTPM)."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .common import ConvBNAct, normalize, resize_like
from .cpcs import CPCS
from .r2gaf import R2GAF


class ThermalPriorExtractor(nn.Module):
    """Return normalized gradient, local contrast, background residual and intensity."""

    def __init__(self, local_ks: int = 7, bg_ks: int = 31, eps: float = 1e-6):
        super().__init__()
        if any(k < 1 or k % 2 == 0 for k in (local_ks, bg_ks)):
            raise ValueError("Both averaging windows must be positive odd numbers.")
        self.local_ks, self.bg_ks, self.eps = local_ks, bg_ks, eps
        sobel = torch.tensor([[-1.0, 0, 1], [-2.0, 0, 2], [-1.0, 0, 1]])
        self.register_buffer("sobel_x", sobel.reshape(1, 1, 3, 3), persistent=False)
        self.register_buffer("sobel_y", sobel.T.contiguous().reshape(1, 1, 3, 3), persistent=False)

    @staticmethod
    def _local_mean(x: Tensor, size: int) -> Tensor:
        return F.avg_pool2d(F.pad(x, (size // 2,) * 4, mode="reflect"), kernel_size=size, stride=1)

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        infrared = image if image.shape[1] == 1 else image.mean(dim=1, keepdim=True)
        infrared = normalize(infrared, self.eps)
        gx = F.conv2d(infrared, self.sobel_x.to(infrared), padding=1)
        gy = F.conv2d(infrared, self.sobel_y.to(infrared), padding=1)
        gradient = torch.sqrt(gx * gx + gy * gy + self.eps)
        contrast = (infrared - self._local_mean(infrared, self.local_ks)).abs()
        residual = (infrared - self._local_mean(infrared, self.bg_ks)).abs()
        return (
            normalize(gradient, self.eps),
            normalize(contrast, self.eps),
            normalize(residual, self.eps),
            normalize(infrared, self.eps),
        )


class PriorEncoder(nn.Module):
    """Project a two-channel prior pair to the width of one backbone level."""

    def __init__(self, channels: int):
        super().__init__()
        hidden = min(64, max(16, channels // 4))
        self.net = nn.Sequential(
            ConvBNAct(2, hidden),
            ConvBNAct(hidden, hidden, kernel=3, groups=hidden),
            ConvBNAct(hidden, hidden),
            nn.Conv2d(hidden, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, pair: Tensor) -> Tensor:
        return self.net(pair)


class HMTPM(nn.Module):
    """Build and encode overlapping pairs for P3, P4 and P5, in that order."""

    def __init__(
        self,
        channels: Sequence[int],
        *,
        cpcs: dict,
        local_ks: int = 7,
        bg_ks: int = 31,
        use_gradient: bool = True,
        use_contrast: bool = True,
        use_residual: bool = True,
        use_intensity: bool = False,
    ):
        super().__init__()
        self.use_gradient = use_gradient
        self.use_contrast = use_contrast
        self.use_residual = use_residual
        self.use_intensity = use_intensity
        self.prior_extractor = ThermalPriorExtractor(local_ks, bg_ks)
        # The original checkpoints index these submodules by pyramid level.
        for i, level in enumerate((3, 4, 5)):
            setattr(self, f"use_s{level}", cpcs["enabled"][i])
            suppressor = CPCS(
                eps=cpcs["eps"][i],
                k=cpcs["k"][i],
                tau=cpcs["tau"][i],
                kappa=cpcs["kappa"][i],
                dynamic_tau=cpcs["dynamic_tau"],
                learnable_weights=cpcs["learnable_weights"],
                use_intensity=level != 5 and use_intensity and cpcs["auxiliary_intensity"],
                lambda_i=cpcs["lambda_i"] if level != 5 else 0.0,
            )
            self.add_module(f"suppress{level}", suppressor)
        for level, width in enumerate(channels, start=3):
            self.add_module(f"encoder{level}", PriorEncoder(width))

    def forward(self, inputs: Sequence[Tensor]) -> list[Tensor | None]:
        """Inputs are [IR image, IR P3, IR P4, IR P5]. None marks a disabled level."""
        image, *features = inputs
        if len(features) != 3:
            raise ValueError("HMTPM expects [IR image, IR P3, IR P4, IR P5].")
        priors = self.prior_extractor(image)
        enabled = (self.use_gradient, self.use_contrast, self.use_residual, self.use_intensity)
        masked = [
            prior if active else torch.zeros_like(prior)
            for prior, active in zip(priors, enabled, strict=True)
        ]

        encoded = []
        for i, feature in enumerate(features):
            level = i + 3
            active = sum(enabled[i : i + 2])
            if active == 0:
                encoded.append(None)
                continue
            # P3 = gradient/contrast, P4 = contrast/residual, P5 = residual/intensity.
            pair = resize_like(torch.cat(masked[i : i + 2], dim=1), feature)
            if active == 2 and getattr(self, f"use_s{level}"):
                suppress = getattr(self, f"suppress{level}")
                pair, _ = suppress(pair, priors[3] if suppress.use_intensity else None)
            encode = getattr(self, f"encoder{level}")
            encoded.append(encode(pair))
        return encoded


class IRRefinement(HMTPM):
    """Apply R²-GAF after HMTPM, preserving the six original graph outputs."""

    def __init__(self, channels: Sequence[int], hmtpm: dict, cpcs: dict, r2gaf: dict):
        super().__init__(channels, cpcs=cpcs, **hmtpm)
        for level, width in enumerate(channels, start=3):
            self.add_module(f"r2gaf{level}", R2GAF(width, **r2gaf))

    def forward(self, inputs: Sequence[Tensor]) -> list[Tensor]:
        priors = super().forward(inputs)
        enhanced = []
        for i, (feature, prior) in enumerate(zip(inputs[1:], priors, strict=True)):
            if prior is None:
                enhanced.append(feature)
                priors[i] = torch.zeros_like(feature)
            else:
                refine = getattr(self, f"r2gaf{i + 3}")
                enhanced.append(refine(feature, prior))
        return enhanced + priors
