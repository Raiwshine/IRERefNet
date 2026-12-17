"""Infrared-Centered Residual Complementary Fusion Module (IRCFM)."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from .common import ConvBNAct, register_scalar, resize_like


class IRCFM(nn.Module):
    """Add a gated visible residual to the enhanced infrared features."""

    def __init__(
        self,
        c_rgb: int,
        c_ir: int,
        beta: float,
        learnable: bool = False,
        prior_channels: int = 0,
        reduction: int = 4,
        gate_bias: float = -1.0,
        zero_init_response: bool = True,
    ):
        super().__init__()
        if min(c_rgb, c_ir, reduction) <= 0 or prior_channels < 0:
            raise ValueError("Check the IRCFM channel counts and reduction.")
        self.use_prior = prior_channels > 0
        self.rgb_proj = ConvBNAct(c_rgb, c_ir)
        self.prior_proj = ConvBNAct(prior_channels, c_ir) if self.use_prior else None

        self.rgb_response = nn.Sequential(
            ConvBNAct(c_ir, c_ir, kernel=3),
            nn.Conv2d(c_ir, c_ir, 1, bias=False),
            nn.BatchNorm2d(c_ir),
        )
        hidden = max(c_ir // reduction, 16)
        gate_channels = (4 if self.use_prior else 3) * c_ir
        self.gate = nn.Sequential(ConvBNAct(gate_channels, hidden), nn.Conv2d(hidden, c_ir, 3, padding=1))
        register_scalar(self, "beta", beta, learnable)
        nn.init.constant_(self.gate[-1].bias, gate_bias)
        if zero_init_response:
            nn.init.zeros_(self.rgb_response[-1].weight)
            nn.init.zeros_(self.rgb_response[-1].bias)

    def forward(self, inputs: Sequence[Tensor]) -> Tensor:
        if len(inputs) != (3 if self.use_prior else 2):
            raise ValueError("Expected [visible, enhanced_ir] and a prior only if enabled.")
        visible, infrared = inputs[:2]
        projected = resize_like(self.rgb_proj(visible), infrared)
        # The recovered implementation uses the magnitude of the feature difference.
        gate_inputs = [infrared, projected, (infrared - projected).abs()]
        if self.use_prior:
            gate_inputs.append(resize_like(self.prior_proj(inputs[2]), infrared))
        gate = self.gate(torch.cat(gate_inputs, dim=1)).sigmoid()
        response = self.rgb_response(projected).tanh()
        return infrared + self.beta * gate * response
