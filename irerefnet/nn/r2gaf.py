"""Response- and Representation-Guided Adaptive Fusion (R²-GAF)."""

import torch
from torch import Tensor, nn

from .common import ConvBNAct, register_scalar, resize_like


class R2GAF(nn.Module):
    """Predict a signed response from the prior and a gate from both representations."""

    def __init__(self, channels: int, alpha: float = 0.1, learnable: bool = False):
        super().__init__()
        hidden = min(64, max(16, channels // 4))
        self.response = nn.Sequential(ConvBNAct(channels, hidden), nn.Conv2d(hidden, channels, 1))
        # Preserve the historical name of the joint gating branch for state_dict compatibility.
        self.reliability = nn.Sequential(ConvBNAct(2 * channels, hidden), nn.Conv2d(hidden, channels, 1))
        # At initialization the response is zero and reliability is 0.5.
        for branch in (self.response, self.reliability):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)
        register_scalar(self, "alpha", alpha, learnable)

    def forward(self, infrared: Tensor, prior: Tensor) -> Tensor:
        prior = resize_like(prior, infrared)
        response = torch.tanh(self.response(prior))
        reliability = torch.sigmoid(self.reliability(torch.cat([infrared, prior], dim=1)))
        return infrared * (1.0 + self.alpha * reliability * response)
