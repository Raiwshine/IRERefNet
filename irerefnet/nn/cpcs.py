"""Cross-Prior Combined-Response Suppression (CPCS)."""

import torch
from torch import Tensor, nn

from .common import normalize, resize_like


class CPCS(nn.Module):
    """Use one spatial gate for both priors. The score may also use auxiliary intensity."""

    def __init__(
        self,
        eps: float,
        k: float,
        tau: float,
        kappa: float,
        dynamic_tau: bool,
        learnable_weights: bool,
        *,
        use_intensity: bool = False,
        lambda_i: float = 0.0,
    ):
        super().__init__()
        if not 0 <= eps <= 1 or k <= 0 or lambda_i < 0:
            raise ValueError("CPCS requires 0 <= eps <= 1, k > 0 and lambda_i >= 0.")
        self.eps = eps
        self.dynamic_tau = dynamic_tau
        self.learnable_weights = learnable_weights
        self.use_intensity = use_intensity
        self.lambda_i = lambda_i
        for name, value in (("k", k), ("tau", tau), ("kappa", kappa)):
            self.register_buffer(name, torch.tensor(float(value)))

        initial = torch.tensor([1.0, 1.0, lambda_i] if use_intensity else [1.0, 1.0])
        self.register_buffer("score_scale", initial.sum())
        if learnable_weights:
            probabilities = initial / (self.score_scale + 1e-6)
            self.weight_logits = nn.Parameter(torch.log(probabilities + 1e-6))

    def compute_score(self, first: Tensor, second: Tensor, auxiliary: Tensor | None) -> Tensor:
        if self.learnable_weights:
            weights = self.score_scale * self.weight_logits.softmax(dim=0)
            score = weights[0] * first + weights[1] * second
            return score if auxiliary is None else score + weights[2] * auxiliary
        score = first + second
        return score if auxiliary is None else score + self.lambda_i * auxiliary

    def compute_tau(self, score: Tensor) -> Tensor:
        if not self.dynamic_tau:
            return self.tau
        mean = score.mean(dim=(-2, -1), keepdim=True)
        std = score.std(dim=(-2, -1), keepdim=True, unbiased=False)
        return mean + self.kappa * std

    def forward(self, pair: Tensor, intensity: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Return the gated pair and the sigmoid mask before the retention floor."""
        if pair.ndim != 4 or pair.shape[1] != 2:
            raise ValueError(f"Expected a prior pair [B, 2, H, W], got {tuple(pair.shape)}")
        auxiliary = None
        if self.use_intensity and intensity is not None:
            auxiliary = normalize(resize_like(intensity, pair))
        score = self.compute_score(normalize(pair[:, :1]), normalize(pair[:, 1:]), auxiliary)
        mask = torch.sigmoid(self.k * (score - self.compute_tau(score)))
        return pair * (self.eps + (1.0 - self.eps) * mask), mask
