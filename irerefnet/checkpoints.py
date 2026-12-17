"""Load trusted research checkpoints without installing a modified Ultralytics fork."""

from pathlib import Path

import torch
from ultralytics.nn.modules import Index
from ultralytics.nn.tasks import temporary_modules

from .nn import CPCS, IRCFM, R2GAF, IRRefinement
from .nn.common import ConvBNAct, RGBIRSplit
from .nn.hmtpm import PriorEncoder, ThermalPriorExtractor

# These names occur in the original pickled module trees, including the dual baseline.
HMAPIM_IRCS = IRRefinement
HMAPIMSelect = Index
PriorConsistencySuppressor = CPCS
__all__ = [
    "load_model",
    "RGBIRSplit",
    "HMAPIM_IRCS",
    "HMAPIMSelect",
    "PriorConsistencySuppressor",
    "ThermalPriorExtractor",
    "PriorEncoder",
    "ConvBNAct",
    "R2GAF",
    "IRCFM",
]
_LEGACY_MODULES = {f"ultralytics.nn.modules.{name}": __name__ for name in ("rgbir_split", "mapim", "ircfm")}


def load_model(weights: str | Path, device: str | torch.device = "cpu") -> torch.nn.Module:
    """Read a local .pt file. Only load files from a trusted source because .pt uses pickle."""
    path = Path(weights).expanduser().resolve(strict=True)
    if path.suffix.lower() != ".pt":
        raise ValueError(f"Expected an Ultralytics .pt checkpoint, got {path.name}")
    with temporary_modules(modules=_LEGACY_MODULES):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        model = checkpoint.get("ema") or checkpoint.get("model")
    else:
        model = checkpoint
    if not isinstance(model, torch.nn.Module) or getattr(model, "yaml", {}).get("channels") != 6:
        raise ValueError("Expected a six-channel IRERefNet or dual-stream OBB checkpoint.")
    # Historical files include entire batches of temporary feature maps. Drop their references.
    for module in model.modules():
        if isinstance(module, IRRefinement | CPCS | IRCFM | R2GAF):
            for name in list(vars(module)):
                if name == "debug_cache" or name.startswith("last_"):
                    delattr(module, name)
    return model.float().to(device).eval()
