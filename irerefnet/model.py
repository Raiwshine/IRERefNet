"""Assemble the dual-stream detector without editing the Ultralytics installation."""

from copy import deepcopy
from pathlib import Path

import torch
import yaml
from torch import nn
from ultralytics.nn.modules import C2PSA, OBB, SPPF, C3k2, Concat, Conv, Index
from ultralytics.nn.tasks import OBBModel
from ultralytics.utils.ops import make_divisible
from ultralytics.utils.torch_utils import initialize_weights

from . import CONFIGS
from .nn import IRCFM, IRRefinement
from .nn.common import RGBIRSplit

# Depth, width and maximum pre-scaling width from the source YAML.
SCALES = {
    "n": (0.33, 0.25, 1024),
    "s": (0.33, 0.50, 1024),
    "m": (0.67, 0.75, 768),
    "l": (1.00, 1.00, 512),
    "x": (1.00, 1.25, 512),
}


def read_config(source: str | Path | dict) -> dict:
    """Load a model recipe. Old positional YAML files are not accepted as new recipes."""
    if isinstance(source, dict):
        cfg = deepcopy(source)
    else:
        path = Path(source)
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        cfg["yaml_file"] = path.name
    if cfg.get("scale") not in SCALES or cfg.get("fusion") not in {"ircfm", "concat"}:
        raise ValueError("Use a model recipe from configs/ with an explicit scale and fusion.")
    if cfg["refine"]:
        for name in ("enabled", "eps", "k", "tau", "kappa"):
            if len(cfg["cpcs"][name]) != 3:
                raise ValueError(f"cpcs.{name} needs one value for each of P3, P4 and P5.")
    if cfg["fusion"] == "ircfm":
        if len(cfg["ircfm"]["beta"]) != 3:
            raise ValueError("ircfm.beta needs one value for each of P3, P4 and P5.")
        if cfg["ircfm"]["use_prior"] and not cfg["refine"]:
            raise ValueError("The optional IRCFM prior requires infrared refinement.")
    return cfg


class _Graph:
    """Build a flat module list so model.<index> keys match the research checkpoints."""

    def __init__(self, scale: str):
        depth, width, limit = SCALES[scale]
        self.widths = tuple(make_divisible(min(c, limit) * width, 8) for c in (64, 128, 256, 512, 1024))
        self.repeats = max(round(2 * depth), 1)
        self.large_blocks = scale in {"m", "l", "x"}
        self.layers = []
        self.save = set()

    def add(self, layer: nn.Module, source: int | list[int] = -1) -> int:
        """Record Ultralytics routing metadata. -1 refers to the immediately preceding output."""
        layer.i = len(self.layers)
        layer.f = source
        layer.type = type(layer).__name__
        layer.np = sum(p.numel() for p in layer.parameters())
        self.layers.append(layer)
        sources = [source] if isinstance(source, int) else source
        self.save.update(index for index in sources if index != -1)
        return layer.i

    def backbone(self, image: int) -> tuple[int, int, int]:
        """Create a fresh branch for one modality and return its P3/P4/P5 layer indices."""
        c1, c2, c3, c4, c5 = self.widths
        n = self.repeats
        self.add(Conv(3, c1, 3, 2), image)
        self.add(Conv(c1, c2, 3, 2))
        self.add(C3k2(c2, c3, n, self.large_blocks, e=0.25))
        self.add(Conv(c3, c3, 3, 2))
        p3 = self.add(C3k2(c3, c3, n, self.large_blocks, e=0.25))
        self.add(Conv(c3, c4, 3, 2))
        p4 = self.add(C3k2(c4, c4, n, c3k=True))
        self.add(Conv(c4, c5, 3, 2))
        self.add(C3k2(c5, c5, n, c3k=True))
        self.add(SPPF(c5, c5, 5))
        p5 = self.add(C2PSA(c5, c5, n))
        return p3, p4, p5

    def fusion(self, cfg: dict, rgb: tuple, ir: tuple, ir_image: int) -> list[int]:
        channels = self.widths[2:]
        priors = []
        if cfg["refine"]:
            refine = IRRefinement(channels, cfg["hmtpm"], cfg["cpcs"], cfg["r2gaf"])
            outputs = self.add(refine, [ir_image, *ir])
            ir = tuple(self.add(Index(i), outputs) for i in range(3))
            if cfg["fusion"] == "ircfm" and cfg["ircfm"]["use_prior"]:
                priors = [self.add(Index(i), outputs) for i in range(3, 6)]

        fused = []
        for i, width in enumerate(channels):
            inputs = [rgb[i], ir[i]]
            if cfg["fusion"] == "concat":
                self.add(Concat(1), inputs)
                fused.append(self.add(Conv(2 * width, width, 1, 1)))
            else:
                if priors:
                    inputs.append(priors[i])
                options = cfg["ircfm"]
                block = IRCFM(
                    width,
                    width,
                    beta=options["beta"][i],
                    learnable=options["learnable"],
                    prior_channels=width if priors else 0,
                )
                fused.append(self.add(block, inputs))
        return fused

    def head(self, fused: list[int], nc: int) -> None:
        """Top-down and bottom-up paths followed by the three-scale rotated box head."""
        p3, p4, p5 = fused
        c3, c4, c5 = self.widths[2:]
        n = self.repeats
        self.add(nn.Upsample(scale_factor=2, mode="nearest"), p5)
        self.add(Concat(1), [-1, p4])
        middle = self.add(C3k2(c5 + c4, c4, n, self.large_blocks))
        self.add(nn.Upsample(scale_factor=2, mode="nearest"))
        self.add(Concat(1), [-1, p3])
        small = self.add(C3k2(c4 + c3, c3, n, self.large_blocks))

        self.add(Conv(c3, c3, 3, 2))
        self.add(Concat(1), [-1, middle])
        medium = self.add(C3k2(c3 + c4, c4, n, self.large_blocks))
        self.add(Conv(c4, c4, 3, 2))
        self.add(Concat(1), [-1, p5])
        large = self.add(C3k2(c4 + c5, c5, n, c3k=True))
        self.add(OBB(nc=nc, ne=1, ch=(c3, c4, c5)), [small, medium, large])


class IRERefNet(OBBModel):
    """Keep the Ultralytics OBB forward pass and loss, with an explicit six-channel graph."""

    def __init__(
        self, cfg: str | Path | dict = CONFIGS / "irerefnet.yaml", nc: int = 5, verbose: bool = False
    ):
        # OBBModel normally calls a parser for stock layers. Construct our own graph here.
        nn.Module.__init__(self)
        self.yaml = read_config(cfg)
        self.yaml.update(nc=nc, channels=6)
        self.task = "obb"
        self.names = {i: str(i) for i in range(nc)}
        self.inplace = True

        graph = _Graph(self.yaml["scale"])
        pair = graph.add(RGBIRSplit())
        visible, thermal = graph.add(Index(0), pair), graph.add(Index(1), pair)
        rgb = graph.backbone(visible)
        ir = graph.backbone(thermal)
        fused = graph.fusion(self.yaml, rgb, ir, thermal)
        graph.head(fused, nc)
        self.model = nn.Sequential(*graph.layers)
        self.save = sorted(graph.save)

        # All supported widths share the same /8, /16, /32 downsampling schedule.
        head = self.model[-1]
        head.inplace = self.inplace
        self.stride = head.stride = torch.tensor([8.0, 16.0, 32.0])
        head.bias_init()
        initialize_weights(self)
        if verbose:
            self.info()
