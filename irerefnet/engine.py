"""Bind the paired dataset to Ultralytics training and standalone OBB validation."""

from ultralytics.models.yolo.obb import OBBTrainer, OBBValidator
from ultralytics.utils import RANK
from ultralytics.utils.torch_utils import unwrap_model

from .data.dataset import build_dataset
from .model import IRERefNet


class PairedTrainer(OBBTrainer):
    """Use the same OBB loss, optimizer and metrics as the source framework."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = IRERefNet(cfg, nc=self.data["nc"], verbose=verbose and RANK == -1)
        if weights is not None:
            model.load_state_dict(weights.float().state_dict(), strict=True)
        return model

    def build_dataset(self, img_path, mode="train", batch=None):
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        return build_dataset(self.args, self.data, img_path, mode, batch, stride)


class PairedValidator(OBBValidator):
    """A standalone validator must build the six-channel dataset itself."""

    def build_dataset(self, img_path, mode="val", batch=None):
        return build_dataset(self.args, self.data, img_path, self.args.split, batch, self.stride)

    def init_metrics(self, model):
        super().init_metrics(model)
        if self.names != self.data["names"]:
            raise ValueError(f"Class order mismatch. Model {self.names}, dataset {self.data['names']}")
