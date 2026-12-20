"""Center classification and a train-only stride-four mask head, without sequence context."""

from copy import copy
import torch
from skp.models.classification.tc_clips import Net as MaskClassifier
from skp.models.classification.tc_triplet import stacked_stem


class Net(MaskClassifier):
    def __init__(self, cfg):
        base = copy(cfg)
        base.with_context = False
        super().__init__(base)
        self.stack = cfg.stack_neighbors
        if self.stack:
            with torch.random.fork_rng(devices=[]):
                stem = "conv_stem" if hasattr(self.backbone, "conv_stem") else "stem_0"
                setattr(self.backbone, stem, stacked_stem(getattr(self.backbone, stem)))

    def forward(self, batch, return_loss=False):
        if not self.stack:
            return super().forward(batch, return_loss)
        x = batch["x"]
        if x.ndim == 4:
            x = x[:, None].expand(-1, 3, -1, -1, -1)
        out = super().forward(dict(batch, x=x.flatten(1, 2)), return_loss)
        if not self.training and return_loss:
            out["single_logits"] = super().forward({"x": x[:, 1].repeat(1, 3, 1, 1)})[
                "logits"
            ]
        return out
