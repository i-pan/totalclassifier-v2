"""Fine-tune a residual temporal correction to the final F01 EMA."""

from itertools import groupby
import json

import numpy as np
import torch

from skp.models.classification.tc_triplet import Net as Triplet
from skp.models.classification.tc_context import SliceContext
from skp.models.classification.tc_fusion import FeatureFusion
from skp.paths import project_path
from skp.tc.common import SHA
from skp.tc.store import sha


def parent_weights(cfg):
    root = project_path("SKP_EXPERIMENTS_DIR", "f01", "triplet-v100", "fixed_split")
    path = root / "checkpoints/last.ckpt"
    assert sha(path) == cfg.parent_sha256
    with np.load(root / "predictions/validation_predictions_final.npz") as f:
        meta = json.loads(str(f["metadata"]))
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert (
        meta["data_provenance"]["sha256"] == SHA
        and meta["target_order"] == cfg.target_order
    )
    assert ck["global_step"] == meta["step"] == 30000 and ck["epoch"] == 14
    assert ck["prediction_weights"] == meta["prediction_weights"] == "ema"
    return {k.removeprefix("model."): v for k, v in ck["state_dict"].items()}


class Net(Triplet):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.load_state_dict(parent_weights(cfg), strict=True)
        self.frozen = cfg.frozen_encoder
        self.linear.requires_grad_(False)
        if self.frozen:
            self.backbone.requires_grad_(False)
        self.fusion = cfg.get("fusion_head")
        with torch.random.fork_rng(devices=[]):
            if self.fusion:
                assert cfg.with_context and cfg.temporal_halo * 2 == cfg.context_window
                assert (
                    cfg.core_size % cfg.temporal_halo == 0
                    and max(cfg.clip_lengths) <= cfg.context_window
                )
                self.context = FeatureFusion(
                    self.linear.in_features, self.fusion, cfg.context_window
                )
            else:
                self.context = (
                    SliceContext(self.linear.in_features, cfg.num_classes)
                    if cfg.with_context
                    else None
                )
        self.context_weight = cfg.context_weight
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.linear.eval()
        self.dropout.eval()
        if self.frozen:
            self.backbone.eval()
        return self

    def correct(self, features, z, lengths):
        if self.context is None:
            return z
        start = 0
        out = []
        for t, items in groupby(lengths):
            n = sum(1 for _ in items)
            end = start + n * t
            f = features[start:end].reshape(n, t, -1)
            if self.fusion:
                out.append(self.context(f).flatten(0, 1))
            else:
                out.append(
                    self.context(f, z[start:end].reshape(n, t, -1)).flatten(0, 1)
                )
            start = end
        assert start == len(z)
        combined = torch.cat(out)
        return self.linear(combined) if self.fusion else combined

    def forward(self, batch, return_loss=False):
        x = batch["x"]
        features = self.backbone(x.flatten(1, 2) * 2 - 1)[-1].mean((2, 3))
        independent = self.linear(features)
        logits = self.correct(features, independent, batch["lengths"])
        if "left" in batch:
            core = slice(batch["left"], batch["left"] + len(batch["y"]))
            logits, independent = logits[core], independent[core]
        out = {"logits": logits, "triplet_logits": independent}
        if not self.training and return_loss:
            # Re-run the encoder with the center in all three slots.
            out["single_logits"] = self.predict(
                x[core, 1] if "left" in batch else x[:, 1]
            )
        if return_loss:
            out.update(self.criterion(out, batch))
            if self.training and self.context is not None and not self.frozen:
                direct = self.criterion({"logits": independent}, batch)["loss"]
                out["loss_direct"] = direct
                out["loss"] = (
                    self.context_weight * out["loss"]
                    + (1 - self.context_weight) * direct
                )
        return out
