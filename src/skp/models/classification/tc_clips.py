from itertools import groupby
import torch
from skp.models.classification.tc import Net as Classifier
from skp.models.classification.tc_context import MaskAuxiliary, SliceContext


def mask_targets(layers, frames, n, classes):
    """Any foreground pixel in each stride-four cell. Preserve concurrent labels."""
    h, w = layers.shape[-2:]
    if h % 4 or w % 4:
        raise ValueError("Expected image dimensions divisible by four")
    area = (h // 4) * (w // 4)
    rows = torch.arange(h, device=layers.device) // 4
    cols = torch.arange(w, device=layers.device) // 4
    cell = rows[:, None] * (w // 4) + cols
    offsets = frames[:, None, None] * (classes + 1)
    idx = (offsets + layers) * area + cell
    targets = torch.zeros(
        n * (classes + 1) * area, dtype=torch.bool, device=layers.device
    )
    targets.scatter_(0, idx.flatten(), True)
    return targets.view(n, classes + 1, h // 4, w // 4)[:, 1:]


def mask_validity(targets, y, valid):
    # A small positive can disappear during a spatial warp.
    return valid & (targets.flatten(2).any(-1) == y.bool())


class Net(Classifier):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.context_weight = cfg.context_weight
        self.aux_weight = cfg.aux_weight
        self.aux_pos_weight = cfg.aux_pos_weight
        channels = self.backbone.feature_info.channels()
        assert self.pool == "avg"
        # Keep backbone/dropout RNG and each optional initialization matched.
        with torch.random.fork_rng(devices=[]):
            self.context = (
                SliceContext(channels[-1], cfg.num_classes)
                if cfg.with_context
                else None
            )
        with torch.random.fork_rng(devices=[]):
            self.aux = (
                MaskAuxiliary(channels, cfg.num_classes) if cfg.aux_masks else None
            )

    def forward(self, batch, return_loss=False):
        maps = self.backbone(batch["x"] * 2 - 1)
        features = maps[-1].mean((2, 3))
        single = self.linear(self.dropout(features))
        z = single
        if self.context is not None:
            groups = []
            start = 0
            for length, items in groupby(batch["lengths"]):
                count = len(list(items))
                end = start + length * count
                groups.append(
                    self.context(
                        features[start:end].reshape(count, length, -1),
                        single[start:end].reshape(count, length, -1),
                    ).flatten(0, 1)
                )
                start = end
            if start != len(features):
                raise ValueError("Clip boundaries do not cover batch")
            z = torch.cat(groups)
        if "left" in batch:
            core = slice(batch["left"], batch["left"] + len(batch["y"]))
            z, single = z[core], single[core]
        out = {"logits": z, "single_logits": single}
        if return_loss:
            out.update(self.criterion(out, batch))
            if self.training:
                if self.context is not None:
                    independent = self.criterion({"logits": single}, batch)["loss"]
                    out["loss_single"] = independent
                    out["loss_context"] = out["loss"]
                    out["loss"] = (
                        self.context_weight * out["loss"]
                        + (1 - self.context_weight) * independent
                    )
                if self.aux is not None:
                    targets = mask_targets(
                        batch["masks"], batch["mask_frames"], *z.shape
                    )
                    out["loss_aux"] = self.aux.loss(
                        maps,
                        targets,
                        mask_validity(targets, batch["y"], batch["valid"]),
                        pos_weight=self.aux_pos_weight,
                    )
                    out["classification"] = out["loss"]
                    out["loss"] = out["loss"] + self.aux_weight * out["loss_aux"]
        return out
