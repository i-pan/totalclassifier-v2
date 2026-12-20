"""D03-equivalent initialization for independent-center triplet experiments."""

import torch
from torch import nn
from skp.models.classification.tc import Net as Single


def stacked_stem(stem):
    assert stem.groups == 1
    conv = nn.Conv2d(
        3 * stem.in_channels,
        stem.out_channels,
        stem.kernel_size,
        stride=stem.stride,
        padding=stem.padding,
        dilation=stem.dilation,
        bias=stem.bias is not None,
    )
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[:, stem.in_channels : 2 * stem.in_channels].copy_(stem.weight)
        if conv.bias is not None:
            conv.bias.copy_(stem.bias)
    return conv


class SpatialDepth(nn.Module):
    """Apply a shared spatial projection, then a nonlinear residual across depth."""

    def __init__(self, stem):
        super().__init__()
        assert stem.groups == 1
        c = stem.out_channels
        self.spatial = nn.Conv3d(
            stem.in_channels,
            c,
            (1, *stem.kernel_size),
            stride=(1, *stem.stride),
            padding=(0, *stem.padding),
            dilation=(1, *stem.dilation),
            bias=stem.bias is not None,
        )
        self.depth = nn.Conv3d(c, c, (3, 1, 1), bias=False)
        with torch.no_grad():
            self.spatial.weight.copy_(stem.weight.unsqueeze(2))
            if stem.bias is not None:
                self.spatial.bias.copy_(stem.bias)
            self.depth.weight.zero_()

    def forward(self, x):
        features = self.spatial(x.transpose(1, 2))
        return features[:, :, 1] + self.depth(
            torch.nn.functional.gelu(features)
        ).squeeze(2)


class Net(Single):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.mode = cfg.stem_mode
        self.score_reverse = "tc.TripletAP" in cfg.metrics
        with torch.random.fork_rng(devices=[]):
            if self.mode == "stack":
                self.backbone.stem_0 = stacked_stem(self.backbone.stem_0)
            elif self.mode == "spatial_depth":
                self.backbone.stem_0 = SpatialDepth(self.backbone.stem_0)
            else:
                raise ValueError(self.mode)

    def predict(self, x):
        if x.ndim == 4:
            x = x[:, None].expand(-1, 3, -1, -1, -1)
        if x.ndim != 5 or x.shape[1:3] != (3, 4):
            raise ValueError("Expected [B,3,4,H,W] or [B,4,H,W]")
        return super().forward({"x": x.flatten(1, 2) if self.mode == "stack" else x})[
            "logits"
        ]

    def forward(self, batch, return_loss=False):
        x = batch["x"]
        out = {"logits": self.predict(x)}
        if not self.training and return_loss:
            if self.score_reverse:
                out["reverse_logits"] = (
                    self.predict(x.flip(1)) if x.ndim == 5 else out["logits"]
                )
            out["single_logits"] = (
                self.predict(x[:, 1]) if x.ndim == 5 else out["logits"]
            )
        if return_loss:
            out.update(self.criterion(out, batch))
        return out
