"""Experimental heads for ordered, unpadded clips from a single study and plane."""

import torch
import torch.nn.functional as F
from torch import nn


class SliceContext(nn.Module):
    """Add a local correction to independent logits using pooled [B,T,C] features."""

    def __init__(self, channels=384, labels=117, width=128, dilations=(1, 2, 4)):
        super().__init__()
        self.radius = sum(dilations)
        self.project = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, width))
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(width, width, 3, dilation=d, padding=d, groups=width),
                nn.GELU(),
                nn.Conv1d(width, width, 1),
            )
            for d in dilations
        )
        self.out = nn.Linear(width, labels, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, features, logits):
        if (
            features.ndim != 3
            or logits.ndim != 3
            or features.shape[:2] != logits.shape[:2]
            or features.size(1) == 0
        ):
            raise ValueError("Expected matching nonempty [B,T,C] clips")
        if features.size(1) == 1:
            return logits
        x = self.project(features).transpose(1, 2)
        for layer in self.layers:
            x = x + layer(x)
        return logits + self.out(x.transpose(1, 2))

    @torch.inference_mode()
    def chunked(self, features, logits, chunk=128):
        """Chunk the temporal head, retaining only pooled features between encoder calls."""
        if chunk < 1 or not features.size(1) or features.shape[:2] != logits.shape[:2]:
            raise ValueError("Invalid chunk size or clip")
        parts = []
        for i in range(0, features.size(1), chunk):
            lo = max(0, i - self.radius)
            hi = i + chunk + self.radius
            z = self(features[:, lo:hi], logits[:, lo:hi])
            parts.append(z[:, i - lo : i - lo + chunk])
        return torch.cat(parts, dim=1)


class MaskAuxiliary(nn.Module):
    """Training-only multiscale projection to independent quarter-resolution masks."""

    def __init__(self, channels=(48, 96, 192, 384), labels=117, width=32):
        super().__init__()
        self.projections = nn.ModuleList(
            nn.Conv2d(c, width, 1, bias=False) for c in channels
        )
        self.head = nn.Sequential(
            nn.GroupNorm(4, width), nn.GELU(), nn.Conv2d(width, labels, 1)
        )

    def forward(self, maps):
        if not self.training:
            raise RuntimeError("Omit the auxiliary head at inference")
        x = None
        for proj, feature in zip(self.projections, maps, strict=True):
            y = proj(feature)
            x = (
                y
                if x is None
                else x
                + F.interpolate(
                    y, size=x.shape[-2:], mode="bilinear", align_corners=False
                )
            )
        return self.head(x)

    def loss(self, maps, targets, valid, pos_weight=1.0):
        logits = self(maps)
        if (
            targets.shape != logits.shape
            or valid.shape != logits.shape[:2]
            or valid.dtype != torch.bool
        ):
            raise ValueError(
                "Expected aligned [N,L,H/4,W/4] targets and [N,L] validity"
            )
        error = F.binary_cross_entropy_with_logits(
            logits.float(),
            targets.float(),
            reduction="none",
            pos_weight=logits.new_tensor(pos_weight, dtype=torch.float32),
        )
        return error.mean((-1, -2)).masked_fill(
            ~valid, 0
        ).sum() / valid.sum().clamp_min(1)
