"""Context-dependent feature modulation before F01's fixed classifier."""

import math
import torch
from torch import nn


class FeatureFusion(nn.Module):
    def __init__(self, channels, kind, window=32):
        super().__init__()
        self.kind = kind
        self.window = window
        width = 128
        self.project = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, width))
        if kind == "bigru":
            self.encoder = nn.GRU(width, 96, batch_first=True, bidirectional=True)
            hidden = 192
        elif kind == "transformer":
            self.encoder = nn.Sequential(
                *[
                    nn.TransformerEncoderLayer(
                        width,
                        4,
                        256,
                        dropout=0.0,
                        activation="gelu",
                        batch_first=True,
                        norm_first=True,
                    )
                    for _ in range(2)
                ]
            )
            hidden = width
        else:
            raise ValueError(kind)
        self.norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, 2 * channels, bias=False)
        nn.init.zeros_(self.out.weight)

    def local(self, x):
        h = self.project(x)
        if self.kind == "bigru":
            h, _ = self.encoder(h)
        else:
            # Centered sinusoidal positions preserve direction at every clip length.
            n, d = h.shape[1:]
            pos = torch.arange(n, device=h.device) - (n - 1) / 2
            freq = torch.exp(
                torch.arange(0, d, 2, device=h.device) * (-math.log(10000) / d)
            )
            a = pos[:, None] * freq
            h = self.encoder(h + torch.stack([a.sin(), a.cos()], -1).flatten(1))
        scale, shift = self.out(self.norm(h)).chunk(2, -1)
        return x * scale.tanh() + shift

    def forward(self, x):
        n = x.size(1)
        if n == 1:
            return x
        # Keep recurrent and attention operations in FP32 under BF16 autocast.
        with torch.autocast(device_type=x.device.type, enabled=False):
            f = x.float()
            if n <= self.window:
                delta = self.local(f)
            else:
                step = self.window // 2
                delta = torch.zeros_like(f)
                count = f.new_zeros(1, n, 1)
                for start in range(0, n - step, step):
                    region = slice(start, start + self.window)
                    delta[:, region] += self.local(f[:, region])
                    count[:, region] += 1
                delta = delta / count
            return (f + delta).to(x.dtype)
