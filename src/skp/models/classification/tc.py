import torch
from torch import nn
from timm import create_model


class Net(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.backbone = create_model(
            cfg.backbone,
            pretrained=cfg.pretrained,
            features_only=True,
            in_chans=cfg.num_input_channels,
            **cfg.get("tc_backbone_args", {"num_classes": 0, "global_pool": ""}),
        )
        self.pool = cfg.pool
        if self.pool not in ("avg", "avgmax"):
            raise ValueError(self.pool)
        self.dropout = nn.Dropout(cfg.dropout)
        self.linear = nn.Linear(
            self.backbone.feature_info.channels()[-1]
            * (2 if self.pool == "avgmax" else 1),
            cfg.num_classes,
        )
        self.criterion = None

    def set_criterion(self, loss):
        self.criterion = loss

    def forward(self, batch, return_loss=False):
        spatial = self.backbone(batch["x"] * 2 - 1)[-1]
        features = spatial.mean((2, 3))
        if self.pool == "avgmax":
            features = torch.cat([features, spatial.amax((2, 3))], dim=1)
        out = {"logits": self.linear(self.dropout(features))}
        if return_loss:
            out.update(self.criterion(out, batch))
        return out
