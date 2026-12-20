import torch


class MaskedBCE(torch.nn.Module):
    def __init__(self, params):
        super().__init__()

    def forward(self, out, batch):
        losses = torch.nn.functional.binary_cross_entropy_with_logits(
            out["logits"].float(), batch["y"].float(), reduction="none"
        )
        mask = batch["valid"]
        n = mask.sum()
        return {
            "loss": (losses * mask).sum() / n.clamp_min(1),
            "loss_denominators": {"loss": n},
        }
