import torch
import numpy as np
from pathlib import Path
from skp.tc.common import score


class PlaneAP(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.rows = []

    def update(self, out, batch):
        self.rows.append(
            (
                batch["y"].cpu().numpy(),
                out["logits"].detach().float().cpu().numpy(),
                batch["plane"].cpu().numpy(),
            )
        )

    def compute(self):
        y, z, p = [np.concatenate(t) for t in zip(*self.rows)]
        metrics, ap = score(y, z, p, self.cfg.target_order)
        if len(y) == 79690:
            path = Path(self.cfg.save_dir) / "per_class"
            path.mkdir(exist_ok=True)
            np.save(path / f"pass_{len(list(path.glob('pass_*.npy'))):03d}.npy", ap)
        return {k: torch.tensor(v) for k, v in metrics.items()}


class ClipAP(PlaneAP):
    """Score independent predictions on exactly the same non-halo slices."""

    def reset(self):
        super().reset()
        self.independent = []

    def update(self, out, batch):
        super().update(out, batch)
        if self.cfg.with_context:
            self.independent.append(out["single_logits"].detach().float().cpu().numpy())

    def compute(self):
        result = super().compute()
        if self.cfg.with_context:
            y, _, p = [np.concatenate(t) for t in zip(*self.rows)]
            metrics, _ = score(
                y, np.concatenate(self.independent), p, self.cfg.target_order
            )
            result.update(
                {
                    "single_" + k: torch.tensor(v)
                    for k, v in metrics.items()
                    if k.startswith("map_")
                }
            )
        else:
            result["single_map_macro"] = result["map_macro"]
        return result


class TripletAP(ClipAP):
    """Keep ordered AP primary. Score reversed neighbors on the same centers."""

    def reset(self):
        super().reset()
        self.reverse = []

    def update(self, out, batch):
        super().update(out, batch)
        self.reverse.append(out["reverse_logits"].detach().float().cpu().numpy())

    def compute(self):
        result = super().compute()
        y, _, p = [np.concatenate(t) for t in zip(*self.rows)]
        metrics, _ = score(y, np.concatenate(self.reverse), p, self.cfg.target_order)
        result.update(
            {
                "reverse_" + k: torch.tensor(v)
                for k, v in metrics.items()
                if k.startswith("map_")
            }
        )
        return result


class SequenceAP(PlaneAP):
    """Score sequence, triplet-only and genuinely isolated inputs on the same centers."""

    def reset(self):
        super().reset()
        self.modes = {"triplet": [], "single": []}

    def update(self, out, batch):
        super().update(out, batch)
        for mode, rows in self.modes.items():
            rows.append(out[mode + "_logits"].detach().float().cpu().numpy())

    def compute(self):
        result = super().compute()
        y, _, p = [np.concatenate(t) for t in zip(*self.rows)]
        for mode, rows in self.modes.items():
            metrics, _ = score(y, np.concatenate(rows), p, self.cfg.target_order)
            result.update(
                {
                    mode + "_" + k: torch.tensor(v)
                    for k, v in metrics.items()
                    if k.startswith("map_")
                }
            )
        return result
