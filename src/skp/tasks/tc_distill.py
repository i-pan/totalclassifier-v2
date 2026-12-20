"""Train a triplet student with an eval-only teacher outside its EMA and checkpoint."""

from copy import deepcopy
from importlib import import_module

import torch
import torch.nn.functional as F

from skp.tasks.tc import Task as SliceTask
from skp.tc.common import SHA, project_path
from skp.tc.store import sha

CANDIDATES = ("i03", "i04", "i05", "i06", "i07", "i08")


def directory(run):
    if run not in CANDIDATES:
        raise ValueError("Unknown scale teacher")
    return project_path("SKP_EXPERIMENTS_DIR", run, "scale-v100", "fixed_split")


def soft_loss(student, teacher, valid, temperature):
    """Independent binary KL, scaled to preserve gradients at higher temperature."""
    if (
        temperature <= 0
        or student.shape != teacher.shape
        or student.shape != valid.shape
    ):
        raise ValueError("Invalid distillation temperature or shape")
    target = teacher.detach().float() / temperature
    p = target.sigmoid()
    ce = F.binary_cross_entropy_with_logits(
        student.float() / temperature, p, reduction="none"
    )
    entropy = F.binary_cross_entropy_with_logits(target, p, reduction="none")
    return (
        (ce - entropy).masked_fill(~valid, 0).sum()
        * temperature**2
        / valid.sum().clamp_min(1)
    )


class Teacher:
    """Non-module holder so Lightning only manages the student."""

    def __init__(self, cfg, device):
        spec = cfg.kd_teacher
        run = spec["run"]
        path = directory(run) / "checkpoints/last.ckpt"
        assert spec["dataset"] == SHA == cfg.data_provenance["sha256"]
        assert sha(path) == spec["checkpoint_sha256"]
        parent = deepcopy(import_module("skp.configs." + run).cfg)
        assert (
            parent.target_order == cfg.target_order
            and parent.stem_mode == cfg.stem_mode == "stack"
        )
        parent.pretrained = False
        with torch.random.fork_rng(devices=[]):
            net = import_module("skp.models." + parent.model).Net(parent)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert (
            ck["prediction_weights"] == "ema"
            and ck["global_step"] == 20000
            and ck["epoch"] == 9
        )
        net.load_state_dict(
            {k.removeprefix("model."): v for k, v in ck["state_dict"].items()},
            strict=True,
        )
        self.net = net.requires_grad_(False).eval().to(device)
        self.size = parent.image_height
        self.chunk = cfg.kd_chunk

    @torch.no_grad()
    def __call__(self, x):
        assert not self.net.training and x.shape[1:3] == (3, 4)
        outputs = []
        for block in x.split(self.chunk):
            # All slices share the student's augmentation, including missing neighbors.
            scaled = F.interpolate(
                block.flatten(1, 2),
                size=(self.size, self.size),
                mode="bilinear",
                align_corners=False,
            )
            outputs.append(
                self.net({"x": scaled.unflatten(1, (3, 4))})["logits"].float()
            )
        return torch.cat(outputs)


class Task(SliceTask):
    def on_train_start(self):
        super().on_train_start()
        self.teacher = Teacher(self.cfg, self.device)

    def training_step(self, batch, batch_idx):
        target = self.teacher(batch["x"])
        out = self.model(batch, return_loss=True)
        hard = out.get("classification", out["loss"])
        soft = soft_loss(out["logits"], target, batch["valid"], self.cfg.kd_temperature)
        loss = torch.lerp(hard, soft, self.cfg.kd_weight)
        if self.cfg.get("aux_masks", False):
            # Distill only the class predictions. Keep the full I07 mask weight.
            loss = loss + self.cfg.aux_weight * out["loss_aux"]
            self.log("loss_aux", out["loss_aux"])
        self.log("loss_hard", hard)
        self.log("loss_distill", soft)
        self.log("loss", loss, prog_bar=True)
        return loss
