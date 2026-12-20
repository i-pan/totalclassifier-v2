"""Four-window MobileNet students with center-mask supervision and I07 distillation."""

from .tc_auxiliary import auxiliary
from .j01 import cfg as student


def mobile(backbone, size):
    cfg = auxiliary(stack=True)
    cfg.tc_control = "j01"
    cfg.backbone = backbone
    # Skip the stride-two map. The auxiliary target grid has stride four.
    cfg.tc_backbone_args = {"out_indices": (1, 2, 3, 4)}
    cfg.image_height = cfg.image_width = size
    cfg.num_epochs = student.num_epochs
    cfg.scheduler_params["warmup_steps"] = student.scheduler_params["warmup_steps"]
    cfg.num_workers = student.num_workers
    cfg.task = student.task
    cfg.kd_teacher = {}
    cfg.kd_temperature = student.kd_temperature
    cfg.kd_weight = student.kd_weight
    cfg.kd_chunk = student.kd_chunk
    return cfg
