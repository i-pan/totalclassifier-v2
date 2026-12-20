"""Femto 256, matched to F03 with a frozen online teacher."""

from copy import deepcopy
from .f03 import cfg as control

cfg = deepcopy(control)
cfg.tc_control = "f03"
cfg.task = "tc_distill"
cfg.kd_teacher = {}
cfg.kd_temperature = 2.0
cfg.kd_weight = 0.5
cfg.kd_chunk = 48
cfg.num_workers = 4
